"""
多级缓存层
==========
提供进程内 LRU + Redis 双层缓存，所有缓存项均支持优雅降级（Redis 不可用时自动退化为进程内缓存）。

缓存层级：
  L1 进程内 LRU：functools.lru_cache，进程生命周期内有效，命中零延迟
  L2 Redis 跨副本共享：多 worker / 多副本共享，TTL 控制

设计原则：
  - 所有 Redis 调用包裹在 try/except 中，失败时退化为 None（缓存未命中），绝不抛异常
  - 缓存 key 通过 stable_hash 保证确定性，namespace 隔离不同 Profile/模型
  - 仅缓存"纯函数"调用（相同输入必相同输出），不缓存含副作用或时间敏感的操作
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import pickle
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

logger = logging.getLogger("HrRAG.cache")

# ── 配置开关（运行时读取，支持环境变量动态调整）──────────────────────────
_CACHE_ENABLED = os.environ.get("HRRAG_CACHE_ENABLED", "1") == "1"
_REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
_REDIS_NAMESPACE = os.environ.get("HRRAG_CACHE_NAMESPACE", "hrrag")

# ── Redis 客户端（懒加载，连接失败时降级）──────────────────────────────
_redis_client = None
_redis_available: bool | None = None  # None=未探测, True/False=已探测
_redis_lock = threading.Lock()


def _get_redis():
    """懒加载 Redis 客户端，连接失败时永久降级（避免每次请求都尝试连接）"""
    global _redis_client, _redis_available
    if _redis_available is False:
        return None
    if _redis_client is not None:
        return _redis_client
    with _redis_lock:
        if _redis_client is not None:
            return _redis_client
        try:
            import redis
            _redis_client = redis.Redis.from_url(
                _REDIS_URL, decode_responses=False,
                socket_connect_timeout=2, socket_timeout=2,
                retry_on_timeout=False,
            )
            _redis_client.ping()
            _redis_available = True
            logger.info(f"Redis 缓存已连接：{_REDIS_URL}")
        except ImportError:
            logger.warning("未安装 redis 包，缓存退化为进程内 LRU")
            _redis_available = False
        except Exception as e:
            logger.warning(f"Redis 连接失败，缓存退化为进程内 LRU：{e}")
            _redis_client = None
            _redis_available = False
    return _redis_client if _redis_available else None


def is_redis_available() -> bool:
    """暴露 Redis 可用性，供健康检查使用"""
    return _get_redis() is not None


def reset_cache_state() -> None:
    """重置缓存连接状态（Profile 切换 / 测试场景使用）"""
    global _redis_client, _redis_available
    with _redis_lock:
        if _redis_client is not None:
            try:
                _redis_client.close()
            except Exception:
                pass
        _redis_client = None
        _redis_available = None


# ── 线程安全的进程内 LRU ──────────────────────────────────────────────
class _ThreadSafeLRU:
    """线程安全 LRU，作为 Redis 不可用时的降级缓存。

    除项数上限（maxsize）外，新增字节预算（max_bytes）：缓存值可能是
    embedding 向量、rerank 结果（含文档原文）等大对象，仅限项数时
    大对象换入换出会撑爆进程内存（历史 OOMKilled 根因之一）。超预算
    时从最久未用淘汰，直至低于 80% 预算。
    """

    def __init__(self, maxsize: int = 512, max_bytes: int = 512 * 1024 * 1024):
        self._data: OrderedDict = OrderedDict()
        self._maxsize = maxsize
        self._max_bytes = max_bytes
        self._bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def _size_of(value: Any) -> int:
        """近似对象占用字节：小对象用 sys.getsizeof，大对象用 pickle 长度（更准）。"""
        try:
            s = sys.getsizeof(value)
            if s > 4096:
                return len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
            return s + 64
        except Exception:
            return 4096

    def get(self, key: str) -> Any:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._data:
                self._bytes -= self._size_of(self._data[key])
            self._data[key] = value
            self._data.move_to_end(key)
            self._bytes += self._size_of(value)
            while (len(self._data) > self._maxsize) or (
                    self._max_bytes and self._bytes > self._max_bytes):
                _k, _v = self._data.popitem(last=False)
                self._bytes -= self._size_of(_v)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._bytes = 0

    def delete(self, key: str) -> None:
        with self._lock:
            if key in self._data:
                self._bytes -= self._size_of(self._data.pop(key))

    @property
    def approx_bytes(self) -> int:
        return self._bytes


_local_lru = _ThreadSafeLRU(
    maxsize=int(os.environ.get("HRRAG_LOCAL_CACHE_MAX_ITEMS", "2048")),
    max_bytes=int(os.environ.get(
        "HRRAG_LOCAL_CACHE_MAX_BYTES", str(512 * 1024 * 1024))),
)


# ── 工具函数 ──────────────────────────────────────────────────────────
def stable_hash(obj: Any) -> str:
    """对任意可序列化对象生成稳定 hash（不依赖 Python hash 随机化）"""
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def _namespaced_key(namespace: str, key: str) -> str:
    return f"{_REDIS_NAMESPACE}:{namespace}:{key}"


# ── 双层缓存装饰器 ────────────────────────────────────────────────────
def cached(
    namespace: str,
    ttl: int = 3600,
    key_fn: Callable[..., str] | None = None,
    local_only: bool = False,
):
    """双层缓存装饰器

    Args:
        namespace: 缓存命名空间（如 embed / vec_recall / rerank / parse_query）
        ttl: Redis 缓存过期秒数
        key_fn: 自定义 key 生成函数，签名 (*args, **kwargs) -> str；默认对所有参数做 hash
        local_only: True 时仅使用进程内 LRU，不写 Redis（用于结果体积大或实例特定的场景）

    Returns:
        装饰后的函数，调用时优先查 L1 LRU，未命中查 L2 Redis，仍未命中执行原函数并回填
    """
    def decorator(fn: Callable) -> Callable:
        if not _CACHE_ENABLED:
            return fn

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            # 生成 cache key
            try:
                if key_fn is not None:
                    cache_key = key_fn(*args, **kwargs)
                else:
                    cache_key = stable_hash({"args": args[1:] if args and args[0] is wrapper else args,
                                              "kwargs": kwargs})
            except Exception:
                # key 生成失败则不缓存
                return fn(*args, **kwargs)

            local_key = f"{namespace}:{cache_key}"

            # L1: 进程内 LRU
            cached_val = _local_lru.get(local_key)
            if cached_val is not None:
                return cached_val

            # L2: Redis
            if not local_only:
                r = _get_redis()
                if r is not None:
                    try:
                        raw = r.get(_namespaced_key(namespace, cache_key))
                        if raw is not None:
                            val = pickle.loads(raw)
                            _local_lru.set(local_key, val)
                            return val
                    except Exception as e:
                        logger.debug(f"Redis 读缓存失败（namespace={namespace}）：{e}")

            # 未命中：执行原函数
            result = fn(*args, **kwargs)

            # 回填缓存
            _local_lru.set(local_key, result)
            if not local_only:
                r = _get_redis()
                if r is not None:
                    try:
                        r.setex(_namespaced_key(namespace, cache_key), ttl, pickle.dumps(result))
                    except Exception as e:
                        logger.debug(f"Redis 写缓存失败（namespace={namespace}）：{e}")

            return result

        # 暴露原函数，便于测试或强制绕过缓存
        wrapper.__wrapped__ = fn  # type: ignore
        return wrapper

    return decorator


def invalidate_namespace(namespace: str) -> int:
    """清空指定 namespace 下的所有 Redis 缓存（Profile 切换时调用）"""
    count = 0
    r = _get_redis()
    if r is not None:
        try:
            pattern = f"{_REDIS_NAMESPACE}:{namespace}:*"
            keys = list(r.scan_iter(match=pattern, count=200))
            if keys:
                r.delete(*keys)
                count = len(keys)
                logger.info(f"已清空缓存 namespace={namespace}（{count} 条）")
        except Exception as e:
            logger.warning(f"清空缓存 namespace={namespace} 失败：{e}")
    return count


def clear_all_local() -> None:
    """清空进程内 LRU（测试场景使用）"""
    _local_lru.clear()


# ── 原始读写接口（业务侧手动缓存管理，如点赞问答复用）───────────────
def cache_set(namespace: str, key: str, value: Any, ttl: int = 3600) -> None:
    """直接写入缓存项：进程内 LRU + Redis（Redis 不可用时仅进程内）。"""
    local_key = f"{namespace}:{key}"
    _local_lru.set(local_key, value)
    r = _get_redis()
    if r is not None:
        try:
            r.setex(_namespaced_key(namespace, key), ttl, pickle.dumps(value))
        except Exception as e:
            logger.debug(f"Redis 写缓存失败（namespace={namespace}）：{e}")


def cache_get(namespace: str, key: str) -> Any:
    """直接读取缓存项：L1 进程内 LRU → L2 Redis；未命中返回 None。"""
    local_key = f"{namespace}:{key}"
    val = _local_lru.get(local_key)
    if val is not None:
        return val
    r = _get_redis()
    if r is not None:
        try:
            raw = r.get(_namespaced_key(namespace, key))
            if raw is not None:
                val = pickle.loads(raw)
                _local_lru.set(local_key, val)
                return val
        except Exception as e:
            logger.debug(f"Redis 读缓存失败（namespace={namespace}）：{e}")
    return None


def cache_delete(namespace: str, key: str) -> None:
    """删除缓存项（进程内 LRU 与 Redis 双删）。"""
    _local_lru.delete(f"{namespace}:{key}")
    r = _get_redis()
    if r is not None:
        try:
            r.delete(_namespaced_key(namespace, key))
        except Exception as e:
            logger.debug(f"Redis 删缓存失败（namespace={namespace}）：{e}")
