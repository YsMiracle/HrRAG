# -*- coding: utf-8 -*-
"""
运行时功能开关（KV 持久化 + 进程内短 TTL 缓存）
═══════════════════════════════════════════════════════════════════
测试性功能开关（图片溯源 image_evidence、章节层级智能二次召回 hierarchy_search
等）统一由本模块管理：

- 状态写入应用库 KV（PolarDB 优先，SQLite 降级），多副本一致；
- key 按部署环境隔离（feature_flag:{env}:{name}），UAT / PRO 互不覆盖；
- 进程内短 TTL 缓存（默认 5s，对齐 config._PROFILE_SYNC_INTERVAL），避免每次
  查询都打库；库不可用时降级到调用方传入的 default。

独立成轻量模块的原因：检索层（retrieval/retriever.py）与路由层
（app/routers/admin.py）都要读写开关，且检索层不能依赖 FastAPI 路由层，
否则形成循环导入。
"""
from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

# KV key 前缀（后接 :{env}:{name}）
_FLAG_KEY_PREFIX = "feature_flag"

# 进程内短 TTL 缓存：{name: (value_bool, monotonic_expire_ts)}
_flag_cache: dict[str, tuple[bool, float]] = {}

# 字符串型设置的进程内短 TTL 缓存：{name: (value_str, monotonic_expire_ts)}
# 与布尔开关分开，避免类型混淆；用于「多选项」类设置（如 page_image_source）。
_str_cache: dict[str, tuple[str, float]] = {}


def _flag_ttl() -> float:
    """缓存 TTL（秒）；读 config.FEATURE_FLAG_TTL，缺失降级 5.0。"""
    try:
        from config import FEATURE_FLAG_TTL
        return float(FEATURE_FLAG_TTL)
    except Exception:
        return 5.0


def _flag_key(name: str) -> str:
    """KV 键名，按部署环境隔离：feature_flag:{env}:{name}。"""
    try:
        from config import get_environment
        env = get_environment()
    except Exception:
        env = "uat"
    return f"{_FLAG_KEY_PREFIX}:{env}:{name}"


def get_flag(name: str, default: bool = False) -> bool:
    """读取功能开关。

    进程内短 TTL 缓存命中直接返回；未命中时读 KV，库不可用 / 无记录降级 default。
    """
    now = time.monotonic()
    cached = _flag_cache.get(name)
    if cached is not None and cached[1] > now:
        return cached[0]

    value = default
    try:
        from app.kb_meta_kv import kv_load
        data = kv_load(_flag_key(name))
        if isinstance(data, dict) and "enabled" in data:
            value = bool(data["enabled"])
        elif data is not None:
            value = bool(data)
    except Exception as e:
        logger.debug(f"[feature-flags] 读取 {name} 失败，降级 default={default}: {e}")

    _flag_cache[name] = (value, now + _flag_ttl())
    return value


def set_flag(name: str, enabled: bool) -> bool:
    """写入功能开关到 KV，并立即失效本进程缓存。返回 KV 是否写入成功。"""
    enabled = bool(enabled)
    ok = False
    try:
        from app.kb_meta_kv import kv_save
        ok = bool(kv_save(_flag_key(name), {"enabled": enabled}))
    except Exception as e:
        logger.warning(f"[feature-flags] 写入 {name} 失败（仅本进程生效）: {e}")

    # 无论库写入成功与否都刷新本进程缓存，保证当前 worker 立即生效
    _flag_cache[name] = (enabled, time.monotonic() + _flag_ttl())
    logger.info(f"[feature-flags] {name} = {enabled} (kv_saved={ok})")
    return ok


def invalidate(name: str | None = None) -> None:
    """失效缓存：不传 name 清空全部，否则只清单个（同时清布尔与字符串缓存）。"""
    if name is None:
        _flag_cache.clear()
        _str_cache.clear()
    else:
        _flag_cache.pop(name, None)
        _str_cache.pop(name, None)


# ── 字符串型设置（多选项，如 page_image_source: ots_snapshot / oss_render）──
def _setting_key(name: str) -> str:
    """字符串设置 KV 键名，按环境隔离：feature_flag:{env}:setting:{name}。"""
    try:
        from config import get_environment
        env = get_environment()
    except Exception:
        env = "uat"
    return f"{_FLAG_KEY_PREFIX}:{env}:setting:{name}"


def get_str_setting(name: str, default: str = "") -> str:
    """读取字符串型设置（带进程内短 TTL 缓存）；库不可用 / 无记录降级 default。"""
    now = time.monotonic()
    cached = _str_cache.get(name)
    if cached is not None and cached[1] > now:
        return cached[0]

    value = default
    try:
        from app.kb_meta_kv import kv_load
        data = kv_load(_setting_key(name))
        if isinstance(data, dict) and "value" in data:
            value = str(data["value"])
        elif isinstance(data, str):
            value = data
    except Exception as e:
        logger.debug(f"[feature-flags] 读取设置 {name} 失败，降级 default={default}: {e}")

    _str_cache[name] = (value, now + _flag_ttl())
    return value


def set_str_setting(name: str, value: str) -> bool:
    """写入字符串型设置到 KV，并立即失效本进程缓存。返回 KV 是否写入成功。"""
    value = str(value)
    ok = False
    try:
        from app.kb_meta_kv import kv_save
        ok = bool(kv_save(_setting_key(name), {"value": value}))
    except Exception as e:
        logger.warning(f"[feature-flags] 写入设置 {name} 失败（仅本进程生效）: {e}")

    _str_cache[name] = (value, time.monotonic() + _flag_ttl())
    logger.info(f"[feature-flags] setting {name} = {value} (kv_saved={ok})")
    return ok


# ── 兼容层：图片证据开关迁移到 KV（保持原函数名，供 admin.py / retriever.py 引用）──
def get_image_evidence_enabled() -> bool:
    return get_flag("image_evidence", default=False)


def set_image_evidence_enabled(enabled: bool) -> None:
    set_flag("image_evidence", enabled)


# ── 检索开关统一解析：rerank 跳过开关（三态入参，四条检索路径口径统一）──
def resolve_skip_rerank(skip_rerank: bool | None) -> bool:
    """解析 rerank 跳过开关的生效值（系统设置全局参数 + 接口传参优先）。

    - skip_rerank=True  → True：请求级强制跳过（返回粗排候选，更快）
    - skip_rerank=False → False：请求级强制执行 rerank（传参优先于全局设置）
    - skip_rerank=None  → 跟随全局：LLM_EARLY_START=1（在线服务早启动）或
      系统设置「Rerank 重排」开关关闭（feature flag rerank=False）时跳过。
    """
    if skip_rerank is not None:
        return bool(skip_rerank)
    try:
        from config import LLM_EARLY_START
        if bool(LLM_EARLY_START):
            return True
    except Exception:
        pass
    return not get_flag("rerank", default=True)
