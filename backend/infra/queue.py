"""
Redis Stream 消息队列
====================
用 Redis Stream 解耦非关键路径任务（落库、Trace 记录、异步预热），
替代 query.py 中裸 threading.Thread 的做法。

设计要点：
  - 仅 Redis 可用时启用；不可用时自动降级为同步执行或本地线程兜底
  - 生产者用 XADD 入队即返回，O(1) 不阻塞请求
  - 消费者在独立线程后台 XREADGROUP 拉取处理，支持 ACK 与失败重投
  - 多副本部署时多个消费者共享同一 consumer group，自动负载均衡

任务类型（通过 type 字段区分）：
  - save_assistant_message: 保存助手消息 + Trace 到数据库
  - warmup_query: 预热指定 query 的检索结果缓存
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Callable

logger = logging.getLogger("HrRAG.queue")

_STREAM_NAME = os.environ.get("HRRAG_QUEUE_STREAM", "hrrag:tasks")
_CONSUMER_GROUP = os.environ.get("HRRAG_QUEUE_GROUP", "hrrag-workers")
_CONSUMER_NAME = os.environ.get("HRRAG_QUEUE_CONSUMER", f"worker-{os.getpid()}")
# 死信队列阈值：超过此次数不再重投，避免毒丸
_MAX_DELIVERY_COUNT = 3


def enqueue(task_type: str, payload: dict[str, Any], max_len: int = 10000) -> bool:
    """入队任务（非阻塞）

    Args:
        task_type: 任务类型标识
        payload: 任务负载数据（必须可 JSON 序列化）
        max_len: Stream 最大长度，FIFO 裁剪旧消息

    Returns:
        True 入队成功，False 队列不可用（调用方应自行降级处理）
    """
    from infra.cache import _get_redis
    r = _get_redis()
    if r is None:
        return False
    try:
        r.xadd(
            _STREAM_NAME,
            {"type": task_type, "payload": json.dumps(payload, ensure_ascii=False, default=str)},
            maxlen=max_len, approximate=True,
        )
        return True
    except Exception as e:
        logger.debug(f"入队失败（task_type={task_type}）：{e}")
        return False


# ── 任务处理器注册 ────────────────────────────────────────────────────
_handlers: dict[str, Callable[[dict], None]] = {}
_handlers_lock = threading.Lock()


def register_handler(task_type: str, handler: Callable[[dict], None]) -> None:
    """注册任务处理器

    Args:
        task_type: 任务类型
        handler: 处理函数，接收 payload dict，抛异常视为失败（将重投）
    """
    with _handlers_lock:
        _handlers[task_type] = handler


# ── 消费者 worker ─────────────────────────────────────────────────────
class StreamConsumer:
    """后台消费者线程，从 Stream 拉取任务并调用注册的 handler"""

    def __init__(self, block_ms: int = 5000, idle_sleep_ms: int = 1000):
        self._block_ms = block_ms
        self._idle_sleep_ms = idle_sleep_ms
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="hrrag-queue-consumer", daemon=True)
        self._thread.start()
        logger.info(f"队列消费者已启动（consumer={_CONSUMER_NAME}）")

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _run(self) -> None:
        from infra.cache import _get_redis
        # 等待 Redis 就绪（最多 30 秒）
        wait_until = time.time() + 30
        while time.time() < wait_until:
            if _get_redis() is not None:
                break
            if self._stop_event.wait(1.0):
                return
        r = _get_redis()
        if r is None:
            logger.warning("Redis 不可用，队列消费者退出")
            return

        # 创建 consumer group（若不存在）
        try:
            r.xgroup_create(_STREAM_NAME, _CONSUMER_GROUP, id="0", mkstream=True)
            logger.info(f"已创建 consumer group={_CONSUMER_GROUP}")
        except Exception as e:
            # BUSYGROUP 表示已存在，正常情况
            if "BUSYGROUP" not in str(e):
                logger.warning(f"创建 consumer group 失败：{e}")

        logger.info(f"消费者开始拉取消息（stream={_STREAM_NAME}, group={_CONSUMER_GROUP}）")
        while not self._stop_event.is_set():
            try:
                # 先处理历史未 ACK 消息（崩溃恢复）
                self._claim_pending(r)
                # 拉取新消息
                resp = r.xreadgroup(
                    _CONSUMER_GROUP, _CONSUMER_NAME,
                    {_STREAM_NAME: ">"}, count=10, block=self._block_ms,
                )
                if not resp:
                    continue
                for _stream, messages in resp:
                    for msg_id, fields in messages:
                        self._process(r, msg_id, fields)
            except Exception as e:
                logger.error(f"消费者拉取异常：{e}", exc_info=True)
                if self._stop_event.wait(self._idle_sleep_ms / 1000.0):
                    return

    def _claim_pending(self, r) -> None:
        """认领超时未 ACK 的消息（崩溃恢复）"""
        try:
            resp = r.xautoclaim(
                _STREAM_NAME, _CONSUMER_GROUP, _CONSUMER_NAME,
                min_idle_time=60000, count=10,
            )
            # redis-py 不同版本返回 (next_start_id, [(id, fields), ...]) 或 (next, msgs, deleted)
            if not resp or len(resp) < 2:
                return
            messages = resp[1] if isinstance(resp[1], list) else []
            for msg_id, fields in messages:
                # 检查投递次数，超过阈值则 ACK 丢弃（毒丸保护）
                delivery_count = self._get_delivery_count(r, msg_id)
                if delivery_count >= _MAX_DELIVERY_COUNT:
                    logger.warning(f"消息 {msg_id} 投递 {delivery_count} 次仍失败，ACK 丢弃（毒丸保护）")
                    r.xack(_STREAM_NAME, _CONSUMER_GROUP, msg_id)
                    continue
                self._process(r, msg_id, fields)
        except Exception as e:
            logger.debug(f"claim_pending 异常：{e}")

    def _get_delivery_count(self, r, msg_id) -> int:
        """通过 XPENDING 获取消息投递次数"""
        try:
            info = r.xpending_range(_STREAM_NAME, _CONSUMER_GROUP, min=msg_id, max=msg_id, count=1)
            if info:
                return info[0].get("times_delivered", 1)
        except Exception:
            pass
        return 1

    def _process(self, r, msg_id: bytes | str, fields: dict) -> None:
        """处理单条消息"""
        try:
            task_type = fields.get("type", b"").decode() if isinstance(fields.get("type"), bytes) else fields.get("type", "")
            payload_raw = fields.get("payload", b"{}").decode() if isinstance(fields.get("payload"), bytes) else fields.get("payload", "{}")
            payload = json.loads(payload_raw)
        except Exception as e:
            logger.error(f"消息 {msg_id} 解析失败：{e}，ACK 丢弃")
            try:
                r.xack(_STREAM_NAME, _CONSUMER_GROUP, msg_id)
            except Exception:
                pass
            return

        with _handlers_lock:
            handler = _handlers.get(task_type)

        if handler is None:
            logger.warning(f"未注册的任务类型：{task_type}，ACK 丢弃")
            try:
                r.xack(_STREAM_NAME, _CONSUMER_GROUP, msg_id)
            except Exception:
                pass
            return

        try:
            handler(payload)
            r.xack(_STREAM_NAME, _CONSUMER_GROUP, msg_id)
        except Exception as e:
            logger.error(f"任务 {task_type} 处理失败（msg_id={msg_id}）：{e}", exc_info=True)
            # 不 ACK，等待 _claim_pending 重投


# ── 全局单例 ──────────────────────────────────────────────────────────
_consumer: StreamConsumer | None = None


def start_consumer() -> None:
    """启动全局消费者（在 FastAPI lifespan 中调用）"""
    global _consumer
    from infra.cache import _get_redis
    if _get_redis() is None:
        logger.info("Redis 不可用，跳过启动队列消费者（将使用本地线程兜底）")
        return
    if _consumer is not None and _consumer._thread and _consumer._thread.is_alive():
        return
    _consumer = StreamConsumer()
    _consumer.start()


def stop_consumer() -> None:
    global _consumer
    if _consumer is not None:
        _consumer.stop()
        _consumer = None


def enqueue_or_fallback(task_type: str, payload: dict, fallback: Callable[[], None] | None = None) -> None:
    """入队，失败时调用 fallback 同步执行

    用于"队列不可用但任务必须执行"的场景（如落库）。
    """
    if not enqueue(task_type, payload):
        if fallback is not None:
            try:
                fallback()
            except Exception as e:
                logger.error(f"fallback 执行失败（task_type={task_type}）：{e}", exc_info=True)
