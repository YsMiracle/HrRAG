"""
点赞问答复用缓存
================
用户点赞某条回答后，将该问答的检索结果（LLM 上下文 + evidence）提升为「点赞缓存」；
同一问题再次提问时直接命中，跳过检索管线，把缓存上下文交给 LLM 生成。

生命周期：
  1. 流式问答完成后 ``store_pending_snapshot`` 写入进程内「候选快照」（未点赞、不可复用）；
  2. 用户点赞时 ``promote_pending_to_liked`` 把候选快照提升为点赞缓存
     （Redis 优先、进程内 LRU 降级，TTL 见 config.LIKED_QA_CACHE_TTL）；
  3. 取消点赞 / 点踩时 ``drop_liked`` 清除，恢复 normal 检索管线；
  4. 提问时 ``get_liked_snapshot`` 检查命中。

设计原则：
  - 候选快照仅存进程内且有界（防内存膨胀），重启丢失不影响正确性
    （点赞端点会回退到 LlmTrace.context + message.evidence 重建）；
  - 点赞缓存只存「纯数据」（context 字符串 + evidence dict），可安全 pickle 进 Redis；
  - 所有函数吞异常友好降级：缓存不可用时等同未命中，绝不阻断问答主链路。
"""
from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict

import config as _cfg
from infra.cache import cache_delete, cache_get, cache_set

logger = logging.getLogger("HrRAG.qa_cache")

_NAMESPACE = "liked_qa"
_PENDING_MAX = 256  # 进程内候选快照上限（超出按 LRU 淘汰）

_lock = threading.Lock()
_pending: "OrderedDict[str, dict]" = OrderedDict()


def normalize_query(query: str) -> str:
    """问题文本归一化：剥离全部空白并小写，保证同题同 key。"""
    return re.sub(r"\s+", "", (query or "")).lower()


def store_pending_snapshot(query: str, snapshot: dict) -> None:
    """问答完成后写入候选快照（尚未点赞，不参与复用命中）。"""
    key = normalize_query(query)
    if not key or not snapshot or not snapshot.get("context"):
        return
    with _lock:
        _pending[key] = snapshot
        _pending.move_to_end(key)
        while len(_pending) > _PENDING_MAX:
            _pending.popitem(last=False)


def get_pending_snapshot(query: str) -> dict | None:
    with _lock:
        return _pending.get(normalize_query(query))


def promote_pending_to_liked(query: str, snapshot: dict | None = None) -> bool:
    """点赞时调用：把候选快照（或显式传入的重建快照）提升为点赞缓存。

    Returns:
        True 表示提升成功；False 表示无可用快照（未提升）。
    """
    key = normalize_query(query)
    if not key:
        return False
    snap = snapshot or get_pending_snapshot(query)
    if not snap or not snap.get("context"):
        logger.info(f"点赞缓存提升跳过（无候选快照）: {query[:40]}")
        return False
    try:
        cache_set(_NAMESPACE, key, snap, ttl=_cfg.LIKED_QA_CACHE_TTL)
    except Exception as e:
        logger.warning(f"点赞缓存写入失败: {e}")
        return False
    logger.info(f"👍 点赞问答已入缓存（同题再问将跳过检索）: {query[:40]}")
    return True


def drop_liked(query: str) -> None:
    """取消点赞 / 点踩时调用：清除点赞缓存，恢复 normal 检索。"""
    key = normalize_query(query)
    if not key:
        return
    try:
        cache_delete(_NAMESPACE, key)
        logger.info(f"点赞问答缓存已清除: {query[:40]}")
    except Exception as e:
        logger.warning(f"点赞缓存清除失败: {e}")


def get_liked_snapshot(query: str) -> dict | None:
    """提问时调用：命中返回快照 dict（含 context/evidence/confidence/layer），未命中 None。"""
    if not _cfg.LIKED_QA_REUSE:
        return None
    try:
        snap = cache_get(_NAMESPACE, normalize_query(query))
    except Exception as e:
        logger.warning(f"点赞缓存读取失败: {e}")
        return None
    if isinstance(snap, dict) and snap.get("context"):
        return snap
    return None
