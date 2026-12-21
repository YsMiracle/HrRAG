"""
队列任务处理器注册
==================
为 Redis Stream 消费者注册各任务类型的 handler。
每个 handler 接收 payload dict，执行实际业务逻辑，抛异常视为失败（将重投）。
"""
from __future__ import annotations

import logging

logger = logging.getLogger("HrRAG.handlers")


def _handle_save_assistant_message(payload: dict) -> None:
    """处理助手消息落库任务

    payload 字段：
      conv_id, user_id, query, answer, context, layer, confidence,
      hit, evidence, latency_ms, assistant_msg_id, model_name

    优先 PolarDB，失败时降级 SQLite。
    """
    from app.database import SessionLocal, get_sqlite_fallback_session
    from app.models import Conversation, LlmTrace, Message, User
    from app.routers.query import _save_assistant_message
    import uuid

    # ── 优先 PolarDB ──
    polar_ok = False
    bg_db = SessionLocal()
    try:
        conv_obj = bg_db.get(Conversation, payload["conv_id"])
        user_obj = bg_db.get(User, payload["user_id"])
        if conv_obj and user_obj:
            _save_assistant_message(
                bg_db, conv_obj, user_obj,
                payload["query"], payload["answer"], payload.get("context", ""),
                layer=payload.get("layer", "L3"),
                confidence=payload.get("confidence", 0.0),
                hit=payload.get("hit", True),
                evidence=payload.get("evidence", {}),
                latency_ms=payload.get("latency_ms", 0),
                assistant_msg_id=payload.get("assistant_msg_id"),
                model_name=payload.get("model_name"),
                source=payload.get("source") or "多级索引+SimpleRAG协作(stream)",
            )
            polar_ok = True
        else:
            logger.warning(f"PolarDB 未找到 conv 或 user（conv_id={payload.get('conv_id')}, user_id={payload.get('user_id')}），降级 SQLite")
    except Exception as e:
        logger.error(f"PolarDB 落库失败（降级 SQLite）: {e}", exc_info=True)
    finally:
        bg_db.close()

    # ── PolarDB 失败时降级到 SQLite ──
    if not polar_ok:
        try:
            lite_db = get_sqlite_fallback_session()
            conv_id = payload["conv_id"]
            user_id = payload["user_id"]
            query_text = payload["query"]

            conv_obj = lite_db.get(Conversation, conv_id)
            if not conv_obj:
                conv_obj = Conversation(id=conv_id, user_id=user_id, title=query_text[:30])
                lite_db.add(conv_obj)
                lite_db.flush()
            user_obj = lite_db.get(User, user_id)
            if not user_obj:
                user_obj = User(id=user_id, username=f"user_{user_id}", password_hash="fallback")
                lite_db.add(user_obj)
                lite_db.flush()
            user_msg_obj = lite_db.query(Message).filter(
                Message.conversation_id == conv_id, Message.role == "user"
            ).first()
            if not user_msg_obj:
                user_msg_obj = Message(
                    id=str(uuid.uuid4()), conversation_id=conv_id,
                    role="user", content=query_text,
                )
                lite_db.add(user_msg_obj)
                lite_db.flush()

            _save_assistant_message(
                lite_db, conv_obj, user_obj,
                query_text, payload["answer"], payload.get("context", ""),
                layer=payload.get("layer", "L3"),
                confidence=payload.get("confidence", 0.0),
                hit=payload.get("hit", True),
                evidence=payload.get("evidence", {}),
                latency_ms=payload.get("latency_ms", 0),
                assistant_msg_id=payload.get("assistant_msg_id"),
                model_name=payload.get("model_name"),
                source=payload.get("source") or "多级索引+SimpleRAG协作(stream)",
            )
            lite_db.close()
            logger.info(f"✓ SQLite 降级保存成功: msg_id={payload.get('assistant_msg_id')}, conv={conv_id}")
        except Exception as e2:
            logger.error(f"SQLite 降级保存也失败: {e2}", exc_info=True)


def _handle_warmup_query(payload: dict) -> None:
    """处理 query 预热任务：预跑检索填充缓存"""
    query = payload.get("query")
    backend = payload.get("vector_store_backend")
    if not query:
        return
    try:
        from app.routers.query import build_context
        build_context(query, vector_store_backend=backend, fast_mode=True)
        logger.info(f"预热完成：{query[:40]}")
    except Exception as e:
        logger.warning(f"预热失败（{query[:40]}）：{e}")


def register_all_handlers() -> None:
    """注册所有任务处理器（在服务启动时调用）"""
    from infra.queue import register_handler
    register_handler("save_assistant_message", _handle_save_assistant_message)
    register_handler("warmup_query", _handle_warmup_query)
    logger.info("队列任务处理器已注册：save_assistant_message, warmup_query")
