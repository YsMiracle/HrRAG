"""对话 CRUD"""
from __future__ import annotations

from datetime import datetime, timezone

import json
import logging

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_current_user, get_user_conversation
from app.models import Conversation, LlmTrace, Message, User, to_local

router = APIRouter(tags=["conversations"])

logger = logging.getLogger("HrRAG.conversations")


def _message_evidence(m: Message) -> dict | None:
    """提取消息的轻量证据（气泡底部 References 与溯源图片展示用）。

    透出 sources（来源摘要）与 candidates_with_images（页面图片），
    避免把完整检索上下文等大字段塞进消息列表接口。
    """
    try:
        raw = getattr(m, "evidence_json", None)
        if not raw:
            return None
        ev = json.loads(raw)
        if not isinstance(ev, dict):
            return None
        out: dict = {}
        sources = ev.get("sources")
        if isinstance(sources, list) and sources:
            out["sources"] = sources
        images = ev.get("candidates_with_images")
        if images:
            out["candidates_with_images"] = images
        # 用户上传的图片（多模态问答）：随用户消息透出，前端气泡渲染与重生成/编辑复用
        uimgs = ev.get("user_images")
        if isinstance(uimgs, list) and uimgs:
            out["user_images"] = uimgs
        # 服务端主动重签图片直链：evidence_json 存的是问答时的临时签名 URL（默认 7 天
        # 过期），查看历史时用当前凭证刷新，使溯源图片持久可见，不再依赖前端 onError 重签
        if out:
            try:
                from app.routers.knowledge_base import resign_evidence_image_urls
                resign_evidence_image_urls(out)
            except Exception as _e:
                logger.debug(f"历史图片重签跳过: {_e}")
        return out or None
    except Exception:
        return None


class FeedbackRequest(BaseModel):
    feedback: str  # 'like' | 'dislike'


class ConversationCreate(BaseModel):
    title: str | None = None


class ConversationUpdate(BaseModel):
    title: str


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    layer: str | None = None
    confidence: float | None = None
    hit: bool | None = None
    feedback: str | None = None
    evidence: dict | None = None  # 图片证据（candidates_with_images 等），气泡底部溯源图片展示用
    created_at: datetime

    model_config = {"from_attributes": True}


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ConversationDetail(ConversationOut):
    messages: list[MessageOut] = []


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    search: str | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # 过滤评测写入 LLM 日志时自动创建的 [评测] 前缀会话，避免污染用户对话列表
    query = db.query(Conversation).filter(
        Conversation.user_id == user.id,
        ~Conversation.title.like("[评测] %"),
    )
    if search:
        kw = f"%{search}%"
        query = (
            query.join(Message, Message.conversation_id == Conversation.id)
            .filter(
                Conversation.title.ilike(kw)
                | Message.content.ilike(kw)
            )
            .distinct()
        )
    return query.order_by(Conversation.updated_at.desc()).all()


@router.post("", response_model=ConversationOut)
def create_conversation(
    req: ConversationCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = Conversation(user_id=user.id, title=req.title or "新对话")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


@router.get("/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conv: Conversation = Depends(get_user_conversation)):
    # 以 PolarDB 为准，不再合并 SQLite 降级数据
    # SQLite 降级数据在服务启动时由 sync_sqlite_to_polardb() 同步到 PolarDB
    msgs = list(sorted(conv.messages, key=lambda x: x.created_at))

    return ConversationDetail(
        id=conv.id,
        title=conv.title,
        created_at=to_local(conv.created_at),
        updated_at=to_local(conv.updated_at),
        messages=[
            MessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                layer=m.layer,
                confidence=m.confidence,
                hit=m.hit,
                feedback=m.feedback,
                evidence=_message_evidence(m),
                created_at=to_local(m.created_at),
            )
            for m in msgs
        ],
    )


@router.patch("/{conversation_id}", response_model=ConversationOut)
def update_conversation(
    req: ConversationUpdate,
    conv: Conversation = Depends(get_user_conversation),
    db: Session = Depends(get_db),
):
    conv.title = req.title
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conv)
    return conv


@router.delete("/{conversation_id}")
def delete_conversation(
    conv: Conversation = Depends(get_user_conversation),
    db: Session = Depends(get_db),
):
    conv_id = conv.id
    message_ids = [m.id for m in conv.messages]
    if message_ids:
        db.query(LlmTrace).filter(LlmTrace.message_id.in_(message_ids)).delete(
            synchronize_session=False
        )
    for m in conv.messages:
        db.delete(m)
    db.delete(conv)
    db.commit()

    # 同步删除 SQLite 降级库中的数据（双存储机制需要双删）
    try:
        from app.database import get_sqlite_fallback_session
        lite_db = get_sqlite_fallback_session()
        lite_msgs = lite_db.query(Message).filter(
            Message.conversation_id == conv_id
        ).all()
        lite_msg_ids = [m.id for m in lite_msgs]
        if lite_msg_ids:
            lite_db.query(LlmTrace).filter(
                LlmTrace.message_id.in_(lite_msg_ids)
            ).delete(synchronize_session=False)
        for m in lite_msgs:
            lite_db.delete(m)
        lite_conv = lite_db.get(Conversation, conv_id)
        if lite_conv:
            lite_db.delete(lite_conv)
        lite_db.commit()
        lite_db.close()
    except Exception:
        pass

    return {"ok": True}


@router.delete("/{conversation_id}/messages/{message_id}")
def delete_message_pair(
    message_id: str,
    conv: Conversation = Depends(get_user_conversation),
    db: Session = Depends(get_db),
):
    msg = db.get(Message, message_id)
    if not msg or msg.conversation_id != conv.id:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="消息不存在")

    msgs = sorted(conv.messages, key=lambda x: x.created_at)
    idx = next((i for i, m in enumerate(msgs) if m.id == message_id), -1)
    to_delete_ids = [msg.id]
    to_delete = [msg]
    if msg.role == "assistant":
        # 删除助手消息时，同时删除前一条用户消息
        if idx > 0 and msgs[idx - 1].role == "user":
            to_delete_ids.append(msgs[idx - 1].id)
            to_delete.append(msgs[idx - 1])
    elif msg.role == "user":
        # 删除用户消息时，同时删除后一条助手消息（如有）
        if idx >= 0 and idx + 1 < len(msgs) and msgs[idx + 1].role == "assistant":
            to_delete_ids.append(msgs[idx + 1].id)
            to_delete.append(msgs[idx + 1])

    db.query(LlmTrace).filter(LlmTrace.message_id.in_(to_delete_ids)).delete(
        synchronize_session=False
    )
    for m in to_delete:
        db.delete(m)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()

    # 同步删除 SQLite 降级库中的对应消息（双存储机制需要双删）
    try:
        from app.database import get_sqlite_fallback_session
        lite_db = get_sqlite_fallback_session()
        lite_db.query(LlmTrace).filter(
            LlmTrace.message_id.in_(to_delete_ids)
        ).delete(synchronize_session=False)
        for mid in to_delete_ids:
            lite_msg = lite_db.get(Message, mid)
            if lite_msg:
                lite_db.delete(lite_msg)
        lite_conv = lite_db.get(Conversation, conv.id)
        if lite_conv:
            lite_conv.updated_at = datetime.now(timezone.utc)
        lite_db.commit()
        lite_db.close()
    except Exception:
        pass

    return {"ok": True, "deleted_count": len(to_delete)}


@router.post("/messages/{message_id}/feedback")
def post_feedback(
    message_id: str,
    req: FeedbackRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """消息反馈：赞/踩切换。

    - 相同反馈再次点击 = 取消（feedback -> None）
    - 不同反馈 = 切换
    """
    msg = db.get(Message, message_id)
    if not msg:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="消息不存在")

    # 验证用户拥有该消息所属对话
    conv = db.get(Conversation, msg.conversation_id)
    if not conv or conv.user_id != user.id:
        from fastapi import HTTPException
        raise HTTPException(status_code=403, detail="无权操作")

    # 切换逻辑：相同则取消，不同则切换
    if msg.feedback == req.feedback:
        msg.feedback = None
    else:
        msg.feedback = req.feedback

    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(msg)

    # ── 点赞问答缓存联动 ──
    # like → 将该问答的检索结果提升为点赞缓存（同题再问跳过检索直接复用）；
    # 取消/点踩 → 清除点赞缓存，恢复 normal 检索管线。
    cache_action = "none"
    try:
        from infra.qa_cache import promote_pending_to_liked, drop_liked
        # 该回答对应的用户问题：同对话中不晚于本消息的最近一条 user 消息
        user_msg = (
            db.query(Message)
            .filter(
                Message.conversation_id == msg.conversation_id,
                Message.role == "user",
                Message.created_at <= msg.created_at,
            )
            .order_by(Message.created_at.desc())
            .first()
        )
        if msg.feedback == "like" and user_msg:
            promoted = promote_pending_to_liked(user_msg.content)
            if not promoted:
                # 进程内候选快照丢失（如后端重启）：用落库 LlmTrace.context + 消息 evidence 重建
                trace = db.query(LlmTrace).filter(LlmTrace.message_id == msg.id).first()
                trace_ctx = (trace.context if trace and trace.context else "") or ""
                try:
                    trace_ev = json.loads(msg.evidence_json) if msg.evidence_json else {}
                except Exception:
                    trace_ev = {}
                if not isinstance(trace_ev, dict):
                    trace_ev = {}
                if trace_ctx:
                    promoted = promote_pending_to_liked(user_msg.content, snapshot={
                        "context": trace_ctx,
                        "evidence": trace_ev,
                        "confidence": msg.confidence or 0.9,
                        "layer": msg.layer or "L3",
                        "merged_count": len(trace_ev.get("sources") or []),
                    })
            cache_action = "set" if promoted else "miss"
        elif msg.feedback != "like" and user_msg:
            drop_liked(user_msg.content)
            cache_action = "cleared"
    except Exception as e:
        logger.warning(f"点赞问答缓存联动失败（不影响反馈落库）: {e}")

    return {"ok": True, "feedback": msg.feedback, "cache_action": cache_action}


# ─── A-RAG 检索过程日志（独立保存） ──────────────────────────────────────

class TraceLogRequest(BaseModel):
    conversation_id: str
    content: str
    message_id: str | None = None


@router.post("/trace-log")
def save_trace_log(req: TraceLogRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """保存检索过程日志（每次问答存新记录，不覆盖历史）"""
    from app.models import TraceLog
    log = TraceLog(
        conversation_id=req.conversation_id,
        message_id=req.message_id,
        user_id=user.id,
        content=req.content,
    )
    db.add(log)
    db.commit()
    return {"ok": True}


@router.get("/trace-log/{conversation_id}")
def get_trace_log(conversation_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """获取对话的所有检索过程日志（按时间正序，含 message_id 以便配对）"""
    from app.models import TraceLog
    logs = db.query(TraceLog).filter(TraceLog.conversation_id == conversation_id).order_by(TraceLog.created_at.asc()).all()
    return {"logs": [{"message_id": log.message_id, "content": log.content} for log in logs]}


@router.delete("/trace-log/by-message/{message_id}")
def delete_trace_log_by_message(message_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """删除某条助手消息对应的检索过程"""
    from app.models import TraceLog
    db.query(TraceLog).filter(TraceLog.message_id == message_id).delete()
    db.commit()
    return {"ok": True}


@router.delete("/trace-log/{conversation_id}")
def delete_trace_log(conversation_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from app.models import TraceLog
    db.query(TraceLog).filter(TraceLog.conversation_id == conversation_id).delete()
    db.commit()
    return {"ok": True}
