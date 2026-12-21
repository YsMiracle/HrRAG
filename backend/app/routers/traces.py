"""溯源查询"""
from __future__ import annotations

import json
from datetime import datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_user_message
from app.models import LlmTrace, Message, to_local

router = APIRouter(tags=["traces"])


class MessageTraceOut(BaseModel):
    id: str
    role: str
    content: str
    layer: str | None = None
    confidence: float | None = None
    hit: bool | None = None
    evidence: dict | None = None
    created_at: datetime


class LlmTraceOut(BaseModel):
    id: str
    query: str
    context: str
    source: str
    model: str
    latency_ms: int | None = None
    created_at: datetime


class TraceResponse(BaseModel):
    message: MessageTraceOut
    trace: LlmTraceOut | None = None


def _strip_base64_from_images(items):
    """从图片列表中剥离 base64 数据，保留 URL 引用"""
    if not isinstance(items, list):
        return items
    cleaned = []
    for item in items:
        if isinstance(item, dict):
            c = {k: v for k, v in item.items() if k != 'base64'}
            # 若含有 url 字段则保留，否则可能是纯 base64 对象
            if 'url' in c:
                cleaned.append(c)
        # 跳过纯字符串型 base64 数据
    return cleaned if cleaned else f"[{len(items)} images]"


def _strip_image_data(evidence: dict) -> dict:
    """剥离 evidence 中的 base64 图片数据，防止前端 JSON.stringify 卡死。

    保留 signed URL（短字符串），仅剥离 base64（超长字符串）。
    """
    if not isinstance(evidence, dict):
        return evidence
    cleaned = {}
    for k, v in evidence.items():
        if k in ("page_image_refs",):
            cleaned[k] = f"[{len(v)} images]" if isinstance(v, list) else v
        elif k == "page_images":
            cleaned[k] = _strip_base64_from_images(v)
        elif k == "candidates_with_images" and isinstance(v, list):
            # 新结构：每个候选关联图片列表，清理 base64 保留 URL。
            # 注意：page_images 必须始终为数组——即使为空（pending 占位候选），
            # 也不能塌缩成 "[N images]" 字符串，否则前端 .filter() 会抛错导致白屏。
            stripped_list = []
            for c in v:
                if not isinstance(c, dict):
                    continue
                pi = _strip_base64_from_images(c.get("page_images", []))
                if not isinstance(pi, list):
                    pi = []
                stripped_list.append({**c, "page_images": pi})
            cleaned[k] = stripped_list
        elif k == "source" and isinstance(v, dict):
            cleaned[k] = _strip_image_data(v)
        else:
            cleaned[k] = v
    return cleaned


@router.get("/messages/{message_id}/trace", response_model=TraceResponse)
def get_message_trace(
    msg: Message = Depends(get_user_message),
    db: Session = Depends(get_db),
):
    evidence = None
    if msg.evidence_json:
        try:
            evidence = json.loads(msg.evidence_json)
            # 剥离 base64 图片数据，防止前端 JSON.stringify 卡死
            evidence = _strip_image_data(evidence)
            # 服务端主动重签图片直链：历史 evidence 存的是临时签名 URL（默认 7 天过期），
            # 用当前凭证刷新使溯源面板图片持久可见（纯本地计算，异常静默降级）
            try:
                from app.routers.knowledge_base import resign_evidence_image_urls
                evidence = resign_evidence_image_urls(evidence)
            except Exception:
                pass
        except json.JSONDecodeError:
            evidence = {"raw": msg.evidence_json}

    trace = db.query(LlmTrace).filter(LlmTrace.message_id == msg.id).first()

    return TraceResponse(
        message=MessageTraceOut(
            id=msg.id,
            role=msg.role,
            content=msg.content,
            layer=msg.layer,
            confidence=msg.confidence,
            hit=msg.hit,
            evidence=evidence,
            created_at=to_local(msg.created_at),
        ),
        trace=LlmTraceOut(
            id=trace.id,
            query=trace.query,
            context=trace.context,
            source=trace.source,
            model=trace.model,
            latency_ms=trace.latency_ms,
            created_at=to_local(trace.created_at),
        ) if trace else None,
    )
