"""权限申请/审批路由 + 全员统计概览

- 普通用户可发起「模型接入配置」/「管理员」权限申请（POST /permissions/requests）
- 管理员审批（POST /permissions/requests/{id}/review），批准即落库授权
- 所有登录用户可读统计概览（GET /permissions/overview），供非管理员的管理页展示
"""
from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import can_config_model, get_current_user, require_admin
from app.models import (
    Conversation, LlmTrace, Message, PermissionRequest, User, is_system_admin, to_local,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/permissions", tags=["permissions"])

_KINDS = {"model_config", "admin"}
_KIND_LABELS = {"model_config": "模型接入配置", "admin": "管理员"}


# ────────────────── Schemas ──────────────────────────────────────────────

class RequestCreate(BaseModel):
    kind: str  # 'model_config' | 'admin'
    reason: str = ""


class RequestReview(BaseModel):
    approve: bool
    note: str = ""


class RequestOut(BaseModel):
    id: str
    user_id: int
    username: str = ""
    kind: str
    kind_label: str = ""
    reason: str
    status: str
    created_at: datetime
    reviewed_at: datetime | None = None
    reviewed_by: str | None = None
    review_note: str | None = None


class PermissionMe(BaseModel):
    role: str
    can_config_model: bool
    requests: list[RequestOut] = []


class OverviewOut(BaseModel):
    total_users: int
    total_conversations: int
    total_messages: int
    total_traces: int
    avg_latency_ms: float | None = None


def _to_out(req: PermissionRequest, username: str = "") -> RequestOut:
    return RequestOut(
        id=req.id,
        user_id=req.user_id,
        username=username,
        kind=req.kind,
        kind_label=_KIND_LABELS.get(req.kind, req.kind),
        reason=req.reason,
        status=req.status,
        created_at=to_local(req.created_at),
        reviewed_at=to_local(req.reviewed_at),
        reviewed_by=req.reviewed_by,
        review_note=req.review_note,
    )


# ────────────────── 本人权限与申请 ────────────────────────────────────────

@router.get("/me", response_model=PermissionMe)
def get_my_permissions(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    reqs = (
        db.query(PermissionRequest)
        .filter(PermissionRequest.user_id == user.id)
        .order_by(desc(PermissionRequest.created_at))
        .limit(50)
        .all()
    )
    return PermissionMe(
        role=user.role,
        can_config_model=can_config_model(user),
        requests=[_to_out(r, user.username) for r in reqs],
    )


@router.post("/requests", response_model=RequestOut)
def create_request(
    req: RequestCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if req.kind not in _KINDS:
        raise HTTPException(status_code=400, detail="kind 必须为 model_config 或 admin")
    # 已具备权限则无需申请
    if req.kind == "admin" and user.role == "admin":
        raise HTTPException(status_code=400, detail="您已是管理员，无需申请")
    if req.kind == "model_config" and can_config_model(user):
        raise HTTPException(status_code=400, detail="您已具备模型接入配置权限，无需申请")
    # 同类待审批申请去重
    pending = (
        db.query(PermissionRequest)
        .filter(
            PermissionRequest.user_id == user.id,
            PermissionRequest.kind == req.kind,
            PermissionRequest.status == "pending",
        )
        .first()
    )
    if pending:
        raise HTTPException(status_code=400, detail="已有同类申请待审批，请耐心等待")
    reason = (req.reason or "").strip()
    if not reason:
        raise HTTPException(status_code=400, detail="请填写申请理由")
    pr = PermissionRequest(user_id=user.id, kind=req.kind, reason=reason[:2000])
    db.add(pr)
    db.commit()
    db.refresh(pr)
    logger.info("用户 %s 发起 %s 权限申请", user.username, req.kind)
    return _to_out(pr, user.username)


# ────────────────── 全员统计概览（非管理员可见） ─────────────────────────

@router.get("/overview", response_model=OverviewOut)
def get_overview(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    total_users = db.query(func.count(User.id)).scalar() or 0
    total_conversations = db.query(func.count(Conversation.id)).scalar() or 0
    total_messages = db.query(func.count(Message.id)).scalar() or 0
    total_traces = db.query(func.count(LlmTrace.id)).scalar() or 0
    avg_latency = db.query(func.avg(LlmTrace.latency_ms)).scalar()
    return OverviewOut(
        total_users=total_users,
        total_conversations=total_conversations,
        total_messages=total_messages,
        total_traces=total_traces,
        avg_latency_ms=round(float(avg_latency), 1) if avg_latency else None,
    )


# ────────────────── 管理员审批 ────────────────────────────────────────────

@router.get("/requests", response_model=list[RequestOut])
def list_requests(
    status_filter: str | None = None,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
):
    q = (
        db.query(PermissionRequest, User.username)
        .join(User, PermissionRequest.user_id == User.id, isouter=True)
        .order_by(desc(PermissionRequest.created_at))
    )
    if status_filter in ("pending", "approved", "rejected"):
        q = q.filter(PermissionRequest.status == status_filter)
    rows = q.limit(200).all()
    return [_to_out(pr, username or "") for pr, username in rows]


@router.post("/requests/{request_id}/review", response_model=RequestOut)
def review_request(
    request_id: str,
    req: RequestReview,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    pr = db.get(PermissionRequest, request_id)
    if not pr:
        raise HTTPException(status_code=404, detail="申请不存在")
    if pr.status != "pending":
        raise HTTPException(status_code=400, detail="该申请已处理，不可重复审批")
    target = db.get(User, pr.user_id)
    if not target:
        raise HTTPException(status_code=404, detail="申请用户已不存在")

    from app.models import _utcnow
    pr.status = "approved" if req.approve else "rejected"
    pr.reviewed_at = _utcnow()
    pr.reviewed_by = admin.username
    pr.review_note = (req.note or "").strip()[:2000] or None

    if req.approve:
        if pr.kind == "admin":
            if is_system_admin(target.username):
                raise HTTPException(status_code=400, detail="system admin账号权限锁定")
            target.role = "admin"
        elif pr.kind == "model_config":
            target.can_config_model = True
    db.commit()
    db.refresh(pr)
    logger.info(
        "管理员 %s %s了 %s 的 %s 权限申请",
        admin.username, "批准" if req.approve else "驳回", target.username, pr.kind,
    )
    return _to_out(pr, target.username)