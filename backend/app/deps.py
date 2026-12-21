"""FastAPI 依赖：当前用户"""
from __future__ import annotations

import logging

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.auth import decode_token
from app.database import get_db, SessionLocal
from app.models import Conversation, Message, User

logger = logging.getLogger(__name__)

# Swagger 文档鉴权方式：OAuth2 密码模式（Authorize 对话框输入账号密码）
# 本地账号验证，签发本系统 JWT
security = OAuth2PasswordBearer(
    tokenUrl="/api/auth/token",
    description="输入本地账号密码（如 admin）；授权后所有接口自动携带 Bearer token",
)


def get_current_user(
    token: str = Depends(security),
) -> User:
    """解析令牌 → 本地用户。

    连接池关键优化：鉴权使用「独立短生命周期会话」，查到 user 后立即
    expunge 脱离并 close() 归还连接，不再复用请求级 get_db 会话。

    原实现用请求级共享会话执行 db.query(User)，该连接会被 session 持有
    直到请求结束才归还；对于 /context（11s+）、/recall、/meta、构建进度轮询
    等「全程不碰应用库」的慢接口，等于白白钉住一个连接十几秒，
    高并发下迅速耗尽 QueuePool（导致连登录都 30s 超时）。现已修正。

    返回的 user 已 detach（仅访问已加载列属性 id/username/role，无懒加载关系），
    连接归还后仍可安全使用。
    """
    payload = decode_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效令牌")

    db = SessionLocal()
    try:
        # 本地 JWT：按用户 id 查询
        try:
            user_id = int(payload["sub"])
        except (TypeError, ValueError):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效令牌")
        user = db.get(User, user_id)
        if not user:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户不存在")
        # 脱离会话：连接归还后 user 仍可读已加载字段（不触发懒加载）
        db.expunge(user)
        return user
    finally:
        db.close()


def get_user_conversation(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if not conv or conv.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问此对话")
    return conv


def get_user_message(
    message_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Message:
    msg = db.get(Message, message_id)
    if not msg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="消息不存在")
    conv = db.get(Conversation, msg.conversation_id)
    if not conv or conv.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问此消息")
    return msg


def require_admin(user: User = Depends(get_current_user)) -> User:
    """要求当前用户具有 admin 角色"""
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
    return user


def can_config_model(user: User) -> bool:
    """模型接入配置权限判定：admin 默认具备，普通用户需经审批授予"""
    return user.role == "admin" or bool(getattr(user, "can_config_model", False))


def require_model_config(user: User = Depends(get_current_user)) -> User:
    """要求当前用户具备「模型接入配置」独立权限（admin 或经审批授权）"""
    if not can_config_model(user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="需要模型接入配置权限，可在管理页「统计概览」中发起权限申请",
        )
    return user
