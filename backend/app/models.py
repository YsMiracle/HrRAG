"""ORM 数据模型"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone, timedelta

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

# 中国标准时区 UTC+8
_CST = timezone(timedelta(hours=8))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_local(dt: datetime | None) -> datetime | None:
    """将数据库中存储的 UTC naive datetime 转换为本地时区（UTC+8）时间。

    SQLite 不保留时区信息，读出后是 naive datetime 但值为 UTC。
    此函数为其标注 UTC 时区后转换为 CST，确保 API 序列化时带正确时区。
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(_CST)


def _new_id() -> str:
    return str(uuid.uuid4())


# system admin账号：角色恒为 admin（启动/登录自愈），
# 其他管理员不可修改其权限、不可重置其密码、禁止注销（删除）
# 可通过环境变量 SYSTEM_ADMIN_USERNAMES（逗号分隔）追加受保护账号
SYSTEM_ADMIN_USERNAMES = frozenset(
    {"admin"}
    | {n.strip() for n in os.environ.get("SYSTEM_ADMIN_USERNAMES", "").split(",") if n.strip()}
)


def is_system_admin(username: str | None) -> bool:
    """判断用户名是否为受保护的system admin账号"""
    return (username or "").strip() in SYSTEM_ADMIN_USERNAMES


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default="user")
    # 模型接入配置权限（独立权限项）：admin 默认具备（代码层判定），
    # 普通用户经申请审批后置 True
    can_config_model: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    conversations: Mapped[list["Conversation"]] = relationship(back_populates="user")


class PermissionRequest(Base):
    """权限申请单：普通用户申请「模型接入配置」或「管理员」权限，管理员审批。"""
    __tablename__ = "permission_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    # 'model_config' | 'admin'
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    # 'pending' | 'approved' | 'rejected'
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(200), default="新对话")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)

    user: Mapped["User"] = relationship(back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    layer: Mapped[str | None] = mapped_column(String(16), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    hit: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    evidence_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    feedback: Mapped[str | None] = mapped_column(String(16), nullable=True)  # 'like' | 'dislike' | None
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")
    trace: Mapped["LlmTrace | None"] = relationship(
        back_populates="message", uselist=False, cascade="all, delete-orphan"
    )


class EvalSession(Base):
    """评测历史记录"""
    __tablename__ = "eval_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(200), default="")
    model_name: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    results_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")


class GenSession(Base):
    """评测用例生成历史记录"""
    __tablename__ = "gen_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    results_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")


class LlmTrace(Base):
    __tablename__ = "llm_traces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    message_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("messages.id"), unique=True, nullable=False
    )
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source: Mapped[str] = mapped_column(String(200), default="")
    model: Mapped[str] = mapped_column(String(64), default="")
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    message: Mapped["Message"] = relationship(back_populates="trace")


class TraceLog(Base):
    """A-RAG 检索过程日志（按 conversation 独立保存，与回答内容解耦）"""
    __tablename__ = "trace_logs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(String(64), index=True)
    message_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class KbMetaKV(Base):
    """知识库元数据 KV 镜像（多实例同步通道）。

    standards_registry.json / doc_meta.json / build_manifest.json 长期是
    实例本地文件：在线端（K8s 容器）上传后仅更新容器内文件，本地/其他
    实例的文档列表永远看不到新文件，而向量数据在共享 PolarDB 中，
    造成“能基于新文件问答、但文件列表没有”的割裂。
    三份 JSON 以 KV 形式镜像到应用库（PolarDB 优先，SQLite 降级），
    读 = KV 优先、文件降级；写 = 文件 + KV 双写，实现多端数据同步。
    """
    __tablename__ = "kb_meta_kv"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)
