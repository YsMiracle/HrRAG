"""管理员路由 — 用户管理 + 全局 LLM 日志"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel
from sqlalchemy import desc, func, or_
from sqlalchemy.orm import Session

from app.auth import hash_password
from app.database import get_db
from app.deps import require_admin
from app.models import Conversation, LlmTrace, Message, User, to_local, is_system_admin

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


# ────────────────── Schemas ──────────────────────────────────────────────

class UserCreate(BaseModel):
    username: str
    password: str
    role: str = "user"


class UserUpdatePassword(BaseModel):
    password: str


class UserRoleUpdate(BaseModel):
    role: str  # "admin" 或 "user"


class UserOut(BaseModel):
    id: int
    username: str
    role: str
    created_at: datetime
    conversation_count: int = 0
    # system admin（admin 等受保护账号）：权限锁定、禁止注销，前端据此收敛操作按钮
    is_system_admin: bool = False
    # 模型接入配置独立权限（admin 恒视为具备）
    can_config_model: bool = False

    model_config = {"from_attributes": True}


class LogOut(BaseModel):
    id: str
    user_id: int
    username: str
    message_id: str
    query: str
    answer: str = ""  # 模型回答（取自关联 assistant 消息 content）
    context: str
    source: str
    model: str
    latency_ms: int | None = None
    feedback: str | None = None  # 用户反馈：'like' | 'dislike' | None
    created_at: datetime


class StatsOut(BaseModel):
    total_users: int
    total_conversations: int
    total_messages: int
    total_traces: int
    avg_latency_ms: float | None = None


# ────────────────── 用户管理 ─────────────────────────────────────────────

@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)):
    users = db.query(User).order_by(User.id).all()
    result = []
    for u in users:
        conv_count = db.query(func.count(Conversation.id)).filter(
            Conversation.user_id == u.id
        ).scalar() or 0
        result.append(UserOut(
            id=u.id,
            username=u.username,
            role=u.role,
            created_at=to_local(u.created_at),
            conversation_count=conv_count,
            is_system_admin=is_system_admin(u.username),
            can_config_model=(u.role == "admin") or bool(u.can_config_model),
        ))
    return result


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(req: UserCreate, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.username == req.username).first()
    if existing:
        raise HTTPException(status_code=409, detail="用户名已存在")
    if req.role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="role 必须为 admin 或 user")
    user = User(
        username=req.username,
        password_hash=hash_password(req.password),
        role=req.role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return UserOut(
        id=user.id,
        username=user.username,
        role=user.role,
        created_at=to_local(user.created_at),
        conversation_count=0,
        is_system_admin=is_system_admin(user.username),
    )


@router.delete("/users/{user_id}")
def delete_user(user_id: int, db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")
    if is_system_admin(user.username):
        raise HTTPException(status_code=403, detail="system admin账号禁止注销（不可删除）")
    # 级联删除对话 → 消息 → 溯源
    db.delete(user)
    db.commit()
    return {"ok": True}


@router.patch("/users/{user_id}/password")
def reset_password(
    user_id: int,
    req: UserUpdatePassword,
    db: Session = Depends(get_db),
    current: User = Depends(require_admin),
):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")
    # system admin账号：仅本人可重置自己的密码，其他管理员无权操作（防接管）
    if is_system_admin(user.username) and user.id != current.id:
        raise HTTPException(status_code=403, detail="无权重置其他system admin的密码")
    user.password_hash = hash_password(req.password)
    db.commit()
    return {"ok": True}


@router.patch("/users/{user_id}/role", response_model=UserOut)
def update_user_role(
    user_id: int,
    req: UserRoleUpdate,
    db: Session = Depends(get_db),
    current: User = Depends(require_admin),
):
    """管理员修改账号权限（user <-> admin）

    安全约束：
    - system admin账号（admin 等受保护账号）权限锁定，任何管理员不可修改
    - 不可修改自己的角色（防止自我降权后无人可管理）
    """
    if req.role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="role 必须为 admin 或 user")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")
    if is_system_admin(user.username):
        raise HTTPException(status_code=403, detail="system admin账号权限锁定，不可修改")
    if user.id == current.id:
        raise HTTPException(status_code=400, detail="不可修改自己的角色")

    old_role = user.role
    user.role = req.role
    db.commit()
    db.refresh(user)
    conv_count = db.query(func.count(Conversation.id)).filter(
        Conversation.user_id == user.id
    ).scalar() or 0
    import logging
    logging.getLogger(__name__).info(
        "管理员 %s 将 %s 的角色从 %s 改为 %s",
        current.username, user.username, old_role, req.role,
    )
    return UserOut(
        id=user.id,
        username=user.username,
        role=user.role,
        created_at=to_local(user.created_at),
        conversation_count=conv_count,
        is_system_admin=is_system_admin(user.username),
        can_config_model=(user.role == "admin") or bool(user.can_config_model),
    )


class UserModelConfigUpdate(BaseModel):
    enabled: bool


@router.patch("/users/{user_id}/model-config", response_model=UserOut)
def update_user_model_config(
    user_id: int,
    req: UserModelConfigUpdate,
    db: Session = Depends(get_db),
    current: User = Depends(require_admin),
):
    """管理员直接授予/收回「模型接入配置」独立权限（admin 角色恒具备，不受此开关影响）"""
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")
    user.can_config_model = bool(req.enabled)
    db.commit()
    db.refresh(user)
    conv_count = db.query(func.count(Conversation.id)).filter(
        Conversation.user_id == user.id
    ).scalar() or 0
    import logging
    logging.getLogger(__name__).info(
        "管理员 %s %s了 %s 的模型接入配置权限",
        current.username, "授予" if req.enabled else "收回", user.username,
    )
    return UserOut(
        id=user.id,
        username=user.username,
        role=user.role,
        created_at=to_local(user.created_at),
        conversation_count=conv_count,
        is_system_admin=is_system_admin(user.username),
        can_config_model=(user.role == "admin") or bool(user.can_config_model),
    )


# ────────────────── 全局 LLM 日志 ────────────────────────────────────────

@router.get("/logs", response_model=list[LogOut])
def list_logs(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    user_id: int | None = Query(None, description="按用户过滤"),
    search: str | None = Query(None, description="按问题/回答/上下文/用户名搜索"),
    start: str | None = Query(None, description="起始日期（北京时间 YYYY-MM-DD，含当日）"),
    end: str | None = Query(None, description="结束日期（北京时间 YYYY-MM-DD，含当日）"),
    source: str | None = Query(None, description="来源过滤：real=排除评测 / eval=仅评测 / 其他=精确匹配"),
    feedback: str | None = Query(None, description="反馈过滤：like / dislike / none"),
    db: Session = Depends(get_db),
):
    q = (
        db.query(LlmTrace, User.username, Message.content, Message.feedback)
        .join(User, LlmTrace.user_id == User.id, isouter=True)
        .join(Message, LlmTrace.message_id == Message.id, isouter=True)
        .order_by(desc(LlmTrace.created_at))
    )
    q = _apply_log_filters(q, user_id, search, start, end, source, feedback)

    offset = (page - 1) * page_size
    rows = q.offset(offset).limit(page_size).all()

    return [
        LogOut(
            id=t.id,
            user_id=t.user_id,
            username=username or "",
            message_id=t.message_id,
            query=t.query,
            answer=answer or "",
            context=t.context,
            source=t.source,
            model=t.model,
            latency_ms=t.latency_ms,
            feedback=fb or None,
            created_at=to_local(t.created_at),
        )
        for t, username, answer, fb in rows
    ]


def _local_date_to_utc(s: str | None, *, end_of_day: bool = False) -> datetime | None:
    """北京时间日期串（YYYY-MM-DD）→ UTC naive datetime（与库中 created_at 口径一致）。

    end_of_day=True 时取次日 00:00（不含），实现「含结束当日」的闭区间过滤。
    解析失败返回 None（忽略该过滤条件）。
    """
    s = (s or "").strip()
    if not s:
        return None
    try:
        d = datetime.strptime(s[:10], "%Y-%m-%d")
    except ValueError:
        return None
    if end_of_day:
        d += timedelta(days=1)
    # 北京时间 → UTC：减 8 小时
    return d - timedelta(hours=8)


def _apply_log_filters(q, user_id: int | None, search: str | None,
                       start: str | None = None, end: str | None = None,
                       source: str | None = None, feedback: str | None = None):
    """为 LLM 日志查询统一叠加过滤（/logs、/logs/count、/logs/export 共用）。

    - 关键词跨字段模糊匹配：问题 / 检索上下文 / 模型回答（关联 Message.content）/
      来源 / 模型名 / 用户名，任一命中即保留。
    - start/end：北京时间日期范围（含结束当日），按 created_at（UTC 存储）过滤。
    - source：real=排除「评测-」前缀记录；eval=仅评测记录；其他非空值=精确匹配。
    - feedback：like/dislike=精确匹配；none=无反馈（NULL 或空串）。
    """
    if user_id is not None:
        q = q.filter(LlmTrace.user_id == user_id)
    s = (search or "").strip()
    if s:
        like = f"%{s}%"
        q = q.filter(or_(
            LlmTrace.query.ilike(like),
            LlmTrace.context.ilike(like),
            LlmTrace.source.ilike(like),
            LlmTrace.model.ilike(like),
            Message.content.ilike(like),
            User.username.ilike(like),
        ))
    dt_start = _local_date_to_utc(start)
    if dt_start is not None:
        q = q.filter(LlmTrace.created_at >= dt_start)
    dt_end = _local_date_to_utc(end, end_of_day=True)
    if dt_end is not None:
        q = q.filter(LlmTrace.created_at < dt_end)
    src = (source or "").strip()
    if src == "real":
        q = q.filter(or_(LlmTrace.source.is_(None), ~LlmTrace.source.like("评测-%")))
    elif src == "eval":
        q = q.filter(LlmTrace.source.like("评测-%"))
    elif src:
        q = q.filter(LlmTrace.source == src)
    fb = (feedback or "").strip()
    if fb in ("like", "dislike"):
        q = q.filter(Message.feedback == fb)
    elif fb == "none":
        q = q.filter(or_(Message.feedback.is_(None), Message.feedback == ""))
    return q


@router.get("/logs/count")
def count_logs(
    user_id: int | None = Query(None, description="按用户过滤"),
    search: str | None = Query(None, description="按问题/回答/上下文/用户名搜索"),
    start: str | None = Query(None, description="起始日期（北京时间 YYYY-MM-DD）"),
    end: str | None = Query(None, description="结束日期（北京时间 YYYY-MM-DD）"),
    source: str | None = Query(None, description="来源过滤：real / eval / 精确值"),
    feedback: str | None = Query(None, description="反馈过滤：like / dislike / none"),
    db: Session = Depends(get_db),
):
    q = (
        db.query(func.count(LlmTrace.id))
        .join(User, LlmTrace.user_id == User.id, isouter=True)
        .join(Message, LlmTrace.message_id == Message.id, isouter=True)
    )
    q = _apply_log_filters(q, user_id, search, start, end, source, feedback)
    total = q.scalar() or 0
    return {"total": total}


# ────────────────── LLM 日志导出 ─────────────────────────────────────────

def _md_cell(text: str | None) -> str:
    """Markdown 表格单元格转义：| → \\|，换行 → <br>（解析端还原）。"""
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return s.replace("|", "\\|").replace("\n", "<br>").strip()


@router.get("/logs/export")
def export_logs(
    user_id: int | None = Query(None, description="按用户过滤"),
    search: str | None = Query(None, description="按问题/回答/上下文/用户名搜索"),
    start: str | None = Query(None, description="起始日期（北京时间 YYYY-MM-DD）"),
    end: str | None = Query(None, description="结束日期（北京时间 YYYY-MM-DD）"),
    source: str | None = Query("real", description="来源过滤：默认 real（排除评测记录）；空串=全部"),
    feedback: str | None = Query(None, description="反馈过滤：like / dislike / none"),
    mode: str = Query("qa", description="导出内容：questions=仅问题 / qa=完整问答"),
    format: str = Query("md", description="导出格式：md=Markdown用例 / csv / json"),
    limit: int = Query(1000, ge=1, le=10000, description="导出条数上限"),
    include_context: bool = Query(True, description="是否导出检索上下文（勾选后 md/csv/json 携带上下文，作为评测评判依据）"),
    db: Session = Depends(get_db),
):
    """按用户指定条件导出 LLM 日志。

    - md：与评测中心 /eval/parse 兼容的 Markdown 用例表。
      两种模式均含 序号|Query|标准答案|类型|模型回答 列：
      标准答案恒为空（线上模型回答不是标准答案，不得混入 gold 列），
      线上回答独立放「模型回答」列导出，供后续评测使用——
      questions 模式：导入后默认重新检索答题（回答模型开启时忽略线上回答）；
      qa 模式：导入后跳过检索直接评判线上真实回答。
      include_context 勾选时再追加 检索上下文 列（两种模式均支持，供评判 grounding）。
    - csv/json：全字段（含用户名/反馈/耗时/时间），供人工分析。CSV 带 UTF-8 BOM。
    - 检索上下文保留完整原文（不截断），大载荷由 GZip 压缩传输、评测环节按组拆分控制。
    """
    if mode not in ("questions", "qa"):
        raise HTTPException(status_code=400, detail="mode 必须为 questions 或 qa")
    if format not in ("md", "csv", "json"):
        raise HTTPException(status_code=400, detail="format 必须为 md、csv 或 json")

    q = (
        db.query(LlmTrace, User.username, Message.content, Message.feedback)
        .join(User, LlmTrace.user_id == User.id, isouter=True)
        .join(Message, LlmTrace.message_id == Message.id, isouter=True)
        .order_by(desc(LlmTrace.created_at))
    )
    q = _apply_log_filters(q, user_id, search, start, end, source, feedback)
    rows = q.limit(limit).all()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"llm_logs_{mode}_{ts}.{format}"

    if format == "md":
        lines: list[str] = []
        # 模型回答列恒导出（线上回答≠标准答案，gold 列留空）：
        # questions 模式导入后可关闭回答模型直评线上回答，qa 模式默认直评
        cols = ["序号", "Query", "标准答案", "类型", "模型回答"]
        if include_context:
            cols.append("检索上下文")
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * len(cols))
        for i, (t, _username, answer, _fb) in enumerate(rows, 1):
            cells = [str(i), _md_cell(t.query), "", "real", _md_cell(answer)]
            if include_context:
                cells.append(_md_cell(t.context))
            lines.append("| " + " | ".join(cells) + " |")
        content = "\n".join(lines) + "\n"
        return Response(
            content=content.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    records = [
        {
            "index": i,
            "username": username or "",
            "query": t.query,
            "answer": answer or "",
            **({"context": t.context or ""} if include_context else {}),
            "source": t.source or "",
            "model": t.model or "",
            "latency_ms": t.latency_ms,
            "feedback": fb or "",
            "created_at": to_local(t.created_at).strftime("%Y-%m-%d %H:%M:%S")
            if t.created_at else "",
        }
        for i, (t, username, answer, fb) in enumerate(rows, 1)
    ]

    if format == "json":
        content = json.dumps(records, ensure_ascii=False, indent=2)
        return Response(
            content=content.encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    # csv：UTF-8 BOM 防 Excel 中文乱码
    base_fields = ["index", "username", "query", "answer"]
    if include_context:
        base_fields.append("context")
    base_fields += ["source", "model", "latency_ms", "feedback", "created_at"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()) if records else base_fields)
    writer.writeheader()
    writer.writerows(records)
    return Response(
        content=("\ufeff" + buf.getvalue()).encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ────────────────── 统计概览 ─────────────────────────────────────────────

@router.get("/stats", response_model=StatsOut)
def get_stats(db: Session = Depends(get_db)):
    total_users = db.query(func.count(User.id)).scalar() or 0
    total_conversations = db.query(func.count(Conversation.id)).scalar() or 0
    total_messages = db.query(func.count(Message.id)).scalar() or 0
    total_traces = db.query(func.count(LlmTrace.id)).scalar() or 0
    avg_latency = db.query(func.avg(LlmTrace.latency_ms)).scalar()

    return StatsOut(
        total_users=total_users,
        total_conversations=total_conversations,
        total_messages=total_messages,
        total_traces=total_traces,
        avg_latency_ms=round(float(avg_latency), 1) if avg_latency else None,
    )


# ────────────────── 系统设置 ─────────────────────────────────────────────

class ImageEvidenceSetting(BaseModel):
    enabled: bool


@router.get("/settings/image-evidence", response_model=ImageEvidenceSetting)
def get_image_evidence_setting():
    from retrieval.retriever import get_image_evidence_enabled
    return ImageEvidenceSetting(enabled=get_image_evidence_enabled())


@router.post("/settings/image-evidence", response_model=ImageEvidenceSetting)
def set_image_evidence_setting(req: ImageEvidenceSetting):
    from retrieval.retriever import set_image_evidence_enabled
    set_image_evidence_enabled(req.enabled)
    return ImageEvidenceSetting(enabled=req.enabled)


class ImageSourceSetting(BaseModel):
    """页面图片溯源数据源（两选项）：ots_snapshot=OTS 预生成快照直链；oss_render=OSS 按需截图渲染"""
    source: str


@router.get("/settings/image-source", response_model=ImageSourceSetting)
def get_image_source_setting():
    """读取管理端「页面图片溯源」生效数据源（未设置时回退 config.PAGE_IMAGE_SOURCE 归一值）。"""
    from knowledge_base.page_image_service import resolve_page_image_source
    return ImageSourceSetting(source=resolve_page_image_source(None))


@router.post("/settings/image-source", response_model=ImageSourceSetting)
def set_image_source_setting(req: ImageSourceSetting):
    """设置管理端「页面图片溯源」默认数据源（KV 持久化、多副本一致、重启保留）。

    取值：ots_snapshot（OTS 预生成快照直链）| oss_render（OSS 按需截图渲染上传）。
    非法值归一为 oss_render/ots_snapshot 之一（与 resolve_page_image_source 一致）。
    """
    from retrieval.feature_flags import set_str_setting
    raw = str(req.source or "").strip().lower()
    if raw in ("legacy_render", "oss_render", "oss"):
        source = "oss_render"
    elif raw in ("ots_snapshot", "ots"):
        source = "ots_snapshot"
    else:
        source = "ots_snapshot"
    set_str_setting("page_image_source", source)
    return ImageSourceSetting(source=source)


class WikiRouteCompositionSetting(BaseModel):
    """Wiki 路由检索组成：top_k 总槽位（1-10）＋std_slots 标准槽位＋brand_slots 品牌槽位
    （独立可配）；互补槽 = top_k - std_slots - brand_slots。默认 4 = 2 标准＋2 品牌（互补 0）。"""
    top_k: int = 4
    std_slots: int = 2
    brand_slots: int = 2


@router.get("/settings/wiki-route-composition", response_model=WikiRouteCompositionSetting)
def get_wiki_route_composition_setting():
    """读取 Wiki 路由组成生效值（未设置/非法值归一为默认 2+2（总 4），Top K 上限 10）。"""
    from retrieval.wiki_router import resolve_route_composition
    top_k, std_slots, brand_slots = resolve_route_composition()
    return WikiRouteCompositionSetting(top_k=top_k, std_slots=std_slots, brand_slots=brand_slots)


@router.post("/settings/wiki-route-composition", response_model=WikiRouteCompositionSetting)
def set_wiki_route_composition_setting(req: WikiRouteCompositionSetting):
    """设置 Wiki 路由组成（KV 持久化、多副本一致、重启保留）。

    双车道分开召回＋并发评分后按组成取数：标准 std_slots 个＋品牌 brand_slots 个，
    剩余互补槽（top_k-std-brand）由两车道剩余高分补齐；某类不足时另一类高分补满
    （槽位 0 的车道不补）。分块配比随本组成设置相应变换。
    """
    import json as _json
    from retrieval.feature_flags import set_str_setting
    from retrieval.wiki_router import resolve_route_composition
    top_k = max(1, min(10, int(req.top_k)))
    std_slots = max(0, min(top_k, int(req.std_slots)))
    brand_slots = max(0, min(top_k - std_slots, int(req.brand_slots)))
    set_str_setting("wiki_route_composition", _json.dumps({"top_k": top_k, "std_slots": std_slots, "brand_slots": brand_slots}))
    top_k, std_slots, brand_slots = resolve_route_composition()
    return WikiRouteCompositionSetting(top_k=top_k, std_slots=std_slots, brand_slots=brand_slots)


class PresetQuestionsSetting(BaseModel):
    """推荐问题（按知识库）：questions 每行一条；空列表=该库问答页不展示推荐问题。"""
    kb_id: str = ""
    questions: list[str] = []


@router.get("/settings/preset-questions", response_model=PresetQuestionsSetting)
def get_preset_questions_setting(kb_id: str = Query("", description="知识库 ID，空=系统默认活跃库")):
    from app.preset_questions import get_preset_questions
    kid, questions = get_preset_questions(kb_id)
    return PresetQuestionsSetting(kb_id=kid, questions=questions)


@router.post("/settings/preset-questions", response_model=PresetQuestionsSetting)
def set_preset_questions_setting(req: PresetQuestionsSetting):
    from app.preset_questions import set_preset_questions
    kid, questions = set_preset_questions(req.kb_id, req.questions)
    return PresetQuestionsSetting(kb_id=kid, questions=questions)


class FeatureFlagSetting(BaseModel):
    enabled: bool


# 章节层级智能二次召回（测试功能）：开关 KV 持久化、多副本一致、重启保留
@router.get("/settings/hierarchy-search", response_model=FeatureFlagSetting)
def get_hierarchy_search_setting():
    from retrieval.feature_flags import get_flag
    return FeatureFlagSetting(enabled=get_flag("hierarchy_search", default=True))


@router.post("/settings/hierarchy-search", response_model=FeatureFlagSetting)
def set_hierarchy_search_setting(req: FeatureFlagSetting):
    from retrieval.feature_flags import set_flag
    set_flag("hierarchy_search", req.enabled)
    return FeatureFlagSetting(enabled=req.enabled)


# SimpleRAG 协作检索开关：默认开启；关闭后检索仅使用多级索引（不混合 SimpleRAG）
@router.get("/settings/simple-rag", response_model=FeatureFlagSetting)
def get_simple_rag_setting():
    from retrieval.feature_flags import get_flag
    return FeatureFlagSetting(enabled=get_flag("simple_rag", default=True))


@router.post("/settings/simple-rag", response_model=FeatureFlagSetting)
def set_simple_rag_setting(req: FeatureFlagSetting):
    from retrieval.feature_flags import set_flag
    set_flag("simple_rag", req.enabled)
    return FeatureFlagSetting(enabled=req.enabled)


# Rerank 开关：关闭后跳过混合检索后的统一重排，直接用向量+关键词分数
@router.get("/settings/rerank", response_model=FeatureFlagSetting)
def get_rerank_setting():
    from retrieval.feature_flags import get_flag
    return FeatureFlagSetting(enabled=get_flag("rerank", default=True))


@router.post("/settings/rerank", response_model=FeatureFlagSetting)
def set_rerank_setting(req: FeatureFlagSetting):
    from retrieval.feature_flags import set_flag
    set_flag("rerank", req.enabled)
    return FeatureFlagSetting(enabled=req.enabled)


# 关键词检索（BM25）开关：默认开启；关闭后混合检索仅用向量召回，
# 跳过与向量结果 RRF 融合的 BM25 关键词候选（向量库故障的应急降级仍保留关键词兜底）
@router.get("/settings/keyword-search", response_model=FeatureFlagSetting)
def get_keyword_search_setting():
    from retrieval.feature_flags import get_flag
    return FeatureFlagSetting(enabled=get_flag("keyword_search", default=True))


@router.post("/settings/keyword-search", response_model=FeatureFlagSetting)
def set_keyword_search_setting(req: FeatureFlagSetting):
    from retrieval.feature_flags import set_flag
    set_flag("keyword_search", req.enabled)
    return FeatureFlagSetting(enabled=req.enabled)



# ────────────────── Nacos 配置中心状态 ───────────────────────

@router.get("/settings/nacos-status", summary="Nacos 配置连接状态（验证配置是否真正导入应用）")
def get_nacos_status_api():
    """返回 Nacos 连接状态元数据（不含配置值，脱敏安全）

    判断标准：
    - loaded=True 且 top_keys 非空 → 配置内容已真正导入应用
    - listener=True → 控制台「配置管理 → 监听查询」可见本应用
    - last_error 非空 → 未导入的原因（依赖缺失/连接失败/鉴权失败/配置不存在）
    """
    from nacos_config import get_nacos_status
    return get_nacos_status()


@router.post("/settings/nacos-reload", summary="强制重新拉取 Nacos 配置")
def reload_nacos_config_api():
    from nacos_config import get_nacos_status, reload_nacos_config
    cfg = reload_nacos_config()
    st = get_nacos_status()
    st["config_keys"] = list(cfg.keys()) if cfg else []
    return st


# ────────────────── API 配置方案 ──────────────────────────────────────────

class ApiProfileSetting(BaseModel):
    profile: str  # "pro" 或 "uat"


# ────────────────── 构建参数配置 ──────────────────────────────────────────

class BuildConfigInfo(BaseModel):
    """构建参数响应体：当前值 + 默认值 + 元信息"""
    values: dict          # 当前生效的参数值
    defaults: dict        # 当前 profile 的默认值
    profile: str          # 当前 API 配置方案（pro/uat）
    environment: str      # 当前部署环境（PRO/UAT）
    param_meta: dict      # 各参数的元信息（label, description, type；知识库参数不设 min/max 范围）


class BuildParamUpdate(BaseModel):
    key: str
    value: bool | str | int | float


class BuildParamsBatchUpdate(BaseModel):
    params: dict[str, bool | str | int | float]


def _build_config_response():
    """构造 BuildConfigInfo 响应的公共逻辑"""
    from app.build_config import get_build_config, PARAM_META, _env_defaults
    from config import get_environment, get_active_profile
    return BuildConfigInfo(
        values=get_build_config(refresh=True),
        defaults=_env_defaults(),
        profile=get_active_profile(),
        environment=get_environment(),
        param_meta=PARAM_META,
    )


@router.get("/settings/build-config", response_model=BuildConfigInfo)
def get_build_config_setting():
    """获取当前构建参数（KV 存储值 > profile 默认值）"""
    return _build_config_response()


@router.put("/settings/build-config/param", response_model=BuildConfigInfo)
def update_build_config_param(req: BuildParamUpdate):
    """更新单个构建参数"""
    from app.build_config import update_build_param
    try:
        update_build_param(req.key, req.value)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _build_config_response()


@router.put("/settings/build-config/params", response_model=BuildConfigInfo)
def update_build_config_params(req: BuildParamsBatchUpdate):
    """批量更新构建参数"""
    from app.build_config import update_build_params
    try:
        update_build_params(req.params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _build_config_response()


@router.post("/settings/build-config/reset", response_model=BuildConfigInfo)
def reset_build_config_route():
    """重置构建参数为当前 profile 的默认值"""
    from app.build_config import reset_build_config
    try:
        reset_build_config()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _build_config_response()


# ────────────────── API 配置方案（原有） ────────────────────────────────


class ApiProfileInfo(BaseModel):
    profile: str
    # 当前部署环境（UAT/PRO）：云端存储按环境隔离，管理端展示当前在编辑哪个环境的配置
    environment: str = ""
    # UAT/PRO 环境配置方案固定（uat/pro），前端据此禁用切换入口
    profile_locked: bool = False
    # API 地址按部署环境固定（UAT/PRO→内部容器、本地→外部域名），前端据此禁用 API Base 下拉
    api_base_locked: bool = False
    # 当前环境固定的地址类别：internal（内部容器）/ external（外部域名）
    api_base_kind: str = ""
    api_base: str
    api_key_masked: str
    llm_model: str
    llm_model_display: str = ""
    embed_model: str
    embed_model_display: str = ""
    rerank_model: str
    rerank_model_display: str = ""
    vlm_model: str
    vlm_model_display: str = ""
    query_llm_model: str
    query_llm_model_display: str = ""
    eval_model: str = ""
    eval_model_display: str = ""
    available_profiles: list[dict] = []
    options: dict = {}


class ProfileParamUpdate(BaseModel):
    profile: str
    param: str
    value: str


class EvalParamsUpdate(BaseModel):
    profile: str
    params: dict


# 注意：以下 api-profile 三个处理函数的路由注册已迁移至
# app/routers/model_config.py（守卫为「模型接入配置」独立权限，admin 默认具备），
# URL 保持 /api/admin/settings/api-profile* 不变。

def get_api_profile_setting():
    import config
    # 轻量级同步：仅拉取参数覆盖到内存，不触发 LLM/向量库重置
    # 确保用户端看到管理员修改后的模型列表
    config.sync_profile_overrides()
    info = config.get_profile_info()
    # 附带所有可用方案的详细信息
    available = []
    for name in config.API_PROFILES:
        available.append(config.get_profile_info(name))
    return ApiProfileInfo(**info, environment=config.get_environment(), available_profiles=available)


@router.get("/settings/eval-params")
def get_eval_params_setting():
    """返回当前方案的评测参数（含默认值合并），管理页「评测参数」栏展示。"""
    import config
    config.sync_profile_overrides()
    profile = config.get_active_profile(force=True)
    return {"profile": profile, "params": config.get_eval_params(profile)}


@router.put("/settings/eval-params")
def update_eval_params_setting(req: EvalParamsUpdate):
    """更新指定方案（UAT/PRO 隔离）的评测参数并持久化。"""
    import config
    try:
        params = config.update_eval_params(req.profile, req.params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"profile": req.profile, "params": params}


def set_api_profile_setting(req: ApiProfileSetting):
    import config
    if req.profile not in config.API_PROFILES:
        raise HTTPException(status_code=400, detail=f"未知的配置方案: {req.profile}")
    try:
        # UAT/PRO 环境配置方案固定，切换到其他方案抛 ValueError → 400
        config.set_active_profile(req.profile)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 检查当前 profile 的向量库是否为空，若为空则自动重建
    try:
        from vector_store import get_vector_store
        main_store = get_vector_store(None, collection_name="pvc_u_clauses")
        if main_store.is_empty():
            import logging
            logger = logging.getLogger(__name__)
            embed_model = config.EMBED_MODEL
            profile = config.get_active_profile()
            logger.info(f"  Profile 切换到 {profile}（embed={embed_model}），向量库为空，启动异步重建...")

            # 优先使用 re-embed-only（跳过 PDF 解析，速度快 10x+）
            # 若 page_index.json 不存在则自动退化为 full-rebuild
            def _run_rebuild():
                try:
                    import subprocess
                    import sys
                    import config as _cfg
                    rebuild_script = _cfg.PROJECT_DIR / "build_kb.py"
                    kb_json = _cfg.get_kb_json_path()

                    # 选择重建模式
                    if kb_json.exists():
                        # 不传 --embed-model，让子进程自动从当前 profile 读取
                        cmd = [sys.executable, str(rebuild_script), "--re-embed-only"]
                        logger.info(f"  使用 Re-Embed Only 模式（page_index.json 已存在，profile={profile}）")
                    else:
                        cmd = [sys.executable, str(rebuild_script), "--full-rebuild"]
                        logger.info(f"  使用 Full Rebuild 模式（page_index.json 不存在，需解析 PDF）")

                    # 注入 KV 构建参数
                    import os
                    from app.build_config import get_build_env_vars, get_build_config
                    build_params = get_build_config()
                    child_env = os.environ.copy()
                    child_env.update(get_build_env_vars())
                    logger.info(f"  构建参数（KV）: {build_params}")

                    result = subprocess.run(
                        cmd, capture_output=True, text=True, timeout=3600,
                        cwd=str(_cfg.PROJECT_DIR), env=child_env,
                    )
                    logger.info(f"  重建完成: returncode={result.returncode}")
                    if result.stdout:
                        logger.info(f"  输出: {result.stdout[-800:]}")
                    if result.stderr:
                        logger.warning(f"  错误: {result.stderr[-500:]}")
                except Exception as e:
                    logger.error(f"  异步重建失败: {e}")

            import threading
            thread = threading.Thread(target=_run_rebuild, daemon=True)
            thread.start()
            logger.info(f"  重建线程已启动（后台异步执行）")
    except Exception:
        pass

    info = config.get_profile_info()
    available = []
    for name in config.API_PROFILES:
        available.append(config.get_profile_info(name))
    return ApiProfileInfo(**info, environment=config.get_environment(), available_profiles=available)


def update_profile_param(req: ProfileParamUpdate):
    """更新当前方案的某个参数（api_base / llm_model / embed_model 等）"""
    import config
    import logging
    import time as _t
    # 切换知识库（embed_model v3↔v4）曾被报告耗时数十秒，加分段计时日志
    # 精确定位瓶颈（配置切换 / 向量库连通性检查 / profile-info 组装）。
    _t0 = _t.time()
    _log = logging.getLogger(__name__)
    try:
        config.update_profile_param(req.profile, req.param, req.value)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _t_cfg = _t.time()

    # embed_model 变更时，向量库需要重建
    # 新集合名包含 embed_model 标签，若集合为空则说明该模型尚未构建过，需自动重建
    _t_vec = _t_cfg
    if req.param == "embed_model":
        try:
            from vector_store import get_vector_store
            main_store = get_vector_store(None, collection_name="pvc_u_clauses")
            if main_store.is_empty():
                import logging
                logger = logging.getLogger(__name__)
                profile = config.get_active_profile()
                logger.info(f"  embed_model 变更（profile={profile}），集合为空，启动异步重建...")

                def _run_rebuild():
                    try:
                        import subprocess, sys, os
                        import config as _cfg
                        rebuild_script = _cfg.PROJECT_DIR / "build_kb.py"
                        kb_json = _cfg.get_kb_json_path()
                        if kb_json.exists():
                            cmd = [sys.executable, str(rebuild_script), "--re-embed-only"]
                            logger.info(f"  使用 Re-Embed Only 模式")
                        else:
                            cmd = [sys.executable, str(rebuild_script), "--full-rebuild"]
                            logger.info(f"  使用 Full Rebuild 模式")
                        from app.build_config import get_build_env_vars, get_build_config
                        build_params = get_build_config()
                        child_env = os.environ.copy()
                        child_env.update(get_build_env_vars())
                        logger.info(f"  构建参数（KV）: {build_params}")
                        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=str(_cfg.PROJECT_DIR), env=child_env)
                        logger.info(f"  重建完成: returncode={result.returncode}")
                        if result.stdout:
                            logger.info(f"  输出: {result.stdout[-800:]}")
                        if result.stderr:
                            logger.warning(f"  错误: {result.stderr[-500:]}")
                    except Exception as e:
                        logger.error(f"  异步重建失败: {e}")

                import threading
                thread = threading.Thread(target=_run_rebuild, daemon=True)
                thread.start()
                logger.info(f"  重建线程已启动（后台异步执行）")
        except Exception:
            pass
        _t_vec = _t.time()

    info = config.get_profile_info()
    available = []
    for name in config.API_PROFILES:
        available.append(config.get_profile_info(name))
    _t_end = _t.time()
    _log.info(
        "[profile-switch] param=%s value=%s | 耗时 config=%.0fms vector_check=%.0fms "
        "profile_info=%.0fms total=%.0fms",
        req.param, req.value, (_t_cfg - _t0) * 1000, (_t_vec - _t_cfg) * 1000,
        (_t_end - _t_vec) * 1000, (_t_end - _t0) * 1000,
    )
    return ApiProfileInfo(**info, environment=config.get_environment(), available_profiles=available)


# ────────────────── GraphRAG 构建参数配置 ────────────────────────────────

class GraphBuildConfigInfo(BaseModel):
    """图谱构建参数响应体"""
    values: dict
    defaults: dict
    profile: str
    environment: str
    param_meta: dict


class GraphBuildParamUpdate(BaseModel):
    key: str
    value: str | int | float


class GraphBuildParamsBatchUpdate(BaseModel):
    params: dict[str, str | int | float]


def _graph_build_config_response():
    """构造 GraphBuildConfigInfo 响应"""
    from graph_rag.graph_build_config import (
        get_graph_build_config, get_param_meta, _env_defaults as _graph_defaults,
    )
    from config import get_environment, get_active_profile
    return GraphBuildConfigInfo(
        values=get_graph_build_config(),
        defaults=_graph_defaults(),
        profile=get_active_profile(),
        environment=get_environment(),
        param_meta=get_param_meta(),
    )


@router.get("/settings/graph-build-config", response_model=GraphBuildConfigInfo)
def get_graph_build_config_setting():
    """获取图谱构建参数（KV 存储值 > profile 默认值）"""
    return _graph_build_config_response()


@router.put("/settings/graph-build-config/param", response_model=GraphBuildConfigInfo)
def update_graph_build_config_param(req: GraphBuildParamUpdate):
    """更新单个图谱构建参数"""
    from graph_rag.graph_build_config import update_graph_param
    try:
        update_graph_param(req.key, req.value)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _graph_build_config_response()


@router.put("/settings/graph-build-config/params", response_model=GraphBuildConfigInfo)
def update_graph_build_config_params(req: GraphBuildParamsBatchUpdate):
    """批量更新图谱构建参数"""
    from graph_rag.graph_build_config import update_graph_params
    try:
        update_graph_params(req.params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _graph_build_config_response()


@router.post("/settings/graph-build-config/reset", response_model=GraphBuildConfigInfo)
def reset_graph_build_config_setting():
    """重置图谱构建参数为默认值"""
    from graph_rag.graph_build_config import reset_graph_config
    reset_graph_config()
    return _graph_build_config_response()
