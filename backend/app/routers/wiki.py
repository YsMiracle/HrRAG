from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictBool

from app.deps import get_current_user, require_admin
from config import MODEL_NAMES
from retrieval.wiki_cards import validate_annotations
from retrieval.wiki_contracts import (
    Annotation, WikiError, WikiRequestFields, invalidate_default_wiki_cache, resolve_scope,
)
from retrieval.wiki_jobs import MAX_BUILD_SLOTS, WikiJobs
from retrieval.wiki_router import create_services


class WikiAPIRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request):
            try:
                return await handler(request)
            except WikiError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc
        return guarded


router = APIRouter(prefix="/kb", tags=["wiki"], route_class=WikiAPIRoute)


def services(kb_id: str):
    return create_services(resolve_scope(kb_id))


class RouteRequest(WikiRequestFields):
    query: str = Field(min_length=1, max_length=4000)
    kb_id: str = Field(min_length=1)


class BuildRequest(BaseModel):
    document_codes: list[str] | None = Field(None, min_length=1, max_length=200)
    all_documents: StrictBool = False
    use_model: StrictBool = True
    missing_only: StrictBool = True
    force: StrictBool = False
    # 集群全局构建并发槽位（1..MAX_BUILD_SLOTS）；不传则保持当前配置（缺省 2）
    concurrency: int | None = Field(None, ge=1, le=MAX_BUILD_SLOTS)
    # 本批构建使用的模型（端点 id）；不传则跟随后端默认回答模型，仅影响本批不改全局配置
    model: str | None = Field(None, min_length=1, max_length=200)


class EditRequest(BaseModel):
    code: str = Field(min_length=1, max_length=200)
    expected_revision: str
    overrides: list[Annotation] = Field(max_length=40)


class RestoreRequest(BaseModel):
    code: str
    expected_revision: str
    revision: str


class SettingsRequest(BaseModel):
    enabled: StrictBool
    expected_revision: str


class BatchControlRequest(BaseModel):
    action: Literal["pause", "resume", "terminate"]


@router.post("/route", summary="定位指定知识库文件，不生成属性答案")
def route_documents(body: RouteRequest, user=Depends(get_current_user)):
    service = services(body.kb_id)
    # 缺省/null 跟随系统设置（与问答主链路同语义）；显式 false 保持关闭
    result = service.route(body.query, body.enable_wiki_routing is not False, body.document_codes)
    return {"query": body.query, "routing": result.routing}


@router.get("/wiki/settings")
def wiki_settings(service=Depends(services), user=Depends(require_admin)):
    return {**service.repository.settings(), "kb_id": service.scope.id,
            "decision_model": service.gateway.config.decision_model, "requires_explicit_opt_in": False}


@router.put("/wiki/settings")
def configure_wiki(body: SettingsRequest, service=Depends(services), user=Depends(require_admin)):
    value = service.repository.configure(body.enabled, body.expected_revision, str(user.id))
    # 开关变更即时失效缺省门控缓存：本副本后续请求立即跟随新设置
    invalidate_default_wiki_cache()
    return value


@router.get("/wiki/cards")
def list_cards(service=Depends(services), user=Depends(require_admin)):
    revision, cards = service.repository.cards()
    live = set(service.sources.codes())
    return {"kb_id": service.scope.id, "wiki_revision": revision, "source_count": len(live),
            "cards": [{"code": card.code, "title": card.title, "revision": card.revision,
                       "source_hash": card.source_hash, "review_required": card.review_required,
                       "source_available": card.code in live, "quality_warnings": card.quality_warnings}
                      for card in cards]}


@router.get("/wiki/card")
def get_card(code: str, revision: str | None = None, service=Depends(services), user=Depends(get_current_user)):
    # 已发布卡片为只读内容，所有登录用户均可查看（编辑/历史仍限管理员）
    card = service.repository.card(code, revision)
    if card is None:
        raise WikiError("wiki_card_not_found", 404)
    # 溯源展示友好名（模型 id → 模型名称，如 qwen-plus → Qwen-Plus）；未知模型回退原 id
    return {**card.model_dump(), "model_display": MODEL_NAMES.get(card.model, card.model)}


@router.get("/wiki/history")
def card_history(code: str, service=Depends(services), user=Depends(require_admin)):
    # 先轻量字段扫描找键再 mget 全值：card: 全值扫描（含向量巨大 JSON）会超
    # 6s statement_timeout 被杀连接（coverage 刷新报错同根因）
    storage = service.repository.storage
    keys = [key for key, fields in storage.scan_fields(
        service.repository.prefix + "card:", ("code",)).items() if fields.get("code") == code]
    return {"versions": list(storage.mget(keys).values()),
            "lineage": storage.get(service.repository.key("lineage", code))}


@router.patch("/wiki/card")
def edit_card(body: EditRequest, service=Depends(services), user=Depends(require_admin)):
    card = service.repository.card(body.code)
    if card is None:
        raise WikiError("wiki_card_not_found", 404)
    service.sources.validate({card.code: card.source_hash})
    overrides = validate_annotations(card, body.overrides)
    updated = card.model_copy(update={"overrides": overrides, "review_required": False, "editor": str(user.id),
                                      "vector": [], "embed_model": "",
                                      "quality_warnings": [warning for warning in card.quality_warnings
                                                           if warning != "manual_overrides_need_review"]})
    return service.repository.publish(updated, body.expected_revision, service.sources).model_dump()


@router.post("/wiki/restore")
def restore_card(body: RestoreRequest, service=Depends(services), user=Depends(require_admin)):
    card = service.repository.card(body.code, body.revision)
    if card is None:
        raise WikiError("wiki_card_not_found", 404)
    card.editor = str(user.id)
    return service.repository.publish(card, body.expected_revision, service.sources).model_dump()


@router.post("/wiki/build", status_code=202)
def build_wiki(body: BuildRequest, kb_id: str = "", service=Depends(services), user=Depends(require_admin)):
    if bool(body.document_codes) == body.all_documents:
        raise WikiError("choose_document_codes_or_all_documents", 422)
    if body.missing_only and body.force:
        raise WikiError("wiki_missing_only_conflicts_with_force", 422)
    codes = service.sources.registered_codes() if body.all_documents else body.document_codes
    jobs = WikiJobs(service.repository, service.sources, service.gateway)
    if body.concurrency is not None:
        jobs.set_concurrency(body.concurrency, str(user.id))
    # 异步入队：大批量立即返回批次骨架，前端轮询入队/构建进度，不再长时间无反馈
    result = {**jobs.start_batch(codes, str(user.id), body.use_model, body.missing_only, body.force,
                               async_enqueue=True, model=body.model),
              "worker_required": False, "shared_content": True, "build_concurrency": jobs.slots()}
    # 显式构建＝用户主动要求 Wiki：清除目标文档的入库 opt-out 开关，恢复自动维护
    try:
        from app.routers.knowledge_base import _set_wiki_auto
        _set_wiki_auto(None if body.all_documents else codes, True, kb_id)
    except Exception as exc:
        logging.getLogger(__name__).warning("wiki opt-out clear failed: %s", exc, exc_info=True)
    return result


@router.get("/wiki/jobs")
def list_jobs(offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=200),
              service=Depends(services), user=Depends(require_admin)):
    jobs = WikiJobs(service.repository, service.sources, service.gateway)
    return {"jobs": jobs.list(offset, limit), "offset": offset, "limit": limit}


@router.get("/wiki/batch")
def batch_status(batch_id: str, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=200),
                 service=Depends(services), user=Depends(require_admin)):
    return WikiJobs(service.repository, service.sources, service.gateway).batch(batch_id, offset, limit)


@router.post("/wiki/batch/control", summary="暂停/继续/终止 Wiki 构建批次")
def control_batch(batch_id: str, body: BatchControlRequest,
                  service=Depends(services), user=Depends(require_admin)):
    jobs = WikiJobs(service.repository, service.sources, service.gateway)
    return jobs.set_batch_control(batch_id, body.action, str(user.id))


@router.get("/wiki/status")
def wiki_status(service=Depends(services), user=Depends(require_admin)):
    jobs = WikiJobs(service.repository, service.sources, service.gateway)
    # 快扫描＋慢指标后台缓存：千文件库不再因逐文件原文加载挂起轮询（进度浮窗冻结根因）
    return {"kb_id": service.scope.id, "shared_content": True, "build_concurrency": jobs.slots(), **jobs.coverage_fast()}
