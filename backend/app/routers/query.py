"""问答 + SSE 流式 + 落库"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import re
import threading
import math
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.llm_client import get_client, build_user_content, normalize_user_images, derive_image_query
from api.schemas import QueryResponse
from retrieval.wiki_contracts import WikiRequestFields, requested as wiki_requested
from app.database import get_db, SessionLocal, get_sqlite_fallback_session
from app.deps import get_current_user
from app.models import Conversation, LlmTrace, Message, User
from config import CTX_ANSWER_INSTRUCTION, SIMPLE_RAG_COLLECTION, MODEL_NAMES, FALLBACK_RESPONSE
from app.prompt_templates import get_active_system_prompt
import config as _cfg

logger = logging.getLogger("HrRAG.query")
router = APIRouter(tags=["query"])

CONTEXT_MAX_BYTES = 100 * 1024  # 100KB：30 条候选 ≈ 60-80KB，预留余量


def _model_display(mid: str) -> str:
    """模型友好名：内部 MODEL_NAMES 优先，其次外部绑定配置的展示名，兜底原 id"""
    if mid in MODEL_NAMES:
        return MODEL_NAMES[mid]
    try:
        from model_providers import get_display_name
        return get_display_name(mid)
    except Exception:
        return mid


@router.get("/profile-info")
def get_profile_info():
    """公开端点：用户端获取当前激活配置的模型列表（无需 admin 权限）

    与 /admin/settings/api-profile 返回相同数据，但不要求 admin 角色。
    用于用户端下拉列表展示可用模型。
    """
    _cfg.sync_profile_overrides()
    info = _cfg.get_profile_info()
    available = [_cfg.get_profile_info(name) for name in _cfg.API_PROFILES]
    return {**info, "available_profiles": available}


@router.get("/preset-questions")
def get_preset_questions_public(
    kb_id: str = "",
    user: User = Depends(get_current_user),
):
    """公开端点：问答页拉取生效知识库的推荐问题（普通用户即可）。

    kb_id 为空时取系统默认活跃库；未配置的库返回内置默认列表。
    """
    from app.preset_questions import get_preset_questions
    kid, questions = get_preset_questions(kb_id)
    return {"kb_id": kid, "questions": questions}


class QueryWithConversation(WikiRequestFields):
    query: str = Field(..., min_length=1, max_length=500)
    conversation_id: str | None = None
    vector_store_backend: str | None = Field(None, description="向量库后端：chroma / polar，None 时使用全局配置")
    llm_model: str | None = Field(None, description="指定 LLM 模型（接口点 ID），为空时使用默认配置")
    include_page_images: bool = Field(False, description="是否在检索上下文中返回页面图片（默认关闭）")
    enable_oss_url: bool | None = Field(None, description="页面图片数据源覆盖：None=跟随管理端 OTS/OSS 设置；True=强制走 OSS 截图渲染路径（未命中页并行渲染上传后展示）；False=不返回图片")
    kb_id: str | None = Field(None, description="指定检索的知识库 ID，为空时指向系统默认知识库")
    # ── 检索开关（对齐 /api/kb/context 检索上下文接口）：默认 None=跟随全局配置/功能开关，
    #    四条检索路径口径统一；仅显式传 True/False 时做请求级强制覆盖 ──
    skip_rerank: bool | None = Field(None, description="是否跳过跨源统一 rerank：None=跟随全局（LLM_EARLY_START 早启动或系统设置「Rerank 重排」关闭时跳过，与 /api/kb/context 口径一致）；True=强制跳过（返回粗排候选，更快）；False=强制执行（传参优先）")
    enable_simple_rag: bool | None = Field(None, description="SimpleRAG 检索通道：None=跟随平台功能开关 simple_rag（默认开启）；True=强制开启；False=强制关闭（仅用 L1+L2 多级索引）")
    enable_keyword_search: bool | None = Field(None, description="关键词(BM25)检索：None=跟随平台功能开关 keyword_search（默认开启）；True=强制开启；False=强制关闭（仅用向量语义召回）")
    enable_secondary_recall: bool | None = Field(None, description="目录块二次召回：None=跟随全局配置 TOC_SECONDARY_SEARCH（默认开启）；True=强制开启；False=强制关闭（避免二次检索触发关键词索引冷启动重建而变慢）")
    images: list[str] | None = Field(None, description="用户上传图片列表（多模态问答）：data:image/...;base64 data URI / http(s) 图片直链 / 裸 base64，最多 4 张，需搭配具备视觉能力的模型")


def _sse(data: dict) -> bytes:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def _make_user_message(conv_id: str, query: str, user_images: list[str]) -> Message:
    """构建用户消息：上传图片存 evidence_json.user_images（复用轻量证据通道，免 DB 迁移）。"""
    return Message(
        conversation_id=conv_id, role="user", content=query,
        evidence_json=(json.dumps({"user_images": user_images}, ensure_ascii=False)
                       if user_images else None),
    )


# ── 流式问答取消注册表 ────────────────────────────────────────────────
# 前端「停止回答」→ POST /query/stream/cancel → 置位对应 message_id 的 Event，
# 令同步生成器在下一次 chunk 检查时中止 LLM 流，避免僵尸线程继续跑完整个回答。
_STREAM_CANCEL_EVENTS: dict[str, threading.Event] = {}
_STREAM_CANCEL_LOCK = threading.Lock()


def _register_stream_cancel(message_id: str) -> threading.Event:
    evt = threading.Event()
    with _STREAM_CANCEL_LOCK:
        _STREAM_CANCEL_EVENTS[message_id] = evt
    return evt


def _unregister_stream_cancel(message_id: str) -> None:
    with _STREAM_CANCEL_LOCK:
        _STREAM_CANCEL_EVENTS.pop(message_id, None)


class CancelStreamRequest(BaseModel):
    message_id: str = Field(..., description="要取消的流式回答 message_id")


@router.post("/query/stream/cancel")
def cancel_query_stream(
    req: CancelStreamRequest,
    user: User = Depends(get_current_user),
):
    """前端点击「停止回答」时调用：置位对应流的取消标志，令后端尽快中止生成。"""
    with _STREAM_CANCEL_LOCK:
        evt = _STREAM_CANCEL_EVENTS.get(req.message_id)
    if evt is not None:
        evt.set()
        logger.info(f"  ⏹️ 收到停止请求，已置位取消标志: msg_id={req.message_id}")
        return {"cancelled": True, "message_id": req.message_id}
    return {"cancelled": False, "message_id": req.message_id}


def _truncate_context(context: str) -> str:
    """智能截断：在 --- 分隔符处截断，避免切断单条候选内容"""
    encoded = context.encode("utf-8")
    if len(encoded) <= CONTEXT_MAX_BYTES:
        return context
    # 先按字节截断，然后找到最后一个 --- 分隔符，从那里截断
    truncated = encoded[:CONTEXT_MAX_BYTES].decode("utf-8", errors="ignore")
    sep_idx = truncated.rfind("\n\n---\n\n")
    if sep_idx > 0:
        truncated = truncated[:sep_idx]
    return truncated


def _build_evidence_from_hint(hint, merged_candidates: list[dict], include_page_images: bool = False,
                              kb_id: str = "", kb_name: str = "") -> dict:
    evidence: dict = {
        "merged_count": len(merged_candidates),
        "kb_source": "多级索引+SimpleRAG协作(stream)",
        # 本次问答的来源知识库（单库作用域检索，全部来源同属该库）
        "kb_id": kb_id,
        "kb_name": kb_name,
    }
    if hint:
        evidence["hint"] = {
            "has_exact_hit": getattr(hint, "has_exact_hit", False),
            "source": getattr(hint, "source", ""),
            "inferred_clauses": getattr(hint, "inferred_clauses", []),
        }
    # 注意：图片溯源映射不再在此对「全部候选」执行（避免映射大量无关文档）。
    # 图片证据统一由 _build_evidence_from_sources 仅针对回答中「来源编号」
    # 命中的候选构建，见 include_page_images 参数保留仅为签名兼容。
    return evidence


# 匹配 LLM 回复中的来源编号行，支持多种格式：
#   来源编号：1,11
#   来源编号: 1, 2, 3
#   来源: 1,11
#   source: 1,11
_SOURCE_NUMBERS_RE = re.compile(
    r'(?:来源编号|来源|source)\s*[:\uff1a]\s*([\d\s,\uff0c]+)',
    re.IGNORECASE,
)


def _parse_source_numbers(answer: str) -> list[int]:
    """从 LLM 回复中解析“来源编号：1,11”等格式，返回 1-based 编号列表"""
    if not answer:
        return []
    m = _SOURCE_NUMBERS_RE.search(answer)
    if not m:
        return []
    raw = m.group(1)
    nums = []
    for part in re.split(r'[,\uff0c\s]+', raw.strip()):
        part = part.strip()
        if part.isdigit():
            nums.append(int(part))
    # 去重并排序
    return sorted(set(nums))


def _build_sources_summary(answer: str, candidates: list[dict],
                           kb_id: str = "", kb_name: str = "") -> list[dict]:
    """从 LLM 引用的来源编号，构建气泡底部 References 列表的来源摘要。

    结构：[{num, standard_code, clause_id, table_id, page_label, type, kb_id, kb_name}]
    编号与回答中的〔来源N〕/来源编号一致（1-based）。
    kb_id/kb_name：来源所属知识库（单次问答按 kb_scope 单库检索，故各来源同库）。
    """
    nums = _parse_source_numbers(answer)
    if not nums or not candidates:
        return []
    out: list[dict] = []
    for num in nums:
        idx = num - 1
        if not (0 <= idx < len(candidates)):
            continue
        c = candidates[idx]
        meta = c.get("meta", {}) or {}
        out.append({
            "num": num,
            "standard_code": meta.get("standard_code", "") or c.get("standard_code", ""),
            "clause_id": meta.get("clause_id", "") or "",
            "table_id": meta.get("table_id", "") or "",
            "type": meta.get("type", "") or c.get("type", ""),
            "page_label": meta.get("page_label", "") or (str(meta["page_num"]) if meta.get("page_num") else ""),
            "kb_id": meta.get("kb_id", "") or kb_id,
            "kb_name": meta.get("kb_name", "") or kb_name,
        })
    return out


def _build_used_sources(
    answer: str,
    candidates: list[dict],
    enable_oss_url: bool | None = None,
    kb_suffix: str | None = None,
    kb_id: str = "",
    kb_name: str = "",
    kb_category: str = "",
) -> list[dict]:
    """构建「真正用于回答的检索上下文」+ 对应 OSS 页面图片直链。

    与 _build_sources_summary（仅返回轻量摘要供气泡 References）不同，本函数返回被
    LLM 引用来源（回答中「来源编号：N」写明）的**完整切块全文 + 元数据 + OSS 直链**，
    供调用方核对答案出处。

    oss_url 上传链路（与检索上下文接口 /api/kb/context 完全一致）：
      get_page_image_urls_batch(allow_lazy=None) —— 由「生效数据源」推导是否渲染：
      数据源=oss_render 时并行探测已缓存图片，缺图页并行下载源 PDF→fitz 渲染→上传→
      签名（首次未命中页会渲染上传，之后命中缓存快速返回）；数据源=ots_snapshot/off
      时仅查快照/缓存，不触发渲染。kb_suffix 透传至源 PDF 解析，确保在「请求指定库」
      的 registry 中定位源文件——修复非轴承库（非全局活跃库）调用 oss_url 丢失问题。

    数据源解析（resolve_page_image_source）：
      - enable_oss_url=None → 跟随管理端 OTS/OSS 设置；且受「页面图片溯源」总开关
        （image_evidence）门禁，总开关关闭时 oss_url 全为空串
      - enable_oss_url=True → 强制 OSS 截图渲染路径（未命中页并行渲染上传后展示，
        绕过总开关，传参优先）
      - enable_oss_url=False / 数据源=off → 全部 oss_url 为空串

    Returns: [{num, standard_code, clause_id, table_id, page_num, page_label,
               type, score, text, oss_url, kb_id, kb_name,
               fileUrl, sourceType, paragraphNo}]

    page_num 按约定 page_num=0 ≡ 1 归一（见 knowledge_base.effective_page_num）：
    未显式标注页码的切块（0）按 1 返回并解析首页图片直链，与 /api/kb/context
    candidates 同口径。
    """
    nums = _parse_source_numbers(answer)
    if not nums or not candidates:
        return []

    # 按来源编号（1-based）映射到候选，保持回答中的引用顺序
    selected: list[tuple[int, dict]] = []
    for num in nums:
        idx = num - 1
        if 0 <= idx < len(candidates):
            selected.append((num, candidates[idx]))
    if not selected:
        return []

    # 解析生效图片数据源；off 时不取图（全部空串）
    source = "off"
    url_map: dict = {}
    try:
        from knowledge_base.page_image_service import (
            resolve_page_image_source, get_page_image_urls_batch,
        )
        source = resolve_page_image_source(enable_oss_url)
    except Exception as e:
        logger.debug(f"used_sources 解析图片数据源失败（降级为无图）: {e}")
        source = "off"

    # 「页面图片溯源」总开关门禁（与 /api/kb/context 候选图片路径口径一致）：
    # enable_oss_url=True 强制 OSS 渲染并绕过总开关（传参优先）；None 跟随总开关，
    # 总开关关闭时 oss_url 全为空串
    if source != "off" and enable_oss_url is not True:
        try:
            from retrieval.retriever import get_image_evidence_enabled
            if not get_image_evidence_enabled():
                source = "off"
        except Exception as e:
            logger.debug(f"used_sources 读取图片溯源总开关失败（降级为无图）: {e}")
            source = "off"

    # 对外新增返参（与 /api/kb/context 共用同一口径）：
    #   fileUrl     切块所属源文件签名直链；sourceType 源知识库类型；paragraphNo 完整章节/表格名称
    #   effective_page_num 页码归一（page_num=0 ≡ 1，封面/文档级切块也能取图）
    try:
        from app.routers.knowledge_base import (
            source_type_label, build_paragraph_no, resolve_file_url,
            effective_page_num,
        )
    except Exception as e:  # 降级：不阻断主流程，三字段置空
        logger.debug(f"used_sources 导入附加返参助手失败（降级）: {e}")
        source_type_label = lambda _c: ""  # noqa: E731
        build_paragraph_no = lambda _m: ""  # noqa: E731
        resolve_file_url = lambda _m, _s="", _k="": ""  # noqa: E731

        def effective_page_num(p):  # noqa: E731
            try:
                v = int(p or 0)
            except (TypeError, ValueError):
                v = 0
            return v if v > 0 else 1

    if source != "off":
        # 按来源库后缀分组（检索路由引用候选带 meta.kb_suffix），保证图片按源库 registry 解析
        pairs_by_suffix: dict = {}
        for _num, c in selected:
            meta = c.get("meta", {}) or {}
            code = meta.get("standard_code", "") or c.get("standard_code", "")
            pn = effective_page_num(meta.get("page_num", 0))
            if code:
                sfx = meta.get("kb_suffix") or kb_suffix
                pairs_by_suffix.setdefault(sfx, []).append((code, pn))
        if pairs_by_suffix:
            try:
                # allow_lazy=None：与检索上下文接口 /api/kb/context 完全一致——由生效
                # 数据源推导（oss_render → 缺图页并行渲染上传后返回直链；ots/off → 仅查缓存）。
                # kb_suffix 透传，确保在「请求指定库」registry 解析源 PDF（修复非轴承库丢图）。
                for sfx, pairs in pairs_by_suffix.items():
                    url_map.update(get_page_image_urls_batch(pairs, source, allow_lazy=None, kb_suffix=sfx))
            except Exception as e:
                logger.debug(f"used_sources 批量附加 oss_url 失败（降级为空链接）: {e}")
                url_map = {}

    out: list[dict] = []
    _source_type = source_type_label(kb_category)
    for num, c in selected:
        meta = c.get("meta", {}) or {}
        code = meta.get("standard_code", "") or c.get("standard_code", "")
        pn = effective_page_num(meta.get("page_num", 0))
        oss_url = ""
        if code:
            oss_url = url_map.get((code, pn), "") or ""
        out.append({
            "num": num,
            "standard_code": code,
            "clause_id": meta.get("clause_id", "") or "",
            "table_id": meta.get("table_id", "") or "",
            "page_num": pn,
            "page_label": meta.get("page_label", "") or (str(pn) if pn else ""),
            "type": meta.get("type", "") or c.get("type", "") or c.get("source", "") or "",
            "score": round(c.get("score", 0) or 0, 4),
            "text": c.get("text", "") or "",
            "oss_url": oss_url,
            "kb_id": meta.get("kb_id", "") or kb_id,
            "kb_name": meta.get("kb_name", "") or kb_name,
            "fileUrl": resolve_file_url(meta, code, meta.get("kb_id") or kb_id),
            "sourceType": _source_type,
            "paragraphNo": build_paragraph_no(meta),
        })
    return out


def _compute_dynamic_confidence(answer: str, merged_candidates: list[dict]) -> float:
    """
    动态计算置信度
    base=0.75，融合【引用来源平均分】+【来源数量饱和增益】
    公式:
    confidence = min(
        1.00,
        base + w_avg * avg_score + w_count * (1 - math.exp(-k * source_cnt))
    )
    """
    base = 0.75
    # 业务调优超参数
    w_avg = 0.15
    w_count = 0.32
    k = 0.32

    source_nums = _parse_source_numbers(answer)
    if not source_nums or not merged_candidates:
        return base

    cited_scores: list[float] = []
    for num in source_nums:
        idx = num - 1  # 转为 0-based
        if 0 <= idx < len(merged_candidates):
            score = merged_candidates[idx].get("score", 0.0)
            cited_scores.append(score)

    source_cnt = len(cited_scores)
    if source_cnt == 0:
        return base

    sum_scores = sum(cited_scores)
    avg_score = sum_scores / source_cnt

    # 数量饱和增益项
    count_gain = w_count * (1.0 - math.exp(-k * source_cnt))
    score_gain = w_avg * avg_score

    confidence = min(1.00, base + score_gain + count_gain)
    logger.info(
        f"  📊 动态置信度: base={base}, cited={source_cnt} sources, "
        f"sum_scores={sum_scores:.3f}, avg_score={avg_score:.3f}, "
        f"score_gain={score_gain:.4f}, count_gain={count_gain:.4f}, confidence={confidence:.4f}"
    )
    return confidence


def _build_evidence_from_sources(
    answer: str,
    merged_candidates: list[dict],
    include_page_images: bool = False,
    enable_oss_url: bool | None = None,
    kb_suffix: str | None = None,
    kb_id: str = "",
    kb_name: str = "",
) -> dict:
    """根据 LLM 回复中的来源编号，从 merged_candidates 中提取对应候选的页面图片证据

    kb_suffix: 知识库作用域后缀（会话库/指定库）。缺省 None 时回退全局活跃库；
        显式传入时用作用域 KB + 作用域 registry 解析源 PDF，修复「候选来自会话库
        但图片按活跃库解析 → 找不到文档 → 图片数据待上传」的作用域错配问题。
    kb_id/kb_name: 来源所属知识库，写入 evidence 顶层与各 candidates_with_images 条目，
        供前端溯源展示「来源知识库」。
    """
    from retrieval.retriever import get_kb, _attach_page_images_with_status

    source_nums = _parse_source_numbers(answer)
    if not source_nums:
        return {}

    selected_indices: list[int] = []
    selected_candidates: list[dict] = []

    for num in source_nums:
        idx = num - 1  # 转为 0-based
        if 0 <= idx < len(merged_candidates):
            selected_indices.append(num)
            selected_candidates.append(merged_candidates[idx])

    result: dict = {
        "source_numbers": source_nums,
        "matched_indices": selected_indices,
        "kb_id": kb_id,
        "kb_name": kb_name,
    }

    # 仅对「来源编号」命中的候选构建图片证据；无图时发出 pending 占位条目，
    # 供前端展示「图片数据待上传」。
    if include_page_images and selected_candidates:
        kb = get_kb(kb_suffix)
        candidates_with_images = _attach_page_images_with_status(
            selected_candidates, kb, enable_oss_url=enable_oss_url, kb_suffix=kb_suffix
        )
        if candidates_with_images:
            # 为每条图片证据补充来源知识库标识（前端溯源展示）
            for _item in candidates_with_images:
                if isinstance(_item, dict):
                    _item.setdefault("kb_id", kb_id)
                    _item.setdefault("kb_name", kb_name)
            result["candidates_with_images"] = candidates_with_images

    return result


def build_context(query: str, vector_store_backend: str | None = None, fast_mode: bool = False, skip_rerank: bool | None = None,
                  kb_scope=None, enable_simple_rag: bool | None = None,
                  enable_keyword_search: bool | None = None,
                  enable_secondary_recall: bool | None = None,
                  reference_only: bool = False, reference_codes=None,
                  defer_reference_guidance: bool = False, file_quota_codes=None):
    """
    构建检索上下文（L1 → L2 → Simple RAG → 合并），返回 context 字符串。
    返回: (context, hint, merged_candidates) 或 (None, None, [])

    已同步 retriever.retrieve() 的全部重排序优化：
      - 语义查询提取（剥离标准号）
      - n-gram 精确匹配加权
      - 结构元素降权
      - 跨源统一重排

    Args:
        query: 用户问题
        vector_store_backend: 向量库后端（chroma / polar），None 时使用 config 默认值
        fast_mode: 为 True 时跳过 TOC 二次检索和统一 rerank，优先响应速度（流式场景）
        skip_rerank: 三态 rerank 跳过开关。None=跟随全局（LLM_EARLY_START 早启动或
            系统设置「Rerank 重排」开关关闭时跳过）；True=强制跳过；False=强制执行
            （传参优先于全局设置）
        kb_scope: 知识库作用域（app.kb_registry.KbScope，含 suffix + embed_model）；
            None 时跟随全局活跃知识库（内部调用/评测），对外接口由调用方
            通过 resolve_api_scope(kb_id) 显式传入（空 kb_id → 系统默认知识库）
        enable_simple_rag: 是否启用 SimpleRAG 检索通道。None=与平台设置保持一致
            （读功能开关 simple_rag，默认开启）；True/False=显式开启/关闭。
        enable_keyword_search: 是否启用关键词（BM25）检索。None=跟随全局功能开关
            keyword_search（默认开启，在线问答走此路径）；True/False=请求级显式开/关
            （检索上下文接口默认传 False 关闭，仅用向量召回）。
        enable_secondary_recall: 是否启用目录块二次召回。None=跟随全局配置
            TOC_SECONDARY_SEARCH（默认开启，在线问答走此路径）；True/False=请求级显式开/关
            （检索上下文接口默认传 False 关闭，避免二次检索触发 keyword_index 冷启动重建而变慢）。
        reference_only: Wiki 软路由参考标准号模式。True 时 query 中「参考文件：…」携带的
            标准号仅用于语义查询剥离（消除 embedding 污染），不做向量/关键词硬过滤：
            硬过滤会把非 Top5 文件（如品牌样册）排除，且 WHERE 过滤触发向量库慢扫描
            （曾使开启 Wiki 后检索阶段 20s+，关闭仅 200ms+）。参考码同样不进
            L1 hint（用语义查询重解析 entities），避免 hint 标准号硬过滤剔除品牌样册候选。
        reference_codes: Wiki 路由 Top K 参考文件码（软路由确定性引导）：命中候选小幅加分＋
            无候选的参考文件从内存 kb 补召 top2，保证路由展示与检索上下文组成一致；
            参考后缀（「参考文件：…」）不进语义查询/embedding/L1，消除标题词污染。
        defer_reference_guidance: Wiki 路由∥主检索并行预取专用。True 时跳过尾段参考引导
            与动态候选选择，返回 (None, hint, 引导前候选池, semantic_query) 四元组，
            由调用方在路由结果就绪后按同序补做引导＋选择（主召回不依赖路由结果，
            决策模型调用与向量召回重叠，省 ~2s 串行等待）。
    """
    from retrieval.retriever import (
        get_kb, _resolve_standard_code, _resolve_standard_filter, _expand_query,
        _merge_layer2_results, _merge_by_ratio,
        _format_hint_context, _format_merged_context,
        _select_context_candidates,
        _log_llm_call,
        _build_semantic_query, _apply_overlap_boost,
        _apply_structural_penalty, _unified_rerank, _apply_table_boost,
        _recall_intent_tables, _inject_intent_tables,
        _handle_toc_secondary_search,
        _detect_page_query, _handle_page_query,
        apply_reference_guidance,
    )
    from retrieval.query_parser import parse_query, parse_query_cached
    from retrieval.layer1 import search_layer1
    from retrieval.layer2 import search_layer2
    from knowledge_base.simple_rag import search_simple_rag
    from vector_store import get_vector_store
    from config import UNIFIED_RERANK_AFTER_MERGE

    # 知识库作用域解析：显式传入时按请求作用域（suffix + embed_model 线程传递，
    # 不碰全局状态，避免并发竞态）；None 时跟随全局活跃库（suffix=None 全链路透传）
    if kb_scope is None:
        from app.kb_registry import resolve_scope
        kb_scope = resolve_scope(None)
    _kb_suffix = kb_scope.suffix
    _embed_model = kb_scope.embed_model
    # 知识库标识（id+name）：写入 LLM 调用日志头部，便于核对问答针对哪个库
    _kb_label = f"{kb_scope.id}({getattr(kb_scope, 'name', '') or kb_scope.id})"

    # SimpleRAG 检索通道开关：None → 读平台功能开关 simple_rag（默认开启），
    # 与平台设置保持一致；True/False → 请求级显式覆盖
    from retrieval.feature_flags import get_flag as _get_flag
    _use_simple = _get_flag("simple_rag", default=True) if enable_simple_rag is None else bool(enable_simple_rag)

    kb = get_kb(_kb_suffix)
    logger.info(f"Query(stream): {query} (backend={vector_store_backend or 'default'}, kb={kb_scope.id})")

    main_store = get_vector_store(vector_store_backend, collection_name="pvc_u_clauses", suffix=_kb_suffix)
    simple_store = get_vector_store(vector_store_backend, collection_name=SIMPLE_RAG_COLLECTION, suffix=_kb_suffix)

    entities = parse_query_cached(query) if _cfg.CACHE_ENABLED else parse_query(query)

    filter_standard, filter_meta = _resolve_standard_filter(entities, kb)
    # 软路由参考码（reference_only）：仅从语义查询剥离参考标准号，不做硬过滤——
    # 保留全库 ANN 快路径，品牌样册等非 Top5 文件仍可被增强 query 语义引导召回
    _semantic_codes = filter_standard
    if reference_only:
        filter_standard, filter_meta = None, None

    # ── 语义查询提取：剥离标准号与结构化标签，消除嵌入污染 ──
    # 软路由参考后缀（「参考文件：…」含文件标题/描述）不进语义查询：曾污染
    # embedding 与 L1 标题匹配（产生数百条无关 hint，如参考样册的型号/章节词）；
    # 参考文件的引导改由 reference_codes 确定性加分/补召承担。
    query_for_semantic = query.split("\n参考文件：")[0] if reference_only else query
    semantic_query = _build_semantic_query(query_for_semantic, _semantic_codes)
    if semantic_query != query:
        logger.info(f"  🧹 语义查询提取(stream): '{query[:40]}...' → '{semantic_query[:40]}...'")
    if reference_only:
        # 参考码不得进入 L1 hint：hint.allowed_standard_codes() 会在
        # _apply_hint_weights 对 L2 候选做标准号硬过滤，参考码会把品牌样册等
        # 非参考文件候选全部剔除（曾致 25→6，上下文只剩 force-include 的参考
        # 标准条款）；用语义查询（已剥参考码）重解析 entities，软路由仅引导
        # embedding，不干预结构化路由。显式 document_codes 硬受限路径不受影响。
        entities = parse_query_cached(semantic_query) if _cfg.CACHE_ENABLED else parse_query(semantic_query)

    # ── 页码检索：当 query 包含页码引用时，直接按页码过滤 ──
    page_ref = _detect_page_query(query)
    if page_ref:
        logger.info(f"  📌 页码检索模式(stream): 页码={page_ref}")
        from retrieval.retriever import _format_merged_context as _fmt_merged
        merged_candidates = _handle_page_query(page_ref, filter_standard, main_store, simple_store if _use_simple else None, kb=kb)
        merged_context = _fmt_merged(merged_candidates)
        context = merged_context if merged_context else None
        _log_llm_call(query, context or "", source="页码检索(stream)", kb=_kb_label)
        return context, None, merged_candidates

    # 使用语义查询进行扩展和检索
    query_variants = _expand_query(semantic_query)

    # ── 检索路由补充召回：尽早并行提交（无路由零开销），统一 rerank 前收集 ──
    from retrieval.ref_recall import recall_ref_candidates, merge_ref_candidates
    _ref_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    _ref_future = _ref_executor.submit(
        recall_ref_candidates, query, semantic_query, query_variants, kb_scope,
        enable_simple_rag=_use_simple, enable_keyword_search=enable_keyword_search,
    )

    # ── 预计算共享 Embedding：单次批量调用，避免 L2/SimpleRAG 重复请求 ──
    from api.llm_client import get_client as _get_llm_client, embed_cached
    _llm = _get_llm_client()
    _variant_embeddings: dict[str, list[float] | None] = {}
    try:
        _batch_vecs = embed_cached(query_variants, embed_model=_embed_model)
        for qv, vec in zip(query_variants, _batch_vecs):
            _variant_embeddings[qv] = vec
    except Exception as e:
        logger.warning(f"  Embedding 预计算失败: {e}，各变体将自行降级调用")
    # semantic_query 的 embedding 共享给 SimpleRAG（两者查询内容相同，避免重复调用）
    _shared_embedding = _variant_embeddings.get(semantic_query)

    # ── 全并行检索：L1 + L2 多变体 + SimpleRAG 同时执行 ──
    from retrieval.layer2 import _force_include_inferred, _apply_hint_weights
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        # 提交 L1 搜索任务（与 L2/SimpleRAG 并行）
        l1_future = executor.submit(search_layer1, kb, entities)
        # 提交 L2 搜索任务（hint=None，L1 完成后再加权）
        # L2 变体以 skip_rerank=True 提交，跳过 per-variant rerank（后续统一 rerank）
        # 传入预计算 embedding 避免重复调用 Embedding API
        l2_futures = {
            executor.submit(
                search_layer2, qv, kb=kb, filter_meta=filter_meta,
                hint=None, vector_store=main_store, skip_rerank=True,
                query_embedding=_variant_embeddings.get(qv),
                embed_model=_embed_model,
                enable_keyword_search=enable_keyword_search,
            ): qv for qv in query_variants
        }
        # 提交 SimpleRAG 搜索任务（共享 semantic_query 的 embedding + skip_rerank）
        # _use_simple=False 时不提交，仅用 L1+L2 多级索引结果
        simple_future = None
        if _use_simple:
            simple_future = executor.submit(
                search_simple_rag, semantic_query,
                filter_standard_code=filter_standard, vector_store=simple_store,
                query_embedding=_shared_embedding, skip_rerank=True,
                embed_model=_embed_model
            )

        # 等待 L1 完成
        hint = l1_future.result()
        if hint.has_exact_hit:
            logger.info(f"  ✓ L1 精确命中（conf={hint.confidence:.2f}，source={hint.source}）")
        else:
            logger.info(f"  ⚠ L1 未精确命中，hint: clauses={hint.inferred_clauses}, tables={hint.inferred_tables}")

        # 收集 L2 结果，并在 L1 完成后应用 hint 加权
        all_candidates: list[list[dict]] = []
        for future in concurrent.futures.as_completed(l2_futures):
            result = future.result()
            if result and result[1]:
                candidates = result[1]
                # 应用 L1 hint 加权
                if hint:
                    candidates = _force_include_inferred(kb, candidates, hint)
                    _apply_hint_weights(candidates, hint)
                    candidates.sort(key=lambda x: x["score"], reverse=True)
                all_candidates.append(candidates)

        # 收集 SimpleRAG 结果（通道关闭时为空）
        simple_candidates = simple_future.result() if simple_future is not None else []

    _, l2_candidates = _merge_layer2_results(query, all_candidates, hint)

    if filter_standard and l2_candidates:
        _allowed_std = (set(filter_standard)
                        if isinstance(filter_standard, (list, tuple, set))
                        else {filter_standard})
        l2_candidates = [
            c for c in l2_candidates
            if c.get("meta", {}).get("standard_code") in _allowed_std
        ]

    # L2 候选后处理：精确匹配加权 + 结构元素降权
    _apply_overlap_boost(l2_candidates, semantic_query)
    # 表格意图加权：查表取属性值类问题时提升 table 候选（含仅被 BM25 低分召回者）
    _apply_table_boost(l2_candidates, semantic_query)
    _apply_structural_penalty(l2_candidates)
    l2_candidates.sort(key=lambda x: x["score"], reverse=True)

    # SimpleRAG 候选后处理
    _apply_overlap_boost(simple_candidates, semantic_query)
    _apply_table_boost(simple_candidates, semantic_query)
    _apply_structural_penalty(simple_candidates)
    simple_candidates.sort(key=lambda x: x["score"], reverse=True)

    merged_candidates = _merge_by_ratio(
        l2_candidates if l2_candidates else [],
        simple_candidates if simple_candidates else [],
        simple_rag_on=bool(_use_simple),
    )

    # ── 检索路由补充召回收集：并入候选池（主库优先去重），后续统一 rerank 自然裁剪 ──
    try:
        _ref_candidates = _ref_future.result(timeout=30)
        if _ref_candidates:
            merged_candidates = merge_ref_candidates(merged_candidates, _ref_candidates)
            logger.info(f"  ✓ 检索路由补充召回并入 {len(_ref_candidates)} 条候选(stream)")
    except Exception as e:
        logger.warning(f"  检索路由补充召回失败，跳过（不影响主库问答）: {e}")
    finally:
        _ref_executor.shutdown(wait=False)

    # ── 目录块二次检索：fast_mode 跳过；enable_secondary_recall 三态控制（None→跟随配置）──
    if not fast_mode:
        merged_candidates = _handle_toc_secondary_search(
            semantic_query, merged_candidates, filter_standard, main_store,
            kb=kb, embed_model=_embed_model,
            enabled_override=enable_secondary_recall,
        )

    # ── 跨源统一重排：fast_mode / rerank 跳过生效值 为 True 时跳过 ──
    # 生效值口径（retrieval.feature_flags.resolve_skip_rerank）：显式传参优先；
    # None=跟随全局（LLM_EARLY_START 早启动 或 系统设置「Rerank 重排」开关关闭）
    from retrieval.feature_flags import resolve_skip_rerank
    _skip_rerank_eff = resolve_skip_rerank(skip_rerank)
    if not fast_mode and not _skip_rerank_eff:
        if UNIFIED_RERANK_AFTER_MERGE and merged_candidates:
            merged_candidates = _unified_rerank(semantic_query, merged_candidates)
            if merged_candidates:
                logger.info(f"  🔄 跨源统一重排完成(stream): {len(merged_candidates)} 条候选")
    else:
        reason = "fast_mode" if fast_mode else "skip_rerank"
        logger.info(f"  ⚡ {reason}: 跳过统一 rerank（{len(merged_candidates)} 条候选直接构建 context）")

    # ── 表格意图定向召回（关键修复）：带标准号时候选池极窄、尺寸表向量/BM25 难召回，
    #    直接按「请求属性词 ↔ 表格列名/标题」从 kb.table_index 补召相关表格并入池，
    #    再经随后的 _apply_table_boost 保底加分 + 表格保底槽，确保表格块进入最终上下文 ──
    _intent_tables = _recall_intent_tables(kb, filter_standard, semantic_query, entities)
    if _intent_tables:
        merged_candidates = _inject_intent_tables(merged_candidates, _intent_tables)

    # ── 表格意图加权（rerank 后 / fast_mode 跳过 rerank 时也生效）：rerank 会用模型分
    #    覆盖原分且偏好散文，此处对 table 候选重新加分+保底并置 table_intent_boost 标记，
    #    供 _select_context_candidates 的表格保底槽无条件保留，避免「库里有表、上下文无表」──
    if _apply_table_boost(merged_candidates, semantic_query):
        merged_candidates.sort(key=lambda x: x.get("score", 0), reverse=True)

    # ── Wiki 软路由确定性引导：参考码加分＋缺失参考文件内存补召（路由展示=上下文组成）──
    if defer_reference_guidance:
        # 并行预取模式：引导＋选择延后到路由结果就绪后由调用方同序补做，
        # 此处返回引导前候选池（与下方引导/选择前的 merged_candidates 完全一致）
        return None, hint, merged_candidates, semantic_query
    if reference_codes:
        merged_candidates = apply_reference_guidance(merged_candidates, reference_codes, kb, semantic_query)

    # 动态上下文选择：阈值过滤 + 上限控制
    # 在构建 context 之前过滤，确保 context 和 evidence 使用同一份候选
    merged_candidates = _select_context_candidates(merged_candidates, file_quota_codes=file_quota_codes)

    context_parts = []
    hint_context = _format_hint_context(hint)
    if hint_context:
        context_parts.append(hint_context)
    merged_context = _format_merged_context(merged_candidates)
    if merged_context:
        context_parts.append(merged_context)
    context = "\n\n---\n\n".join(context_parts) if context_parts else None

    _log_llm_call(query, context or "", source="多级索引+SimpleRAG协作(stream)", kb=_kb_label)

    return context, hint, merged_candidates


def _get_or_create_conversation(
    db: Session, user: User, conversation_id: str | None, first_query: str
) -> Conversation:
    if conversation_id:
        conv = db.get(Conversation, conversation_id)
        if not conv or conv.user_id != user.id:
            raise HTTPException(status_code=403, detail="无权访问此对话")
        return conv

    title = first_query[:30] + ("..." if len(first_query) > 30 else "")
    conv = Conversation(user_id=user.id, title=title)
    db.add(conv)
    db.flush()
    return conv


def _save_assistant_message(
    db: Session,
    conv: Conversation,
    user: User,
    query: str,
    answer: str,
    context: str,
    layer: str,
    confidence: float,
    hit: bool,
    evidence: dict,
    latency_ms: int,
    assistant_msg_id: str | None = None,
    model_name: str | None = None,
    source: str = "多级索引+SimpleRAG协作(stream)",
) -> Message:
    now = datetime.now(timezone.utc)
    msg_id = assistant_msg_id or str(uuid.uuid4())
    msg = Message(
        id=msg_id,
        conversation_id=conv.id,
        role="assistant",
        content=answer,
        layer=layer,
        confidence=confidence,
        hit=hit,
        evidence_json=json.dumps(evidence, ensure_ascii=False),
    )
    db.add(msg)

    trace = LlmTrace(
        message_id=msg_id,
        user_id=user.id,
        query=query,
        context=_truncate_context(context),
        source=source,
        model=model_name or _model_display(_cfg.LLM_MODEL),
        latency_ms=latency_ms,
    )
    db.add(trace)

    conv.updated_at = now
    db.commit()
    db.refresh(msg)
    return msg


@router.post("/query", response_model=QueryResponse, response_model_exclude_none=True)
def api_query(
    req: QueryWithConversation,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # ── 多模态前置改写：有图时先调视觉模型把图片＋文字整合为检索问题 ──
    # 检索/Wiki 路由/生成均使用改写后的问题；用户消息落库仍保留原始文本
    _cfg.get_active_profile()
    original_query = req.query
    user_images = normalize_user_images(req.images)
    if user_images:
        _img_q = derive_image_query(req.query, user_images, model=_cfg.resolve_model_id(req.llm_model))
        if _img_q and _img_q != req.query:
            req.query = _img_q
            logger.info(f"[image_query] 图片理解生成检索问题: {_img_q[:80]}")

    # Wiki 插拔式：命中时仅把 Wiki 受限检索作为检索阶段插件接入，
    # 证据/图片/used_sources/落库/响应编排与正常链路完全共享（无并行问答链路）
    if wiki_requested(req):
        from app import wiki_api
        wiki = wiki_api.start(req)
    else:
        wiki = None

    from retrieval.retriever import retrieve

    # 同步 Admin 端配置变更
    _cfg.get_active_profile()

    # 知识库作用域（对外接口口径：空 kb_id → 系统默认知识库；Wiki 插件按路由作用域）
    from app.kb_registry import resolve_api_scope
    kb_scope = wiki.scope if wiki is not None else resolve_api_scope(req.kb_id)

    # ── LLM 模型解析（与在线流式 api_query_stream 完全一致）─────────────────
    # llm_model 兼容传入接入点 ID 或友好模型名（与返参 model 字段一致），
    # resolve_model_id 统一解析为接入点 ID；空值回退到 profile 默认 LLM_MODEL。
    # 透传给 retrieve 用于 L3 合成/agentic 改写，避免同步接口退化到旧单例默认模型。
    resolved_model = _cfg.resolve_model_id(req.llm_model)
    actual_model = resolved_model or _cfg.LLM_MODEL
    model_display_name = MODEL_NAMES.get(actual_model, actual_model)
    logger.info(f"Query(sync): {req.query[:60]} | kb={kb_scope.id}({getattr(kb_scope, 'name', '') or kb_scope.id}) | model={model_display_name} | explicit={bool(resolved_model)}")

    t0 = time.time()
    conv = _get_or_create_conversation(db, user, req.conversation_id, req.query)

    user_msg = _make_user_message(conv.id, original_query, user_images)
    db.add(user_msg)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()

    try:
        if wiki is not None:
            # Wiki 检索插件：产出与 retrieve 同形的 RetrievalResult（回答保持原始 query）
            result = wiki_api.retrieve_result(req, wiki, actual_model)
        else:
            result = retrieve(
                req.query,
                vector_store_backend=req.vector_store_backend,
                kb_scope=kb_scope,
                skip_rerank=req.skip_rerank,
                enable_simple_rag=req.enable_simple_rag,
                enable_keyword_search=req.enable_keyword_search,
                enable_secondary_recall=req.enable_secondary_recall,
                llm_model=resolved_model,
                images=user_images,
            )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"知识库未加载：{e}")
    except Exception as e:
        logger.error(f"检索失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"检索失败：{e}")

    latency_ms = int((time.time() - t0) * 1000)

    # ── 落库溯源与流式接口对齐：完整检索上下文 + 精简展示 evidence ──
    # 网页端问答记录展示需要：trace.context（检索上下文）+ 简短的 evidence；
    # API 响应仍返回完整 result.evidence（供程序消费/测试程序输出完整溯源）。
    #
    # 非流式接口不再保留旧版「同步阻塞渲染图片」兼容路径（include_page_images /
    # candidates_with_images / _build_evidence_from_sources 的 _attach_page_images_with_status）：
    # evidence 只做轻量元数据构建，页面图片直链统一由 used_sources 承载，且其
    # oss_url 上传链路与检索上下文接口 /api/kb/context 完全一致（allow_lazy=None，
    # 数据源=oss_render 时缺图页并行渲染上传，按 kb_scope.suffix 定位源文件）。
    if result.layer == "fallback":
        db_evidence = dict(result.evidence) if result.evidence else {}
        db_evidence.setdefault("kb_id", kb_scope.id)
        db_evidence.setdefault("kb_name", kb_scope.name)
        trace_source = "fallback"
    else:
        db_evidence = _build_evidence_from_hint(
            result.hint, result.candidates, include_page_images=False,
            kb_id=kb_scope.id, kb_name=kb_scope.name,
        )
        # 气泡底部 References：来源摘要（编号与回答内联〔来源N〕一致）
        db_evidence["sources"] = _build_sources_summary(
            result.answer_text, result.candidates, kb_id=kb_scope.id, kb_name=kb_scope.name,
        )
        db_evidence["kb_source"] = "多级索引+SimpleRAG协作"
        trace_source = result.evidence.get("kb_source") or "多级索引+SimpleRAG协作"

    # Wiki 插件：路由/来源标识/耗时注入落库证据（与流式 evidence 口径一致）
    if wiki is not None:
        db_evidence["routing"] = wiki.route.routing
        db_evidence["kb_source"] = result.evidence.get("kb_source") or db_evidence.get("kb_source")
        db_evidence["timing"] = {**result.evidence.get("timing", {}), "total_ms": latency_ms}
        trace_source = db_evidence["kb_source"]

    # ── 最后一步：标准全名替换（标准编号 → 编号《完整标准名》）──
    # 回答中提及的标准编号按封面页提取的标准全名映射替换（无映射时不改动）
    final_answer = result.answer_text
    try:
        from knowledge_base.std_name_service import replace_std_codes
        final_answer, _std_map = replace_std_codes(final_answer)
        if final_answer != result.answer_text:
            logger.info("[std_name] 已替换回答中的标准编号为完整标准名")
    except Exception as e:
        logger.warning(f"[std_name] 标准名替换失败（保留原文）: {e}")

    # ── 真正用于回答的检索上下文（回答中写明的来源）+ 对应 OSS 图片直链 ──
    # oss_url 上传链路与 /api/kb/context 一致：allow_lazy=None 由数据源推导，
    # oss_render 时缺图页并行渲染上传后返回直链；kb_suffix 保证在请求指定库解析源文件。
    try:
        used_sources = _build_used_sources(
            result.answer_text, result.candidates, enable_oss_url=req.enable_oss_url,
            kb_suffix=kb_scope.suffix, kb_id=kb_scope.id, kb_name=kb_scope.name,
            kb_category=getattr(kb_scope, "category", ""),
        )
    except Exception as e:
        logger.warning(f"used_sources 构建失败（降级为空列表）: {e}")
        used_sources = []
    # 一并写入落库 evidence，供问答记录回放展示引用上下文
    db_evidence["used_sources"] = used_sources
    # 多模态：记录图片理解得到的检索问题（溯源展示用）
    if user_images and req.query != original_query:
        db_evidence["image_query"] = req.query

    _save_assistant_message(
        db, conv, user, req.query, final_answer,
        context=result.context or "", layer=result.layer, confidence=result.confidence,
        hit=result.hit, evidence=db_evidence, latency_ms=latency_ms,
        source=trace_source, model_name=model_display_name,
    )

    # API 响应：evidence 仅返回轻量溯源元数据（页面图片直链见 used_sources[].oss_url）
    # 顶层补充本次问答的来源知识库标识（kb_id/kb_name），供调用方溯源定位知识库
    response_evidence = dict(result.evidence) if result.evidence else {}
    response_evidence.setdefault("kb_id", kb_scope.id)
    response_evidence.setdefault("kb_name", kb_scope.name)
    # 本次问答实际使用的 LLM 模型（与在线端溯源信息口径一致；强制覆盖保证兜底路径也有值）
    response_evidence["llm_model"] = actual_model
    response_evidence["model"] = model_display_name
    if user_images and req.query != original_query:
        response_evidence["image_query"] = req.query
    if wiki is not None:
        response_evidence["timing"] = db_evidence["timing"]

    return QueryResponse(
        answer=final_answer,
        layer=result.layer,
        confidence=result.confidence,
        hit=result.hit,
        conversation_id=conv.id,
        model=model_display_name,
        evidence=response_evidence,
        used_sources=used_sources,
        routing=wiki.route.routing if wiki is not None else None,
        timing=db_evidence.get("timing") if wiki is not None else None,
    )


@router.post("/query/stream")
def api_query_stream(
    req: QueryWithConversation,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # ── 多模态前置改写：有图时先调视觉模型把图片＋文字整合为检索问题 ──
    # 检索/Wiki 路由/生成均使用改写后的问题；用户消息落库仍保留原始文本
    _cfg.get_active_profile()
    original_query = req.query
    user_images = normalize_user_images(req.images)
    if user_images:
        _img_q = derive_image_query(req.query, user_images, model=_cfg.resolve_model_id(req.llm_model))
        if _img_q and _img_q != req.query:
            req.query = _img_q
            logger.info(f"[image_query] 图片理解生成检索问题: {_img_q[:80]}")

    # Wiki 插拔式：命中时 Wiki 受限检索作为检索阶段事件源插件接入，
    # SSE/证据（含溯源图片）/耗时/落库编排与正常链路完全共享（无并行问答链路）
    if wiki_requested(req):
        from app import wiki_api
        wiki = wiki_api.start(req, fast_mode=True)
    else:
        wiki = None

    conv = _get_or_create_conversation(db, user, req.conversation_id, req.query)

    # 用户上传图片（多模态问答）：随用户消息落库（原始文本），user_content 供各生成分支复用
    user_msg = _make_user_message(conv.id, original_query, user_images)
    db.add(user_msg)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()

    conv_id = conv.id
    query_text = req.query
    user_content = build_user_content(query_text, user_images)
    user_id = user.id
    assistant_msg_id = str(uuid.uuid4())
    # 知识库作用域（对外接口口径：空 kb_id → 系统默认知识库；Wiki 插件按路由作用域）；
    # 全链路按请求显式传递，不碰全局状态
    from app.kb_registry import resolve_api_scope
    kb_scope = wiki.scope if wiki is not None else resolve_api_scope(req.kb_id)

    def event_stream():
        t0 = time.time()
        answer_parts: list[str] = []
        include_imgs = req.include_page_images  # 请求级图片控制
        # 取消标志：前端「停止回答」置位后，LLM 循环检查并尽快中止，避免僵尸线程
        cancel_evt = _register_stream_cancel(assistant_msg_id)
        cancelled = False
        # 落库命中层（Wiki 澄清/兜底分支会覆写；正常链路恒为 L3）
        stream_layer = "L3"

        # 章节层级智能二次召回开关（测试功能，KV 持久化）：开启时抑制 LLM 早启动，
        # 先做一轮工具决策再流式生成，代价是多一次非流式 LLM 调用。
        try:
            from retrieval.feature_flags import get_flag
            agentic_on = get_flag("hierarchy_search", default=True)
        except Exception:
            agentic_on = False

        # ── 点赞问答复用检查：同题已有被点赞的回答时，跳过检索直接复用其检索结果 ──
        # 带图问答不复用：回答依赖本轮上传图片，纯文本缓存无法覆盖
        liked_snap: dict | None = None
        if _cfg.LIKED_QA_REUSE and wiki is None and not user_images:
            try:
                from infra.qa_cache import get_liked_snapshot
                liked_snap = get_liked_snapshot(query_text)
                if liked_snap:
                    logger.info(f"  ♻️ 命中点赞问答缓存，跳过检索：{query_text[:40]}")
            except Exception as e:
                logger.warning(f"点赞问答缓存读取失败（走正常检索）: {e}")
                liked_snap = None

        # 立即发送 searching 事件，让用户看到即时反馈
        yield _sse({"type": "searching"})
        # 多模态：前置改写产出的检索问题即时提示（用户可见图片理解结果）
        if user_images and query_text != original_query:
            yield _sse({"type": "agentic_step", "message": f"🖼️ 已结合图片内容生成检索问题：{query_text}"})
        if wiki is not None:
            # Wiki 路由结果即时下发（前端检索面板展示应用状态/选中文件/降级原因）
            yield _sse({"type": "routing", "routing": wiki.route.routing})
        if liked_snap:
            yield _sse({"type": "agentic_step", "message": "♻️ 命中点赞问答缓存：复用上次已点赞确认的检索结果，本轮跳过检索"})
        else:
            yield _sse({"type": "agentic_step", "message": "🔍 第一轮检索：向量+关键词混合召回…"})

        import time as _time
        _t0 = _time.time()

        try:
            # ── 阶段化流式检索：LLM 早启动 + Rerank 后置 ──
            from retrieval.stream_pipeline import build_context_stream
            from retrieval.retriever import _log_llm_call

            # 同步 Admin 端配置变更（从 Redis 拉取最新 profile/参数覆盖）
            # 确保管理后台修改的 LLM 模型等配置在所有 Worker 上即时生效
            _cfg.get_active_profile()

            context: str | None = None
            hint = None
            merged_candidates: list[dict] = []
            final_candidates: list[dict] = []  # Rerank 后的最终候选
            llm_started = False
            llm = get_client()
            resolved_model = _cfg.resolve_model_id(req.llm_model)
            actual_model = resolved_model or _cfg.LLM_MODEL
            model_display_name = MODEL_NAMES.get(actual_model, actual_model)
            logger.info(f"Query(stream): {query_text[:60]} | kb={kb_scope.id}({getattr(kb_scope, 'name', '') or kb_scope.id}) | model={model_display_name} | explicit={bool(resolved_model)}")
            # 本轮回答生成的 token 用量采集（仅回答生成，不含检索阶段 LLM 调用）
            gen_usage: dict = {}
            # 响应时间三段埋点（均以 _t0 为起点，与 GraphRAG 口径一致）：
            #   retrieve_ms=检索完成（生成开始前）、first_token_ms=首个 token、total_ms=结束
            _retrieve_ms: int | None = None
            _first_token_ms: int | None = None

            # 用 early_context 在 Rerank 完成前就启动 LLM 流式
            early_context: str | None = None

            # LLM 实际使用的编号体系（溯源一致性关键）：
            # 回答中的「来源编号：N」基于 LLM 启动时的候选列表生成，
            # 落库 trace.context 与证据映射必须用同一份列表，
            # 否则 rerank 重排/过滤后会出现编号错位或引用不存在的切块。
            llm_context: str | None = None      # LLM 实际看到的 context
            llm_candidates: list[dict] = []     # LLM 看到的 [来源N] 候选列表

            # ── 点赞问答复用：命中时跳过检索管线，直接用缓存上下文启动 LLM ──
            cached_evidence: dict = (liked_snap or {}).get("evidence") or {}
            liked_hit = bool(liked_snap and liked_snap.get("context"))
            if liked_hit:
                context = liked_snap["context"]
                llm_context = context
                llm_started = True
                yield _sse({
                    "type": "metadata",
                    "layer": liked_snap.get("layer") or "L3",
                    "confidence": liked_snap.get("confidence", 0.95),
                    "merged_count": liked_snap.get("merged_count", 0),
                    "evidence": cached_evidence,
                    "message_id": assistant_msg_id,
                })
                yield _sse({"type": "agentic_step", "message": "🤖 模型开始生成回答（复用已点赞检索结果）…"})
                messages = [
                    {"role": "system", "content": get_active_system_prompt()},
                    {"role": "system", "content": CTX_ANSWER_INSTRUCTION + "\n\n" + context},
                    {"role": "user", "content": user_content},
                ]
                try:
                    for chunk in llm.chat_stream(messages, model=actual_model):
                        if cancel_evt.is_set():
                            cancelled = True
                            break
                        answer_parts.append(chunk)
                        yield _sse({"type": "token", "content": chunk})
                except Exception as e:
                    logger.error(f"流式生成失败(点赞复用): {type(e).__name__}: {e}")
                    yield _sse({"type": "token", "content": f"\n\n[生成中断: 模型服务暂时不可用，请稍后重试]"})

            def _retrieval_events():
                """点赞复用命中时不产生检索事件（跳过检索）；Wiki 命中时走插件事件源；否则正常流式检索管线。"""
                if liked_hit:
                    return
                if wiki is not None:
                    yield from wiki_api.retrieval_events(req, wiki)
                    return
                yield from build_context_stream(
                    query_text, vector_store_backend=req.vector_store_backend,
                    kb_scope=kb_scope,
                    skip_rerank=req.skip_rerank,
                    enable_simple_rag=req.enable_simple_rag,
                    enable_keyword_search=req.enable_keyword_search,
                    enable_secondary_recall=req.enable_secondary_recall,
                )

            for event_type, payload in _retrieval_events():
                if cancelled:
                    break
                if event_type == "l1_done":
                    hint = payload.get("hint")
                    # L1-5：精确命中且有行数据/条款文本时，短路启动 LLM 流式
                    if hint and hint.has_exact_hit and (hint.exact_row_data or hint.exact_clause_text):
                        from retrieval.retriever import _format_hint_context
                        early_context = _format_hint_context(hint)
                        if early_context:
                            context = early_context
                            llm_started = True
                            # L1 短路：LLM 看到的是 hint 精确结果（无 [来源N] 编号）
                            llm_context = early_context
                            llm_candidates = []
                            yield _sse({
                                "type": "metadata",
                                "layer": "L1",
                                "confidence": getattr(hint, "confidence", 0.95),
                                "merged_count": 0,
                                "evidence": _build_evidence_from_hint(hint, [], include_page_images=include_imgs, kb_id=kb_scope.id, kb_name=kb_scope.name),
                                "message_id": assistant_msg_id,
                            })
                            # 启动 LLM 流式
                            messages = [
                                {"role": "system", "content": get_active_system_prompt()},
                                {"role": "system", "content": CTX_ANSWER_INSTRUCTION + "\n\n" + early_context},
                                {"role": "user", "content": user_content},
                            ]
                            try:
                                if _retrieve_ms is None:
                                    _retrieve_ms = int((_time.time() - _t0) * 1000)
                                for chunk in llm.chat_stream(messages, model=actual_model, usage_out=gen_usage):
                                    if cancel_evt.is_set():
                                        cancelled = True
                                        break
                                    if _first_token_ms is None:
                                        _first_token_ms = int((_time.time() - _t0) * 1000)
                                    answer_parts.append(chunk)
                                    yield _sse({"type": "token", "content": chunk})
                            except Exception as e:
                                logger.error(f"流式生成失败: {type(e).__name__}: {e}")
                                yield _sse({"type": "token", "content": f"\n\n[生成中断: 模型服务暂时不可用，请稍后重试]"})
                    elif hint and hint.has_exact_hit:
                        # L1 精确命中但无行数据/条款文本，仅推送 metadata
                        yield _sse({
                            "type": "metadata",
                            "layer": "L1",
                            "confidence": getattr(hint, "confidence", 0.95),
                            "merged_count": 0,
                            "evidence": _build_evidence_from_hint(hint, [], include_page_images=include_imgs, kb_id=kb_scope.id, kb_name=kb_scope.name),
                            "message_id": assistant_msg_id,
                        })

                elif event_type == "l2_candidates":
                    merged_candidates = payload.get("candidates", [])
                    hint = payload.get("hint", hint)
                    # ── LLM 早启动：用粗排候选拼 context，立即开始流式 ──
                    # agentic_on 时不早启动，等 final 阶段做完二次召回决策再生成
                    if _cfg.LLM_EARLY_START and merged_candidates and not llm_started and not agentic_on:
                        from retrieval.retriever import _format_hint_context, _format_merged_context, _select_context_candidates
                        # 动态选择：阈值过滤 + 上限控制
                        merged_candidates = _select_context_candidates(merged_candidates)
                        ctx_parts = []
                        hint_ctx = _format_hint_context(hint)
                        if hint_ctx:
                            ctx_parts.append(hint_ctx)
                        merged_ctx = _format_merged_context(merged_candidates)
                        if merged_ctx:
                            ctx_parts.append(merged_ctx)
                        early_context = "\n\n---\n\n".join(ctx_parts) if ctx_parts else None

                        if early_context:
                            context = early_context
                            llm_started = True
                            # 记录 LLM 实际使用的编号体系（粗排过滤后列表）
                            llm_context = early_context
                            llm_candidates = list(merged_candidates)
                            # 推送 metadata（粗排候选数）
                            yield _sse({
                                "type": "metadata",
                                "layer": "L3",
                                "confidence": 0.80,
                                "merged_count": len(merged_candidates),
                                "evidence": _build_evidence_from_hint(hint, merged_candidates, include_page_images=include_imgs, kb_id=kb_scope.id, kb_name=kb_scope.name),
                                "message_id": assistant_msg_id,
                            })
                            # 启动 LLM 流式
                            messages = [
                                {"role": "system", "content": get_active_system_prompt()},
                                {"role": "system", "content": CTX_ANSWER_INSTRUCTION + "\n\n" + early_context},
                                {"role": "user", "content": user_content},
                            ]
                            try:
                                if _retrieve_ms is None:
                                    _retrieve_ms = int((_time.time() - _t0) * 1000)
                                for chunk in llm.chat_stream(messages, model=actual_model, usage_out=gen_usage):
                                    if cancel_evt.is_set():
                                        cancelled = True
                                        break
                                    if _first_token_ms is None:
                                        _first_token_ms = int((_time.time() - _t0) * 1000)
                                    answer_parts.append(chunk)
                                    yield _sse({"type": "token", "content": chunk})
                            except Exception as e:
                                logger.error(f"流式生成失败: {type(e).__name__}: {e}")
                                yield _sse({"type": "token", "content": f"\n\n[生成中断: 模型服务暂时不可用，请稍后重试]"})

                elif event_type == "rerank_done":
                    final_candidates = payload.get("candidates", [])
                    # 若 LLM 已早启动，这里仅推送 evidence_update（Rerank 后置）
                    # 若 LLM 未启动（早启动关闭或无候选），则用最终候选启动 LLM
                    # agentic_on 时同样不在此启动：延迟到 final 分支做完二次召回决策再生成
                    if not llm_started and final_candidates and not agentic_on:
                        from retrieval.retriever import _format_hint_context, _format_merged_context, _select_context_candidates
                        # 动态选择：阈值过滤 + 上限控制
                        final_candidates = _select_context_candidates(final_candidates)
                        ctx_parts = []
                        hint_ctx = _format_hint_context(hint)
                        if hint_ctx:
                            ctx_parts.append(hint_ctx)
                        merged_ctx = _format_merged_context(final_candidates)
                        if merged_ctx:
                            ctx_parts.append(merged_ctx)
                        context = "\n\n---\n\n".join(ctx_parts) if ctx_parts else None

                        if context:
                            llm_started = True
                            # 记录 LLM 实际使用的编号体系（rerank 后过滤列表）
                            llm_context = context
                            llm_candidates = list(final_candidates)
                            yield _sse({
                                "type": "metadata",
                                "layer": "L3",
                                "confidence": 0.80,
                                "merged_count": len(final_candidates),
                                "evidence": _build_evidence_from_hint(hint, final_candidates, include_page_images=include_imgs, kb_id=kb_scope.id, kb_name=kb_scope.name),
                                "message_id": assistant_msg_id,
                            })
                            messages = [
                                {"role": "system", "content": get_active_system_prompt()},
                                {"role": "system", "content": CTX_ANSWER_INSTRUCTION + "\n\n" + context},
                                {"role": "user", "content": user_content},
                            ]
                            try:
                                if _retrieve_ms is None:
                                    _retrieve_ms = int((_time.time() - _t0) * 1000)
                                for chunk in llm.chat_stream(messages, model=actual_model, usage_out=gen_usage):
                                    if cancel_evt.is_set():
                                        cancelled = True
                                        break
                                    if _first_token_ms is None:
                                        _first_token_ms = int((_time.time() - _t0) * 1000)
                                    answer_parts.append(chunk)
                                    yield _sse({"type": "token", "content": chunk})
                            except Exception as e:
                                logger.error(f"流式生成失败: {type(e).__name__}: {e}")
                                yield _sse({"type": "token", "content": f"\n\n[生成中断: 模型服务暂时不可用，请稍后重试]"})

                elif event_type == "final":
                    # 溯源一致性 + 展示完整性：
                    # - 早启动（llm_candidates 非空）：保留 LLM 实际使用的 context，
                    #   不用 rerank 后列表覆盖——回答中的来源编号基于该列表生成；
                    # - L1 短路（llm_started 但 llm_candidates 为空）：LLM 只看到
                    #   hint 精确结果（无编号），回答不会引用编号，此时用 rerank 后
                    #   的完整 context 覆盖——检索上下文必须真实完整（≥CONTEXT_MIN_CHUNKS 条），
                    #   不允许因为 L1 短路而只展示 hint 导致检索上下文为空；
                    # - 未启动：正常接收 final context（含降级/页码检索路径）
                    if not llm_started or not llm_candidates:
                        context = payload.get("context") or context
                    hint = payload.get("hint", hint)
                    final_candidates = payload.get("candidates", final_candidates)
                    _t_retrieve = _time.time() - _t0
                    yield _sse({"type": "agentic_step", "message": f"✅ 第一轮检索完成，耗时 {_t_retrieve:.1f}s，召回 {len(final_candidates)} 条候选"})
                    # 降级路径（_legacy_build_context_stream）只发 final，此时启动 LLM
                    if not llm_started:
                        # ── 章节层级智能二次召回（KV 开关控制）：先于兜底执行 ──
                        # 无论首轮上下文是否为空都尝试二次召回：空上下文/弱召回时
                        # maybe_agentic_recall 会触发全局二次召回补救，避免直接落入兜底模板。
                        # Wiki 插件链路同样接入（wiki_api.secondary_recall）：直接使用
                        # 模型生成的原始子query，补充证据经 Wiki 源校验，两轮上下文
                        # 整合（至多 30 条）传给模型；歧义路由走澄清问句不做扩召。
                        if agentic_on and (wiki is None or (not wiki.route.ambiguous and wiki.route.codes != ())):
                            try:
                                from retrieval.agentic_recall import maybe_agentic_recall
                                step_events: list = []
                                def _collect_step(msg):
                                    step_events.append(msg)
                                if wiki is not None:
                                    aug_context, aug_candidates, trace = wiki_api.secondary_recall(
                                        req, wiki, context, final_candidates, actual_model,
                                        on_step=_collect_step,
                                    )
                                else:
                                    aug_context, aug_candidates, trace = maybe_agentic_recall(
                                        query_text, context, final_candidates, hint, actual_model,
                                        on_step=_collect_step,
                                        kb_suffix=kb_scope.suffix, embed_model=kb_scope.embed_model,
                                        enable_simple_rag=req.enable_simple_rag,
                                    )
                                if not step_events:
                                    step_events.append("✅ 上下文充分，直接作答")
                                for s in step_events:
                                    yield _sse({"type": "agentic_step", "message": s})
                                if trace:
                                    context = aug_context
                                    final_candidates = aug_candidates
                                    llm_context = context
                                    llm_candidates = list(final_candidates)
                                    yield _sse({"type": "agentic_recall", **trace})
                            except Exception as e:
                                logger.warning(f"agentic 二次召回失败，使用原上下文: {e}")

                        if not context and not user_images:
                            # 二次召回后仍无上下文且无用户图片 → 返回兜底模板，避免回答丢失
                            # Wiki 插件：歧义路由返回澄清问句（layer=clarification），其余同兜底
                            fixed = wiki_api.static_answer(wiki.route, context) if wiki is not None else None
                            fb_layer = "clarification" if wiki is not None and wiki.route.ambiguous else "fallback"
                            stream_layer = fb_layer
                            logger.info("  检索无结果，返回兜底模板")
                            yield _sse({
                                "type": "metadata",
                                "layer": fb_layer,
                                "confidence": 0.0,
                                "merged_count": 0,
                                "evidence": {"note": "未检索到相关内容"},
                                "message_id": assistant_msg_id,
                            })
                            fallback_text = fixed or FALLBACK_RESPONSE
                            answer_parts.append(fallback_text)
                            yield _sse({"type": "token", "content": fallback_text})
                        else:
                            yield _sse({
                                "type": "metadata",
                                "layer": "L3",
                                "confidence": 0.80,
                                "merged_count": len(final_candidates),
                                "evidence": _build_evidence_from_hint(hint, final_candidates, include_page_images=include_imgs, kb_id=kb_scope.id, kb_name=kb_scope.name),
                                "message_id": assistant_msg_id,
                            })
                            _t_llm = _time.time()
                            yield _sse({"type": "agentic_step", "message": "🤖 模型开始生成回答…"})
                            # 有图无检索结果：仍带图调 LLM 生成（不落兜底模板）
                            _ctx_text = context or "（本轮无检索结果，请基于用户上传的图片与问题作答）"
                            # Wiki 插件：回答保持原始 query＋Wiki 约束（简洁清晰/证据不足不补值）
                            messages = (wiki_api.answer_messages(query_text, _ctx_text, images=user_images) if wiki is not None else [
                                {"role": "system", "content": get_active_system_prompt()},
                                {"role": "system", "content": CTX_ANSWER_INSTRUCTION + "\n\n" + _ctx_text},
                                {"role": "user", "content": user_content},
                            ])
                            try:
                                if _retrieve_ms is None:
                                    _retrieve_ms = int((_time.time() - _t0) * 1000)
                                for chunk in llm.chat_stream(messages, model=actual_model, usage_out=gen_usage):
                                    if cancel_evt.is_set():
                                        cancelled = True
                                        break
                                    if _first_token_ms is None:
                                        _first_token_ms = int((_time.time() - _t0) * 1000)
                                    answer_parts.append(chunk)
                                    yield _sse({"type": "token", "content": chunk})
                            except Exception as e:
                                logger.error(f"流式生成失败: {type(e).__name__}: {e}")
                                yield _sse({"type": "token", "content": f"\n\n[生成中断: 模型服务暂时不可用，请稍后重试]"})

                elif event_type == "wiki_error":
                    # Wiki 检索契约错误（作用域/源变更/不可用）：直接终止，不兜底、不发 done
                    raise HTTPException(status_code=503, detail=payload.get("message") or "wiki_retrieval_unavailable")

                elif event_type == "error":
                    # 检索异常：未启动 LLM 时返回兜底模板；
                    # 已启动（早启动）则保留已生成的部分回答与检索上下文，
                    # break 走统一落库——即便回答不完整，溯源上下文也必须展示
                    logger.info(f"  检索异常: {payload.get('message')}")
                    if not llm_started and not answer_parts and not user_images:
                        yield _sse({
                            "type": "metadata",
                            "layer": "fallback",
                            "confidence": 0.0,
                            "merged_count": 0,
                            "evidence": {"note": "检索异常"},
                            "message_id": assistant_msg_id,
                        })
                        fallback_text = FALLBACK_RESPONSE
                        answer_parts.append(fallback_text)
                        yield _sse({"type": "token", "content": fallback_text})
                    break

            # ── 用户主动停止：同步落库已生成的部分回答后立即结束流 ──
            # 前端已中止 SSE 连接，此处不再 yield（避免向断开连接写入触发异常），
            # 直接同步保存部分回答，保证刷新后历史可见「已停止生成」的内容。
            if cancelled:
                answer = "".join(answer_parts)
                latency_ms = int((time.time() - t0) * 1000)
                logger.info(f"  ⏹️ 用户停止生成，同步落库部分回答（{len(answer)} 字）")
                if answer:
                    try:
                        bg_db = SessionLocal()
                        conv_obj = bg_db.get(Conversation, conv_id)
                        user_obj = bg_db.get(User, user_id)
                        if conv_obj and user_obj:
                            _save_assistant_message(
                                bg_db, conv_obj, user_obj, query_text,
                                answer + "\n\n_（已停止生成）_", context or "",
                                layer="L3", confidence=0.0, hit=True, evidence={},
                                latency_ms=latency_ms, assistant_msg_id=assistant_msg_id,
                                model_name=model_display_name,
                            )
                        bg_db.close()
                    except Exception as e:
                        logger.warning(f"停止生成落库失败: {e}")
                # 取消注册表统一由 finally 清理（避免重复 unregister）
                return

            if not llm_started and not answer_parts:
                # 所有阶段结束仍未启动 LLM 且无任何回答内容
                # （answer_parts 非空说明 final/error 分支已生成兜底或部分回答，避免重复）
                if user_images:
                    # 检索无结果但用户上传了图片：带图直接调 LLM 生成，不落兜底模板
                    logger.info("  未检索到相关内容，基于用户上传图片直接生成")
                    yield _sse({
                        "type": "metadata",
                        "layer": "L3",
                        "confidence": 0.50,
                        "merged_count": 0,
                        "evidence": {"note": "未检索到相关内容，基于用户上传图片回答"},
                        "message_id": assistant_msg_id,
                    })
                    yield _sse({"type": "agentic_step", "message": "🖼️ 未检索到相关内容，基于上传图片直接回答…"})
                    messages = [
                        {"role": "system", "content": get_active_system_prompt()},
                        {"role": "user", "content": user_content},
                    ]
                    try:
                        if _retrieve_ms is None:
                            _retrieve_ms = int((_time.time() - _t0) * 1000)
                        for chunk in llm.chat_stream(messages, model=actual_model, usage_out=gen_usage):
                            if cancel_evt.is_set():
                                cancelled = True
                                break
                            if _first_token_ms is None:
                                _first_token_ms = int((_time.time() - _t0) * 1000)
                            answer_parts.append(chunk)
                            yield _sse({"type": "token", "content": chunk})
                    except Exception as e:
                        logger.error(f"流式生成失败(图片直答): {type(e).__name__}: {e}")
                        yield _sse({"type": "token", "content": "\n\n[生成中断: 模型服务暂时不可用，请稍后重试]"})
                else:
                    logger.info("  未启动 LLM（无检索结果），返回兜底模板")
                    stream_layer = "fallback"
                    yield _sse({
                        "type": "metadata",
                        "layer": "fallback",
                        "confidence": 0.0,
                        "merged_count": 0,
                        "evidence": {"note": "未检索到相关内容"},
                        "message_id": assistant_msg_id,
                    })
                    fallback_text = FALLBACK_RESPONSE
                    answer_parts.append(fallback_text)
                    yield _sse({"type": "token", "content": fallback_text})

            answer = "".join(answer_parts)
            if wiki is not None:
                # Wiki 契约：回答后源快照校验（变更 → error 终止，不发 done/不落库）
                wiki_api.validate_sources(wiki.service, wiki.route)
            # Wiki 插件：落库 layer/hit/source 跟随实际检索结果（澄清/兜底/L3）
            _save_layer = stream_layer if wiki is not None else "L3"
            _save_hit = bool(context) if wiki is not None else True
            _save_source = (f"{kb_scope.id} Wiki受限检索(stream)" if wiki is not None
                            else "多级索引+SimpleRAG协作(stream)")
            latency_ms = int((time.time() - t0) * 1000)
            # 响应时间三段拆分（检索/首字/总计，均以 _t0 为起点，与 GraphRAG 口径一致）
            _total_ms = int((_time.time() - _t0) * 1000)
            _timing = {
                "retrieve_ms": _retrieve_ms if _retrieve_ms is not None else _total_ms,
                "first_token_ms": _first_token_ms if _first_token_ms is not None else _total_ms,
                "total_ms": _total_ms,
            }
            if wiki is not None:
                # Wiki 路由耗时单独列示（含在检索阶段内，前端溯源面板展示「路由 X ms」）
                _timing["routing_ms"] = wiki.route.routing.get("latency_ms", 0)
            # 本轮问答花费的 tokens 总数（仅回答生成阶段）
            _tokens = gen_usage.get("total_tokens")

            # ── 最后一步：标准全名替换（标准编号 → 编号《完整标准名》）──
            # 同步/流式统一：落库使用替换后文本；流式 token 已流出，
            # 替换映射随 done 事件下发，前端在打字完成后应用同一替换。
            std_name_map: dict[str, str] = {}
            try:
                from knowledge_base.std_name_service import replace_std_codes
                answer, std_name_map = replace_std_codes(answer)
                if std_name_map:
                    logger.info(f"[std_name] 流式回答替换标准编号: {len(std_name_map)} 处")
            except Exception as e:
                logger.warning(f"[std_name] 流式标准名替换失败（保留原文）: {e}")

            # 在 LLM 响应完成后记录日志（异步，不阻塞前端 done）
            # 头部同时落知识库标识与实际使用模型，便于溯源核对
            import threading as _th
            _kb_label_s = f"{kb_scope.id}({getattr(kb_scope, 'name', '') or kb_scope.id})"
            _th.Thread(
                target=lambda: _log_llm_call(
                    query_text, llm_context or context or "", source=_save_source,
                    kb=_kb_label_s, model=model_display_name,
                ),
                daemon=True,
            ).start()

            # ── 溯源一致性：来源编号映射用 LLM 启动时的候选列表（llm_candidates）──
            # 回答中「来源编号：N」基于该列表生成，置信度与证据映射必须同源，
            # 否则 rerank 后列表错位会导致映射到错误切块或越界；
            # 无来源编号时的回退图片用 rerank 后最佳候选（更准）
            evidence_candidates = (
                llm_candidates if llm_candidates
                else (final_candidates or merged_candidates)
            )
            fallback_candidates = final_candidates or merged_candidates
            if liked_hit:
                # 点赞复用：置信度沿用被点赞回答的置信度（候选列表为空不参与动态计算）
                dynamic_confidence = liked_snap.get("confidence") or _compute_dynamic_confidence(answer, evidence_candidates)
            else:
                dynamic_confidence = _compute_dynamic_confidence(answer, evidence_candidates)

            # 先立即发送 done：回答主体已经完整，前端可立即上屏并恢复输入框（可继续提问）
            yield _sse({
                "type": "done",
                "message_id": assistant_msg_id,
                "conversation_id": conv_id,
                "confidence": dynamic_confidence,
                "std_name_map": std_name_map,
                "timing": _timing,
                "tokens": _tokens,
                **({"routing": wiki.route.routing} if wiki is not None else {}),
            })

            # ── 后处理：构建 evidence（图片签名、来源摘要等，可能耗时），前端已可交互 ──
            # 全程 try/except 防护：图片签名/来源摘要任一步抛异常都必须保证
            # sources 摘要、evidence_update 下发与后续落库执行，否则前端气泡丢失
            # References 且消息溯源无法落库（交叉引用展示不稳定的根因之一）
            if liked_hit:
                # 点赞复用：直接复用上次落库的 evidence（来源摘要/溯源图片保持一致）
                evidence = dict(cached_evidence)
                # 兼容历史缓存：补齐来源知识库标识
                evidence.setdefault("kb_id", kb_scope.id)
                evidence.setdefault("kb_name", kb_scope.name)
            else:
                evidence = {}
                try:
                    evidence = _build_evidence_from_hint(
                        hint, fallback_candidates, include_page_images=include_imgs,
                        kb_id=kb_scope.id, kb_name=kb_scope.name,
                    )
                    source_evidence = _build_evidence_from_sources(
                        answer, evidence_candidates, include_page_images=include_imgs,
                        enable_oss_url=req.enable_oss_url, kb_suffix=kb_scope.suffix,
                        kb_id=kb_scope.id, kb_name=kb_scope.name,
                    )
                    if source_evidence:
                        evidence.update(source_evidence)
                except Exception as e:
                    logger.warning(f"evidence 图片/hint 构建失败（降级为仅来源摘要）: {e}")
                try:
                    # 气泡底部 References：来源摘要（编号与回答内联〔来源N〕一致）
                    evidence["sources"] = _build_sources_summary(
                        answer, evidence_candidates, kb_id=kb_scope.id, kb_name=kb_scope.name,
                    )
                except Exception as e:
                    logger.warning(f"来源摘要构建失败（References 降级为空）: {e}")
                    evidence.setdefault("sources", [])
                if wiki is not None:
                    # Wiki 插件：注入路由与来源标识（图片/摘要已由主链路统一构建）
                    evidence["routing"] = wiki.route.routing
                    evidence["kb_source"] = f"{kb_scope.id} Wiki受限检索"
                # ── 写入候选快照：用户点赞后提升为点赞缓存，同题再问可跳过检索 ──
                # 兜底模板/无上下文不写快照，避免劣质结果被点赞后固化
                try:
                    from infra.qa_cache import store_pending_snapshot
                    _snap_ctx = llm_context or context or ""
                    # Wiki 插件不写点赞快照（受限检索上下文不可被通用缓存复用）
                    if _snap_ctx and answer and FALLBACK_RESPONSE not in answer and wiki is None:
                        store_pending_snapshot(query_text, {
                            "context": _snap_ctx,
                            "evidence": evidence,
                            "confidence": dynamic_confidence,
                            "layer": "L3",
                            "merged_count": len(evidence_candidates),
                        })
                except Exception as e:
                    logger.debug(f"点赞候选快照写入失败: {e}")

            # ── 真正用于回答的检索上下文（回答中写明的来源）+ 对应 OSS 图片直链 ──
            # oss_url 上传链路与 /api/kb/context 一致：allow_lazy=None 由数据源推导，
            # oss_render 时缺图页并行渲染上传后返回直链；kb_suffix 保证在请求指定库解析源文件。
            # 该步在 done 事件之后执行（回答主体已先行返回），渲染上传不阻塞前端上屏。
            try:
                used_sources = _build_used_sources(
                    answer, evidence_candidates, enable_oss_url=req.enable_oss_url,
                    kb_suffix=kb_scope.suffix, kb_id=kb_scope.id, kb_name=kb_scope.name,
                    kb_category=getattr(kb_scope, "category", ""),
                )
            except Exception as e:
                logger.warning(f"used_sources 构建失败（降级为空列表）: {e}")
                used_sources = []
            if not used_sources and liked_hit:
                # 点赞复用且候选为空时，回退到上次落库的引用上下文
                used_sources = cached_evidence.get("used_sources") or []
            evidence["used_sources"] = used_sources
            # 多模态：记录图片理解得到的检索问题（溯源展示用）
            if user_images and query_text != original_query:
                evidence["image_query"] = query_text

            # 溯源信息：注入本轮响应时间三段拆分与 tokens 总数（全局口径）
            evidence["timing"] = _timing
            if _tokens is not None:
                evidence["tokens"] = _tokens
                evidence["llm_usage"] = gen_usage

            # evidence 就绪后下发 evidence_update，前端补充来源与图片、停止加载动画
            yield _sse({
                "type": "evidence_update",
                "message_id": assistant_msg_id,
                "evidence": evidence,
                "confidence": dynamic_confidence,
                "used_sources": used_sources,
            })

            # ── 后台落库：优先入队 Redis Stream，降级为本地线程 ──
            def _bg_save():
                # ── 优先 PolarDB ──
                polar_ok = False
                try:
                    bg_db = SessionLocal()
                    conv_obj = bg_db.get(Conversation, conv_id)
                    user_obj = bg_db.get(User, user_id)
                    if conv_obj and user_obj:
                        _save_assistant_message(
                            bg_db, conv_obj, user_obj, query_text, answer, context or "",
                            layer=_save_layer, confidence=dynamic_confidence, hit=_save_hit, evidence=evidence,
                            latency_ms=latency_ms, assistant_msg_id=assistant_msg_id,
                            model_name=model_display_name, source=_save_source,
                        )
                        polar_ok = True
                    else:
                        logger.warning(f"PolarDB 未找到 conv={conv_id} 或 user={user_id}，降级 SQLite")
                    bg_db.close()
                except Exception as e:
                    logger.error(f"PolarDB 后台保存失败（降级到 SQLite）: {e}", exc_info=True)

                # ── PolarDB 失败时降级到 SQLite ──
                if not polar_ok:
                    try:
                        lite_db = get_sqlite_fallback_session()
                        # 确保 conversation 存在（主请求可能存入了 PolarDB，SQLite 中可能没有）
                        conv_obj = lite_db.get(Conversation, conv_id)
                        if not conv_obj:
                            conv_obj = Conversation(id=conv_id, user_id=user_id, title=query_text[:30])
                            lite_db.add(conv_obj)
                            lite_db.flush()
                        # 确保 user 存在
                        user_obj = lite_db.get(User, user_id)
                        if not user_obj:
                            user_obj = User(id=user_id, username=f"user_{user_id}", password_hash="fallback")
                            lite_db.add(user_obj)
                            lite_db.flush()
                        # 确保 user 消息存在
                        user_msg_obj = lite_db.query(Message).filter(
                            Message.conversation_id == conv_id, Message.role == "user"
                        ).first()
                        if not user_msg_obj:
                            user_msg_obj = Message(
                                id=str(uuid.uuid4()), conversation_id=conv_id,
                                role="user", content=original_query,
                            )
                            lite_db.add(user_msg_obj)
                            lite_db.flush()
                        # 保存 assistant 消息
                        _save_assistant_message(
                            lite_db, conv_obj, user_obj, query_text, answer, context or "",
                            layer=_save_layer, confidence=dynamic_confidence, hit=_save_hit, evidence=evidence,
                            latency_ms=latency_ms, assistant_msg_id=assistant_msg_id,
                            model_name=model_display_name, source=_save_source,
                        )
                        lite_db.close()
                        logger.info(f"✓ SQLite 降级保存成功: msg_id={assistant_msg_id}, conv={conv_id}")
                    except Exception as e2:
                        logger.error(f"SQLite 降级保存也失败: {e2}", exc_info=True)

            if _cfg.QUEUE_PERSIST_ENABLED:
                from infra.queue import enqueue_or_fallback
                enqueue_or_fallback(
                    "save_assistant_message",
                    {
                        "conv_id": conv_id,
                        "user_id": user_id,
                        "query": query_text,
                        "answer": answer,
                        "context": context or "",
                        "layer": _save_layer,
                        "confidence": dynamic_confidence,
                        "hit": _save_hit,
                        "evidence": evidence,
                        "latency_ms": latency_ms,
                        "assistant_msg_id": assistant_msg_id,
                        "model_name": model_display_name,
                        "source": _save_source,
                    },
                    fallback=_bg_save,
                )
            else:
                threading.Thread(target=_bg_save, daemon=True).start()

        except Exception as e:
            logger.error(f"流式检索失败: {e}", exc_info=True)
            if wiki is not None:
                # Wiki 契约：error 终止（不兜底、不发 done、不落库），附路由供前端展示
                reason = e.detail if isinstance(e, HTTPException) else "wiki_stream_unavailable"
                yield _sse({"type": "error", "message": reason, "routing": wiki.route.routing,
                            "message_id": assistant_msg_id})
                return
            # 返回兜底模板，避免回答完全丢失
            if not answer_parts:
                yield _sse({
                    "type": "metadata",
                    "layer": "fallback",
                    "confidence": 0.0,
                    "merged_count": 0,
                    "evidence": {"note": f"检索异常: {str(e)[:100]}"},
                    "message_id": assistant_msg_id,
                })
                fallback_text = FALLBACK_RESPONSE
                answer_parts.append(fallback_text)
                yield _sse({"type": "token", "content": fallback_text})
            else:
                yield _sse({"type": "error", "message": str(e)})
        finally:
            # 无论正常结束/异常/客户端断开（GeneratorExit），都清理取消注册表，避免 Event 泄漏
            _unregister_stream_cancel(assistant_msg_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream; charset=utf-8",
        },
    )


# ════════════════════════════════════════════════════════════════════════════
#  融合问答（Fusion）：文档检索 + 图谱检索 双通道并行，合并上下文单次 LLM 生成
#  方案 B：溯源双通道分区并列，文档来源编号 [D*]、图谱来源编号 [G*]，保留遍历路径
# ════════════════════════════════════════════════════════════════════════════

_FUSION_CONV_PREFIX = "[Fusion] "
_FUSION_LOG_SOURCE = "融合问答(文档+图谱)"
_FUSION_DOC_LIMIT = 8

FUSION_SYSTEM_PROMPT = (
    "你是 PVC-U 给水管道标准文档的智能问答助手。用户问题会同时提供两类检索证据：\n"
    "1.【文档检索结果】：来自多级索引向量检索的原文切块，编号形如 [D1]、[D2]；\n"
    "2.【图谱检索结果】：来自知识图谱遍历的结构化证据，编号形如 [G1]、[G2]，可能附带遍历路径。\n"
    "回答要求：\n"
    "- 两段式作答（**依据**＋**结论**，标题加粗独占一行，先推导后结论）：正确回答优先于精简，原文有可答证据禁拒答（表中数值即属性值本身，列名符号≠无数据；适用性按语义判，禁名称字面差异拒答；判「原文未明确」前须先完成查表取值）；先依据（关键证据/步骤，每条严格限一句，禁多句展开/对比权衡；查表类计数链——序号k＋从原行逐字抄录的值序列含「—」占位＋第k个值——必写不算展开，禁以表头标签代替数据值、禁照搬示例值；依据段逐行提取表格多行数值须用Markdown表格渲染禁枚举长句/超长列表，表格不受每条限一句约束，结论禁重列依据表格行、禁「dn20:…；dn25:…」式连续罗列全部取值（不美观），整表类限一句概括/单值给该值、表格只出现一次），后结论（第一句直接给最终取值，无开场白、不复述问题，取值与依据一致，禁已取到值却拒答）；\n"
    "- 综合两类证据作答，优先采用相互印证的信息；\n"
    "- 在引用具体证据处标注对应编号，如 [D1]、[G2]；\n"
    "- 回答末尾单独一行输出「来源编号：D1,D3,G2」，列出实际引用的全部编号；\n"
    "- 严禁编造标准号、条款号或数值。\n"
    "- 【至高准则·禁直接兜底】只要两类证据中已定位到与问题相关的来源却无法给出精确答案，"
    "不得简单回复「未查询到/无法回答」，必须基于检索到的内容说明详细原因："
    "①已命中的具体来源（[D*]/[G*] 编号及其标准号/条款号/表号）与实际包含的内容；"
    "②用户所问的属性/条件/指标为何在这些来源中缺失或不足；"
    "③建议补充检索的标准章节或调整后的关键词。"
)


class FusionQueryRequest(WikiRequestFields):
    query: str = Field(..., min_length=1, max_length=500)
    conversation_id: str | None = None
    vector_store_backend: str | None = Field(None, description="向量库后端：chroma / polar")
    llm_model: str | None = Field(None, description="指定 LLM 模型（接口点 ID）")
    include_page_images: bool = Field(False, description="是否返回页面图片证据")
    kb_id: str | None = Field(None, description="指定检索的知识库 ID，为空时指向系统默认知识库")
    images: list[str] | None = Field(None, description="用户上传图片列表（多模态问答）：data URI / http(s) 直链 / 裸 base64，最多 4 张，需搭配具备视觉能力的模型")


def _fusion_get_or_create_conversation(
    db: Session, user: User, conversation_id: str | None, first_query: str
) -> Conversation:
    """融合对话：新建时加 [Fusion] 前缀，与主问答 / GraphRAG 对话区分。"""
    if conversation_id:
        conv = db.get(Conversation, conversation_id)
        if not conv or conv.user_id != user.id:
            raise HTTPException(status_code=403, detail="无权访问此对话")
        return conv
    conv = Conversation(user_id=user.id, title=f"{_FUSION_CONV_PREFIX}{first_query[:30]}")
    db.add(conv)
    db.flush()
    return conv


def _fusion_doc_sources(candidates: list[dict], limit: int = _FUSION_DOC_LIMIT,
                        kb_id: str = "", kb_name: str = "") -> tuple[list[dict], list[dict]]:
    """将文档检索候选整理为带 [D*] 编号的来源列表（供 prompt 与 evidence 复用）。

    kb_id/kb_name：来源所属知识库（融合模式文档通道按 kb_scope 单库检索，故各来源同库）。

    Returns:
        (doc_sources, selected_candidates)：两者按 num 顺序一一对应，
        selected_candidates 保留原始候选 dict（含 meta），供图片证据管线复用。
    """
    out: list[dict] = []
    selected: list[dict] = []
    for c in (candidates or [])[:limit]:
        meta = c.get("meta", {}) or {}
        text = str(c.get("text", "") or "").strip()
        if not text:
            continue
        out.append({
            "num": len(out) + 1,
            "standard_code": meta.get("standard_code", "") or c.get("standard_code", ""),
            "clause_id": meta.get("clause_id", "") or "",
            "table_id": meta.get("table_id", "") or "",
            "type": meta.get("type", "") or c.get("type", ""),
            "page_label": meta.get("page_label", "") or (str(meta["page_num"]) if meta.get("page_num") else ""),
            "score": round(float(c.get("score", 0.0) or 0.0), 4),
            "kb_id": meta.get("kb_id", "") or kb_id,
            "kb_name": meta.get("kb_name", "") or kb_name,
            "text_preview": text[:200],
            "text": text,
        })
        selected.append(c)
    return out, selected


def _fusion_source_tag(s: dict) -> str:
    return " ".join(x for x in (
        s.get("standard_code", ""),
        f"条款 {s['clause_id']}" if s.get("clause_id") else "",
        f"表 {s['table_id']}" if s.get("table_id") else "",
    ) if x)


def _fusion_doc_section(doc_sources: list[dict]) -> str:
    parts = []
    for s in doc_sources:
        tag = _fusion_source_tag(s)
        body = (s.get("text") or "")[:800]
        parts.append(f"[D{s['num']}]（{tag}）{body}" if tag else f"[D{s['num']}] {body}")
    return "\n\n".join(parts)


def _fusion_graph_section(graph_sources: list[dict], traversal: list[dict]) -> str:
    parts = []
    for s in graph_sources:
        tag = _fusion_source_tag(s)
        rank = s.get("rank", 0)
        text = s.get("text") or ""
        # 表格证据保留全文（表头+数据行即答案本体，600 字符截断会把
        # 千余字符的规格表腰斩 → "命中表格却答不出枚举值"）；
        # 条款/标准节点维持原 600 字符预览预算。
        cap = 4000 if s.get("type") == "table" else 600
        body = text[:cap]
        parts.append(f"[G{rank}]（{tag}）{body}" if tag else f"[G{rank}] {body}")
    text = "\n\n".join(parts)
    if traversal:
        paths = []
        for t in traversal[:5]:
            paths.append("  " + " → ".join((t.get("path") or [])[:5]) + f"（{t.get('hops', 0)} 跳）")
        text += ("\n\n" if text else "") + "【图谱遍历路径】\n" + "\n".join(paths)
    return text


_FUSION_CITE_SUMMARY_RE = re.compile(r'来源编号\s*[:\uff1a]\s*([DdGg\d,\s\uff0c]+)')


def _parse_fusion_citations(answer: str) -> tuple[list[int], list[int]]:
    """解析回答中引用的文档编号 [D*] 与图谱编号 [G*]（含末尾「来源编号」汇总行）。"""
    answer = answer or ""
    doc_nums = set(int(m) for m in re.findall(r'\[D(\d+)\]', answer))
    graph_nums = set(int(m) for m in re.findall(r'\[G(\d+)\]', answer))
    m = _FUSION_CITE_SUMMARY_RE.search(answer)
    if m:
        for tok in re.split(r'[,\s\uff0c]+', m.group(1).strip()):
            tok = tok.strip()
            dm = re.match(r'^[Dd](\d+)$', tok)
            gm = re.match(r'^[Gg](\d+)$', tok)
            if dm:
                doc_nums.add(int(dm.group(1)))
            elif gm:
                graph_nums.add(int(gm.group(1)))
    return sorted(doc_nums), sorted(graph_nums)


def _fusion_doc_confidence(doc_nums: list[int], doc_sources: list[dict]) -> float:
    """文档通道置信度：base=0.70 + 引用来源平均分 + 数量饱和增益。"""
    if not doc_sources:
        return 0.0
    cited = [s for s in doc_sources if s["num"] in set(doc_nums)] or doc_sources[:1]
    scores = [float(s.get("score", 0.0)) for s in cited]
    avg = sum(scores) / len(scores)
    n = len(scores)
    base, w_avg, w_count, k = 0.70, 0.15, 0.25, 0.40
    return round(min(1.0, base + w_avg * avg + w_count * (1 - math.exp(-k * n))), 3)


def _fusion_merge_confidence(doc_conf: float, graph_conf: float, has_doc: bool, has_graph: bool) -> float:
    """双通道融合置信度：两通道均命中时用 noisy-OR（相互印证提升可信度）。"""
    if has_doc and has_graph:
        fused = 1 - (1 - doc_conf) * (1 - graph_conf)
    elif has_doc:
        fused = doc_conf
    elif has_graph:
        fused = graph_conf
    else:
        fused = 0.0
    return round(min(0.99, max(0.0, fused)), 3)


def _fusion_save_assistant(
    conv_id: str, user_id: int, query: str, answer: str, context: str,
    evidence: dict, confidence: float, latency_ms: int, model_name: str,
    assistant_msg_id: str, layer: str = "hybrid", hit: bool = True,
    source: str = _FUSION_LOG_SOURCE,
) -> None:
    """融合助手消息落库：PolarDB 优先，失败降级 SQLite（与主问答链路口径一致）。"""
    saved = False
    try:
        bg_db = SessionLocal()
        try:
            conv_obj = bg_db.get(Conversation, conv_id)
            user_obj = bg_db.get(User, user_id)
            if conv_obj and user_obj:
                _save_assistant_message(
                    bg_db, conv_obj, user_obj, query, answer, context,
                    layer=layer, confidence=confidence, hit=hit, evidence=evidence,
                    latency_ms=latency_ms, assistant_msg_id=assistant_msg_id,
                    model_name=model_name, source=source,
                )
                saved = True
        finally:
            bg_db.close()
    except Exception as e:
        logger.error(f"[fusion] PolarDB 保存失败（降级 SQLite）: {e}", exc_info=True)
    if saved:
        return
    try:
        lite_db = get_sqlite_fallback_session()
        conv_obj = lite_db.get(Conversation, conv_id)
        if not conv_obj:
            conv_obj = Conversation(id=conv_id, user_id=user_id, title=f"{_FUSION_CONV_PREFIX}{query[:30]}")
            lite_db.add(conv_obj)
            lite_db.flush()
        user_obj = lite_db.get(User, user_id)
        if not user_obj:
            user_obj = User(id=user_id, username=f"user_{user_id}", password_hash="fallback")
            lite_db.add(user_obj)
            lite_db.flush()
        _save_assistant_message(
            lite_db, conv_obj, user_obj, query, answer, context,
            layer=layer, confidence=confidence, hit=hit, evidence=evidence,
            latency_ms=latency_ms, assistant_msg_id=assistant_msg_id,
            model_name=model_name, source=source,
        )
        lite_db.close()
        logger.info(f"✓ [fusion] SQLite 降级保存成功: msg_id={assistant_msg_id}")
    except Exception as e2:
        logger.error(f"[fusion] SQLite 降级保存失败: {e2}", exc_info=True)


@router.post("/query/fusion/stream")
def api_query_fusion_stream(
    req: FusionQueryRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """融合流式问答：文档检索 + 图谱检索双通道并行，合并上下文单次 LLM 生成单一答案。

    SSE 事件：
      searching / doc_hit / graph_hit / generating / token / done / error
    done 携带完整 evidence（doc_sources + graph_sources + traversal + confidence + timing）。
    """
    # ── 多模态前置改写：有图时先调视觉模型把图片＋文字整合为检索问题 ──
    # 双通道检索/Wiki 路由/生成均使用改写后的问题；用户消息落库仍保留原始文本
    _cfg.get_active_profile()
    original_query = req.query
    user_images = normalize_user_images(req.images)
    if user_images:
        _img_q = derive_image_query(req.query, user_images, model=_cfg.resolve_model_id(req.llm_model))
        if _img_q and _img_q != req.query:
            req.query = _img_q
            logger.info(f"[image_query] 图片理解生成检索问题: {_img_q[:80]}")

    # Wiki 插拔式接入：命中时仅把受限检索作为文档通道插件，SSE/证据/落库仍由本链路统一编排
    if wiki_requested(req):
        from app import wiki_api
        wiki = wiki_api.start(req, fusion=True, fast_mode=True)
    else:
        wiki = None

    conv = _fusion_get_or_create_conversation(db, user, req.conversation_id, req.query)
    # 用户上传图片（多模态问答）：随用户消息落库（原始文本）并接入生成消息
    user_msg = _make_user_message(conv.id, original_query, user_images)
    db.add(user_msg)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()

    conv_id = conv.id
    query_text = req.query
    user_id = user.id
    assistant_msg_id = str(uuid.uuid4())
    include_imgs = req.include_page_images
    # 知识库作用域（对外接口口径：空 kb_id → 系统默认知识库）；文档通道按请求作用域，
    # 图谱通道沿用全局活跃库图谱（图谱随后缀隔离，切换活跃库即切换图谱）
    from app.kb_registry import resolve_api_scope
    kb_scope = wiki.scope if wiki is not None else resolve_api_scope(req.kb_id)

    def event_stream():
        t0 = time.time()
        answer_parts: list[str] = []
        first_token_ms: int | None = None
        try:
            _cfg.get_active_profile()
            yield _sse({"type": "searching"})
            # 多模态：前置改写产出的检索问题即时提示
            if user_images and query_text != original_query:
                yield _sse({"type": "agentic_step", "message": f"🖼️ 已结合图片内容生成检索问题：{query_text}"})
            if wiki is not None:
                yield _sse({"type": "routing", "routing": wiki.route.routing})

            # ── 双通道并行检索 ──
            doc_result: dict = {"candidates": [], "ms": 0}
            graph_result: dict = {"sources": [], "traversal": [], "conf": 0.0, "ms": 0, "fallback": False}

            def _run_doc():
                _td = time.time()
                try:
                    if wiki is not None:
                        # Wiki 插件：文档通道替换为受限检索（fast_mode 跳过 TOC 二次召回/rerank）
                        _ctx, cands = wiki_api.retrieve(req, wiki.service, wiki.route, fast_mode=True)
                        doc_result["context"] = _ctx
                    else:
                        _ctx, _hint, cands = build_context(
                            query_text, vector_store_backend=req.vector_store_backend, fast_mode=True,
                            kb_scope=kb_scope,
                        )
                    doc_result["candidates"] = cands or []
                except Exception as e:
                    if wiki is not None:
                        raise  # Wiki 契约错误向主流程传播 → error 终止（不兜底）
                    logger.warning(f"[fusion] 文档检索失败: {e}")
                finally:
                    doc_result["ms"] = int((time.time() - _td) * 1000)

            def _run_graph():
                _tg = time.time()
                try:
                    # Wiki 路由范围 → 图谱 doc_scope（契约对齐 wiki_router）：
                    #   显式 document_codes → codes 硬隔离；软路由选中 → reference_codes 引导
                    doc_scope = None
                    hard_scope = False
                    if wiki is not None:
                        if wiki.route.ambiguous:
                            # 歧义路由：待用户澄清文件范围，图谱通道跳过以免越范围取证
                            graph_result["skipped"] = True
                            return
                        scope_codes = list(wiki.route.codes) if wiki.route.codes else None
                        ref_codes = [d.get("code") for d in
                                     (wiki.route.routing.get("selected_documents") or [])
                                     if d.get("code")]
                        hard_scope = bool(scope_codes)
                        doc_scope = {"codes": scope_codes, "reference_codes": ref_codes}
                    from graph_rag.graph_query import (
                        _build_context as _graph_build_context,
                        _compute_graph_confidence, _vector_fallback_sources,
                    )
                    from graph_rag.graph_retriever import graph_traverse_retrieve
                    from graph_rag import try_get_kg
                    gres: list[dict] = []
                    # 非阻塞取图：大图（数百 MB）首次下载/解析需数分钟，
                    # 绝不能阻塞问答 SSE（曾致长时间无响应+并发解析 OOM）。
                    # 未就绪 → 后台加载，本次降级文档通道（或向量兜底）。
                    if try_get_kg() is not None:
                        try:
                            gres = graph_traverse_retrieve(query_text, doc_scope=doc_scope)
                        except Exception as e:
                            logger.warning(f"[fusion] 图遍历检索失败: {e}")
                    else:
                        graph_result["loading"] = True
                    used_fb = False
                    # Wiki 显式范围硬隔离时跳过向量兜底（其无范围过滤，会破坏隔离）
                    if not gres and not hard_scope:
                        gres = _vector_fallback_sources(query_text)
                        used_fb = bool(gres)
                    _gctx, gsources, gtrav = _graph_build_context(gres)
                    graph_result["sources"] = gsources
                    graph_result["traversal"] = gtrav
                    graph_result["conf"] = _compute_graph_confidence(gsources)
                    graph_result["fallback"] = used_fb
                except Exception as e:
                    logger.warning(f"[fusion] 图谱检索失败: {e}")
                finally:
                    graph_result["ms"] = int((time.time() - _tg) * 1000)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fd = ex.submit(_run_doc)
                fg = ex.submit(_run_graph)
                fd.result()
                fg.result()

            doc_sources, doc_selected_cands = _fusion_doc_sources(
                doc_result["candidates"], kb_id=kb_scope.id, kb_name=kb_scope.name,
            )
            graph_sources = graph_result["sources"]
            traversal = graph_result["traversal"]
            retrieve_ms = int((time.time() - t0) * 1000)

            # 两通道命中事件（前端方案 B 分区渲染）
            yield _sse({
                "type": "doc_hit",
                "doc_sources": [{k: v for k, v in s.items() if k != "text"} for s in doc_sources],
                "timing": {"doc_ms": doc_result["ms"]},
            })
            yield _sse({
                "type": "graph_hit",
                "sources": graph_sources,
                "traversal": traversal,
                "confidence": graph_result["conf"],
                "entity_count": len(graph_sources),
                "fallback": graph_result["fallback"],
                "skipped": graph_result.get("skipped", False),
                "loading": graph_result.get("loading", False),
                "timing": {"retrieve_ms": graph_result["ms"]},
            })

            # ── 合并上下文，单次 LLM 生成 ──
            doc_section = _fusion_doc_section(doc_sources)
            graph_section = _fusion_graph_section(graph_sources, traversal)
            if wiki is not None:
                # Wiki 插件：受限检索完整原文作为上下文（不截断）；
                # 图谱通道命中（同 doc_scope 范围）时追加图谱分区，双证据合并生成
                fused_context = doc_result.get("context") or ""
                if graph_section:
                    fused_context = (f"{fused_context}\n\n【图谱检索结果】：\n{graph_section}").lstrip("\n")
            else:
                fused_context = (
                    f"【文档检索结果】：\n{doc_section or '（无文档检索结果）'}\n\n"
                    f"【图谱检索结果】：\n{graph_section or '（无图谱检索结果）'}"
                )
            yield _sse({"type": "generating"})

            # 同步 Admin 端配置变更（与 api_query_stream/api_query_sync 口径一致）：
            # 融合链路此前未同步，未显式指定模型时会用 Worker 启动时固化的旧默认模型
            # （如管理员改默认模型前的 flash）→ 生成前强制拉取最新 profile/override。
            _cfg.get_active_profile()
            llm = get_client()
            resolved_model = _cfg.resolve_model_id(req.llm_model)
            actual_model = resolved_model or _cfg.LLM_MODEL
            model_display_name = MODEL_NAMES.get(actual_model, actual_model)
            logger.info(f"Query(fusion): {query_text[:60]} | kb={kb_scope.id}({getattr(kb_scope, 'name', '') or kb_scope.id}) | model={model_display_name} | explicit={bool(resolved_model)}")
            gen_usage: dict = {}
            # Wiki 插件：歧义路由澄清/无上下文兜底为固定文案，不调用 LLM
            # 带图问答例外：即使检索无结果也带图调 LLM 生成，不落固定兜底文案
            fixed = wiki_api.static_answer(wiki.route, fused_context) if wiki is not None else None
            gen_error: str | None = None
            if fixed is not None and not user_images:
                first_token_ms = int((time.time() - t0) * 1000)
                answer_parts.append(fixed)
                yield _sse({"type": "token", "content": fixed})
            else:
                # Wiki 插件：回答保持原始 query＋Wiki 约束（简洁清晰/证据不足不补值）
                messages = (wiki_api.answer_messages(query_text, fused_context, images=user_images) if wiki is not None else [
                    {"role": "system", "content": FUSION_SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_content(f"【用户问题】：{query_text}\n\n{fused_context}", user_images)},
                ])
                try:
                    for chunk in llm.chat_stream(messages, model=actual_model, usage_out=gen_usage):
                        if first_token_ms is None:
                            first_token_ms = int((time.time() - t0) * 1000)
                        answer_parts.append(chunk)
                        yield _sse({"type": "token", "content": chunk})
                except Exception as e:
                    gen_error = str(e)
                    logger.error(f"[fusion] 流式生成失败: {type(e).__name__}: {e}")
                    yield _sse({"type": "token", "content": "\n\n[生成中断: 模型服务暂时不可用，请稍后重试]"})

            answer = "".join(answer_parts)
            if wiki is not None:
                # Wiki 契约：回答后源快照校验（变更 → error 终止，不发 done/不落库）
                wiki_api.validate_sources(wiki.service, wiki.route)
            total_ms = int((time.time() - t0) * 1000)

            # LLM 调用日志（异步，不阻塞前端）：融合链路同样落知识库标识与实际模型
            try:
                from retrieval.retriever import _log_llm_call as _log_fusion
                import threading as _th_f
                _kb_label_f = f"{kb_scope.id}({getattr(kb_scope, 'name', '') or kb_scope.id})"
                _th_f.Thread(
                    target=lambda: _log_fusion(
                        query_text, fused_context,
                        source=(f"{kb_scope.id} Wiki受限检索(融合stream)" if wiki is not None
                                else "融合检索(文档+图谱)(stream)"),
                        kb=_kb_label_f, model=model_display_name,
                    ),
                    daemon=True,
                ).start()
            except Exception as _e_log:
                logger.warning(f"[fusion] 写入 LLM 日志失败: {_e_log}")

            timing = {
                "doc_ms": doc_result["ms"],
                "graph_ms": graph_result["ms"],
                "retrieve_ms": retrieve_ms,
                "first_token_ms": first_token_ms if first_token_ms is not None else total_ms,
                "total_ms": total_ms,
            }
            if wiki is not None:
                # Wiki 路由耗时单独列示（前端溯源面板展示「路由 X ms」）
                timing["routing_ms"] = wiki.route.routing.get("latency_ms", 0)
            # 本轮问答花费的 tokens 总数（仅回答生成阶段）
            _tokens = gen_usage.get("total_tokens")

            # 标准全名替换（与主问答链路一致）
            std_name_map: dict[str, str] = {}
            try:
                from knowledge_base.std_name_service import replace_std_codes
                answer, std_name_map = replace_std_codes(answer)
            except Exception as e:
                logger.warning(f"[fusion] 标准名替换失败（保留原文）: {e}")

            doc_nums, graph_nums = _parse_fusion_citations(answer)
            has_doc = len(doc_sources) > 0
            has_graph = len(graph_sources) > 0
            doc_conf = _fusion_doc_confidence(doc_nums, doc_sources) if has_doc else 0.0
            graph_conf = graph_result["conf"] if has_graph else 0.0
            fused_conf = _fusion_merge_confidence(doc_conf, graph_conf, has_doc, has_graph)

            persist_doc = [{**s, "text": (s.get("text") or "")[:500]} for s in doc_sources]
            persist_graph = [{**s, "text": (s.get("text") or "")[:500]} for s in graph_sources]
            evidence: dict = {
                "kb_source": "融合检索(文档+图谱)",
                # 本次问答的来源知识库（文档通道按 kb_scope 单库检索）
                "kb_id": kb_scope.id,
                "kb_name": kb_scope.name,
                "doc_sources": persist_doc,
                "graph_sources": persist_graph,
                "traversal": traversal,
                "confidence": {"doc": doc_conf, "graph": graph_conf, "fused": fused_conf},
                "timing": timing,
                "doc_source_numbers": doc_nums,
                "graph_source_numbers": graph_nums,
                "graph_fallback": graph_result["fallback"],
            }
            # 多模态：记录图片理解得到的检索问题（溯源展示用）
            if user_images and query_text != original_query:
                evidence["image_query"] = query_text
            if wiki is not None:
                # Wiki 插件：注入路由与来源标识（图片/摘要已由本链路统一构建）
                evidence["routing"] = wiki.route.routing
                evidence["kb_source"] = f"{kb_scope.id} Wiki受限检索(融合)"
            # 溯源信息：注入本轮 tokens 总数（timing 已在 evidence 中）
            if _tokens is not None:
                evidence["tokens"] = _tokens
                evidence["llm_usage"] = gen_usage
            # 图片证据（可选）：仅对引用的文档来源附图，复用主问答图片管线
            if include_imgs and doc_nums:
                try:
                    from retrieval.retriever import get_kb, _attach_page_images_with_status
                    cited_set = set(doc_nums)
                    cited_cands = [
                        cand for s, cand in zip(doc_sources, doc_selected_cands)
                        if s["num"] in cited_set
                    ]
                    if cited_cands:
                        imgs = _attach_page_images_with_status(cited_cands, get_kb(kb_scope.suffix))
                        if imgs:
                            evidence["candidates_with_images"] = imgs
                except Exception as e:
                    logger.warning(f"[fusion] 图片证据构建失败: {e}")

            yield _sse({
                "type": "done",
                "message_id": assistant_msg_id,
                "conversation_id": conv_id,
                "answer": answer,
                "confidence": fused_conf,
                "std_name_map": std_name_map,
                "evidence": evidence,
                "timing": timing,
                "tokens": _tokens,
                **({"routing": wiki.route.routing} if wiki is not None else {}),
            })

            # 后台落库（不阻塞前端）；Wiki 插件：layer/hit/source 跟随实际检索结果
            _save_layer = "hybrid"
            _save_hit = True
            _save_source = _FUSION_LOG_SOURCE
            if wiki is not None:
                _save_layer = ("clarification" if wiki.route.ambiguous
                               else ("hybrid" if fused_context else "fallback"))
                _save_hit = bool(fused_context)
                _save_source = f"{kb_scope.id} Wiki受限检索(融合)"
            threading.Thread(
                target=lambda: _fusion_save_assistant(
                    conv_id, user_id, query_text, answer, fused_context, evidence,
                    fused_conf, total_ms, model_display_name, assistant_msg_id,
                    layer=_save_layer, hit=_save_hit, source=_save_source,
                ),
                daemon=True,
            ).start()

            if gen_error:
                yield _sse({"type": "error", "message": f"生成失败: {gen_error}"})
        except Exception as e:
            logger.error(f"[fusion] 流式失败: {e}", exc_info=True)
            if wiki is not None:
                # Wiki 契约：error 终止（不兜底、不发 done、不落库），附路由供前端展示
                reason = e.detail if isinstance(e, HTTPException) else "wiki_stream_unavailable"
                yield _sse({"type": "error", "message": reason, "routing": wiki.route.routing,
                            "message_id": assistant_msg_id})
                return
            yield _sse({"type": "error", "message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream; charset=utf-8",
        },
    )
