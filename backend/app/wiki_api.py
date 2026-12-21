from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from fastapi import HTTPException

from retrieval.wiki_contracts import WikiError
from retrieval.wiki_retrieval import build_restricted_context

logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════════════════
#  Wiki 插拔式检索插件（无独立问答编排）
#
#  /api/query、/api/query/stream、融合流式三个入口在命中 wiki_requested 时，
#  仅把 Wiki 受限检索作为「检索阶段插件」接入原有链路：
#    - start()            入口解析作用域/路由（失败抛 HTTPException，与常规参数校验同形）
#    - retrieval_events() 流式检索事件源（与 build_context_stream 的 (type, payload) 协议同形）
#    - retrieve_result()  同步检索插件（产出与 retriever.retrieve 同形的 RetrievalResult）
#  会话/SSE/证据（含溯源图片）/耗时/落库编排全部由 app.routers.query 主链路统一承担，
#  杜绝双链路漂移（曾导致开启 Wiki 后溯源图片丢失、路由耗时不展示）。
# ════════════════════════════════════════════════════════════════════════════


# 路由∥主检索并行预取池：软路由（codes=None）主召回不依赖路由结果，prepare 在
# 决策模型调用（~2s）前提交同参 build_context（延迟参考引导），两者重叠执行；
# 路由就绪后 build_restricted_context 消费预取候选池补做引导＋选择。
_PREFETCH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wiki-prefetch")


def _prefetch_context(request, scope, fast_mode):
    from app.routers.query import build_context
    _, hint, pool, semantic_query = build_context(
        request.query, kb_scope=scope,
        vector_store_backend=getattr(request, "vector_store_backend", None),
        fast_mode=fast_mode,
        skip_rerank=getattr(request, "skip_rerank", None),
        enable_simple_rag=(False if getattr(request, "method", "") == "HrRAG" else
                           getattr(request, "enable_simple_rag", None)),
        enable_keyword_search=getattr(request, "enable_keyword_search", None),
        enable_secondary_recall=getattr(request, "enable_secondary_recall", None),
        reference_only=True, reference_codes=[], defer_reference_guidance=True)
    return pool, semantic_query


def prepare(request, fusion=False, fast_mode=False):
    from app.routers.wiki import services
    from retrieval.wiki_router import explicit_query_codes

    if getattr(request, "method", "HrRAG") not in ("HrRAG", "SimpleRAG"):
        raise HTTPException(status_code=422, detail="wiki_recall_method_invalid")
    try:
        # 缺省跟随系统设置的请求可不携 kb_id：回退活跃库（显式启用已由
        # schema 校验强制 kb_id，此处仅影响默认路径）
        kb_id = getattr(request, "kb_id", None)
        if not str(kb_id or "").strip():
            from app.kb_registry import get_active_id
            kb_id = get_active_id()
        service = services(kb_id)
        # 软路由预取：仅 HrRAG＋无显式文件范围＋pro 方案（非 pro 路由即时降级，
        # 预取纯浪费）时提交；显式码路径/降级/歧义时预取结果被丢弃（有界浪费）。
        prefetch = None
        if (getattr(request, "method", "HrRAG") == "HrRAG"
                and getattr(request, "document_codes", None) is None
                and not explicit_query_codes(request.query)
                and service.gateway.config.profile == "pro"):
            prefetch = _PREFETCH_POOL.submit(_prefetch_context, request, service.scope, fast_mode)
        # 门控（wiki_requested）已保证进入此处时非显式关闭：缺省/null 视为启用
        # （系统开关关闭时由 router 内部 settings 检查降级，语义不变）
        route = service.route(request.query, request.enable_wiki_routing is not False,
                              request.document_codes)
        if prefetch is not None:
            object.__setattr__(route, "_prefetch", prefetch)
        # 融合链路图谱通道已接入 doc_scope（显式 codes 硬隔离 / 软路由引导），
        # 不再标记 graph_scope_not_supported
        return service, route
    except WikiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc


def start(request, fusion=False, fast_mode=False):
    """插件入口：解析 Wiki 作用域与路由，返回主链路注入用的插件句柄。
    fast_mode 预取口径须与后续检索一致（流式 True，同步/上下文 False）。"""
    service, route = prepare(request, fusion, fast_mode=fast_mode)
    return SimpleNamespace(service=service, route=route, scope=route.scope)


def retrieve(request, service, route, fast_mode=False):
    try:
        return build_restricted_context(request.query, route, service, request, fast_mode=fast_mode)
    except WikiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc
    except Exception as exc:
        logger.warning("Wiki restricted retrieval failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="wiki_retrieval_unavailable") from exc


def retrieval_events(request, wiki):
    """流式检索插件事件源：与 build_context_stream 的 (event_type, payload) 协议同形。

    Wiki 受限检索为一次性完整管线（fast_mode 跳过 TOC 二次召回/统一 rerank），
    仅产出 final 事件，由主链路统一启动 LLM/构建证据/落库；
    契约错误走 wiki_error → 主链路以 error 事件终止（不兜底、不发 done）。
    """
    try:
        context, candidates = retrieve(request, wiki.service, wiki.route, fast_mode=True)
    except HTTPException as exc:
        yield "wiki_error", {"message": exc.detail}
        return
    yield "final", {"context": context, "hint": None, "candidates": candidates}


def secondary_recall(request, wiki, context, candidates, model, on_step=None):
    """Wiki 插件链路二次召回：与主链路 maybe_agentic_recall 共享决策/召回编排。

    - 直接使用决策模型生成的原始子query（use_raw_tool_query=True，不做原问题
      核心融合——长问题文本融合会稀释型号/属性等聚焦检索维度）；
    - 补充候选经 Wiki 契约过滤＋源校验（keep_allowed + rehydrate），与首轮
      受限检索同口径（允许文件集、原文校验、kb_id/file_name 元信息）；
    - 两轮上下文整合为一份传给模型，终选硬上限至多 30 条（top_k 口径），
      并按路由文件配额终选（与首轮 _select_context_candidates 同口径）。
    返回 (aug_context, aug_candidates, trace)，与 maybe_agentic_recall 同形。
    """
    from retrieval.agentic_recall import maybe_agentic_recall
    from retrieval.wiki_retrieval import keep_allowed, rehydrate_candidates

    route, service = wiki.route, wiki.service
    top_k = getattr(request, "top_k", 30) or 30
    reference_codes = [item["code"] for item in (route.routing.get("selected_documents") or [])]
    # 允许文件集：显式 codes 硬受限；软路由为库内全部可用文件（与首轮同口径）
    if route.codes is not None:
        allowed = set(route.codes)
    else:
        allowed = set(service.sources.codes())
    warnings = route.routing["quality_warnings"]

    def _filter_added(added):
        # 源变更/不可用等契约异常：丢弃补充、保持原上下文（二次召回尽力而为，
        # 绝不阻断主问答；首轮上下文已通过完整契约校验）
        try:
            kept = keep_allowed(added, allowed)
            return rehydrate_candidates(kept, service, route.source_hashes, warnings)
        except Exception as exc:
            logger.warning("Wiki secondary recall evidence check failed (drop additions): %s",
                           type(exc).__name__)
            return []

    return maybe_agentic_recall(
        request.query, context, candidates, None, model,
        on_step=on_step,
        kb_suffix=wiki.scope.suffix, embed_model=wiki.scope.embed_model,
        enable_simple_rag=(False if getattr(request, "method", "") == "HrRAG" else
                           getattr(request, "enable_simple_rag", None)),
        use_raw_tool_query=True,
        max_total_chunks=min(int(top_k), 30),
        file_quota_codes=reference_codes or None,
        added_filter=_filter_added,
    )


def retrieve_result(request, wiki, actual_model):
    """同步检索插件：产出与 retriever.retrieve 同形的 RetrievalResult，/api/query 无缝接入。

    回答生成保持原始 query（增强 query 仅引导检索）；证据/图片/落库由主链路统一构建。
    """
    from api.llm_client import get_client, normalize_user_images
    from app.routers.query import _compute_dynamic_confidence
    from knowledge_base.models import RetrievalResult

    started = time.monotonic()
    context, candidates = retrieve(request, wiki.service, wiki.route)
    # ── 章节层级智能二次召回（与流式在线问答链路对齐，KV 开关 hierarchy_search）──
    # Wiki 首轮常命中正确文件但切块不对（如品牌样册召回无关产品表），由决策模型
    # 判定充分性并用原始子query补充检索；两轮上下文整合（≤30 条）后再生成回答。
    try:
        from retrieval.feature_flags import get_flag
        _agentic_on = get_flag("hierarchy_search", default=True)
    except Exception:
        _agentic_on = False
    recall_trace = None
    if _agentic_on and not wiki.route.ambiguous and wiki.route.codes != ():
        try:
            context, candidates, recall_trace = secondary_recall(
                request, wiki, context, candidates, actual_model)
        except Exception as exc:
            logger.warning("Wiki secondary recall failed (keep original context): %s",
                           type(exc).__name__)
    retrieved = time.monotonic()
    # 用户上传图片（多模态问答）：有图时即使检索无结果也带图调 LLM，不落固定兜底文案
    user_images = normalize_user_images(getattr(request, "images", None))
    answer = static_answer(wiki.route, context)
    if answer is not None and user_images:
        answer = None
    if answer is None:
        try:
            answer = get_client().chat(answer_messages(request.query, context, images=user_images), model=actual_model)["answer"]
        except Exception as exc:
            raise HTTPException(status_code=503, detail="wiki_answer_unavailable") from exc
    validate_sources(wiki.service, wiki.route)
    layer = "clarification" if wiki.route.ambiguous else ("L3" if context else "fallback")
    evidence = {"routing": wiki.route.routing, "kb_source": f"{wiki.scope.id} Wiki受限检索",
                "merged_count": len(candidates),
                # 路由耗时单独列示（retrieve_ms 为受限检索阶段耗时，不含路由）
                "timing": {"routing_ms": wiki.route.routing.get("latency_ms", 0),
                           "retrieve_ms": round((retrieved - started) * 1000)}}
    if recall_trace:
        evidence["agentic_recall"] = recall_trace
    confidence = _compute_dynamic_confidence(answer, candidates) if candidates else 0.0
    return RetrievalResult(layer=layer, confidence=confidence, answer_text=answer,
                           evidence=evidence, context=context, candidates=candidates, hint=None)


def validate_sources(service, route):
    try:
        # 库内新鲜性快路径：请求期间文档/registry/墓碑均未变更（changed_since 返回
        # False）→ 零全量拉取（原先回答后对每个候选文档再全量重读，数 MB×N 公网传输
        # 计入总耗时）；不支持/异常（None）/有变更（True）→ 全量 validate，错误语义不变。
        since = getattr(route, "source_since", "")
        if since and service.sources.changed_since(since) is False:
            return
        service.sources.validate(route.source_hashes)
    except WikiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc


def candidate_metadata(candidates, scope, request, warnings):
    from app.routers.knowledge_base import (
        build_paragraph_no, effective_page_num, resolve_file_url, source_type_label,
    )

    output = []
    for rank, candidate in enumerate(candidates, 1):
        meta = candidate.get("meta", {})
        code = meta["standard_code"]
        try:
            file_url = resolve_file_url(meta, code, scope.id)
        except Exception:
            file_url = ""
            if "source_url_unavailable" not in warnings:
                warnings.append("source_url_unavailable")
        output.append({
            "rank": rank, "score": round(candidate.get("score", 0), 4),
            "text": candidate.get("text", ""), "standard_code": code,
            "clause_id": meta.get("clause_id", ""), "table_id": meta.get("table_id", ""),
            "figure_id": meta.get("figure_id", ""), "file_name": meta.get("file_name", ""),
            "page_num": effective_page_num(meta.get("page_num", 0)),
            "page_label": meta.get("page_label", ""), "kb_source": candidate.get("source", ""),
            "kb_id": scope.id, "kb_name": scope.name,
            "sourceType": source_type_label(getattr(scope, "category", "")),
            "paragraphNo": build_paragraph_no(meta), "fileUrl": file_url, "oss_url": "",
        })
    source = "off"
    if output and getattr(request, "enable_oss_url", None) is not False:
        try:
            from knowledge_base.page_image_service import resolve_page_image_source, get_page_image_urls_batch
            from retrieval.retriever import get_image_evidence_enabled

            option = getattr(request, "enable_oss_url", None)
            if option is True or get_image_evidence_enabled():
                source = resolve_page_image_source(option)
            if source != "off":
                pairs = [(item["standard_code"], item["page_num"]) for item in output]
                urls = get_page_image_urls_batch(pairs, source, kb_suffix=scope.suffix)
                for item in output:
                    item["oss_url"] = urls.get((item["standard_code"], item["page_num"]), "") or ""
        except Exception:
            warnings.append("page_image_unavailable")
    return output, source


def context_response(request, recall=False):
    from retrieval.feature_flags import get_flag, resolve_skip_rerank
    import config

    started = time.monotonic()
    service, route = prepare(request)
    context, candidates = retrieve(request, service, route)
    retrieved = time.monotonic()
    items, image_source = candidate_metadata(candidates, route.scope, request, route.routing["quality_warnings"])
    validate_sources(service, route)
    common = {"query": request.query, "kb_id": route.scope.id, "kb_name": route.scope.name,
              "routing": route.routing, "cache_hit": False}
    if recall:
        return dict(common, semantic_query=request.query, method=request.method, total=len(items), results=items)
    simple = request.enable_simple_rag
    keyword = request.enable_keyword_search
    secondary = request.enable_secondary_recall
    return dict(common, context=context, context_length=len(context), candidate_count=len(items),
                candidates=items, hint=None, skip_rerank=resolve_skip_rerank(request.skip_rerank),
                enable_simple_rag=get_flag("simple_rag", True) if simple is None else simple,
                enable_keyword_search=get_flag("keyword_search", True) if keyword is None else keyword,
                enable_secondary_recall=config.TOC_SECONDARY_SEARCH if secondary is None else secondary,
                enable_oss_url=image_source != "off", page_image_source=image_source,
                # wiki_routing 单独列示路由耗时（含在 build_context 段内，started 早于 prepare）
                timings_ms={"wiki_routing": route.routing.get("latency_ms", 0),
                            "build_context": round((retrieved - started) * 1000),
                            "oss_url_attach": round((time.monotonic() - retrieved) * 1000),
                            "total": round((time.monotonic() - started) * 1000)})


def answer_messages(query, context, images=None):
    from config import CTX_ANSWER_INSTRUCTION
    from app.prompt_templates import get_active_system_prompt
    from api.llm_client import build_user_content

    constraint = ("两段式作答（**依据**＋**结论**，标题加粗独占一行，先推导后结论）：正确回答优先于精简——表题（如「公称壁厚」）标明表中数值即目标属性值本身，列名S/SDR/PN符号≠「无数据/仅对应关系」，禁据此拒答；适用性按语义非字面（PVC-U给水管≡给水用硬聚氯乙烯管材），禁因名称措辞差异臆造「材质/标准体系不匹配」拒答；判「原文未明确」前须先完成定位行→序号对齐→取第k值，能取到值禁拒答、禁再以适用性推翻，禁以未问及属性（如颜色）无证据或他来源无数据为由拒答所问属性。先依据（每条严格限一句，只写检索原文关键证据/查表/解码要点，禁多句展开、禁对比权衡、禁铺陈背景；查表类计数链——序号k＋从原行逐字抄录的值序列含「—」占位＋第k个值——为必写内容不算展开，禁以表头标签代替数据值、禁省略计数按列名就近读值、禁照搬示例值），"
                  "后结论（推导完成后第一句直接给最终取值，无开场白、不复述问题/检索过程，属性清单每属性一行，取值须与依据计数链一致，禁已取到值却拒答）。"
                  "只输出终稿：禁思考过程/自我修正/犹豫文字（如*修正：…*、等等/让我再看/策略调整），依据段同样适用，每属性只给一个最终取值；"
                  "依据段写证据/计数链，结论段只给最终取值（属性＝取值＋内联〔来源X〕），结论禁复述推导、依据禁铺陈独白；"
                  "证据不足属性只写「原文未明确」，禁臆测值与行业常识，图标推断须有原文图例定义；"
                  "引用禁暴露内部标识符（clause_id语义串/图_pXX_N等），用页码/表号/图题/章节标题，内联仅全角〔来源X〕（句中/句末均可内嵌），禁裸文本来源N/半角[来源N]/圆括号（来源N），叙述性提及同样用〔来源X〕；"
                  "Query直取项标「（来自问题描述/型号解码）」不挂来源编号，末尾来源编号行与内联集合一致。"
                  "仅依据以下检索原文回答，不能把文件导航信息当成属性证据。"
                  "检索由参考文件编号（当前为标准/品牌手册编号，类型可扩展）引导，用户问题仅含问题内容："
                  "检索到的文档即本问参考范围，禁要求用户补充文件编号。"
                  "非标准号形态的来源（当前如品牌手册，后续新类型同样适用）用文件编码/文件名＋页码/表号/章节标题引用，禁臆造条款号；"
                  "数值须归属来源文档及发布主体（如厂商资料归属品牌），禁写成国标规定；特定对象规格优先用其专属资料取值，"
                  "试验方法/通用限值优先用规范性文档条款，各文档取值不同分列各值并标所属文件。"
                  "DN通径与dn外径不同；必须同时核对外径、壁厚等条件。"
                  "缺失表格、行列或条件时逐属性明确证据不足，不从其他文档（他标准/他牌手册等）补值。"
                  "引用保留原文中的来源编号、表号、行列标签、条款号。"
                  "数值区间用全角～或–禁半角~（防删除线乱码）；多行同构数值必须用标准Markdown管道表格（表头＋|---|分隔行＋数据行，前后留空行），依据段逐行提取多行数值一律以表格渲染禁枚举长句/超长列表，表格不受每条限一句约束；依据已表格化时结论禁重列/枚举表格行、禁「dn20:…；dn25:…」式连续罗列全部取值（不美观），整表类限一句概括/单值给该值，表格全文只出现一次。")
    return [{"role": "system", "content": get_active_system_prompt()},
            {"role": "system", "content": CTX_ANSWER_INSTRUCTION + "\n" + constraint + "\n\n" + (context or "")},
            {"role": "user", "content": build_user_content(query, images)}]


def static_answer(route, context):
    from config import FALLBACK_RESPONSE

    if route.ambiguous:
        return route.routing.get("clarification") or "请补充产品材质、用途及适用标准版本，以便确定文件范围。"
    return FALLBACK_RESPONSE if not context else None