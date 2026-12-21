"""
流式检索 Pipeline
================
把 build_context 的同步阻塞调用拆为阶段化生成器，
配合 /query/stream 端点实现"LLM 早启动 + Rerank 后置"。

事件序列（yield 出 (event_type, payload)）：
  ("l1_done",    {"hint": StructuredHint})
      Layer 1 完成。若 hint.has_exact_hit=True，调用方可短路直接用 hint 启动 LLM。
  ("l2_candidates", {"candidates": list[dict], "hint": hint})
      L2 召回 + SimpleRAG 合并完成，含 hint 加权但未跑统一 Rerank。
      调用方此时可启动 LLM 流式（用粗排候选拼 context）。
  ("rerank_done", {"candidates": list[dict]})
      跨源统一 Rerank 完成，候选已重排。
      调用方通过 evidence_update 事件把最终证据推给前端。
  ("final", {"context": str, "hint": hint, "candidates": list[dict]})
      最终上下文构建完成，可用于落库。
  ("error", {"message": str})
      任意阶段异常。

降级策略：
  - 若 STREAM_PIPELINE_ENABLED=False 或 LLM_EARLY_START=False，
    退化为先跑完整个 build_context 再 yield final（保持原行为）
  - Redis 不可用不影响流程，仅缓存失效
"""
from __future__ import annotations

import concurrent.futures
import logging
from typing import Generator

logger = logging.getLogger("HrRAG.stream_pipeline")


def build_context_stream(
    query: str,
    vector_store_backend: str | None = None,
    kb_scope=None,
    skip_rerank: bool | None = None,
    enable_simple_rag: bool | None = None,
    enable_keyword_search: bool | None = None,
    enable_secondary_recall: bool | None = None,
) -> Generator[tuple[str, dict], None, None]:
    """阶段化检索生成器

    用法（在 SSE endpoint 中）：
        for event_type, payload in build_context_stream(query, backend):
            if event_type == "l1_done" and payload["hint"].has_exact_hit:
                # 短路：直接用 hint 拼 context 启动 LLM
                ...
            elif event_type == "l2_candidates":
                # 早启动：用粗排候选拼 context 启动 LLM
                ...
            elif event_type == "rerank_done":
                # 后置：推送 evidence_update
                ...
            elif event_type == "final":
                # 落库用最终 context
                ...
    """
    import config as _cfg

    # 降级开关：关闭时走原始同步路径
    if not _cfg.STREAM_PIPELINE_ENABLED:
        yield from _legacy_build_context_stream(
            query, vector_store_backend, kb_scope=kb_scope,
            skip_rerank=skip_rerank, enable_simple_rag=enable_simple_rag,
            enable_keyword_search=enable_keyword_search,
            enable_secondary_recall=enable_secondary_recall,
        )
        return

    try:
        yield from _stream_build_context(
            query, vector_store_backend, kb_scope=kb_scope,
            skip_rerank=skip_rerank, enable_simple_rag=enable_simple_rag,
            enable_keyword_search=enable_keyword_search,
            enable_secondary_recall=enable_secondary_recall,
        )
    except Exception as e:
        logger.error(f"stream pipeline 异常: {e}", exc_info=True)
        yield ("error", {"message": str(e)})


def _stream_build_context(
    query: str,
    vector_store_backend: str | None = None,
    kb_scope=None,
    skip_rerank: bool | None = None,
    enable_simple_rag: bool | None = None,
    enable_keyword_search: bool | None = None,
    enable_secondary_recall: bool | None = None,
) -> Generator[tuple[str, dict], None, None]:
    """实际的阶段化检索流程"""
    from retrieval.retriever import (
        get_kb, _resolve_standard_code, _resolve_standard_filter, _expand_query,
        _merge_layer2_results, _merge_by_ratio,
        _format_hint_context, _format_merged_context,
        _build_semantic_query, _apply_overlap_boost,
        _apply_structural_penalty, _unified_rerank,
        _apply_table_boost, _recall_intent_tables, _inject_intent_tables,
    )
    from retrieval.query_parser import parse_query_cached, parse_query
    from retrieval.layer1 import search_layer1
    from retrieval.layer2 import search_layer2, _force_include_inferred, _apply_hint_weights
    from knowledge_base.simple_rag import search_simple_rag
    from vector_store import get_vector_store
    from config import SIMPLE_RAG_COLLECTION, UNIFIED_RERANK_AFTER_MERGE
    from api.llm_client import get_client as _get_llm_client, embed_cached
    import config as _cfg

    # 知识库作用域：None 时跟随全局活跃库（内部/评测），对外接口由调用方显式传入
    if kb_scope is None:
        from app.kb_registry import resolve_scope
        kb_scope = resolve_scope(None)
    _kb_suffix = kb_scope.suffix
    _embed_model = kb_scope.embed_model

    kb = get_kb(_kb_suffix)
    logger.info(f"Query(stream-pipeline): {query} (backend={vector_store_backend or 'default'}, kb={kb_scope.id})")

    main_store = get_vector_store(vector_store_backend, collection_name="pvc_u_clauses", suffix=_kb_suffix)
    simple_store = get_vector_store(vector_store_backend, collection_name=SIMPLE_RAG_COLLECTION, suffix=_kb_suffix)

    # ── SimpleRAG 全局开关：None=跟随平台功能开关 simple_rag（默认开启）；True/False=请求级覆盖。
    #    关闭后跳过 SimpleRAG 检索（省 embedding/向量调用），仅用多级索引 ──
    try:
        from retrieval.feature_flags import get_flag
        _simple_rag_on = get_flag("simple_rag", default=True) if enable_simple_rag is None else bool(enable_simple_rag)
    except Exception:
        _simple_rag_on = True if enable_simple_rag is None else bool(enable_simple_rag)
    # ── rerank 跳过开关：None=跟随全局（LLM_EARLY_START 早启动或系统设置「Rerank 重排」
    #    关闭时跳过，与 /api/kb/context 口径一致）；True/False=请求级覆盖（传参优先）──
    from retrieval.feature_flags import resolve_skip_rerank as _resolve_skip_rerank
    _skip_rerank = _resolve_skip_rerank(skip_rerank)

    # Step 0：Query 理解（带缓存）
    entities = parse_query_cached(query) if _cfg.CACHE_ENABLED else parse_query(query)

    filter_standard, filter_meta = _resolve_standard_filter(entities, kb)

    semantic_query = _build_semantic_query(query, filter_standard)
    if semantic_query != query:
        logger.info(f"  🧹 语义查询提取(stream): '{query[:40]}...' → '{semantic_query[:40]}...'")

    # 页码检索短路
    from retrieval.retriever import _detect_page_query, _handle_page_query
    page_ref = _detect_page_query(query)
    if page_ref:
        logger.info(f"  📌 页码检索模式(stream): 页码={page_ref}")
        merged_candidates = _handle_page_query(page_ref, filter_standard, main_store, simple_store if _simple_rag_on else None, kb=kb)
        merged_context = _format_merged_context(merged_candidates)
        context = merged_context if merged_context else None
        # LLM 日志延迟到响应完成后写入（在 query.py 中统一记录）
        yield ("final", {"context": context, "hint": None, "candidates": merged_candidates})
        return

    query_variants = _expand_query(semantic_query)

    # ── 检索路由补充召回：尽早并行提交（无路由零开销），统一 rerank 前收集 ──
    from retrieval.ref_recall import recall_ref_candidates, merge_ref_candidates
    _ref_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    _ref_future = _ref_executor.submit(
        recall_ref_candidates, query, semantic_query, query_variants, kb_scope,
        enable_simple_rag=_simple_rag_on, enable_keyword_search=enable_keyword_search,
    )

    # 预计算共享 Embedding（带缓存）
    _variant_embeddings: dict[str, list[float] | None] = {}
    try:
        _batch_vecs = embed_cached(query_variants, embed_model=_embed_model)
        for qv, vec in zip(query_variants, _batch_vecs):
            _variant_embeddings[qv] = vec
    except Exception as e:
        logger.warning(f"  Embedding 预计算失败: {e}，各变体将自行降级调用")
    _shared_embedding = _variant_embeddings.get(semantic_query)

    # ── 阶段 1：L1 + L2 + SimpleRAG 全并行 ──
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        l1_future = executor.submit(search_layer1, kb, entities)
        l2_futures = {
            executor.submit(
                search_layer2, qv, kb=kb, filter_meta=filter_meta,
                hint=None, vector_store=main_store, skip_rerank=True,
                query_embedding=_variant_embeddings.get(qv),
                embed_model=_embed_model,
                enable_keyword_search=enable_keyword_search,
            ): qv for qv in query_variants
        }
        simple_future = None
        if _simple_rag_on:
            simple_future = executor.submit(
                search_simple_rag, semantic_query,
                filter_standard_code=filter_standard, vector_store=simple_store,
                query_embedding=_shared_embedding, skip_rerank=True,
                embed_model=_embed_model
            )

        hint = l1_future.result()
        if hint.has_exact_hit:
            logger.info(f"  ✓ L1 精确命中（conf={hint.confidence:.2f}，source={hint.source}）")
        else:
            logger.info(f"  ⚠ L1 未精确命中，hint: clauses={hint.inferred_clauses}, tables={hint.inferred_tables}")

        # ── yield l1_done：L1 完成 ──
        yield ("l1_done", {"hint": hint})

        # 收集 L2 结果
        all_candidates: list[list[dict]] = []
        for future in concurrent.futures.as_completed(l2_futures):
            result = future.result()
            if result and result[1]:
                candidates = result[1]
                if hint:
                    candidates = _force_include_inferred(kb, candidates, hint)
                    _apply_hint_weights(candidates, hint)
                    candidates.sort(key=lambda x: x["score"], reverse=True)
                all_candidates.append(candidates)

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

    _apply_overlap_boost(l2_candidates, semantic_query)
    # 表格意图加权：查表取属性值类问题时提升 table 候选（对齐非流式 build_context）
    _apply_table_boost(l2_candidates, semantic_query)
    _apply_structural_penalty(l2_candidates)
    l2_candidates.sort(key=lambda x: x["score"], reverse=True)

    _apply_overlap_boost(simple_candidates, semantic_query)
    _apply_table_boost(simple_candidates, semantic_query)
    _apply_structural_penalty(simple_candidates)
    simple_candidates.sort(key=lambda x: x["score"], reverse=True)

    merged_candidates = _merge_by_ratio(
        l2_candidates if l2_candidates else [],
        simple_candidates if simple_candidates else [],
        simple_rag_on=_simple_rag_on,
    )

    # ── 检索路由补充召回收集：并入候选池（主库优先去重），后续统一 rerank 自然裁剪 ──
    try:
        _ref_candidates = _ref_future.result(timeout=30)
        if _ref_candidates:
            merged_candidates = merge_ref_candidates(merged_candidates, _ref_candidates)
            logger.info(f"  ✓ 检索路由补充召回并入 {len(_ref_candidates)} 条候选(stream-pipeline)")
    except Exception as e:
        logger.warning(f"  检索路由补充召回失败，跳过（不影响主库问答）: {e}")
    finally:
        _ref_executor.shutdown(wait=False)

    # ── 目录块二次检索（与非流式路径一致，补齐 P0-3）──
    from retrieval.retriever import _handle_toc_secondary_search
    merged_candidates = _handle_toc_secondary_search(
        semantic_query, merged_candidates, filter_standard, main_store,
        kb=kb, embed_model=_embed_model,
        enabled_override=enable_secondary_recall,
    )

    # ── 混合召回阶段统一 Rerank：在候选交给 LLM 早启动之前完成重排 ──
    # 用户要求「主模块在混合召回阶段开启 rerank」：将统一 rerank 前置到召回阶段，
    # 使 LLM 早启动即看到重排后的候选。此前 rerank 后置（yield l2_candidates 之后），
    # 早启动已用粗排候选拼 context，rerank 结果仅作 evidence_update 未进入 LLM 上下文，
    # 表现为「rerank 模型似乎没有开启」。前置后 rerank 真正作用于回答上下文。
    if UNIFIED_RERANK_AFTER_MERGE and merged_candidates and not _skip_rerank:
        try:
            merged_candidates = _unified_rerank(semantic_query, merged_candidates)
            if merged_candidates:
                logger.info(f"  🔄 混合召回统一重排完成(stream-pipeline): {len(merged_candidates)} 条候选")
        except Exception as e:
            logger.warning(f"  统一 Rerank 失败，使用粗排候选: {e}")
    elif _skip_rerank and merged_candidates:
        logger.info(f"  ⚡ skip_rerank: 跳过统一 rerank（{len(merged_candidates)} 条粗排候选直接构建 context）")

    # ── 表格意图定向召回（关键修复，对齐非流式 build_context）：
    #    带标准号时候选池极窄（VECTOR_TOP_K=10/关键词10/RRF融合16），密集数值尺寸表
    #    向量余弦低、型号又不在数据中致 BM25 难精确命中，表格常根本不进候选池。
    #    直接按「请求属性词/品类词 ↔ 表格列名/标题」从 kb.table_index 补召相关表格并入池，
    #    再经保底加分 + 表格保底槽，确保表格块进入最终上下文。
    #    必须置于 yield l2_candidates 之前：LLM 早启动与后续 agentic 二次召回合并都依赖此候选集。
    _intent_tables = _recall_intent_tables(kb, filter_standard, semantic_query, entities)
    if _intent_tables:
        merged_candidates = _inject_intent_tables(merged_candidates, _intent_tables)
    if _apply_table_boost(merged_candidates, semantic_query):
        merged_candidates.sort(key=lambda x: x.get("score", 0), reverse=True)

    # ── yield l2_candidates：重排后候选就绪，可启动 LLM ──
    yield ("l2_candidates", {"candidates": merged_candidates, "hint": hint})

    # ── rerank 已在召回阶段前置完成，此处直接透出重排后候选 ──
    yield ("rerank_done", {"candidates": merged_candidates})

    # ── 阶段 3：动态上下文选择 + 构建最终 context ──
    # 在构建 context 之前对候选列表本身做动态选择，
    # 确保 context 和 evidence 使用同一份过滤后的候选
    from retrieval.retriever import _select_context_candidates
    merged_candidates = _select_context_candidates(merged_candidates)

    context_parts = []
    hint_context = _format_hint_context(hint)
    if hint_context:
        context_parts.append(hint_context)
    merged_context = _format_merged_context(merged_candidates)
    if merged_context:
        context_parts.append(merged_context)
    context = "\n\n---\n\n".join(context_parts) if context_parts else None

    # LLM 日志延迟到响应完成后写入，确保时间戳与后端日志一致
    # （通过 final 事件将 context 传回给调用方，在 LLM 响应完成后记录）

    yield ("final", {"context": context, "hint": hint, "candidates": merged_candidates})


def _legacy_build_context_stream(
    query: str,
    vector_store_backend: str | None = None,
    kb_scope=None,
    skip_rerank: bool | None = None,
    enable_simple_rag: bool | None = None,
    enable_keyword_search: bool | None = None,
    enable_secondary_recall: bool | None = None,
) -> Generator[tuple[str, dict], None, None]:
    """降级路径：走原 build_context 同步流程，仅 yield final 事件。

    开关口径与主路径一致：skip_rerank 三态透传（build_context 内部统一解析，
    None=跟随全局），fast_mode=False 保证目录块二次召回等全局开关不被旁路。
    """
    from app.routers.query import build_context
    try:
        context, hint, merged_candidates = build_context(
            query, vector_store_backend=vector_store_backend, fast_mode=False,
            skip_rerank=skip_rerank,
            kb_scope=kb_scope,
            enable_simple_rag=enable_simple_rag,
            enable_keyword_search=enable_keyword_search,
            enable_secondary_recall=enable_secondary_recall,
        )
        yield ("final", {"context": context, "hint": hint, "candidates": merged_candidates})
    except Exception as e:
        logger.error(f"legacy build_context_stream 异常: {e}", exc_info=True)
        yield ("error", {"message": str(e)})
