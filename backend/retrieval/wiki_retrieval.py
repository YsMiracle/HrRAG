from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from retrieval.wiki_contracts import WikiError, check_scope
from retrieval.wiki_store import _UNSET, source_digest

logger = logging.getLogger("HrRAG.wiki_retrieval")


def keep_allowed(candidates, allowed):
    return [candidate for candidate in candidates
            if candidate.get("meta", {}).get("standard_code") in allowed]


def build_restricted_context(query, route, service, request, fast_mode=False):
    from retrieval.retriever import _format_merged_context, _select_context_candidates

    check_scope(route.scope)
    warnings = route.routing["quality_warnings"]
    # agentic 二次召回已支持 Wiki 链路（wiki_api.secondary_recall：原始子query＋
    # 补充证据 keep_allowed/rehydrate 源校验＋两轮上下文整合≤30 条），
    # 不再标记 agentic_scope_not_supported
    if route.ambiguous or route.codes == ():
        return "", []
    top_k = getattr(request, "top_k", 30)
    if not 1 <= top_k <= 100:
        raise WikiError("wiki_top_k_out_of_range", 422)
    # 纯评分 Top K 后 codes=None：检索用原始 query（参考后缀不进语义查询/embedding/L1，
    # 消除标题词污染），路由 Top K 改由 reference_codes 确定性引导（加分＋缺失补召），
    # 保证前端路由展示与检索上下文组成一致；augmented_query 仅留作展示/对外接口。
    reference_codes = [item["code"] for item in (route.routing.get("selected_documents") or [])]
    # 请求级文档缓存：检索与 rehydrate 共享同一份原文，避免逐 code 重复全量加载 PG 文档
    doc_cache = {}
    # 源新鲜性基线（DB 钟，与 updated_at 同口径）：在任何源读取前记录，回答后
    # validate_sources 据此走 changed_since 库内轻校验快路径；不支持/失败 → 空串降级全量
    clock = getattr(service.sources.storage, "clock_now", None)
    object.__setattr__(route, "source_since", (clock() if clock is not None else None) or "")
    # registry＋禁用/墓碑快照一次读取，codes()/validate()/rehydrate/受限检索全程复用
    # （原先每 code 重复 3 读，5 文档×多轮校验累计数十次公网往返）
    registry, blocked = service.sources.access_snapshot()
    stage_started = time.monotonic()
    if route.codes is None and getattr(request, "method", "") == "SimpleRAG":
        from knowledge_base.simple_rag import search_simple_rag
        from vector_store import get_vector_store
        from config import SIMPLE_RAG_COLLECTION
        from retrieval.retriever import apply_reference_guidance, get_kb

        store = get_vector_store(getattr(request, "vector_store_backend", None),
                                 collection_name=SIMPLE_RAG_COLLECTION, suffix=route.scope.suffix)
        candidates = [dict(candidate, source="SimpleRAG") for candidate in
                      search_simple_rag(query, vector_store=store, embed_model=route.scope.embed_model)]
        candidates = apply_reference_guidance(candidates, reference_codes, get_kb(route.scope.suffix), query)
        allowed = set(service.sources.codes(registry=registry, blocked=blocked))
    elif route.codes is None:
        from app.routers.query import build_context
        from retrieval.retriever import (
            apply_reference_guidance, get_kb, _recall_intent_tables, _inject_intent_tables,
        )
        # 路由∥主检索并行预取（wiki_api.prepare 在路由决策前已提交同参 build_context，
        # 延迟参考引导）：软路由主召回不依赖路由结果，决策模型 ~2s 与向量召回重叠。
        # 预取失败/超时 → 回落同步 build_context，语义不变。
        prefetch = getattr(route, "_prefetch", None)
        pool = None
        if prefetch is not None:
            try:
                pool, semantic_query = prefetch.result(timeout=60)
            except Exception:
                pool = None
        if pool is not None:
            # 与 build_context 尾段同序：参考引导（加分＋缺失补召）→ 动态候选选择
            if reference_codes:
                kb = get_kb(route.scope.suffix)
                pool = apply_reference_guidance(pool, reference_codes, kb, semantic_query)
                # 软路由意图表定向召回：路由 Top K 提供允许标准集，按「请求属性词↔
                # 表列名/标题」补召路由标准的相关表格（密集数值表全局向量/BM25 难召回，
                # 软路由无硬过滤致 build_context 意图召回被禁用）。修复「选对标准却召回
                # 不到目标表」（如 PVC-U 平均外径和不圆度表4 被品牌 dn 规格表挤出）。
                # 纯内存枚举 kb.table_index，零额外 IO/嵌入调用。
                intent_tables = _recall_intent_tables(kb, reference_codes, semantic_query)
                if intent_tables:
                    pool = _inject_intent_tables(pool, intent_tables)
            # 路由自然排序优先＋保底覆盖：避免上下文聚焦单一文件（纯内存分组，零额外耗时）
            candidates = _select_context_candidates(pool, file_quota_codes=reference_codes)
        else:
            _, _, candidates = build_context(
                query, kb_scope=route.scope, vector_store_backend=getattr(request, "vector_store_backend", None),
                fast_mode=fast_mode,
                skip_rerank=getattr(request, "skip_rerank", None),
                enable_simple_rag=(False if getattr(request, "method", "") == "HrRAG" else
                                   getattr(request, "enable_simple_rag", None)),
                enable_keyword_search=getattr(request, "enable_keyword_search", None),
                enable_secondary_recall=getattr(request, "enable_secondary_recall", None),
                # 软路由：参考文件编码仅引导检索，不做硬过滤（硬过滤排除品牌样册等
                # 非 Top5 文件，且 WHERE 过滤触发向量库慢扫描，检索阶段 20s+）
                reference_only=True, reference_codes=reference_codes,
                file_quota_codes=reference_codes)
            # 预取回落路径同样补召路由标准的意图表（与预取路径同语义）
            if reference_codes:
                intent_tables = _recall_intent_tables(get_kb(route.scope.suffix), reference_codes, query)
                if intent_tables:
                    candidates = _inject_intent_tables(candidates, intent_tables)
        allowed = set(service.sources.codes(registry=registry, blocked=blocked))
    else:
        # 种子化 doc_cache：后续 _scoped_candidates/rehydrate/终检全复用，零重复全量拉取
        service.sources.validate(route.source_hashes, doc_cache=doc_cache, registry=registry, blocked=blocked)
        allowed = set(route.codes)
        candidates = _scoped_candidates(query, route, service, request, fast_mode=fast_mode,
                                        doc_cache=doc_cache, registry=registry, blocked=blocked)
    main_ms = (time.monotonic() - stage_started) * 1000
    candidates = keep_allowed(candidates, allowed)
    stage_started = time.monotonic()
    candidates = rehydrate_candidates(candidates, service, route.source_hashes, warnings,
                                      doc_cache=doc_cache, registry=registry, blocked=blocked)
    rehydrate_ms = (time.monotonic() - stage_started) * 1000
    # 终选同口径配额：rehydrate 后仍按路由文件均分（软路由 reference_codes 非空；
    # 显式/文件范围路径 reference_codes 为空 → 不启用配额，行为不变）
    candidates = _select_context_candidates(candidates, max_chunks=top_k,
                                            file_quota_codes=reference_codes)[:top_k]
    stage_started = time.monotonic()
    service.sources.validate(route.source_hashes, doc_cache=doc_cache, registry=registry, blocked=blocked)
    logger.info("wiki restricted retrieval: main=%.0fms rehydrate=%.0fms final_validate=%.0fms candidates=%d",
                main_ms, rehydrate_ms, (time.monotonic() - stage_started) * 1000, len(candidates))
    return _format_merged_context(candidates), candidates


def rehydrate_candidates(candidates, service, hashes, warnings, doc_cache=None,
                         registry=_UNSET, blocked=_UNSET):
    cache = doc_cache if doc_cache is not None else {}
    # 并行预取缺失 code（轻校验命中进程缓存零全量；冷 code 并行 1 次 fragment get/code），
    # 替代原先逐 code 串行 document()（每 code 4 次公网往返，5 文档串行 20s+）
    codes = list(dict.fromkeys(candidate.get("meta", {}).get("standard_code") for candidate in candidates))
    missing = [code for code in codes if code and code not in cache]
    errors = {}
    if missing:
        fetched, errors = service.sources.fetch_documents(missing, registry=registry, blocked=blocked)
        cache.update(fetched)
    documents, snapshots, output = {}, {}, []
    for candidate in candidates:
        meta = candidate.get("meta", {})
        code = meta.get("standard_code")
        if code not in documents:
            try:
                raw = cache.get(code)
                if raw is None:
                    if code in errors:
                        raise errors[code]
                    raw = service.sources.document(code, registry=registry, blocked=blocked)
                    cache[code] = raw
                current_hash = service.sources.digest(code, raw)
                if code in hashes and current_hash != hashes[code]:
                    raise WikiError("wiki_source_changed", 409)
                snapshots[code] = current_hash
                documents[code] = service.sources.structured(code, raw)
            except WikiError as exc:
                if code in hashes:
                    raise
                if exc.status_code == 503:
                    raise
                documents[code] = None
        document = documents[code]
        if document is None:
            continue
        item = None
        if meta.get("figure_id"):
            item = document.figures.get(meta["figure_id"])
        elif meta.get("table_id"):
            item = document.tables.get(meta["table_id"])
        elif meta.get("clause_id"):
            item = document.clauses.get(meta["clause_id"])
        if item is not None:
            text = item.to_text()
            meta = dict(meta, page_num=item.page_num, page_label=item.page_label,
                        title=getattr(item, "title", getattr(item, "caption", "")),
                        file_name=document.source_file)
        elif candidate.get("source") == "SimpleRAG":
            text = candidate.get("text", "").strip()
            if not text or not any(text in clause.text for clause in document.clauses.values()):
                if "simple_chunk_not_verified" not in warnings:
                    warnings.append("simple_chunk_not_verified")
                continue
        else:
            continue
        meta = dict(meta, standard_code=code, kb_id=service.scope.id, kb_name=service.scope.name,
                    file_name=document.source_file)
        output.append(dict(candidate, text=text, meta=meta))
    # snapshots 已并入 hashes；新鲜性由 build_restricted_context 随后统一 validate（避免此处再全量重读 PG）
    hashes.update(snapshots)
    return output


def _scoped_candidates(query, route, service, request, fast_mode=False, doc_cache=None,
                       registry=_UNSET, blocked=_UNSET):
    from knowledge_base.models import PageIndexKB
    from retrieval.layer1 import search_layer1
    from retrieval.layer2 import search_layer2
    from knowledge_base.simple_rag import search_simple_rag
    from vector_store import get_vector_store
    from retrieval.feature_flags import get_flag, resolve_skip_rerank
    from retrieval.retriever import (
        _recall_intent_tables, _handle_toc_secondary_search,
        _apply_overlap_boost, _apply_structural_penalty, _apply_table_boost, _unified_rerank,
    )
    from config import SIMPLE_RAG_COLLECTION

    scope = route.scope
    method = getattr(request, "method", "")
    simple_option = getattr(request, "enable_simple_rag", None)
    use_simple = method == "SimpleRAG" or (method != "HrRAG" and
                 (get_flag("simple_rag", True) if simple_option is None else simple_option))
    backend = getattr(request, "vector_store_backend", None)
    main_store = get_vector_store(backend, collection_name="pvc_u_clauses", suffix=scope.suffix) if method != "SimpleRAG" else None
    simple_store = get_vector_store(backend, collection_name=SIMPLE_RAG_COLLECTION, suffix=scope.suffix) if use_simple else None
    intent = route.routing["intent"]
    diameter = next((item["value"] for item in intent["conditions"] if item["kind"] == "outside_diameter"), None)

    def search_document(code):
        kb = PageIndexKB()
        raw = (doc_cache or {}).get(code)
        if raw is None:
            raw = service.sources.document(code, registry=registry, blocked=blocked)
            if doc_cache is not None:
                doc_cache[code] = raw
        document = service.sources.structured(code, raw)
        kb.add_standard(document)
        candidates = []
        if main_store is not None:
            _, layer2 = search_layer2(query, kb=kb, filter_meta={"standard_code": code}, hint=None,
                                     vector_store=main_store, skip_rerank=True, embed_model=scope.embed_model,
                                     enable_keyword_search=getattr(request, "enable_keyword_search", None))
            candidates.extend(dict(candidate, source="多级索引") for candidate in keep_allowed(layer2, {code}))
            for attribute in intent["attributes"] or [None]:
                entities = {"standard_code": code, "dn": diameter, "clause_id": intent["clause_id"], "attr": attribute}
                hint = search_layer1(kb, entities)
                for kind, refs, collection in (("clause", hint.inferred_clauses, document.clauses),
                                                ("table", hint.inferred_tables, document.tables)):
                    for ref in refs:
                        item = collection.get(ref)
                        if item:
                            candidates.append({"text": item.to_text(), "score": .8, "source": "多级索引",
                                               "meta": {"standard_code": code, kind + "_id": ref, "type": kind,
                                                        "page_num": item.page_num, "page_label": item.page_label,
                                                        "title": item.title, "file_name": document.source_file}})
            candidates.extend(keep_allowed(_recall_intent_tables(kb, code, query), {code}))
        if simple_store is not None:
            simple = search_simple_rag(query, filter_standard_code=code, vector_store=simple_store,
                                       skip_rerank=True, embed_model=scope.embed_model)
            candidates.extend(dict(candidate, source="SimpleRAG") for candidate in keep_allowed(simple, {code}))
        # fast_mode（流式）跳过 TOC 二次召回，对齐正常流式 build_context 提速契约
        if not fast_mode:
            candidates = _handle_toc_secondary_search(
                query, candidates, code, main_store if main_store is not None else simple_store,
                kb=kb if method != "SimpleRAG" else None, embed_model=scope.embed_model,
                enabled_override=False if method == "SimpleRAG" else getattr(request, "enable_secondary_recall", None))
        return keep_allowed(candidates, {code})

    with ThreadPoolExecutor(max_workers=min(4, len(route.codes))) as executor:
        groups = list(executor.map(search_document, route.codes))
    unique = {}
    for candidate in (candidate for group in groups for candidate in group):
        meta = candidate.get("meta", {})
        key = (meta.get("standard_code"), meta.get("clause_id"), meta.get("table_id"),
               meta.get("figure_id"), candidate.get("text"))
        if key not in unique or candidate.get("score", 0) > unique[key].get("score", 0):
            unique[key] = candidate
    candidates = list(unique.values())
    _apply_overlap_boost(candidates, query)
    _apply_structural_penalty(candidates)
    if not fast_mode and not resolve_skip_rerank(getattr(request, "skip_rerank", None)):
        candidates = _unified_rerank(query, candidates)
    _apply_table_boost(candidates, query)
    candidates.sort(key=lambda candidate: candidate.get("score", 0), reverse=True)
    return keep_allowed(candidates, set(route.codes))
