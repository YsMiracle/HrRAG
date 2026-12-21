"""检索路由补充召回（search_refs 联邦检索，零数据搬运）。

目标库注册表配置 search_refs: [{kb_id, codes}]（源库 + 文档编号白名单）后，
三条检索路径（retrieve / build_context / _stream_build_context）在统一 rerank
前调用本模块并行补充召回源库候选：
  - 按源库自身 Embedding 模型计算查询向量（跨 Embedding 模型库也可引用）；
  - L2 各变体（skip_rerank=True）+ SimpleRAG 并行召回，白名单硬过滤；
  - 候选剔除源库墓碑与 enabled=False 文档，每源库上限 10 条防稀释；
  - 打 meta.kb_id / kb_name / kb_suffix 来源标识，供溯源链路按源库解析。

召回仅单跳（不递归跟随被引用库的路由），环路天然无害；任何源库异常仅
log + 跳过，绝不影响主库问答（对齐项目降级兜底规范）。
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

# 每个源库补充召回候选上限（防跨库候选稀释主库上下文）
REF_RECALL_PER_SOURCE_LIMIT = 10


def _cand_key(c: dict) -> tuple:
    """候选去重键：(standard_code, chunk 标识)；无 chunk_idx 时回落文本前缀。"""
    m = c.get("meta") or {}
    idx = m.get("chunk_idx")
    if idx is not None and idx != "":
        return (m.get("standard_code", ""), "idx", str(idx))
    return (m.get("standard_code", ""), "txt", (c.get("text") or "")[:200])


def merge_ref_candidates(primary: list[dict], ref_candidates: list[dict]) -> list[dict]:
    """ref 候选并入主库 merged_candidates：按 (standard_code, chunk 标识) 去重，
    主库候选优先；后续统一 rerank 与 _select_context_candidates 自然裁剪。"""
    if not ref_candidates:
        return primary
    seen = {_cand_key(c) for c in primary}
    out = list(primary)
    for c in ref_candidates:
        k = _cand_key(c)
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out


def _blocked_codes(scope) -> set[str]:
    """源库不可见文档集合：删除墓碑 ∪ doc_meta enabled=False。
    读取失败时降级为不过滤（仅 log，不阻断召回）。"""
    try:
        from app.routers.knowledge_base import _load_tombstones, _load_doc_meta_scoped
        tombstones = _load_tombstones(scope.suffix)
        metadata = _load_doc_meta_scoped(scope.id)
        return set(tombstones) | {
            code for code, item in metadata.items()
            if isinstance(item, dict) and item.get("enabled") is False
        }
    except Exception as e:
        logger.warning(f"[ref-recall] 源库 {scope.id} 可见状态读取失败，跳过过滤: {e}")
        return set()


def _recall_one_ref(ref: dict, semantic_query: str, query_variants: list[str],
                    *, enable_simple_rag: bool, enable_keyword_search) -> list[dict]:
    """单个源库补充召回：白名单硬过滤 + L2 多变体 + SimpleRAG 并行。"""
    from app.kb_registry import get_entry, resolve_scope
    from api.llm_client import embed_cached
    from config import SIMPLE_RAG_COLLECTION
    from knowledge_base.simple_rag import search_simple_rag
    from retrieval.layer2 import search_layer2
    from retrieval.retriever import get_kb
    from vector_store import get_vector_store

    rid = (ref.get("kb_id") or "").strip()
    codes = {str(c).strip() for c in (ref.get("codes") or []) if str(c).strip()}
    if not rid or not codes:
        return []
    if not get_entry(rid):
        logger.info(f"[ref-recall] 源库已删除，跳过路由: {rid}")
        return []
    scope = resolve_scope(rid)
    allowed = sorted(codes - _blocked_codes(scope))
    if not allowed:
        logger.info(f"[ref-recall] 源库 {rid} 白名单文档均已删除/停用，跳过")
        return []

    kb = get_kb(scope.suffix)
    main_store = get_vector_store(None, collection_name="pvc_u_clauses", suffix=scope.suffix)
    simple_store = (get_vector_store(None, collection_name=SIMPLE_RAG_COLLECTION, suffix=scope.suffix)
                    if enable_simple_rag else None)

    # 查询向量按源库自身 Embedding 模型批量预计算（跨模型库可引用，缓存含模型 ID 不串）
    variant_vecs: dict[str, list[float] | None] = {}
    try:
        batch = embed_cached(query_variants, embed_model=scope.embed_model)
        variant_vecs = dict(zip(query_variants, batch))
    except Exception as e:
        logger.warning(f"[ref-recall] {rid} 查询向量预计算失败: {e}，各变体将自行降级调用")

    filter_meta = {"standard_code": allowed if len(allowed) > 1 else allowed[0]}
    collected: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        l2_futures = [
            executor.submit(
                search_layer2, qv, kb=kb, filter_meta=filter_meta,
                hint=None, vector_store=main_store, skip_rerank=True,
                query_embedding=variant_vecs.get(qv),
                embed_model=scope.embed_model,
                enable_keyword_search=enable_keyword_search,
            ) for qv in query_variants
        ]
        simple_future = None
        if simple_store is not None:
            simple_future = executor.submit(
                search_simple_rag, semantic_query,
                filter_standard_code=allowed, vector_store=simple_store,
                query_embedding=variant_vecs.get(semantic_query), skip_rerank=True,
                embed_model=scope.embed_model,
            )
        for future in l2_futures:
            try:
                _, candidates = future.result()
                for c in candidates or []:
                    c.setdefault("source", "多级索引")
                collected.extend(candidates or [])
            except Exception as e:
                logger.warning(f"[ref-recall] {rid} L2 变体召回失败，跳过: {e}")
        if simple_future is not None:
            try:
                for c in simple_future.result() or []:
                    c.setdefault("source", "SimpleRAG")
                    collected.append(c)
            except Exception as e:
                logger.warning(f"[ref-recall] {rid} SimpleRAG 召回失败，跳过: {e}")

    # 白名单 ∩ 源库可见 code 双保险（向量层已硬过滤，此处防融合引入越界候选）
    allowed_set = set(allowed)
    uniq: dict[tuple, dict] = {}
    for c in collected:
        if (c.get("meta") or {}).get("standard_code") not in allowed_set:
            continue
        k = _cand_key(c)
        if k not in uniq or c.get("score", 0) > uniq[k].get("score", 0):
            uniq[k] = c
    top = sorted(uniq.values(), key=lambda x: x.get("score", 0), reverse=True)[:REF_RECALL_PER_SOURCE_LIMIT]

    # 来源库标识：溯源链路（图片 kb_suffix / fileUrl kb_id / References）按源库解析
    for c in top:
        m = c.setdefault("meta", {})
        m["kb_id"] = scope.id
        m["kb_name"] = scope.name
        m["kb_suffix"] = scope.suffix
    logger.info(f"[ref-recall] {scope.id}({scope.name}) 补充召回 {len(top)} 条（白名单 {len(allowed)} 个文档）")
    return top


def recall_ref_candidates(query: str, semantic_query: str, query_variants: list[str],
                          primary_scope, *, enable_simple_rag: bool = True,
                          enable_keyword_search=None) -> list[dict]:
    """主库检索路由补充召回入口：读 search_refs，空则零开销返回 []。

    多源库 ThreadPoolExecutor 并行；任何源库异常仅 log + 跳过，绝不影响主库问答。
    返回候选已带 meta.kb_id/kb_name/kb_suffix 来源标识，调用方用
    merge_ref_candidates() 并入 merged_candidates 后走现有统一 rerank。
    """
    from app.kb_registry import get_search_refs
    try:
        refs = get_search_refs(getattr(primary_scope, "id", None))
    except Exception as e:
        logger.warning(f"[ref-recall] 检索路由读取失败，跳过补充召回: {e}")
        return []
    if not refs:
        return []

    sq = semantic_query or query
    variants = list(query_variants) if query_variants else [sq]
    out: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(4, len(refs))) as executor:
        futures = {
            executor.submit(
                _recall_one_ref, ref, sq, variants,
                enable_simple_rag=enable_simple_rag,
                enable_keyword_search=enable_keyword_search,
            ): ref for ref in refs
        }
        for future in as_completed(futures):
            ref = futures[future]
            try:
                out.extend(future.result())
            except Exception as e:
                logger.warning(f"[ref-recall] 源库 {ref.get('kb_id')} 补充召回失败，跳过: {e}")
    return out