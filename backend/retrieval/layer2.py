"""
Layer 2：语义向量检索 + Rerank
对应 Hierarchical_Retrieval_设计方案.md 第 7.4 节

流程：Query Embedding → ChromaDB Top-K → Rerank → 置信度评估
注意：本层只负责检索，不做 LLM 合成（合成由 retriever 统一调度）
"""
from __future__ import annotations

import logging
from typing import Any

from api.llm_client import get_client
from knowledge_base.models import RetrievalResult, StructuredHint
from retrieval.hybrid_search import keyword_search, reciprocal_rank_fusion
from vector_store import VectorStore, get_vector_store
from config import (
    VECTOR_TOP_K, RERANK_TOP_K, VECTOR_STORE_BACKEND,
    SIMILARITY_CUTOFF, L2_THRESHOLD,
    VECTOR_TOP_K_NO_STD, KEYWORD_TOP_K_NO_STD,
)

logger = logging.getLogger(__name__)

_vector_store: VectorStore | None = None


def _get_vector_store(backend: str | None = None) -> VectorStore:
    global _vector_store
    backend = backend or VECTOR_STORE_BACKEND
    if _vector_store is None:
        _vector_store = get_vector_store(backend, collection_name="pvc_u_clauses")
    return _vector_store


def search_layer2(
    query: str,
    *,
    kb=None,
    filter_meta: dict | None = None,
    hint: StructuredHint | None = None,
    vector_store: VectorStore | None = None,
    skip_rerank: bool = False,
    query_embedding: list[float] | None = None,
    embed_model: str | None = None,
    enable_keyword_search: bool | None = None,
) -> tuple[RetrievalResult | None, list[dict]]:
    """
    Layer 2 检索：向量召回 → Rerank → 置信度判断
    返回 (result_or_None, top_k_candidates)
      - result: 置信度达标时返回 RetrievalResult，否则 None
      - top_k_candidates: 始终返回候选列表（供 LLM 合成使用）
        格式: [{"text": str, "score": float, "meta": dict}, ...]

    新增 hint 参数：接收 L1 的结构化提示，对匹配候选进行加权。
    新增 skip_rerank 参数：为 True 时跳过 Rerank API 调用，直接用向量相似度
    分数 + 关键词 RRF 融合结果返回候选（用于多变体批量处理后再统一 rerank）。
    新增 query_embedding 参数：传入预计算的向量时跳过 embed_single 调用，避免重复 Embedding。
    新增 embed_model 参数：无预计算向量时按指定 Embedding 模型回退（多知识库作用域）。
    新增 enable_keyword_search 参数：关键词检索开关覆盖（None=跟随全局开关，
    True/False=强制开/关），由调用方（如检索上下文接口）按需透传。
    """
    llm = get_client()
    store = vector_store or _get_vector_store()

    # 1. Query 向量化（若已有预计算向量则直接复用，避免重复调用 Embedding API）
    if query_embedding is not None:
        query_vec = query_embedding
    else:
        try:
            if embed_model:
                from api.llm_client import get_client_for_embed
                query_vec = get_client_for_embed(embed_model).embed_single(query)
            else:
                query_vec = llm.embed_single(query)
        except Exception as e:
            logger.warning(f"  L2 Embedding 失败: {e}")
            return None, []

    # 2. 向量召回（ChromaDB/PolarDB 统一接口）
    # 无标准号（filter_meta is None）时扩大候选池，避免正确表格被语义 rerank 挤出
    vec_top_k = VECTOR_TOP_K if filter_meta else VECTOR_TOP_K_NO_STD
    try:
        raw = store.query(
            query_embedding=query_vec,
            n_results=vec_top_k,
            where=filter_meta,
        )
    except Exception as e:
        logger.warning(f"  L2 向量库查询失败: {e}")
        return None, []

    if not raw.get("ids") or not raw["ids"][0]:
        logger.debug("  L2 ChromaDB 无候选")
        return None, []

    ids       = raw["ids"][0]
    documents = raw["documents"][0]
    metadatas = raw["metadatas"][0]
    distances = raw["distances"][0]

    # 过滤相似度低于阈值的候选（ChromaDB cosine distance = 1 - similarity）
    candidates = [
        (doc, meta, dist)
        for doc, meta, dist in zip(documents, metadatas, distances)
        if (1.0 - dist) >= SIMILARITY_CUTOFF
    ]

    if not candidates:
        logger.debug("  L2 所有候选低于相似度阈值")
        return None, []

    if skip_rerank:
        # 跳过 Rerank API 调用，直接使用向量相似度分数（1.0 - distance）
        vector_candidates = [
            {
                "text":  doc,
                "score": 1.0 - dist,
                "meta":  meta,
            }
            for doc, meta, dist in candidates
        ]
        logger.info(f"  L2 skip_rerank: 直接使用向量分数（{len(vector_candidates)} 条候选）")
    else:
        docs_for_rerank = [c[0] for c in candidates]

        # 3. Rerank（二次排序，带缓存）
        from api.llm_client import rerank_cached
        reranked = rerank_cached(query, docs_for_rerank, top_k=RERANK_TOP_K)

        if not reranked:
            logger.debug("  L2 Rerank 返回空")
            return None, []

        # 记录 Rerank 分数（调试用）
        if reranked:
            top_scores = [f"{r['score']:.3f}" for r in reranked[:3]]
            logger.info(f"  L2 Rerank top3 分数: {', '.join(top_scores)}")

        # 4. 构建向量候选列表（含 meta，供 LLM 合成用）
        vector_candidates = []
        for r in reranked:
            meta = {}
            for doc, m, _ in candidates:
                if doc == r["text"]:
                    meta = m
                    break
            vector_candidates.append({
                "text":  r["text"],
                "score": r["score"],
                "meta":  meta,
            })

    # 4.5 关键词检索 + RRF 融合（同样应用文件过滤）
    filter_std = None
    if filter_meta:
        filter_std = filter_meta.get("standard_code")
    # 无标准号时扩大关键词候选池，让 BM25 精确命中标识符/表名的表格进入融合
    kw_top_k = VECTOR_TOP_K if filter_meta else KEYWORD_TOP_K_NO_STD
    keyword_candidates = keyword_search(
        query, kb, top_k=kw_top_k,
        filter_standard_code=filter_std,
        enable=enable_keyword_search,
    ) if kb else []
    if keyword_candidates:
        logger.info(f"  关键词检索命中 {len(keyword_candidates)} 条")

    # 无标准号时保留更多融合候选，供上层统一 rerank / force-include 使用
    fuse_top_k = RERANK_TOP_K * 2 if filter_meta else max(RERANK_TOP_K * 2, KEYWORD_TOP_K_NO_STD)
    fused_candidates = reciprocal_rank_fusion(
        vector_candidates, keyword_candidates, k=60.0, top_k=fuse_top_k
    )

    # 4.6 [新增] 强制把 L1 推断的 clause/table 加入候选池（或提升已存在候选分数）
    top_k_candidates = fused_candidates
    if hint:
        top_k_candidates = _force_include_inferred(kb, top_k_candidates, hint)

    # 4.7 [新增] 基于 L1 hint 对候选进行加权（在 force-include 之后，
    #     使 force-included 候选也能获得 clause/table 匹配加分）
    if hint:
        _apply_hint_weights(top_k_candidates, hint)

    # 加权/强制加入后重新排序
    top_k_candidates.sort(key=lambda x: x["score"], reverse=True)

    # 5. 选择最高分结果（使用加权后的 top_k_candidates）
    best      = top_k_candidates[0]
    score     = best["score"]
    best_doc  = best["text"]
    best_meta = best["meta"]

    # 6. 置信度评估
    confidence = _compute_confidence(score, best_meta)

    logger.info(f"  L2 检索完成（score={score:.3f}, conf={confidence:.2f}，"
                f"候选 {len(top_k_candidates)} 条）→ "
                f"{best_meta.get('standard_code','?')} "
                f"{best_meta.get('clause_id','') or best_meta.get('table_id','')}")

    if confidence < L2_THRESHOLD:
        # 低于阈值：不直接返回结果，但候选保留供 LLM 合成
        return None, top_k_candidates

    result = RetrievalResult(
        layer="L2",
        confidence=confidence,
        answer_text=best_doc,
        evidence={
            "type":          best_meta.get("type", ""),
            "standard_code": best_meta.get("standard_code", ""),
            "clause_id":     best_meta.get("clause_id", ""),
            "table_id":      best_meta.get("table_id", ""),
            "page_num":      best_meta.get("page_num", 0),
            "rerank_score":  score,
            "top_results":   [
                {"text": c["text"][:80], "score": c["score"]}
                for c in top_k_candidates[:3]
            ],
        },
    )
    return result, top_k_candidates


def _compute_confidence(rerank_score: float, meta: dict) -> float:
    """
    置信度 = 0.7 × rerank_score + 0.3 × evidence_completeness
    evidence_completeness: 有 standard_code + page_num 得满分
    """
    evidence_score = 0.0
    if meta.get("standard_code"):
        evidence_score += 0.5
    if meta.get("page_num"):
        evidence_score += 0.3
    if meta.get("clause_id") or meta.get("table_id"):
        evidence_score += 0.2
    return 0.7 * rerank_score + 0.3 * evidence_score


def _apply_hint_weights(candidates: list[dict], hint: StructuredHint) -> None:
    """
    根据 L1 hint 对 L2 候选进行加权/过滤：
    - 候选 clause_id 在推断列表中 → 加分
    - 候选 table_id 在推断列表中 → 加分
    - 候选 standard_code 与 hint 不一致 → 硬过滤（直接移除）
    """
    inferred_clauses = set(hint.inferred_clauses or [])
    inferred_tables  = set(hint.inferred_tables or [])
    # 多标准号场景：按允许集合放行，避免仅保留首个标准号的候选
    allowed_codes = hint.allowed_standard_codes()

    to_remove: list[int] = []
    for i, candidate in enumerate(candidates):
        meta = candidate.get("meta", {})
        score = candidate["score"]

        # clause 匹配加分
        if meta.get("clause_id") in inferred_clauses:
            score *= 1.15

        # table 匹配加分
        if meta.get("table_id") in inferred_tables:
            score *= 1.15

        # 标准号硬过滤：hint 明确指定标准时，移除不在允许集合内的候选（支持多标准号）
        if allowed_codes and meta.get("standard_code") not in allowed_codes:
            to_remove.append(i)
            continue

        # 限制分数上限，避免过度放大
        candidate["score"] = min(score, 1.0)

    # 从后往前删除，避免索引偏移
    for i in reversed(to_remove):
        candidates.pop(i)


def _force_include_inferred(
    kb,
    candidates: list[dict],
    hint: StructuredHint,
) -> list[dict]:
    """
    当 L1 给出 inferred_clauses / inferred_tables 时：
    - 若候选池中已存在对应文本 → 提升其分数至 force_include_score（仅当原分数更低时）
    - 若不存在 → 强制加入候选池，赋予较高基础分

    这样即使 Rerank 找到了条款但分数较低（如 RRF 融合后），
    也能通过 force-include 提升至合理水平。
    """
    if not hint.standard_code:
        return candidates

    FORCE_CLAUSE_SCORE = 0.80
    FORCE_TABLE_SCORE  = 0.85
    std_code = hint.standard_code

    # 构建文本→索引映射，便于查找和更新
    text_to_idx: dict[str, int] = {}
    for i, c in enumerate(candidates):
        text_to_idx[c.get("text", "")] = i

    # 处理推断的表格
    for tid in hint.inferred_tables or []:
        table = kb.table_index.get((std_code, tid))
        if not table:
            continue
        text = table.to_text()
        if text in text_to_idx:
            # 已存在：提升分数（仅当原分数更低时）
            idx = text_to_idx[text]
            if candidates[idx]["score"] < FORCE_TABLE_SCORE:
                candidates[idx]["score"] = FORCE_TABLE_SCORE
                logger.debug(f"  force-include 提升 {tid} 分数 → {FORCE_TABLE_SCORE}")
        else:
            # 不存在：强制加入
            candidates.append({
                "text": text,
                "score": FORCE_TABLE_SCORE,
                "meta": {
                    "type": "table",
                    "standard_code": std_code,
                    "table_id": tid,
                    "page_num": table.page_num,
                    "title": table.title,
                    "file_name": getattr(kb.documents.get(std_code), 'source_file', ''),
                    "l1_authoritative": True,  # L1-4: 标记为 L1 权威候选
                },
            })
            text_to_idx[text] = len(candidates) - 1

    # 处理推断的条款
    for cid in hint.inferred_clauses or []:
        clause = kb.clause_index.get((std_code, cid))
        if not clause:
            continue
        text = clause.to_text()
        if text in text_to_idx:
            # 已存在：提升分数（仅当原分数更低时）
            idx = text_to_idx[text]
            if candidates[idx]["score"] < FORCE_CLAUSE_SCORE:
                candidates[idx]["score"] = FORCE_CLAUSE_SCORE
                logger.debug(f"  force-include 提升 条款{cid} 分数 → {FORCE_CLAUSE_SCORE}")
        else:
            # 不存在：强制加入
            candidates.append({
                "text": text,
                "score": FORCE_CLAUSE_SCORE,
                "meta": {
                    "type": "clause",
                    "standard_code": std_code,
                    "clause_id": cid,
                    "page_num": clause.page_num,
                    "title": clause.title,
                    "file_name": getattr(kb.documents.get(std_code), 'source_file', ''),
                    "l1_authoritative": True,  # L1-4: 标记为 L1 权威候选
                },
            })
            text_to_idx[text] = len(candidates) - 1

    return candidates
