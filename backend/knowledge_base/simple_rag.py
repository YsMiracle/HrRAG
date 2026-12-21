"""
简单 RAG 知识库：固定规则切块 + 向量检索 + Rerank 精排

作为多级索引（PageIndex）的兜底知识库：
- 切块规则：从 page_index.json 提取全文，按 \n\n 分段，每 2 段合并为一个 chunk
- 独立存储：ChromaDB collection "pvc_u_simple"（与主库 "pvc_u_clauses" 隔离）
- 检索方式：向量召回 + Rerank 精排（无属性路由）
"""
from __future__ import annotations

import logging
import re
from typing import Any

from config import (
    SIMPLE_RAG_COLLECTION, SIMPLE_RAG_TOP_K, SIMILARITY_CUTOFF,
    SIMPLE_RAG_RERANK_TOP_K, SIMPLE_RAG_RERANK_CUTOFF,
)
import config
from vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)

_simple_store: VectorStore | None = None


# ────────────────── 切块 ────────────────────────────────────────────────────

def _clause_sort_key(cid: str) -> tuple:
    """
    将条款号转为可排序的元组，保证 4.10 排在 4.2 之后，附录排在数字条款之后。
    支持：数字条款（4 / 4.3 / 9.4.4）、附录（附录A / 附录A.1）、references、_fallback_*、_toc。

    【类型安全约束】所有分支一律返回「首元素为分组号、其后元素全为 int」的元组，
    杜绝 str 与 int 混比。历史 bug：部分老标准的条款号含 Unicode 上标/全角数字
    （如 '²'，str.isdigit() 为真但 int() 抛 ValueError），旧实现落入
    `except ValueError: return (1, cid)` 分支返回**字符串**元组，与附录/兜底块的
    (1, int) 比较时触发 TypeError: '<' not supported between instances of
    'str' and 'int'，导致整份文档构建失败。现改为数字段逐项 try/except 提取，永不返回字符串。
    """
    def _digits(parts) -> list:
        """提取数字段转 int；isdigit() 为真但 int() 抛错的 Unicode 上标/带圈数字跳过。"""
        out = []
        for p in parts:
            if p.isdigit():
                try:
                    out.append(int(p))
                except ValueError:
                    pass
        return out

    # 参考文献始终排最后
    if cid == "references":
        return (2, 0)
    # 目录页排在最前
    if cid == "_toc":
        return (-1, 0)
    # 兜底块按序号排在中部偏后
    if cid.startswith("_fallback_"):
        idx = _digits(cid.split("_")[-1:])
        return (1, idx[0] if idx else 0)
    # 附录
    if cid.startswith("附录"):
        suffix = cid[2:].strip()
        parts = []
        if suffix:
            # 字母部分
            if suffix[0].isalpha():
                parts.append(ord(suffix[0].upper()))
                rest = suffix[1:].lstrip(".").strip()
            else:
                rest = suffix
            parts.extend(_digits(rest.split(".")))
        return (1, 9000) + tuple(parts)
    # 数字条款（无法解析出数字时退化为 (0,)，仍为全 int 结构，绝不返回字符串）
    return (0,) + tuple(_digits(cid.split(".")))


def _extract_full_text(kb) -> list[tuple[str, str]]:
    """
    从 PageIndexKB 提取全文，返回 [(standard_code, text), ...]
    每个元素是一个标准的全部条款+表格文本拼接
    """
    results = []
    for std_code, std in kb.documents.items():
        parts = []
        # 条款（按标准层级排序，保证原始内容顺序）
        for cid, clause in sorted(std.clauses.items(), key=lambda x: _clause_sort_key(x[0])):
            text = clause.to_text()
            if text.strip():
                parts.append(text)
        # 表格
        for tid, table in sorted(std.tables.items()):
            text = table.to_text()
            if text.strip():
                parts.append(text)
        if parts:
            results.append((std_code, "\n\n".join(parts)))
    return results


def _chunk_by_double_newline(full_text: str, paragraphs_per_chunk: int = 2) -> list[str]:
    """
    按 \n\n 分段，每 paragraphs_per_chunk 段合并为一个 chunk
    """
    # 按 \n\n 分割（兼容连续多个 \n\n）
    raw_paragraphs = re.split(r'\n\n+', full_text)
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

    chunks = []
    for i in range(0, len(paragraphs), paragraphs_per_chunk):
        group = paragraphs[i:i + paragraphs_per_chunk]
        chunks.append("\n\n".join(group))
    return chunks


# ────────────────── 构建 ────────────────────────────────────────────────────

def _extract_fine_chunks(kb) -> list[tuple[str, str, dict]]:
    """
    细粒度切块：
    - 每个条款作为一个 chunk（过长则按段落拆分）
    - 每个表格作为一个 chunk（行数过多时每 10 行一组）
    - 短 chunk 按 \n\n 合并，避免过小
    返回 [(std_code, text, meta), ...]
    """
    results = []
    for std_code, std in kb.documents.items():
        file_name = std.source_file
        # 1. 条款级 chunk
        for cid, clause in sorted(std.clauses.items(), key=lambda x: _clause_sort_key(x[0])):
            text = clause.to_text()
            if not text.strip():
                continue
            # 过长则拆分
            sub_chunks = _chunk_by_double_newline(text, paragraphs_per_chunk=2)
            for sub_idx, sub_text in enumerate(sub_chunks):
                results.append((std_code, sub_text, {
                    "type": "clause_chunk",
                    "standard_code": std_code,
                    "file_name": file_name,
                    "clause_id": cid,
                    "page_num": clause.page_num,
                    "page_label": clause.page_label,
                    "sub_idx": sub_idx,
                }))

        # 2. 表格级 chunk（每 10 行一组）
        for tid, table in sorted(std.tables.items()):
            if not table.columns:
                continue
            header = f"【{std_code} {table.table_id}】{table.title}"
            rows_per_chunk = 10
            rows = table.rows
            for i in range(0, len(rows), rows_per_chunk):
                chunk_rows = rows[i:i + rows_per_chunk]
                lines = [header]
                lines.append(" | ".join(c.name for c in table.columns))
                for row in chunk_rows:
                    lines.append(" | ".join(str(row.get(c.name, "")) for c in table.columns))
                text = "\n".join(lines)
                results.append((std_code, text, {
                    "type": "table_chunk",
                    "standard_code": std_code,
                    "file_name": file_name,
                    "table_id": tid,
                    "page_num": table.page_num,
                    "page_label": table.page_label,
                    "row_start": i,
                }))

    # 3. 合并同一标准下的短 chunk（<80 字符）
    merged: list[tuple[str, str, dict]] = []
    buffer_text = ""
    buffer_meta: dict | None = None
    buffer_std = ""

    for std_code, text, meta in results:
        if len(text) < 80:
            if buffer_std == std_code:
                buffer_text += "\n\n" + text
                continue
            else:
                if buffer_text:
                    merged.append((buffer_std, buffer_text, buffer_meta))
                buffer_std = std_code
                buffer_text = text
                buffer_meta = meta
        else:
            if buffer_text:
                merged.append((buffer_std, buffer_text, buffer_meta))
                buffer_text = ""
                buffer_meta = None
                buffer_std = ""
            merged.append((std_code, text, meta))

    if buffer_text:
        merged.append((buffer_std, buffer_text, buffer_meta))

    return merged


def build_simple_rag_from_kb(
    kb,
    llm,
    rebuild: bool = False,
    vector_store: VectorStore | None = None,
    batch_size: int = 100,
    batch_delay: float = 0.0,
) -> None:
    """
    从 PageIndexKB 提取全文，按固定规则切块，嵌入向量库

    参数：
      kb:           PageIndexKB 实例
      llm:          LLMClient 实例（用于 Embedding）
      rebuild:      是否先删除旧集合/表
      vector_store: 可指定向量存储后端，否则使用全局默认
      batch_size:   每批嵌入的文本数量
      batch_delay:  批次间延时（秒）
    """
    store = vector_store or get_vector_store(config.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)

    if rebuild:
        try:
            store.reset()
            logger.info(f"已清空简单 RAG 集合 {store.collection_name}（rebuild 模式）")
        except Exception:
            pass

    # 细粒度切块
    chunks = _extract_fine_chunks(kb)
    all_chunks: list[str] = []
    all_ids: list[str] = []
    all_metas: list[dict] = []

    for idx, (std_code, text, meta) in enumerate(chunks):
        all_chunks.append(text)
        all_ids.append(f"simple:{std_code}:{idx}")
        all_metas.append(meta)

    if not all_chunks:
        logger.warning("简单 RAG：无可嵌入 chunk，跳过")
        return

    logger.info(f"简单 RAG：共 {len(all_chunks)} 个 chunk，开始嵌入...")

    # 并发 Embedding（速率受控），然后按批次顺序 upsert（checkpoint）
    import config as _cfg
    from concurrent.futures import ThreadPoolExecutor
    from infra.rate_limiter import get_embed_limiter

    eff_batch_size = batch_size or _cfg.EMBED_BATCH_SIZE
    max_workers = min(_cfg.EMBED_MAX_WORKERS, max(1, (len(all_chunks) + eff_batch_size - 1) // eff_batch_size))
    limiter = get_embed_limiter()

    batches = []
    for i in range(0, len(all_chunks), eff_batch_size):
        batches.append((i, all_chunks[i:i + eff_batch_size], all_ids[i:i + eff_batch_size], all_metas[i:i + eff_batch_size]))

    embeddings_by_idx: dict[int, list] = {}

    def _embed_batch(idx: int, batch_texts: list[str]) -> None:
        limiter.acquire()
        try:
            embeddings_by_idx[idx] = llm.embed(batch_texts)
        except Exception as e:
            logger.error(f"  简单 RAG 批次 {idx // eff_batch_size} 嵌入失败: {e}，随机向量降级")
            import random
            random.seed(42 + idx)
            embeddings_by_idx[idx] = [[random.random() for _ in range(1024)] for _ in batch_texts]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_embed_batch, idx, bt) for idx, bt, _, _ in batches]
        for f in futures:
            f.result()

    # 按批次顺序 upsert（checkpoint）
    for idx, batch_texts, batch_ids, batch_metas in batches:
        vecs = embeddings_by_idx.get(idx, [])
        try:
            store.upsert(
                ids=batch_ids,
                embeddings=vecs,
                documents=batch_texts,
                metadatas=batch_metas,
            )
        except Exception as e:
            logger.warning(f"  简单 RAG 批次 {idx // eff_batch_size} upsert 失败: {e}")

        completed = min(idx + eff_batch_size, len(all_chunks))
        logger.info(f"  简单 RAG 已嵌入 {completed}/{len(all_chunks)}（批次 {idx // eff_batch_size + 1}/{len(batches)}，workers={max_workers}）")

    logger.info(f"简单 RAG 向量库已构建 → {store.collection_name}（{store.count()} 条）")


# ────────────────── 检索 ────────────────────────────────────────────────────

def _get_vector_store(backend: str | None = None) -> VectorStore:
    global _simple_store
    backend = backend or config.VECTOR_STORE_BACKEND
    if _simple_store is None:
        _simple_store = get_vector_store(backend, collection_name=SIMPLE_RAG_COLLECTION)
    return _simple_store


def search_simple_rag(
    query: str,
    top_k: int = None,
    filter_standard_code: str | list | None = None,
    vector_store: VectorStore | None = None,
    query_embedding: list[float] | None = None,
    skip_rerank: bool = False,
    embed_model: str | None = None,
) -> list[dict]:
    """
    简单 RAG 向量检索 + Rerank，返回 top-k 候选

    流程：Query Embedding → 向量库 Top-K → 相似度过滤 → Rerank 精排 → 分数下限过滤
    返回格式: [{"text": str, "score": float, "meta": dict}, ...]

    参数：
      filter_standard_code: 若指定，仅检索该标准的 chunks（硬过滤）；可传入列表支持多标准号
      vector_store: 可指定向量存储后端，否则使用全局默认
      query_embedding: 预计算的查询向量，传入时跳过 embed_single 调用
      skip_rerank: 为 True 时跳过 Rerank，直接返回向量召回结果（用于统一 rerank）
      embed_model: 无预计算向量时按指定 Embedding 模型回退（多知识库作用域）
    """
    if top_k is None:
        top_k = SIMPLE_RAG_TOP_K

    from api.llm_client import get_client
    llm = get_client()

    # 1. Query Embedding（若已有预计算向量则直接复用，避免重复调用 Embedding API）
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
            logger.warning(f"  Simple RAG Embedding 失败: {e}")
            return []

    # 2. 向量召回（统一接口）
    store = vector_store or _get_vector_store()
    where = {"standard_code": filter_standard_code} if filter_standard_code else None

    try:
        raw = store.query(
            query_embedding=query_vec,
            n_results=top_k,
            where=where,
        )
    except Exception as e:
        logger.warning(f"  Simple RAG 向量库查询失败: {e}")
        return []

    if not raw.get("ids") or not raw["ids"][0]:
        return []

    documents = raw["documents"][0]
    metadatas = raw["metadatas"][0]
    distances = raw["distances"][0]

    # 3. 相似度过滤
    candidates = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        score = 1.0 - dist  # cosine distance → similarity
        if score >= SIMILARITY_CUTOFF:
            candidates.append({
                "text":  doc,
                "score": score,
                "meta":  meta,
            })

    if not candidates:
        return []

    # 4. Rerank 精排（二次排序）— skip_rerank 时跳过，直接返回向量召回结果
    if skip_rerank:
        logger.info(f"  Simple RAG: skip_rerank, 向量召回 {len(candidates)} 条")
        return candidates

    docs_for_rerank = [c["text"] for c in candidates]
    from api.llm_client import rerank_cached
    reranked = rerank_cached(query, docs_for_rerank, top_k=SIMPLE_RAG_RERANK_TOP_K)

    if not reranked:
        logger.debug("  Simple RAG Rerank 返回空，退回向量召回结果")
        return candidates

    # 记录 Rerank 分数（调试用）
    top_scores = [f"{r['score']:.3f}" for r in reranked[:3]]
    logger.info(f"  Simple RAG Rerank top3 分数: {', '.join(top_scores)}")

    # 5. 关联 meta + Rerank 分数下限过滤
    results = []
    for r in reranked:
        rerank_score = r.get("score", 0.0)
        if rerank_score < SIMPLE_RAG_RERANK_CUTOFF:
            continue
        # 通过文本匹配关联原始 meta
        meta = {}
        for c in candidates:
            if c["text"] == r["text"]:
                meta = c["meta"]
                break
        results.append({
            "text":  r["text"],
            "score": rerank_score,
            "meta":  meta,
        })

    logger.info(f"  Simple RAG: 向量召回 {len(candidates)} 条 → "
                f"Rerank 后 {len(results)} 条")
    return results