"""
混合检索组件：
- 基于 keyword_index 的轻量 BM25/TF-IDF 关键词检索
- 与向量检索结果进行 RRF 融合
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import pickle
import re
import threading
import zlib
from typing import Any

logger = logging.getLogger(__name__)

# keyword_index 构建锁：并发首次查询 / 启动预热线程可能同时触发构建，
# 用双检锁保证 ~29 万关键词的倒排索引只构建一次，避免重复 CPU 开销与竞态。
_KI_BUILD_LOCK = threading.Lock()

# 首查懒加载兜底的最长等待秒数：正常情况索引已由启动预热线程构建好，此路径
# 几乎不触发。仅当首问早于预热完成时，才短暂等待预热构建收尾；超过该阈值仍
# 未就绪，则本次查询降级为「仅向量检索」（返回空关键词结果），避免首问被
# 全量构建长时间阻塞。构建仍在后台/预热线程继续进行，后续查询即可命中。
# 曾设 20s：冷启动首问实测白等 20s 后仍降级（检索阶段 48s 的主因之一），
# 现缩至 3s：预热收尾通常秒级，等不到即快速降级，不牺牲首响应。
_KI_WAIT_SECONDS = 3.0

# BM25Index 复用缓存锁：_build_stats 会遍历全部关键词倒排表（百万级）统计
# doc_lengths / avg_dl，其结果只依赖 keyword_index、与具体 query 无关，却在每个
# query 变体、每次查询被重复重建（单请求 3~6 个变体 → 3~6 次全量遍历，纯 CPU 且
# 受 GIL 串行化，是关键词检索 ~7s 的主因）。用双检锁保证同一 keyword_index 只建一次。
_BM25_CACHE_LOCK = threading.Lock()

# keyword_index 磁盘缓存写互斥：同一时刻只允许一个后台写线程（避免预热与
# 懒加载并发重复序列化数百 MB 索引）；拿不到锁直接跳过（下次构建再写）。
_KI_CACHE_SAVE_LOCK = threading.Lock()


def _ki_cache_path():
    """磁盘缓存路径：随 embedding 版本后缀隔离（与 page_index 分片同目录）。"""
    from config import KB_DIR, get_embed_version_suffix
    return KB_DIR / f"keyword_index_cache{get_embed_version_suffix()}.pkl"


def _ki_fingerprint(kb) -> str:
    """内容指纹：覆盖 build_keyword_index 的全部输入（标题/类目/条款标题正文/
    表格标题列名行值[:100]/图注描述）。用 crc32 避免逐字分词，成本秒级；
    任何内容变更（含加载期后处理修复）都会使指纹变化 → 缓存失效重建。
    """
    h = hashlib.sha1()
    upd = h.update

    def crc(s: str) -> bytes:
        return str(zlib.crc32((s or "").encode("utf-8", "ignore"))).encode()

    for code in sorted(kb.documents):
        std = kb.documents[code]
        upd(code.encode("utf-8", "ignore"))
        upd(crc(std.title))
        upd(crc(std.category))
        for cid in sorted(std.clauses):
            c = std.clauses[cid]
            upd(cid.encode("utf-8", "ignore"))
            upd(crc(c.title))
            upd(crc(c.text))
        for tid in sorted(std.tables):
            t = std.tables[tid]
            upd(tid.encode("utf-8", "ignore"))
            upd(crc(t.title))
            for col in t.columns:
                upd(crc(col.name))
                upd(crc(col.unit))
            for row in t.rows[:100]:
                for val in row.values():
                    if isinstance(val, str):
                        upd(crc(val))
        for fid in sorted(getattr(std, "figures", {})):
            f = std.figures[fid]
            upd(fid.encode("utf-8", "ignore"))
            upd(crc(getattr(f, "caption", "")))
            upd(crc(getattr(f, "description", "")))
    return h.hexdigest()


def _ki_cache_load(path, fp: str):
    """读磁盘缓存；指纹不匹配/损坏返回 None（降级全量构建）。"""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict) or payload.get("fp") != fp:
        return None
    if not isinstance(payload.get("index"), dict):
        return None
    return payload


def _ki_cache_save_async(kb, path) -> None:
    """后台线程写缓存（指纹计算＋pickle 序列化不阻塞查询/预热收尾）。

    原子写：先写 .tmp 再 os.replace，避免进程中断留下半个文件。
    """
    if not _KI_CACHE_SAVE_LOCK.acquire(blocking=False):
        return

    def _run():
        try:
            index = kb.keyword_index
            bm25 = getattr(kb, "_bm25_cache", None)
            if not index or bm25 is None or bm25.keyword_index is not index:
                return  # KB 已重建/替换，本次快照作废
            fp = _ki_fingerprint(kb)
            payload = {"fp": fp, "index": index,
                       "doc_lengths": bm25.doc_lengths, "avg_dl": bm25.avg_dl}
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(payload, f, protocol=5)
            os.replace(tmp, path)
            logger.info(f"keyword_index 磁盘缓存已写入：{path.name}"
                        f"（{path.stat().st_size / 1e6:.0f}MB，下次启动秒级加载）")
        except Exception as e:
            logger.warning(f"keyword_index 磁盘缓存写入失败（不影响服务）: {e}")
        finally:
            _KI_CACHE_SAVE_LOCK.release()

    threading.Thread(target=_run, daemon=True, name="ki-cache-save").start()


def _load_or_build_keyword_index(kb) -> None:
    """优先加载磁盘缓存（指纹校验），未命中才全量构建（并后台写缓存）。

    调用方必须持有 _KI_BUILD_LOCK。旧实现每次重启都全量分词构建
    257 万关键词倒排索引（~156s CPU），期间首问只能降级仅向量；
    现重启命中缓存时跳过构建，BM25 统计也随缓存恢复（免 7s 全量遍历）。
    """
    path = _ki_cache_path()
    if path.exists():
        try:
            fp = _ki_fingerprint(kb)
            cached = _ki_cache_load(path, fp)
            if cached is not None:
                kb.keyword_index = cached["index"]
                kb._bm25_cache = BM25Index(
                    kb.keyword_index,
                    stats=(cached.get("doc_lengths") or {}, cached.get("avg_dl") or 0.0))
                logger.info(f"keyword_index 命中磁盘缓存：{len(kb.keyword_index)} 个关键词（跳过全量构建）")
                return
            logger.info("keyword_index 磁盘缓存指纹不匹配（内容已变更），重新构建")
        except Exception as e:
            logger.warning(f"keyword_index 磁盘缓存读取失败（降级全量构建）: {e}")
    from kb_framework.indexer import build_keyword_index
    logger.info("keyword_index 开始全量构建…")
    kb.keyword_index = build_keyword_index(kb)
    _get_cached_bm25(kb)  # 顺带构建 BM25 统计（随缓存一并持久化）
    _ki_cache_save_async(kb, path)


def prewarm_keyword_index(kb) -> int:
    """启动期后台预热 keyword_index：若尚未构建则同步构建并缓存到 kb。

    供 server.py lifespan 的后台守护线程调用，使首次用户查询前索引即就绪，
    消除「部署后首查触发延迟加载」的长耗时。返回构建后的关键词数量。
    线程安全：与首查懒加载路径共用 _KI_BUILD_LOCK，双检避免重复构建。
    预热同时构建 BM25 统计缓存（doc_lengths/avg_dl），使预热后首个真实
    请求也不必再付一次百万级倒排表的全量遍历成本。
    """
    if getattr(kb, "keyword_index", None) is not None:
        _get_cached_bm25(kb)  # 幂等：已缓存则直接命中，未缓存则构建一次
        return len(kb.keyword_index)
    with _KI_BUILD_LOCK:
        if kb.keyword_index is None:
            logger.info("keyword_index 启动预热：开始后台加载/构建…")
            _load_or_build_keyword_index(kb)
            logger.info(f"keyword_index 启动预热完成：{len(kb.keyword_index)} 个关键词")
        _get_cached_bm25(kb)  # 顺带预热 BM25 统计缓存
        return len(kb.keyword_index)


# ────────────────── 轻量 BM25 索引 ─────────────────────────────────────────

class BM25Index:
    """
    基于 keyword_index 构建的轻量 BM25 索引。
    不持久化，每次从 PageIndexKB.keyword_index 重建，保持与 KB 同步。
    """

    def __init__(self, keyword_index: dict[str, list[tuple[str, str]]] | None = None,
                 stats: tuple[dict, float] | None = None):
        self.keyword_index = keyword_index or {}
        self.avg_dl = 0.0
        self.doc_lengths: dict[tuple[str, str], int] = {}
        if stats is not None:
            # 磁盘缓存恢复的统计（与索引同指纹，免百万级倒排表全量遍历）
            self.doc_lengths, self.avg_dl = stats
        else:
            self._build_stats()

    def _build_stats(self) -> None:
        """计算每个文档的 term 频率和平均长度"""
        term_freq: dict[tuple[str, str], int] = {}
        for term, postings in self.keyword_index.items():
            for doc_id in postings:
                term_freq[doc_id] = term_freq.get(doc_id, 0) + 1

        if term_freq:
            self.avg_dl = sum(term_freq.values()) / len(term_freq)
        self.doc_lengths = term_freq

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """
        对 query 分词后查倒排索引，返回 BM25 打分的候选。
        返回格式: [{"id": (std_code, clause_or_table_id), "score": float}, ...]
        """
        tokens = _tokenize_query(query)
        if not tokens:
            return []

        scores: dict[tuple[str, str], float] = {}
        N = max(len(self.doc_lengths), 1)

        for token in tokens:
            postings = self.keyword_index.get(token, [])
            if not postings:
                continue

            df = len(set(postings))
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

            # 统计 token 在每个 doc 中的命中次数
            tf: dict[tuple[str, str], int] = {}
            for doc_id in postings:
                tf[doc_id] = tf.get(doc_id, 0) + 1

            for doc_id, freq in tf.items():
                dl = self.doc_lengths.get(doc_id, self.avg_dl) or 1.0
                score = idf * (freq * 2.0) / (freq + 1.2 * (0.25 + 0.75 * dl / self.avg_dl))
                scores[doc_id] = scores.get(doc_id, 0.0) + score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [{"id": doc_id, "score": score} for doc_id, score in ranked[:top_k]]


# ────────────────── 基于 keyword_index 的检索 ───────────────────────────────

def _tokenize_query(query: str) -> list[str]:
    """对 query 进行简单分词"""
    if not query:
        return []

    tokens = []
    # 中文 1-4 字
    for m in re.finditer(r'[\u4e00-\u9fff]{1,4}', query):
        seg = m.group(0)
        tokens.append(seg)
        for i in range(len(seg) - 1):
            tokens.append(seg[i:i + 2])

    # 英文/数字混合
    for m in re.finditer(r'[A-Za-z0-9][A-Za-z0-9./\-]*', query):
        tok = m.group(0).strip(". -")
        if len(tok) >= 2:
            tokens.append(tok.lower())

    for m in re.finditer(r'\d+(?:\.\d+)?', query):
        tokens.append(m.group(0))

    seen = set()
    result = []
    for t in tokens:
        t = t.strip().lower()
        if t and t not in seen:
            seen.add(t)
            result.append(t)
    return result


def _get_cached_bm25(kb) -> "BM25Index":
    """复用与 kb.keyword_index 绑定的 BM25Index，避免每次查询重建全量统计。

    以「缓存实例持有的 keyword_index 与 kb 当前 keyword_index 的同一性」为校验：
    keyword_index 被整体替换（构建/删除文档 → rebuild_indexes 置 None 后重建）时
    同一性失效 → 自动重建，杜绝脏缓存。BM25Index.search 全程只读不改，多线程共享安全。
    """
    cached = getattr(kb, "_bm25_cache", None)
    if cached is not None and cached.keyword_index is kb.keyword_index:
        return cached
    with _BM25_CACHE_LOCK:
        cached = getattr(kb, "_bm25_cache", None)
        if cached is not None and cached.keyword_index is kb.keyword_index:
            return cached
        bm25 = BM25Index(kb.keyword_index)
        kb._bm25_cache = bm25
        return bm25


def keyword_search(
    query: str,
    kb,
    top_k: int = 10,
    filter_standard_code: str | list | None = None,
    enable: bool | None = None,
) -> list[dict]:
    """
    使用 keyword_index 进行关键词检索，返回带文本和 meta 的候选。
    返回格式: [{"text": str, "score": float, "meta": dict}, ...]

    参数：
      filter_standard_code: 若指定，仅返回该标准的候选（硬过滤）；可传入列表支持多标准号
      enable: 关键词检索开关覆盖（三态）：
        - None（默认）：跟随全局功能开关 keyword_search（默认开启）——在线问答走此路径；
        - True：强制启用（旁路全局开关）——向量库不可用的应急降级路径用，
          避免「关键词关闭 + 向量库故障」时彻底无检索结果；
        - False：强制关闭（旁路全局开关）——检索上下文接口默认关闭关键词检索时传入。

    keyword_index 采用延迟加载策略：
      - None 表示尚未构建（rebuild_indexes 仅设哨兵，不立即构建）
      - 首次查询时自动触发 build_keyword_index 并缓存到 kb.keyword_index
    """
    # 关键词检索开关（三态）：False=强制关闭；None=跟随全局开关（默认开启）；
    # True=强制启用。关闭时直接返回空，不触发延迟加载/构建。
    if enable is False:
        return []
    if enable is None:
        from retrieval.feature_flags import get_flag
        if not get_flag("keyword_search", default=True):
            return []

    if kb.keyword_index is None:
        # 延迟加载兜底：正常已由启动预热线程构建；若预热未完成/未开启，
        # 首查在此按需处理。用有界等待的锁避免并发查询与预热线程重复构建，
        # 且不让首问被全量构建无限阻塞。
        acquired = _KI_BUILD_LOCK.acquire(timeout=_KI_WAIT_SECONDS)
        try:
            if acquired:
                # 拿到锁：预热已结束（索引非 None）或预热未启动，双检后由本次加载/构建。
                if kb.keyword_index is None:
                    logger.info("keyword_index 尚未构建，触发延迟加载...")
                    _load_or_build_keyword_index(kb)
            else:
                # 等待超时：预热线程正在构建但尚未完成。若此时仍无索引，
                # 本次降级为仅向量检索（返回空关键词结果），不阻塞首问。
                if kb.keyword_index is None:
                    logger.warning(
                        f"keyword_index 预热构建中（等待 {_KI_WAIT_SECONDS:.0f}s 未就绪），"
                        "本次查询降级为仅向量检索；后台构建完成后后续查询即恢复关键词检索"
                    )
                    return []
        finally:
            if acquired:
                _KI_BUILD_LOCK.release()

    if not kb.keyword_index:
        logger.debug("keyword_index 为空，跳过关键词检索")
        return []

    bm25 = _get_cached_bm25(kb)
    hits = bm25.search(query, top_k=top_k * 2)

    # 允许的标准号集合（支持传入单个 str 或列表，多标准号时按集合放行）
    allowed_std = None
    if filter_standard_code:
        allowed_std = (set(filter_standard_code)
                       if isinstance(filter_standard_code, (list, tuple, set))
                       else {filter_standard_code})

    candidates = []
    for hit in hits:
        std_code, doc_id = hit["id"]
        # 硬过滤：仅保留指定标准的候选（支持多标准号）
        if allowed_std and std_code not in allowed_std:
            continue
        text, meta = _resolve_doc_text_and_meta(kb, std_code, doc_id)
        if text:
            candidates.append({
                "text":  text,
                "score": hit["score"],
                "meta":  meta,
            })

    # 按分数排序并截断
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


def _resolve_doc_text_and_meta(kb, std_code: str, doc_id: str) -> tuple[str, dict]:
    """根据 (std_code, doc_id) 解析出文本和 meta"""
    if doc_id == "__doc__":
        std = kb.documents.get(std_code)
        if not std:
            return "", {}
        return std.to_text(), {
            "type": "document",
            "standard_code": std_code,
            "title": std.title,
        }

    # 优先查 table
    table = kb.table_index.get((std_code, doc_id))
    if table:
        return table.to_text(), {
            "type": "table",
            "standard_code": std_code,
            "table_id": doc_id,
            "page_num": table.page_num,
            "title": table.title,
        }

    # 再查 clause
    clause = kb.clause_index.get((std_code, doc_id))
    if clause:
        return clause.to_text(), {
            "type": "clause",
            "standard_code": std_code,
            "clause_id": doc_id,
            "page_num": clause.page_num,
            "title": clause.title,
        }

    # 最后查 figure（图片切块：VLM 图注 + 内容描述）
    figure = getattr(kb, "figure_index", {}).get((std_code, doc_id))
    if figure:
        return figure.to_text(), {
            "type": "figure",
            "standard_code": std_code,
            "figure_id": doc_id,
            "clause_id": getattr(figure, "clause_id", ""),
            "page_num": getattr(figure, "page_num", 0),
            "title": getattr(figure, "caption", ""),
        }

    return "", {}


# ────────────────── RRF 融合 ──────────────────────────────────────────────

def reciprocal_rank_fusion(
    vector_results: list[dict],
    keyword_results: list[dict],
    k: float = 60.0,
    top_k: int = 10,
    rerank_weight: float = 0.7,
    rrf_weight: float = 0.3,
) -> list[dict]:
    """
    对向量检索结果和关键词检索结果做加权融合。

    改进：向量候选保留原始 Rerank 分数（权重 0.7），
    RRF 排名分作为辅助（权重 0.3），避免 Rerank 分数被丢弃。
    关键词候选仅使用 RRF 排名分。
    """
    scores: dict[str, float] = {}
    metas: dict[str, dict] = {}

    # 向量候选：保留 Rerank 原始分数 + RRF 排名分
    for rank, r in enumerate(vector_results, start=1):
        text = r.get("text", "")
        if not text:
            continue
        rrf = 1.0 / (k + rank)
        real_score = r.get("score", 0.0)
        if real_score > 0:
            # 有 Rerank 分数：加权组合
            combined = rerank_weight * real_score + rrf_weight * rrf
        else:
            combined = rrf
        scores[text] = scores.get(text, 0.0) + combined
        if text not in metas:
            metas[text] = r.get("meta", {})

    # 关键词候选：仅使用 RRF 排名分
    for rank, r in enumerate(keyword_results, start=1):
        text = r.get("text", "")
        if not text:
            continue
        rrf = 1.0 / (k + rank)
        scores[text] = scores.get(text, 0.0) + rrf
        if text not in metas:
            metas[text] = r.get("meta", {})

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [
        {"text": text, "score": score, "meta": metas.get(text, {})}
        for text, score in ranked[:top_k]
    ]
