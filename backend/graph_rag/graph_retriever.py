"""
图遍历检索模块
==============
独立的检索器，不修改现有 retrieval/retriever.py。

检索流程：
  1. 从 query 中提取种子节点（直接节点 ID / 标准号+条款号 / 标准号+表号 /
     hint 线索 / 关键词全文搜索兜底）
  2. 多跳扩展（depth=3，按 深度+查询亲和度 排序截断）
  3. 收集关联内容：检索期 join PageIndex，取条款正文 / 表格全行
     （图节点 description 仅有标题，正文必须回源 PageIndex）
  4. 中文感知相关度评分 + 排序截断
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

from graph_rag.config import (
    GRAPH_TRAVERSAL_DEPTH, GRAPH_TOP_K_ENTITIES, GRAPH_TOP_K_RESULTS,
    GRAPH_TOP_K_ENTITIES_NO_STD, GRAPH_TOP_K_RESULTS_NO_STD,
    GRAPH_RERANK_ENABLED, GRAPH_RERANK_CANDIDATES,
    GRAPH_RERANK_TIMEOUT, GRAPH_RERANK_MAX_CHARS,
)

logger = logging.getLogger(__name__)


# ── 标准号正则（GB/T、QB/T、HG/T 等） ──
_STD_CODE_RE = re.compile(
    r"[A-Z]{1,4}/T\s?\d{1,6}(?:\.\d{1,3})?(?:-\d{4})?",
    re.IGNORECASE,
)

# ── 直接节点 ID：std::子节点（如 "GB/T 39554.2-2020::表31"、"GB/T 39554.2-2020::5.13"） ──
# 子节点收紧为表号或层级号，避免 "::(...)" 贪婪吞掉整句（如 "::表31写了什么"）
_NODE_ID_RE = re.compile(
    r"([A-Z]{1,4}/T\s?\d{1,6}(?:\.\d{1,3})?(?:-\d{4})?)::(表\s*\d{1,3}|\d+(?:\.\d+)+)",
    re.IGNORECASE,
)

# ── 条款号："条款 5.13" / "第5.13条" / 裸层级号 "5.13" ──
_CLAUSE_NUM_RE = re.compile(r"(?:条款|第)\s*(\d+(?:\.\d+)+)\s*条?")
_BARE_NUM_RE = re.compile(r"(?<![\d.])(\d+\.\d+(?:\.\d+)*)(?![\d.])")

# ── 表号："表31" / "表 31" / "Table 31" ──
_TABLE_NUM_RE = re.compile(r"(?:表|Table)\s*(\d{1,3})", re.IGNORECASE)

# ── 字母数字标识符（WINDP48 / H0153A0000 / UN03000007 / C_is 等）──
# 内容型查表问题的主键列值常为此类标识符，是极强的表格定位信号。
_IDENT_TOKEN_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9]*[0-9][A-Za-z0-9_]*"   # 字母开头且含数字
    r"|[A-Za-z0-9]+_[A-Za-z0-9_]+"               # 含下划线的标识符
)


def _extract_ident_tokens(query: str) -> list[str]:
    """提取字母数字标识符 token（去标准号片段、去重、长度≥3）。

    这些标识符（如 WINDP48）在 _extract_keywords 的中文 2 字滑窗中会被
    噪声关键词挤出前排，永远无法命中表格全文；单独前置提取修复此缺陷。
    """
    # 去掉标准号，避免 "39554.2" 之类被误当标识符
    q = _STD_CODE_RE.sub(" ", query)
    tokens: list[str] = []
    for m in _IDENT_TOKEN_RE.finditer(q):
        tok = m.group(0)
        if len(tok) >= 3 and tok not in tokens:
            tokens.append(tok)
    return tokens[:6]


# ────────────────────────────────────────────────────────────────────────────
#  PageIndex 检索期缓存：图节点仅存标题，条款正文/表格行需回源 PageIndex
# ────────────────────────────────────────────────────────────────────────────

# ── 分片 store 实例缓存：KB 路径 → {"store": KbStore, "mtime": index.json mtime} ──
# 按路径键控（而非单槽 mtime），杜绝跨库切换时 mtime 碰撞串库；
# index 指纹变化（重建/增量落盘）→ 缓存失效重开。
_STORE_CACHE: dict[str, dict[str, Any]] = {}

# 旧单文件库整库缓存（仅非分片库使用；分片库一律走单文档懒加载，不再 materialize_full）
_kb_cache: dict[str, Any] = {"path": None, "kb": None, "mtime": None}


def _get_cached_store(kb_path):
    """按 KB 路径取分片 store（单文档 LRU 懒加载入口）。

    背景：materialize_full 一次性组装全库（千余文档，冷加载约 54s、内存数 GB），
    图谱构建期间内存压力下极易加载失败 → 异常被捕获返回 None → 全部证据
    降级为图节点标题（"检索到也答不出内容"的根因）。改用 store.get_doc
    单文档懒加载（毫秒级、LRU 限量），构建期间也能稳定回源全文。
    """
    from knowledge_base.page_index_store import open_store, _default_root
    index_fp = _default_root(kb_path) / "index.json"
    if not index_fp.exists():
        return None
    mtime = index_fp.stat().st_mtime
    key = str(kb_path)
    ent = _STORE_CACHE.get(key)
    if ent is not None and ent["mtime"] == mtime:
        return ent["store"]
    store = open_store(kb_path)
    _STORE_CACHE[key] = {"store": store, "mtime": mtime}
    return store


def _get_page_index_kb():
    """加载旧单文件 PageIndex KB（按 路径+mtime 缓存，重建后自动失效重载）。

    仅非分片库走此路径；分片库检索期回源一律用 _get_cached_store().get_doc()
    单文档懒加载，避免整库 materialize 的耗时与内存峰值。
    """
    try:
        import config as _cfg
        kb_path = _cfg.get_kb_json_path()
        from knowledge_base.page_index import _store_enabled
        if _store_enabled(kb_path):
            return None  # 分片库：调用方应走 _get_cached_store
        if not kb_path.exists():
            return None
        mtime = kb_path.stat().st_mtime
        if (_kb_cache["kb"] is not None and _kb_cache["path"] == str(kb_path)
                and _kb_cache["mtime"] == mtime):
            return _kb_cache["kb"]
        # 纯本地加载（不用 load_kb_merged）：图谱构建时已把云端合并结果
        # 物化写回本地文件，本地即完整；且避免检索时因云端 KV 网络不可达而挂起。
        from knowledge_base.page_index import load_kb
        kb = load_kb(kb_path)
        _kb_cache["kb"] = kb
        _kb_cache["path"] = str(kb_path)
        _kb_cache["mtime"] = mtime
        return kb
    except Exception as e:
        logger.warning(f"[graph-retrieve] PageIndex 加载失败（降级为图节点标题）: {e}")
        return None


# ── 外部引用文档跨库回源缓存：code → (时刻, std|None)，含未命中负缓存 ──
_REF_STD_CACHE: dict[str, tuple[float, Any]] = {}
_REF_STD_TTL = 60.0

# ── 云端单文档回源缓存：(库路径, code) → (时刻, std|None)，含未命中负缓存 ──
# 成功回源已物化本地分片，此缓存主要摊销「云端也没有」的负命中，
# 避免同一缺失文档在多跳证据节点上反复发起 KV 查询。
_CLOUD_DOC_CACHE: dict[tuple[str, str], tuple[float, Any]] = {}
_CLOUD_DOC_TTL = 60.0
_CLOUD_DOC_TIMEOUT = float(os.environ.get("GRAPH_CLOUD_DOC_TIMEOUT", "10"))


def _fetch_cloud_doc(kb_path, std_code: str):
    """本地分片缺失时按 code 从云端 KV 拉取单文档并物化到本地 store。

    根因场景：图谱经云端 KV 恢复到本地图谱文件（含全部文档节点），但
    PageIndex 分片未同步物化（本地仅少量文档）→ join 全部落空 → 证据
    降级为图节点标题（"检索到表4却只有标题无内容"）。此函数按需单文档
    回源（毫秒~秒级），不做整库 merge_cloud_shards（数百 MB 全量拉取），
    也不重建图谱。带硬超时 + 负缓存，云端不可达时快速降级不阻断检索。
    """
    key = (str(kb_path), std_code)
    now = time.monotonic()
    hit = _CLOUD_DOC_CACHE.get(key)
    if hit and now - hit[0] < _CLOUD_DOC_TTL:
        return hit[1]
    std = None
    try:
        from app.kb_meta_kv import kv_load, get_kv_key_page_index_doc_prefix
        # page_index_v4.json → "_v4"；page_index.json → ""（与 store.suffix 同口径）
        suffix = kb_path.stem[len("page_index"):]
        prefix = get_kv_key_page_index_doc_prefix(suffix)
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutTimeout
        # 硬超时兜底：KV 走远端 PG，网络挂起时不能拖死整条问答链路。
        # 不用 with（__exit__ 会 shutdown(wait=True) 抵消硬超时）。
        ex = ThreadPoolExecutor(max_workers=1)
        try:
            frag = ex.submit(kv_load, prefix + std_code).result(
                timeout=_CLOUD_DOC_TIMEOUT)
        except _FutTimeout:
            logger.warning(f"[graph-retrieve] 云端单文档回源超时（>{_CLOUD_DOC_TIMEOUT}s）: {std_code}")
            frag = None
        finally:
            ex.shutdown(wait=False)
        # 分片镜像格式 {"built_at", "doc"}；兼容裸 doc dict
        doc = None
        if isinstance(frag, dict):
            doc = frag.get("doc") if isinstance(frag.get("doc"), dict) else (
                frag if (frag.get("tables") or frag.get("clauses")) else None)
        if isinstance(doc, dict):
            from knowledge_base.page_index_store import _dict_to_std
            std = _dict_to_std(doc)
            # 物化本地分片（不再回镜像云端，避免抬高云端前缀版本）：
            # 后续 join / 表格种子扫描直接本地命中
            try:
                store = _get_cached_store(kb_path)
                if store is not None:
                    store.put_document(std_code, doc, mirror_kv=False)
                    logger.info(f"[graph-retrieve] 云端单文档回源并物化: {std_code}")
            except Exception as e:
                logger.warning(f"[graph-retrieve] 云端分片本地物化失败（仅本次内存生效）: {std_code}: {e}")
    except Exception as e:
        logger.warning(f"[graph-retrieve] 云端单文档回源失败: {std_code}: {e}")
    _CLOUD_DOC_CACHE[key] = (time.monotonic(), std)
    return std


def _get_std_document(std_code: str):
    """按标准号取 StructuredStandard：本库 PageIndex 优先，外部引用文档跨库回退。

    分片库走 store.get_doc 单文档懒加载（LRU，毫秒级），不再整库 materialize；
    本地分片缺失时按 code 云端 KV 单文档回源并物化（_fetch_cloud_doc）；
    旧单文件库仍走 load_kb 整库缓存。全品类库经 search_refs 引用的外部文件
    已入图（Standard 节点带 is_ref），但正文在源库；此处按 ref_docs 白名单
    跨库读取（60s 缓存摊销清单/分片开销），失败仅降级为图节点标题，不阻断检索。
    """
    if not std_code:
        return None
    try:
        import config as _cfg
        kb_path = _cfg.get_kb_json_path()
        from knowledge_base.page_index import _store_enabled
        if _store_enabled(kb_path):
            store = _get_cached_store(kb_path)
            if store is not None:
                std = store.get_doc(std_code)
                if std is not None:
                    return std
            # 本地分片缺失（云端构建/恢复后未物化）→ 云端单文档回源
            std = _fetch_cloud_doc(kb_path, std_code)
            if std is not None:
                return std
        else:
            kb = _get_page_index_kb()
            if kb is not None:
                std = kb.documents.get(std_code)
                if std is not None:
                    return std
            std = _fetch_cloud_doc(kb_path, std_code)
            if std is not None:
                return std
    except Exception as e:
        logger.warning(f"[graph-retrieve] PageIndex 回源失败（降级为图节点标题）: {std_code}: {e}")
    now = time.monotonic()
    hit = _REF_STD_CACHE.get(std_code)
    if hit and now - hit[0] < _REF_STD_TTL:
        return hit[1]
    std = None
    try:
        from graph_rag.ref_docs import get_ref_doc
        got = get_ref_doc(std_code)
        if got:
            std = got[0]
    except Exception as e:
        logger.debug(f"[graph-retrieve] 外部文档 {std_code} 跨库回源失败: {e}")
    _REF_STD_CACHE[std_code] = (now, std)
    return std


def graph_traverse_retrieve(
    query: str,
    hint: Any = None,
    doc_scope: dict | None = None,
) -> list[dict]:
    """图遍历检索入口。

    Args:
        query: 用户查询文本
        hint:  可选的 StructuredHint（来自 query_parser），提供标准号/品类/属性等线索
        doc_scope: 可选 Wiki 路由文档范围（契约对齐 wiki_router）：
            - codes: 显式 document_codes → 硬隔离（仅这些文档的证据，空结果不回退）
            - reference_codes: 软路由选中文档 → 仅引导（文档种子前置 + 评分加权），
              不硬过滤，避免路由偏差漏掉正确证据

    Returns:
        list[dict]，每条包含：
        - text: 检索到的文本（条款正文 / 表格文本）
        - source: {"standard_code", "clause_id" / "table_id", "type"}
        - score: 相关度得分（0-1）
        - traversal_path: 遍历路径（节点 ID 列表）

    非阻塞契约：图谱未就绪（冷启动云端下载/解析在途）时立即返回 []，
    由调用方降级文档通道（try_get_kg 后台加载，就绪后自动命中缓存）。
    """
    from graph_rag import try_get_kg, is_kg_available
    import time as _t

    if not is_kg_available():
        logger.info("知识图谱不可用，跳过图遍历检索")
        return []

    _t0 = _t.time()
    # 非阻塞取图：冷启动/解析在途时立即返回空走文档兜底，
    # 绝不让请求线程同步等待大图下载/解析（容器启动后图谱问答慢的根因之一）。
    kg = try_get_kg()
    if kg is None:
        logger.info("[graph-retrieve] 图谱未就绪（后台加载中），本次跳过图遍历检索")
        return []
    _t_kg = _t.time()

    # ── Wiki 路由范围解析：显式 codes 硬隔离 / reference_codes 软引导 ──
    scope_codes: set[str] = set()
    ref_codes_norm: set[str] = set()
    if doc_scope:
        scope_codes = {_norm_std(c) for c in (doc_scope.get("codes") or []) if c}
        ref_codes_norm = {_norm_std(c) for c in (doc_scope.get("reference_codes") or []) if c}
    hard_scope = bool(scope_codes)

    # ── 1. 提取种子实体 ──
    seed_nodes = _extract_seed_nodes(kg, query, hint)
    # 路由文档种子前置：使多跳扩展覆盖路由选中/指定文档的条款与表格
    guided = scope_codes or ref_codes_norm
    if guided:
        doc_seeds = [
            n for n in kg.get_nodes_by_type("Standard")
            if _norm_std(n) in guided and kg.graph.nodes[n].get("built")
        ]
        seed_nodes = list(dict.fromkeys(doc_seeds + seed_nodes))
    _t_seed = _t.time()
    if not seed_nodes:
        logger.info(f"[graph-retrieve] 未找到种子节点，返回空 | query={query!r} | "
                    f"get_kg={(_t_kg-_t0)*1000:.0f}ms seed={(_t_seed-_t_kg)*1000:.0f}ms")
        return []

    logger.debug(f"图遍历: 种子节点 {seed_nodes}")

    # ── 检索标准隔离：query 显式指定标准号时，限定证据仅来自这些标准 ──
    # 多跳扩展会经共享的 Category/Attribute 枢纽节点串到其他标准的条款/表格，
    # 导致「问 A 标准却混入 B 标准数据」（如问 QB/T 1916 壁厚却混入 GB/T 18477.1）。
    # 当 query 明确给出标准号时，解析为图谱真实 Standard 节点并据此过滤收集结果。
    restrict_std = _query_std_isolation_set(kg, query)
    if hard_scope:
        # Wiki 显式文档范围：硬隔离优先于 query 标准号解析（范围已经路由校验）
        restrict_std = set(scope_codes)
    if restrict_std:
        logger.debug(f"图遍历: 检索标准隔离已启用，仅保留 {restrict_std}")

    # ── 无标准号判定：query 未显式给出标准号（restrict_std 为空）→ 放大证据面 ──
    no_std = not restrict_std
    top_k_entities = GRAPH_TOP_K_ENTITIES_NO_STD if no_std else GRAPH_TOP_K_ENTITIES
    top_k_results = GRAPH_TOP_K_RESULTS_NO_STD if no_std else GRAPH_TOP_K_RESULTS

    # ── 2. 多跳扩展（带查询亲和度排序） ──
    # 门控：仅无标准号时把标识符前置到关键词并作为相关度评分强信号；带标号保持原样。
    if no_std:
        ident_tokens = _extract_ident_tokens(query)
        keywords = list(dict.fromkeys(ident_tokens + _extract_keywords(query)))
    else:
        ident_tokens = []
        keywords = _extract_keywords(query)
    # 遍历深度：运行时优先读 KV（后台可调），降级到 config 默认值
    from graph_rag.graph_build_config import get_param
    depth = get_param("graph_traversal_depth", GRAPH_TRAVERSAL_DEPTH)
    expanded = _multi_hop_expand(
        kg, seed_nodes, depth, top_k_entities, keywords
    )
    _t_expand = _t.time()

    # ── 3. 收集关联内容（join PageIndex 取正文/表格行） ──
    results = _collect_content(kg, expanded, query, keywords, set(seed_nodes),
                               restrict_std=restrict_std,
                               priority_tokens=(ident_tokens or None),
                               hard_scope=hard_scope)
    _t_collect = _t.time()

    # ── 3b. Wiki 软路由引导：路由选中文档的证据加权（不硬过滤，契约对齐）──
    if ref_codes_norm and not hard_scope:
        for r in results:
            if _norm_std(r["source"].get("standard_code", "")) in ref_codes_norm:
                r["score"] = min(1.0, r["score"] * 1.2 + 0.05)

    # ── 4. 启发式排序（关键词/亲和度打分）──
    results.sort(key=lambda x: -x["score"])

    # ── 5. Rerank（可选）：对启发式 top-N 候选调用 rerank 模型统一重排 ──
    #    图谱检索原仅用启发式打分；开启后与主模块一致，用 rerank 模型对证据重排，
    #    使进入图谱问答上下文的证据排序更贴合语义相关度。
    _n_before_rerank = len(results)
    if GRAPH_RERANK_ENABLED and results:
        results = _rerank_graph_results(query, results[:GRAPH_RERANK_CANDIDATES])
    _t_end = _t.time()

    final = results[:top_k_results]
    logger.info(
        "[graph-retrieve] 检索完成 | "
        f"no_std={no_std} seeds={len(seed_nodes)} expanded={len(expanded)} "
        f"collected={_n_before_rerank} returned={len(final)} rerank={GRAPH_RERANK_ENABLED} | "
        f"耗时 get_kg={(_t_kg-_t0)*1000:.0f}ms seed={(_t_seed-_t_kg)*1000:.0f}ms "
        f"expand={(_t_expand-_t_seed)*1000:.0f}ms collect={(_t_collect-_t_expand)*1000:.0f}ms "
        f"rerank+sort={(_t_end-_t_collect)*1000:.0f}ms total={(_t_end-_t0)*1000:.0f}ms"
    )
    return final


def _rerank_graph_results(query: str, results: list[dict]) -> list[dict]:
    """调用 rerank 模型对图遍历候选重排（与主模块排序口径一致）。

    - 以候选 text（截断至 GRAPH_RERANK_MAX_CHARS）送入 rerank（带缓存），按 relevance_score 降序重排；
    - 对延迟敏感的交互问答路径：传入硬超时 GRAPH_RERANK_TIMEOUT 且禁用 LLM 退化
      （避免 rerank 端点慢/不可用时退化为耗时数分钟的 LLM 重排，卡死整条问答）；
    - rerank 失败/超时/返回空时回退到传入的启发式顺序，保证检索不中断；
    - 保留原启发式分到 heuristic_score，便于调试对比。
    """
    if not results:
        return results
    # 截断送入 rerank 的文本：图谱证据多为完整表格，过长会放大载荷与延迟；
    # 仅影响相关度排序，答题上下文仍用完整原文。
    docs = [(r.get("text", "") or "")[:GRAPH_RERANK_MAX_CHARS] for r in results]
    from api.llm_client import rerank_cached
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutTimeout
    # 硬超时兑底：HTTP 层 timeout 叠加连接池重试仍可能超限，用线程池给绝对上限。
    # 不用 with（其 __exit__ 会 shutdown(wait=True) 阻塞等待挂起任务，抵消硬超时），
    # 改为 finally 中 shutdown(wait=False)，超时后立即回退，遗留线程自行结束。
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(
            rerank_cached, query, docs, len(docs),
            timeout=GRAPH_RERANK_TIMEOUT, llm_fallback=False,
        )
        reranked = fut.result(timeout=GRAPH_RERANK_TIMEOUT + 5)
    except _FutTimeout:
        logger.warning(
            f"[graph-retrieve] rerank 超时（>{GRAPH_RERANK_TIMEOUT}s），回退启发式排序")
        return results
    except Exception as e:
        logger.warning(f"[graph-retrieve] rerank 调用失败，回退启发式排序: {e}")
        return results
    finally:
        ex.shutdown(wait=False)
    if not reranked:
        return results
    out: list[dict] = []
    for item in reranked:
        idx = item.get("index")
        if idx is None or not (0 <= idx < len(results)):
            continue
        r = dict(results[idx])
        r["heuristic_score"] = r.get("score", 0.0)
        r["score"] = float(item.get("score", 0.0))
        out.append(r)
    if not out:
        return results
    out.sort(key=lambda x: -x["score"])
    logger.info(f"[graph-retrieve] rerank 完成：{len(out)} 条候选，top score {out[0]['score']:.3f}")
    return out



def _extract_seed_nodes(kg, query: str, hint: Any = None) -> list[str]:
    """从查询中提取种子节点。

    策略（按优先级）：
    1. 直接节点 ID（"GB/T xxx::表31"）→ has_node 精确匹配
    2. 标准号 + 条款号（"条款 5.13"/裸层级号）→ 组合节点 ID 匹配
    3. 标准号 + 表号（"表31"/"Table31"）→ 组合节点 ID 匹配（含常见变体）
    4. hint 中的标准号/品类/属性/条款 → 精确匹配
    5. 关键词全文搜索（兜底，search_nodes 已支持 title/description 匹配）
    """
    seeds: list[str] = []
    std_codes: list[str] = []

    # ── 正则提取标准号（解析为图谱真实节点 ID，保留 "GB/T " 空格） ──
    for m in _STD_CODE_RE.findall(query):
        for sc in _resolve_std_node(kg, m):
            if sc not in std_codes:
                std_codes.append(sc)
            if kg.graph.has_node(sc):
                seeds.append(sc)

    # ── 1. 直接节点 ID（std::子节点） ──
    for std_m, sub in _NODE_ID_RE.findall(query):
        sub_norm = sub.replace(" ", "")
        tn = re.match(r"^表?(\d{1,3})$", sub_norm)
        for sc in _resolve_std_node(kg, std_m):
            if sc not in std_codes:
                std_codes.append(sc)
            candidates = [f"{sc}::{sub}", f"{sc}::{sub_norm}"]
            if tn:
                candidates.append(f"{sc}::表{tn.group(1)}")
            for cand in candidates:
                if kg.graph.has_node(cand):
                    seeds.append(cand)
                    break

    # ── 2. 条款号（"条款 5.13" / "第5.13条" / 裸层级号） ──
    clause_nums: list[str] = []
    for m in _CLAUSE_NUM_RE.findall(query):
        if m not in clause_nums:
            clause_nums.append(m)
    # 裸层级号兜底：过滤掉标准号自身携带的数字（如 "39554.2"）
    std_digits = set()
    for sc in std_codes:
        std_digits.update(re.findall(r"\d+(?:\.\d+)*", sc))
    for m in _BARE_NUM_RE.findall(query):
        if m not in clause_nums and m not in std_digits:
            clause_nums.append(m)
    if clause_nums and std_codes:
        for sc in std_codes:
            for cn in clause_nums:
                nid = f"{sc}::{cn}"
                if kg.graph.has_node(nid):
                    seeds.append(nid)

    # ── 3. 表号（"表31" / "Table 31"） ──
    table_nums = _TABLE_NUM_RE.findall(query)
    if table_nums and std_codes:
        for sc in std_codes:
            for tn in table_nums:
                for tid in (f"表{tn}", f"表 {tn}", f"Table{tn}", f"Table {tn}"):
                    nid = f"{sc}::{tid}"
                    if kg.graph.has_node(nid):
                        seeds.append(nid)
                        break

    # ── 4. hint 精确线索 ──
    if hint:
        std_code = getattr(hint, "standard_code", None)
        if std_code and kg.graph.has_node(std_code):
            seeds.append(std_code)
            if std_code not in std_codes:
                std_codes.append(std_code)

        category = getattr(hint, "category", None)
        if category:
            cat_results = kg.search_nodes(category, node_type="Category", limit=3)
            seeds.extend(r["id"] for r in cat_results)

        attr = getattr(hint, "attr", None)
        if attr:
            attr_results = kg.search_nodes(attr, node_type="Attribute", limit=3)
            seeds.extend(r["id"] for r in attr_results)

        for cid in getattr(hint, "inferred_clauses", []):
            for sc in std_codes:
                clause_id = f"{sc}::{cid}"
                if kg.graph.has_node(clause_id):
                    seeds.append(clause_id)

    # ── 5. 关键词全文搜索（兜底：中文语义查询无标准号/条款号时） ──
    keywords = _extract_keywords(query)
    # 门控：仅「无标准号」（未从 query 解析出任何标准号）时启用标识符/表名前置放大，
    # 带标号链路完全保持原有关键词与种子行为，杜绝回归。
    no_std_seed = not std_codes
    if no_std_seed:
        # 字母数字标识符（WINDP48 等）前置：修复其被中文 2 字滑窗噪声挤出前排的缺陷
        ident_tokens = _extract_ident_tokens(query)
        # hint 可能携带 table_title / key_value（无标准号时由 LLM 抽取），一并作为强信号前置
        hint_tokens: list[str] = []
        if hint is not None:
            for _attr in ("table_title", "key_value"):
                _v = getattr(hint, _attr, None)
                if _v and isinstance(_v, str) and len(_v.strip()) >= 2:
                    hint_tokens.append(_v.strip())
        # 优先级：标识符 > hint 表名/主键 > 常规关键词
        priority_kws = list(dict.fromkeys(ident_tokens + hint_tokens))
        ordered_kws = list(dict.fromkeys(priority_kws + keywords))

        if not seeds:
            for kw in ordered_kws[:8]:
                results = kg.search_nodes(kw, limit=3)
                seeds.extend(r["id"] for r in results)

        # ── 6. PageIndex 表格内容种子（内容型查表：材料名/属性值直接命中 Table） ──
        seeds.extend(_table_content_seeds(kg, ordered_kws, limit_per_kw=6,
                                          priority_tokens=priority_kws))
    else:
        if not seeds:
            for kw in keywords[:5]:
                results = kg.search_nodes(kw, limit=3)
                seeds.extend(r["id"] for r in results)
        seeds.extend(_table_content_seeds(kg, keywords))

    # 去重保序
    return list(dict.fromkeys(seeds))


def _resolve_std_node(kg, raw: str) -> list[str]:
    """将正则捕获的标准号解析为图谱中真实存在的 Standard 节点 ID。

    图谱节点 ID 采用 PageIndex 的 key 形式（如 "GB/T 39554.2-2020"，/T 后带空格），
    而用户输入可能带/不带空格。逐一尝试变体 has_node，避免空格归一化导致失配。
    """
    up = raw.upper().strip()
    variants = [up, up.replace(" ", "")]
    m = re.match(r"([A-Z]{1,4}/T)\s*(.+)", up)
    if m:
        variants.append(f"{m.group(1)} {m.group(2)}")
    # 去重保序
    seen = []
    for v in variants:
        if v not in seen:
            seen.append(v)
    hit = [v for v in seen if kg.graph.has_node(v)]
    if hit:
        return hit
    # 节点不存在时降级为 Standard 模糊搜索
    for v in seen:
        res = kg.search_nodes(v, node_type="Standard", limit=2)
        if res:
            return [r["id"] for r in res]
    return seen[:1]  # 均未命中：返回首选变体供后续组合尝试


def _norm_std(code: str) -> str:
    """标准号归一化：去空格、转大写，用于隔离比对。"""
    return (code or "").upper().replace(" ", "")


def _query_std_isolation_set(kg, query: str) -> set[str]:
    """从 query 提取显式标准号并解析为图谱真实 Standard 节点，返回归一化隔离集合。

    仅当 query 明确写出标准号（如「QB/T 1916-2004 的…」「GB/T 10002.1 表5…」）时才启用
    隔离；返回空集表示不隔离（保持原有多标准召回行为）。用图谱真实节点 ID 而非原始输入，
    可自动补全年份/空格差异（QB/T 1916 → QB/T 1916-2004）。
    """
    iso: set[str] = set()
    for m in _STD_CODE_RE.findall(query):
        for sc in _resolve_std_node(kg, m):
            if kg.graph.has_node(sc):
                iso.add(_norm_std(sc))
    return iso


def _std_in_isolation(std_code: str, restrict_std: set[str]) -> bool:
    """判断节点标准号是否落在隔离集合内（容忍年份缺失的前缀差异）。"""
    if not restrict_std:
        return True
    n = _norm_std(std_code)
    if not n:
        return False
    if n in restrict_std:
        return True
    for r in restrict_std:
        # 前缀容忍：query 写 "QB/T1916" 而节点为 "QB/T1916-2004"（反之亦然）
        if n.startswith(r) or r.startswith(n):
            return True
    return False


_STOPWORDS = {
    "的", "是", "在", "和", "与", "或", "什么", "哪些", "哪个", "如何",
    "怎么", "多少", "要求", "规定", "标准", "需要", "请", "有", "写了",
    "可以", "不", "了", "吗", "呢", "个", "中", "上", "下", "内容",
    "针对", "关于", "有哪些", "是什么", "条款", "查询", "告诉", "列出",
    "说明", "包含", "包括", "是否", "以及", "对于",
}


def _extract_keywords(query: str) -> list[str]:
    """中文感知的关键词提取。

    1. 按标点/空格切分
    2. 过滤停用词与标准号片段
    3. 长片段再按停用词二次切分；仍过长的生成 2 字滑窗子词
       （子串匹配下短词命中率更高，如"表面缺陷针对弹簧钢丝表面"
       → "表面缺陷"/"弹簧钢丝"/"表面"）
    4. 完整词段（≥3字）整体前置于 2 字滑窗噪声：长品名拆出的滑窗
       （"给水"/"水用"/"用硬"…）会把真正的属性词（"平均外径"/"不圆度"）
       挤出 keywords[:8] 种子扫描窗口，导致目标表格/条款无法被种子化。
    """
    # 去掉标准号与直接节点 ID，避免产生无意义关键词
    q = _NODE_ID_RE.sub(" ", query)
    q = _STD_CODE_RE.sub(" ", q)
    parts = re.split(r"[，。？！、\s,\?!:：;；]+", q)
    primary: list[str] = []   # 完整词段（含 2 字独立短词）
    windows: list[str] = []   # 长词段的 2 字滑窗子词（噪声，置后）
    stop_pat = "|".join(sorted(_STOPWORDS, key=len, reverse=True))
    for part in parts:
        part = part.strip()
        if not part or part in _STOPWORDS or len(part) < 2:
            continue
        # 长片段按停用词二次切分
        if len(part) > 6:
            subs = [s for s in re.split(f"(?:{stop_pat})", part) if s and s not in _STOPWORDS]
        else:
            subs = [part]
        for sub in subs:
            if len(sub) < 2 or sub in _STOPWORDS:
                continue
            primary.append(sub)
            if len(sub) > 6:
                # 2 字滑窗，提升子串命中率
                windows.extend(sub[i:i + 2] for i in range(len(sub) - 1))
    return list(dict.fromkeys(primary + windows))


# PageIndex 表格全文种子缓存（key=(库路径, index/文件 mtime)；kg 对象更换时失效重建）
_TABLE_TEXT_CACHE: dict = {"key": None, "kg": None, "entries": []}


def _scan_table_texts_stream(store, kg) -> list[tuple[str, str]]:
    """流式扫描分片库表格全文，仅驻留「命中图节点的表格文本」。

    用 get_doc_raw 直读原始 dict（不做条款/图对象转换），逐文档扫描后即释放，
    峰值内存从整库 materialize 的数 GB 降为单文档+表格文本级；
    只为 kg 中存在的 Table 节点构造 StructuredTable 取 to_text。
    """
    from knowledge_base.models import StructuredTable, TableColumn
    entries: list[tuple[str, str]] = []
    t0 = time.time()
    for code in store.doc_codes():
        raw = store.get_doc_raw(code)
        if not raw:
            continue
        for tid, t in (raw.get("tables") or {}).items():
            node_id = f"{code}::{tid}"
            if not kg.graph.has_node(node_id):
                continue
            try:
                t = dict(t)  # 拷贝，避免原地修改共享 raw
                t["columns"] = [TableColumn(**col) for col in t.pop("columns", [])]
                entries.append((node_id, StructuredTable(**t).to_text().lower()))
            except Exception:
                continue
    logger.info(f"[graph-retrieve] 表格全文种子缓存构建: {len(entries)} 表, "
                f"{(time.time() - t0) * 1000:.0f}ms（流式扫描）")
    return entries


def _ensure_table_text_cache(kg) -> bool:
    """确保表格全文种子缓存就绪（缓存键/kg 同一性变化时重建）。

    分片库流式扫描（不整库 materialize），旧单文件库仍用 kb.table_index。
    返回缓存是否可用；异常仅告警并返回 False（调用方降级）。
    """
    try:
        import config as _cfg
        kb_path = _cfg.get_kb_json_path()
        from knowledge_base.page_index import _store_enabled
        if _store_enabled(kb_path):
            store = _get_cached_store(kb_path)
            if store is None:
                return False
            cache_key = (str(kb_path), store.index_path.stat().st_mtime)
            if _TABLE_TEXT_CACHE["key"] != cache_key or _TABLE_TEXT_CACHE["kg"] is not kg:
                entries = _scan_table_texts_stream(store, kg)
                _TABLE_TEXT_CACHE["key"] = cache_key
                _TABLE_TEXT_CACHE["kg"] = kg
                _TABLE_TEXT_CACHE["entries"] = entries
        else:
            kb = _get_page_index_kb()
            if kb is None:
                return False
            cache_key = ("legacy", str(kb_path), kb_path.stat().st_mtime)
            if _TABLE_TEXT_CACHE["key"] != cache_key or _TABLE_TEXT_CACHE["kg"] is not kg:
                entries = []
                for (std_code, tid), tbl in kb.table_index.items():
                    node_id = f"{std_code}::{tid}"
                    if kg.graph.has_node(node_id):
                        entries.append((node_id, tbl.to_text().lower()))
                _TABLE_TEXT_CACHE["key"] = cache_key
                _TABLE_TEXT_CACHE["kg"] = kg
                _TABLE_TEXT_CACHE["entries"] = entries
        return True
    except Exception as e:
        logger.warning(f"[graph-retrieve] 表格全文种子扫描失败: {e}")
        return False


def prewarm_table_seed_cache() -> None:
    """启动预热：图谱就绪后预建表格全文种子缓存（首查免全量扫描）。

    由启动后台串行线程在 get_kg() 成功后调用；顺带预热分片 store 句柄
    （_STORE_CACHE）。图谱未就绪时静默跳过；后续分片物化导致 index
    mtime 变化时，缓存按既有键机制自动失效重建。
    """
    try:
        from graph_rag import try_get_kg
        kg = try_get_kg()
        if kg is None:
            return
        if _ensure_table_text_cache(kg):
            logger.info("[graph-retrieve] 表格全文种子缓存预热完成: "
                        f"{len(_TABLE_TEXT_CACHE['entries'])} 表")
    except Exception as e:
        logger.warning(f"[graph-retrieve] 表格种子缓存预热失败（首查懒加载兜底）: {e}")


def _table_content_seeds(kg, keywords: list[str], limit_per_kw: int = 3,
                         priority_tokens: list[str] | None = None) -> list[str]:
    """按关键词匹配 PageIndex 表格全文（列名/行值/表注）种子化 Table 节点。

    图节点属性不含表格内容（历史图谱也无 content_summary），内容型查表
    问题（如"冷拉碳素弹簧钢丝的试验切应力"）无法经 search_nodes 命中
    Table 节点；直接扫描 PageIndex 表文本（后处理已填充合并单元格+
    表注）补种子，旧图谱无需重建即可生效。

    缓存构建见 _ensure_table_text_cache（启动预热与首查共用同一入口）。
    """
    if not keywords and not priority_tokens:
        return []
    if not _ensure_table_text_cache(kg):
        return []
    entries = _TABLE_TEXT_CACHE["entries"]
    if not entries:
        return []
    seeds: list[str] = []
    # 强信号 token（标识符/表名）全部扫描且命中上限更高；无强信号（带标号）时保持
    # 原有窗口 keywords[:5] 与 limit_per_kw，行为与改动前完全一致。
    scan_list: list[tuple[str, int]] = []
    for tok in (priority_tokens or []):
        scan_list.append((tok, max(limit_per_kw, 8)))
    kw_window = keywords[:8] if priority_tokens else keywords[:5]
    for kw in kw_window:
        scan_list.append((kw, limit_per_kw))
    for kw, cap in scan_list:
        kw_l = kw.lower().strip()
        if len(kw_l) < 2:
            continue
        hit = 0
        for node_id, low in entries:
            if kw_l in low:
                seeds.append(node_id)
                hit += 1
                if hit >= cap:
                    break
    return seeds


def _effective_type(node_data: dict) -> str:
    """推断节点真实类型。

    兼容历史图谱：kg_builder 先用 add_edge 隐式创建 Table/Clause 端点
    （type=Unknown），随后的 add_node 旧实现未修正 type，导致这些节点
    type 停留在 Unknown。但其 table_id / clause_id 属性已由 add_node 补齐，
    据此推断真实类型，无需重建图谱即可正确检索。
    """
    t = node_data.get("type", "Unknown")
    if t and t != "Unknown":
        return t
    if node_data.get("table_id"):
        return "Table"
    if node_data.get("figure_id"):
        return "Figure"
    if node_data.get("clause_id"):
        return "Clause"
    return t


def _node_affinity(kg, nid: str, keywords: list[str]) -> float:
    """节点与查询关键词的亲和度（用于 BFS 截断排序）"""
    if not keywords:
        return 0.0
    data = kg.graph.nodes[nid]
    text = " ".join(str(data.get(k, "")) for k in ("title", "description", "name"))
    text = (text + " " + nid).lower()
    return sum(1 for kw in keywords if kw.lower() in text) / len(keywords)


def _multi_hop_expand(
    kg, seed_nodes: list[str], depth: int, top_k: int,
    keywords: list[str] | None = None,
) -> list[dict]:
    """多跳扩展：从种子节点出发，逐跳扩展邻居。

    截断排序：depth 升序 + 同层按查询亲和度降序。
    旧实现按插入序截断，Standard 枢纽节点的目标条款（插入靠后）会被丢弃。

    Returns:
        list[dict] — 每个 dict 含 node_id, node_type, depth, path
    """
    visited = set()
    current_level = []
    all_expanded = []
    # node_id → 遍历路径 的 O(1) 查表。
    # 原实现在最内层邻居循环里用 next(e for e in all_expanded if e.node_id==nid)
    # 线性扫描父路径，大图/枢纽节点密集（无标准号语义查询经 Category/Attribute
    # 在 depth=3 内扩展到上万节点）时退化为 O(N²)（数十亿次比较 → 数分钟），
    # 是图谱问答长时间无响应的根因。改为 path_map 后严格等价且降为 O(N)。
    path_map: dict[str, list[str]] = {}

    for nid in seed_nodes:
        if kg.graph.has_node(nid):
            visited.add(nid)
            current_level.append(nid)
            path_map[nid] = [nid]
            node_data = kg.graph.nodes[nid]
            all_expanded.append({
                "node_id": nid,
                "node_type": _effective_type(node_data),
                "depth": 0,
                "path": [nid],
            })

    for d in range(1, depth + 1):
        next_level = []
        for nid in current_level:
            parent_path = path_map.get(nid) or [nid]
            for nb in kg.graph.neighbors(nid):
                if nb not in visited:
                    visited.add(nb)
                    next_level.append(nb)
                    node_data = kg.graph.nodes[nb]
                    # 构建路径（O(1) 查父路径，替代原 O(N) 线性扫描）
                    path = parent_path + [nb]
                    path_map[nb] = path
                    all_expanded.append({
                        "node_id": nb,
                        "node_type": _effective_type(node_data),
                        "depth": d,
                        "path": path,
                    })

        current_level = next_level
        if not current_level:
            break

    # 深度优先 + 同层按查询亲和度降序截断（种子节点 depth=0 永不丢失）
    all_expanded.sort(
        key=lambda x: (x["depth"], -_node_affinity(kg, x["node_id"], keywords or []))
    )
    return all_expanded[:max(top_k * 4, 90)]  # 扩展多一些，后续评分筛选（depth=3 时上调上限，避免第三跳被过度截断）


def _collect_content(
    kg, expanded: list[dict], query: str,
    keywords: list[str] | None = None,
    seed_set: set[str] | None = None,
    restrict_std: set[str] | None = None,
    priority_tokens: list[str] | None = None,
    hard_scope: bool = False,
) -> list[dict]:
    """从扩展节点中收集可用的文本内容（条款正文、表格全文）。

    文本来源：检索期 join PageIndex（ClauseContent.text / StructuredTable.to_text），
    图节点 description 仅有标题，直接用于生成会导致"检索到也答不出内容"。

    restrict_std：检索标准隔离集合（归一化）。非空时仅保留标准号落在集合内的证据，
    杜绝多跳扩展经共享枢纽串入的其他标准内容；若过滤后为空则回退不过滤，避免误伤。
    hard_scope：Wiki 显式文档范围（硬隔离契约）——过滤后为空也不回退。
    """
    seed_set = seed_set or set()
    restrict_std = restrict_std or set()
    keywords = keywords if keywords is not None else _extract_keywords(query)

    def _collect(active_restrict: set[str]) -> list[dict]:
        out = []
        for entry in expanded:
            nid = entry["node_id"]
            ntype = entry["node_type"]
            node_data = kg.graph.nodes[nid]
            is_seed = nid in seed_set

            # 标准隔离：Clause/Table 取节点 standard_code，Standard 取节点 ID
            if active_restrict:
                node_std = nid if ntype == "Standard" else node_data.get("standard_code", "")
                if not _std_in_isolation(node_std, active_restrict):
                    continue

            if ntype == "Clause":
                text = _build_clause_text(node_data)
                if text:
                    score = _compute_relevance(text, keywords, entry["depth"], is_seed,
                                               priority_tokens=priority_tokens)
                    out.append({
                        "text": text,
                        "source": {
                            "standard_code": node_data.get("standard_code", ""),
                            "clause_id": node_data.get("clause_id", ""),
                            "type": "clause",
                        },
                        "score": score,
                        "traversal_path": entry["path"],
                    })

            elif ntype == "Table":
                text = _build_table_text(node_data)
                if text:
                    score = _compute_relevance(text, keywords, entry["depth"], is_seed,
                                               priority_tokens=priority_tokens)
                    out.append({
                        "text": text,
                        "source": {
                            "standard_code": node_data.get("standard_code", ""),
                            "table_id": node_data.get("table_id", ""),
                            "type": "table",
                        },
                        "score": score,
                        "traversal_path": entry["path"],
                    })

            elif ntype == "Figure":
                text = _build_figure_text(node_data)
                if text:
                    score = _compute_relevance(text, keywords, entry["depth"], is_seed,
                                               priority_tokens=priority_tokens)
                    out.append({
                        "text": text,
                        "source": {
                            "standard_code": node_data.get("standard_code", ""),
                            "figure_id": node_data.get("figure_id", ""),
                            "type": "figure",
                        },
                        "score": score,
                        "traversal_path": entry["path"],
                    })

            elif ntype == "Standard":
                title = node_data.get("title", "")
                category = node_data.get("category", "")
                desc = node_data.get("description", "")
                if title:
                    text = f"【{nid}】{title}（品类: {category}）"
                    if desc and desc != text:
                        text += f"\n{desc}"
                    score = _compute_relevance(text, keywords, entry["depth"], is_seed) * 0.7
                    out.append({
                        "text": text,
                        "source": {
                            "standard_code": nid,
                            "type": "standard",
                        },
                        "score": score,
                        "traversal_path": entry["path"],
                    })
        # 外部引用文档证据打来源库标识（溯源链路按源库解析图片/文件 URL）
        for r in out:
            sc = r["source"].get("standard_code", "")
            snd = kg.graph.nodes.get(sc) if sc else None
            if snd and snd.get("is_ref"):
                r["source"]["is_ref"] = True
                r["source"]["kb_id"] = snd.get("kb_id", "")
                r["source"]["kb_name"] = snd.get("kb_name", "")
                r["source"]["kb_suffix"] = snd.get("kb_suffix", "")
        return out

    results = _collect(restrict_std)
    # 回退保护：隔离过滤后无任何证据时（标准号解析偏差/图谱缺该标准节点），
    # 退回不过滤重新收集，避免因隔离过度导致图谱无内容返回。
    # Wiki 显式文档范围（hard_scope）例外：硬隔离契约，空结果不回退。
    if restrict_std and not results and not hard_scope:
        logger.debug("图遍历: 检索标准隔离过滤后为空，回退为不过滤")
        results = _collect(set())
    return results


def _build_clause_text(node_data: dict) -> str:
    """构建 Clause 文本：优先 PageIndex 条款正文（含标题/页码），回退图节点标题"""
    std_code = node_data.get("standard_code", "")
    clause_id = node_data.get("clause_id", "")
    if std_code and clause_id:
        std = _get_std_document(std_code)
        if std is not None:
            cc = std.clauses.get(clause_id)
            if cc is not None and (cc.text or cc.title):
                return cc.to_text()
    # 回退：图节点仅有标题
    title = node_data.get("title", "")
    desc = node_data.get("description", "")
    if not title and not desc:
        return ""
    return f"【{std_code} 条款 {clause_id}】{title}\n{desc}" if desc else f"【{std_code} 条款 {clause_id}】{title}"


def _build_table_text(node_data: dict) -> str:
    """构建 Table 文本：优先 PageIndex 表格全文（标题+表头+行数据），回退图节点标题"""
    std_code = node_data.get("standard_code", "")
    table_id = node_data.get("table_id", "")
    if std_code and table_id:
        std = _get_std_document(std_code)
        if std is not None:
            tbl = std.tables.get(table_id)
            if tbl is not None:
                return tbl.to_text()
    # 回退：图节点标题 + 内容摘要（新图 Table 节点带 content_summary：
    # 列名/枚举值摘要，PageIndex 不可用时仍能提供部分实质内容）
    title = node_data.get("title", "")
    desc = node_data.get("description", "")
    summary = node_data.get("content_summary", "")
    if summary and summary not in desc:
        base = desc or (f"【{std_code} {table_id}】{title}" if title else "")
        return f"{base}\n{summary}" if base else summary
    if not title and not desc:
        return ""
    return f"【{std_code} {table_id}】{title}" if not desc else desc


def _build_figure_text(node_data: dict) -> str:
    """构建 Figure 文本：优先 PageIndex 图注+VLM描述，回退图节点摘要"""
    std_code = node_data.get("standard_code", "")
    figure_id = node_data.get("figure_id", "")
    if std_code and figure_id:
        std = _get_std_document(std_code)
        if std is not None:
            fig = getattr(std, "figures", {}).get(figure_id)
            if fig is not None:
                return fig.to_text()
    # 回退：图节点摘要（题注 + 模型描述）
    summary = node_data.get("content_summary", "")
    title = node_data.get("title", "")
    if summary:
        return f"【{std_code} 图 {figure_id}】{summary}"
    if title:
        return f"【{std_code} 图 {figure_id}】{title}"
    return ""


def _compute_relevance(
    text: str, keywords: list[str], depth: int, is_seed: bool = False,
    priority_tokens: list[str] | None = None,
) -> float:
    """中文感知的相关度评分。

    旧实现按空白分词，中文整句成单一 token → match_ratio≈0，排序失效。
    现改为：关键词命中率 × 深度衰减；精确种子节点（depth=0，来自条款号/
    表号/节点 ID 的精确匹配）保底 0.9，确保问答直接命中目标条款/表格。

    priority_tokens（标识符/表名等强信号）：命中的证据几乎唯一确定目标表格，
    直接给高分，减少多跳噪声对正确表格的稀释。
    """
    if is_seed and depth == 0:
        return 0.9

    text_lower = text.lower()

    # 标识符/表名强信号命中 → 高分（随深度轻微衰减）
    if priority_tokens:
        for tok in priority_tokens:
            tl = (tok or "").lower().strip()
            if len(tl) >= 3 and tl in text_lower:
                return max(0.88 * (0.9 ** depth), 0.6)

    kws = [kw for kw in keywords if len(kw) >= 2]
    if not kws:
        return 0.5 * (0.8 ** depth)

    matched = sum(1 for kw in kws if kw.lower() in text_lower)
    match_ratio = matched / len(kws)

    # 深度衰减：每跳衰减 20%
    depth_decay = 0.8 ** depth
    return max(match_ratio * depth_decay, 0.05 if match_ratio else 0.0)
