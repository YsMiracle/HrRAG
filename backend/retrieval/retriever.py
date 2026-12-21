"""
主检索器：协作检索 + 置信度门控 + LLM 合成
对应 Hierarchical_Retrieval_设计方案.md 第 7/8 章

流程：
  Query → parse_query()
       → Layer1（结构化精确查找）→ 产出 StructuredHint
       → Layer2（向量检索+Rerank）→ 多级索引候选
       → Simple RAG（协作检索）→ 简单RAG候选（不再作为兜底）
       → 混合合并（2:1比例，上限15条）→ 统一送入 L3
       → Layer3（LLM 合成答案）→ [有上下文则生成，否则兜底]
"""
from __future__ import annotations

import logging
import json
import re
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from api.llm_client import get_client
from knowledge_base.models import PageIndexKB, RetrievalResult, StructuredHint
from knowledge_base.page_index import load_kb_merged
from knowledge_base.attribute_route import load_routes
from knowledge_base.simple_rag import search_simple_rag
from retrieval.query_parser import parse_query
from retrieval.layer1 import search_layer1
from retrieval.layer2 import search_layer2
from config import (
    KB_DIR, ROUTES_FILE, FALLBACK_RESPONSE, get_kb_json_path,
    L1_THRESHOLD, L2_THRESHOLD, L3_THRESHOLD,
    COLLAB_L2_RATIO, COLLAB_SIMPLE_RATIO, COLLAB_MAX_TOTAL,
    SIMPLE_RAG_COLLECTION, CTX_ANSWER_INSTRUCTION,
    SEMANTIC_QUERY_STRIP_STD_CODE, OVERLAP_BOOST_WEIGHT, OVERLAP_MIN_NGRAM,
    UNIFIED_RERANK_AFTER_MERGE, UNIFIED_RERANK_TOP_K, STRUCTURAL_PENALTY,
    TOC_SECONDARY_SEARCH, TOC_SECONDARY_TOP_K,
    CONTEXT_SCORE_THRESHOLD, CONTEXT_MAX_CHUNKS, CONTEXT_MIN_CHUNKS, CONTEXT_FILE_FLOOR,
    # ── 无标准号召回放大参数 ──
    COLLAB_MAX_TOTAL_NO_STD, CONTEXT_MAX_CHUNKS_NO_STD,
    UNIFIED_RERANK_TOP_K_NO_STD, IDENTIFIER_BOOST_WEIGHT, KEYWORD_TOP_K_NO_STD,
    # ── 表格意图加权参数 ──
    TABLE_INTENT_BOOST_ENABLED, TABLE_INTENT_BOOST_WEIGHT,
    TABLE_INTENT_FLOOR_SCORE, TABLE_INTENT_PIN_SLOTS, TABLE_INTENT_RECALL_LIMIT,
)

logger = logging.getLogger(__name__)

# page_index.json 路径随 embedding 版本隔离（v3=page_index.json / v4=page_index_v4.json），
# 必须运行时求值，不能用模块级常量：切版本后常量不会更新。见 config.get_kb_json_path()。


# ────────────────── 知识库加载 ─────────────────────────────────────────────

_kb: PageIndexKB | None = None
_kb_mtime: float = 0.0          # page_index.json 上次加载时的 mtime
_kb_last_check: float = 0.0     # 上次检查文件是否更新的时间（monotonic）
_kb_kv_version: str | None = None  # 上次加载时的云端分片版本（max updated_at）
_KB_CHECK_INTERVAL = 60.0       # 每 60 秒最多检查一次文件 mtime / 云端版本（减少 PolarDB 查询和重建）
# ── 重载互斥与后台化（修复构建期间列表/检索接口被同步重载卡死）──
# 历史 bug：全量重载（800+ 标准，10-15s）直接在调用线程执行。OSS 批量导入期间
# 重建线程 `_kb=None; get_kb()` 强制重载，同时请求线程（/documents、/meta、
# /documents/count）检测到 mtime 变化也各自同步重载 → 多个 15s 重载并发 +
# GIL 争抢 → 列表请求长期挂起（页面“加载中”），并占满浏览器同源连接池连带
# 拖慢进度轮询。现改为：请求线程检测到变化时仅触发【后台】重载并立即返回旧
# KB（最终一致，60s 内自愈）；重建线程用 reload_kb_blocking() 持锁原子替换，
# 不再置空全局 _kb，避免请求线程落入同步首载路径。
_kb_reload_lock = threading.Lock()
_kb_reload_inflight = False


def _kb_kv_version_now() -> str | None:
    """云端 page_index 分片版本号（轻量 max(updated_at) 查询）。
    库不可用 / 无分片时返回 None → 降级为仅本地文件检测。"""
    try:
        from app.kb_meta_kv import kv_prefix_version, get_kv_key_page_index_doc_prefix
        return kv_prefix_version(get_kv_key_page_index_doc_prefix())
    except Exception:
        return None


def _reload_kb_locked(kv_version: str | None, merge_cloud: bool = True) -> None:
    """执行全量重载并原子替换全局 _kb（调用方必须持有 _kb_reload_lock）。

    不置空 _kb：加载期间请求线程仍可读到旧 KB，避免同步阻塞。
    merge_cloud=False 时纯本地加载（首载 local-first，云端合并后台化）。
    """
    global _kb, _kb_mtime, _kb_kv_version
    kb_path = get_kb_json_path()
    kb, _ = load_kb_merged(kb_path, merge_cloud=merge_cloud)
    kb.attribute_routes = load_routes(ROUTES_FILE)
    _kb = kb
    _kb_kv_version = kv_version
    try:
        # 合并写回会刷新 mtime，load 后重新 stat 避免下一轮误判
        _kb_mtime = kb_path.stat().st_mtime
    except OSError:
        _kb_mtime = 0.0
    logger.info(f"知识库加载完毕：{len(_kb.documents)} 份标准 / "
                f"{len(_kb.attribute_routes)} 条路由规则")


def _prewarm_kb_bg(kb: PageIndexKB | None) -> None:
    """KB 热替换后后台预热 keyword_index（新 KB 对象的索引为 None）。

    不阻塞调用线程；与首查懒加载共用 _KI_BUILD_LOCK 双检，不会重复构建。
    命中磁盘缓存时秒级就绪，否则后台全量构建（期间查询 3s 降级仅向量）。
    """
    if kb is None:
        return

    def _run():
        try:
            from retrieval.hybrid_search import prewarm_keyword_index
            prewarm_keyword_index(kb)
        except Exception as e:
            logger.warning(f"[kb] 热替换后 keyword_index 预热失败（首查懒加载兜底）: {e}")

    threading.Thread(target=_run, daemon=True, name="kb-ki-prewarm").start()


def _bg_reload_kb(kv_version: str | None) -> None:
    """后台重载线程体：持锁重载，结束后清除 inflight 标志。"""
    global _kb_reload_inflight
    try:
        with _kb_reload_lock:
            _reload_kb_locked(kv_version)
        _prewarm_kb_bg(_kb)  # 新 KB 的 keyword_index 需重建/加载缓存
    except Exception as e:
        logger.warning(f"[kb] 后台重载知识库失败（保留旧 KB）: {e}")
    finally:
        _kb_reload_inflight = False


def _bg_cloud_merge(kv_version: str | None) -> None:
    """首载 local-first 后的后台云端分片合并（不阻塞请求线程）。

    仅当云端确有变更（merged>0）时才持锁全量重载热替换；无变更时
    只更新版本号，避免重复物化整库（方案A快路径下合并检查为毫秒级）。
    """
    global _kb_reload_inflight, _kb_kv_version
    try:
        kb_path = get_kb_json_path()
        from knowledge_base.page_index import _store_enabled
        if _store_enabled(kb_path):
            from knowledge_base.page_index_store import open_store
            merged = open_store(kb_path).merge_cloud_shards() > 0
        else:
            # legacy 单文件：合并发生时会物化写回本地文件
            _, merged = load_kb_merged(kb_path)
        if merged:
            with _kb_reload_lock:
                _reload_kb_locked(kv_version)
            logger.info("[kb] 云端分片已后台合并并热替换知识库")
            _prewarm_kb_bg(_kb)
        else:
            _kb_kv_version = kv_version
    except Exception as e:
        logger.warning(f"[kb] 后台云端分片合并失败（保留本地 KB）: {e}")
    finally:
        _kb_reload_inflight = False


def reload_kb_blocking() -> PageIndexKB:
    """同步全量重载（供重建/删除等写路径调用）：持锁加载并原子替换 _kb。

    与 get_kb() 的后台重载互斥；不会把 _kb 置空，故不会让并发请求线程
    落入同步首载路径而被阻塞。
    """
    with _kb_reload_lock:
        _reload_kb_locked(_kb_kv_version)
    _prewarm_kb_bg(_kb)  # 写路径重载后同样需预热新 KB 的关键词索引
    return _kb


def _get_kb_default() -> PageIndexKB:
    """懒加载 PageIndexKB；多 worker 时每 5s 检测本地文件 mtime 与云端
    分片版本（KV max updated_at），任一变化自动重载。

    加载走 load_kb_merged：本地文件 ∪ 云端分片并集（如 UAT 构建的
    GB/T 70.1-2000 本地无源文件，但向量已在共享 PolarDB，合并分片后
    即可查看分块与检索）。云端不可用时降级纯本地文件。

    重载策略（防请求线程卡死）：
    - 首次加载（_kb 为 None）：local-first 纯本地同步加载（秒级），
      云端分片合并转后台线程，有变更时热替换（首问不再被公网全量
      拉取阻塞数分钟）；
    - 已有旧数据且检测到变化：触发【后台】重载并立即返回旧 KB，
      请求线程不阻塞（列表/检索最终一致，重载完成即自愈）。
    """
    global _kb, _kb_mtime, _kb_last_check, _kb_kv_version, _kb_reload_inflight
    now = time.monotonic()
    # 首次加载 或 超过检查间隔时 才 stat 文件 / 查云端版本
    if _kb is not None and (now - _kb_last_check) < _KB_CHECK_INTERVAL:
        return _kb
    _kb_last_check = now

    kb_path = get_kb_json_path()
    # KV 版本检查仅在首次加载时做一次（容器启动/重启时合并云端分片），
    # 后续问答不检查 KV 版本，避免每次查询触发整库重建
    kv_version = None
    kv_changed = False
    if _kb is None:
        kv_version = _kb_kv_version_now()
        kv_changed = kv_version is not None

    if _kb is not None and not kb_path.exists():
        return _kb
    # 分片化存储：单文件不存在但分片目录存在时，仍可从分片+云端KV加载
    shards_dir = kb_path.parent / (kb_path.stem + "_shards")
    if _kb is None and not kb_path.exists() and not shards_dir.exists():
        raise FileNotFoundError(
            f"知识库文件不存在：{kb_path}\n"
            "请先运行 python build_kb.py --rebuild 构建知识库！"
        )

    if _kb is None:
        # 首次加载：local-first（双检防并发重复首载）。纯本地加载秒级可用；
        # 云端存在分片时后台合并，有变更才热替换（旧行为：同步等全量
        # 公网拉取 ~500s，期间所有问答请求被首载锁阻塞堆积）。
        with _kb_reload_lock:
            if _kb is None:
                _reload_kb_locked(kv_version, merge_cloud=False)
                if kv_version is not None and not _kb_reload_inflight:
                    _kb_reload_inflight = True
                    threading.Thread(
                        target=_bg_cloud_merge, args=(kv_version,), daemon=True,
                        name="kb-cloud-merge",
                    ).start()
        return _kb

    file_changed = False
    if kb_path.exists():
        try:
            file_changed = kb_path.stat().st_mtime > _kb_mtime
        except OSError:
            file_changed = False

    if file_changed or kv_changed:
        # 已有旧 KB：后台异步重载，本请求线程立即返回旧 KB（不阻塞）
        if not _kb_reload_inflight:
            _kb_reload_inflight = True
            threading.Thread(
                target=_bg_reload_kb, args=(kv_version,), daemon=True,
                name="kb-bg-reload",
            ).start()
    return _kb


# ── 多知识库：按存储后缀作用域的 KB 缓存（不依赖全局活跃库）───────
# 检索 API 按请求指定 kb_id 时，需加载非活跃库的 page_index（文件 + 云端
# 分片均按后缀隔离）。同步加载 + TTL 缓存；首次加载较慢（秒级），后续命中。
_kb_scoped: dict[str, tuple[PageIndexKB, float]] = {}
_KB_SCOPED_TTL = 300.0  # 非活跃库缓存 5 分钟（活跃库切换后由 reset_version_scoped_caches 清理）
_kb_scoped_lock = threading.Lock()


def get_kb(suffix: str | None = None) -> PageIndexKB:
    """获取知识库（suffix 为 None 或等于全局活跃后缀时走默认单例逻辑）。

    suffix 显式传入非活跃后缀时，从 _kb_scoped 缓存加载对应知识库
    （page_index{sfx}.json ∪ page_index_doc{sfx}: 云端分片并集）；
    文件不存在时降级为空 KB（新建库尚未构建文档，检索返回空而非 500）。
    """
    if suffix is None:
        return _get_kb_default()
    try:
        from config import get_embed_version_suffix
        if suffix == get_embed_version_suffix():
            return _get_kb_default()
    except Exception:
        pass
    now = time.monotonic()
    hit = _kb_scoped.get(suffix)
    if hit and (now - hit[1]) < _KB_SCOPED_TTL:
        return hit[0]
    with _kb_scoped_lock:
        hit = _kb_scoped.get(suffix)
        if hit and (time.monotonic() - hit[1]) < _KB_SCOPED_TTL:
            return hit[0]
        from config import KB_DIR
        from app.kb_meta_kv import get_kv_key_page_index_doc_prefix
        kb_path = KB_DIR / f"page_index{suffix}.json"
        kv_prefix = get_kv_key_page_index_doc_prefix(suffix)
        try:
            kb, _ = load_kb_merged(kb_path, kv_prefix=kv_prefix)
            kb.attribute_routes = load_routes(ROUTES_FILE)
        except FileNotFoundError:
            logger.warning(f"[kb] 知识库分片不存在（suffix={suffix!r}），降级为空 KB")
            kb = _empty_kb()
        except Exception as e:
            logger.warning(f"[kb] 作用域知识库加载失败（suffix={suffix!r}）: {e}，降级为空 KB")
            kb = _empty_kb()
        _kb_scoped[suffix] = (kb, time.monotonic())
        return kb


def _empty_kb() -> PageIndexKB:
    from knowledge_base.page_index import _kb_from_raw
    return _kb_from_raw({"documents": {}, "attribute_routes": []})


# ── 多知识库：轻量作用域元信息读取（管理端计数/列表专用，不加载分片全文）──
# 切换非活跃库时，get_kb(suffix) 会经 load_kb_merged → merge_cloud_shards 拉取该库
# 全部分片的完整内容并逐个落盘（秒级）。而「文件数量 / 文档清单」只需 code 集合与
# 轻量元数据：本地读 index.json（含 clause/table/figure 计数），云端用 kv_list_keys
# 只取 key（code 内嵌于 key）得到精确 code 集合，二者并集即云端精确、且零分片全文加载。
_scoped_meta_cache: dict[str, tuple[dict[str, dict], int, float]] = {}
_SCOPED_META_TTL = 30.0  # 轻量元信息缓存 30s（写路径经 invalidate_scoped_kb 立即失效）
_scoped_meta_lock = threading.Lock()


def _scoped_meta_key(suffix: str | None) -> str:
    return "__active__" if suffix is None else f"sfx:{suffix}"


def _scoped_kb_path(suffix: str | None) -> Path:
    """作用域 page_index 路径（None → 活跃库默认路径）。"""
    if suffix is None:
        return get_kb_json_path()
    return KB_DIR / f"page_index{suffix}.json"


def _read_local_index_meta(kb_path: Path) -> tuple[dict[str, dict], int]:
    """只读本地 index.json 的每文档轻量元信息（含计数）与路由规则数，不加载分片全文。

    分片化未启用时降级读单体 page_index 文件的 documents（此时无法避免整文件解析，
    但仅提取计数后即丢弃，不组装 PageIndexKB）。
    """
    try:
        from knowledge_base.page_index_store import open_store, store_exists
        if store_exists(kb_path):
            store = open_store(kb_path)
            out: dict[str, dict] = {}
            for code in store.doc_codes():
                m = store.doc_meta(code) or {}
                out[code] = dict(m)
            return out, len(store.attribute_routes())
    except Exception as e:
        logger.warning(f"[kb-meta] 轻量索引读取失败（{kb_path}）: {e}")
    # 降级：单体文件
    try:
        if kb_path.exists():
            raw = json.loads(kb_path.read_text(encoding="utf-8"))
            out = {}
            for code, d in (raw.get("documents", {}) or {}).items():
                if not isinstance(d, dict):
                    continue
                out[code] = {
                    "title": d.get("title", ""),
                    "category": d.get("category", ""),
                    "source_file": d.get("source_file", ""),
                    "page_count": d.get("page_count", 0),
                    "clause_count": len(d.get("clauses", {}) or {}),
                    "table_count": len(d.get("tables", {}) or {}),
                    "figure_count": len(d.get("figures", {}) or {}),
                }
            return out, len(raw.get("attribute_routes", []) or [])
    except Exception as e:
        logger.warning(f"[kb-meta] 单体 page_index 读取失败（{kb_path}）: {e}")
    return {}, 0


def _scoped_snapshot(suffix: str | None = None) -> tuple[dict[str, dict], int]:
    """返回 ({code: 轻量元信息}, 路由规则数) 的「本地 index ∪ 云端 keys」快照（带 30s 缓存）。

    - 云端精确：并集 code 集合 = 本地 index.json ∪ 云端 page_index_doc{sfx}: 键；
    - 本地缺失但云端存在的 code 补 {"cloud_only": True} 占位（计数留待懒加载）；
    - 不触发 merge_cloud_shards、不读分片全文，故切换/计数近实时；
    - 写路径经 invalidate_scoped_kb 立即失效。
    """
    key = _scoped_meta_key(suffix)
    now = time.monotonic()
    hit = _scoped_meta_cache.get(key)
    if hit and (now - hit[2]) < _SCOPED_META_TTL:
        return hit[0], hit[1]
    with _scoped_meta_lock:
        hit = _scoped_meta_cache.get(key)
        if hit and (time.monotonic() - hit[2]) < _SCOPED_META_TTL:
            return hit[0], hit[1]
        kb_path = _scoped_kb_path(suffix)
        meta, routes = _read_local_index_meta(kb_path)
        try:
            from app.kb_meta_kv import (
                get_kv_key_page_index_doc_prefix, kv_list_keys,
            )
            prefix = get_kv_key_page_index_doc_prefix(suffix)
            for code in kv_list_keys(prefix):
                if code and code not in meta:
                    meta[code] = {"cloud_only": True}
        except Exception as e:
            logger.warning(f"[kb-meta] 云端 code 集合读取失败（降级纯本地）: {e}")
        _scoped_meta_cache[key] = (meta, routes, time.monotonic())
        return meta, routes


def list_scoped_doc_meta(suffix: str | None = None) -> dict[str, dict]:
    """按存储后缀返回 {code: 轻量元信息}（本地 index ∪ 云端 keys，云端精确、零分片全文加载）。"""
    return _scoped_snapshot(suffix)[0]


def scoped_routes_count(suffix: str | None = None) -> int:
    """按存储后缀返回属性路由规则数（轻量，取自 index.json）。"""
    return _scoped_snapshot(suffix)[1]


def get_scoped_doc_counts(suffix: str | None, code: str) -> tuple[int, int, int] | None:
    """懒加载单个标准的 (clause_count, table_count, figure_count)。

    仅用于列表当前页中 index 元信息缺计数（cloud_only 或旧索引未回填）的少数标准：
    先读本地分片，未命中再读云端单键分片。都拿不到时返回 None（调用方按 0 处理）。
    """
    try:
        from knowledge_base.page_index_store import open_store, store_exists
        kb_path = _scoped_kb_path(suffix)
        if store_exists(kb_path):
            store = open_store(kb_path)
            m = store.doc_meta(code) or {}
            if "clause_count" in m:
                return (int(m.get("clause_count", 0)), int(m.get("table_count", 0)),
                        int(m.get("figure_count", 0)))
            d = store.get_doc_nocache(code)
            if d is not None:
                return (len(getattr(d, "clauses", {}) or {}),
                        len(getattr(d, "tables", {}) or {}),
                        len(getattr(d, "figures", {}) or {}))
    except Exception as e:
        logger.debug(f"[kb-meta] 本地分片计数懒加载失败（{code}）: {e}")
    # 云端单键兜底
    try:
        from app.kb_meta_kv import get_kv_key_page_index_doc_prefix, kv_load
        prefix = get_kv_key_page_index_doc_prefix(suffix)
        frag = kv_load(prefix + code)
        doc = (frag or {}).get("doc") if isinstance(frag, dict) else None
        if isinstance(doc, dict):
            return (len(doc.get("clauses", {}) or {}),
                    len(doc.get("tables", {}) or {}),
                    len(doc.get("figures", {}) or {}))
    except Exception as e:
        logger.debug(f"[kb-meta] 云端分片计数懒加载失败（{code}）: {e}")
    return None


def invalidate_scoped_kb(suffix: str | None = None) -> None:
    """写路径（构建/删除/导入/自愈）后失效指定库的作用域缓存，杜绝 TTL 陈旧。

    suffix=None 时清空全部作用域缓存（活跃库切换等无明确后缀的场景）。
    同时清除整库 KB 缓存 _kb_scoped 与轻量元信息缓存 _scoped_meta_cache。
    """
    if suffix is None:
        _kb_scoped.clear()
        _scoped_meta_cache.clear()
        return
    _kb_scoped.pop(suffix, None)
    _scoped_meta_cache.pop(_scoped_meta_key(suffix), None)


# ────────────────── 页面图片溯源 ───────────────────────────────────────────
# 基于 OSS 懒渲染：首次访问时从源 PDF 渲染页面并上传 OSS，返回签名 URL

def _get_page_image_urls_from_candidate(candidate: dict, kb: PageIndexKB,
                                        source: str | None = None,
                                        allow_lazy: bool | None = None,
                                        kb_suffix: str | None = None) -> list[dict]:
    """从候选的 meta 信息获取页面图片签名 URL 列表

    返回: [{url: str, page_num: int, page_label: str}]

    source: 显式数据源（"oss_render"/"ots_snapshot"/"off"）。非 None 时为强制路径，
        绕过 PAGE_IMAGE_ENABLED 总开关；None 时由 resolve_page_image_source 解析（跟随
        管理端/配置）并尊重总开关。
    allow_lazy: None 时按数据源推导（oss_render → True，问答场景也渲染上传并展示；
        其他 → False，仅查缓存/快照，不阻塞主流程）。
    kb_suffix: 知识库作用域后缀，透传至源 PDF 解析，确保在「请求指定库」registry
        定位源文件（修复会话库/非活跃库文档缺图 → "图片数据待上传" 的问题）。
    """
    import config as _cfg
    from knowledge_base.page_image_service import resolve_page_image_source
    forced = source is not None
    src = source if forced else resolve_page_image_source(None)
    if src == "off":
        return []
    if not forced and not _cfg.PAGE_IMAGE_ENABLED:
        return []
    if allow_lazy is None:
        allow_lazy = (src == "oss_render")

    meta = candidate.get("meta", {})
    # 检索路由引用候选：优先按来源库后缀解析源 PDF（候选已带 meta.kb_suffix 标识）
    kb_suffix = meta.get("kb_suffix") or kb_suffix
    std_code = meta.get("standard_code", "")
    if not std_code:
        return []

    # 从 meta 直接获取 page_num（1-indexed，与 parser 中 page_idx + 1 一致）
    page_num = meta.get("page_num")
    if page_num is None:
        # 回退：从 KB 内存中查找
        cid = meta.get("clause_id")
        tid = meta.get("table_id")
        if std_code and cid:
            clause = kb.clause_index.get((std_code, cid))
            if clause:
                page_num = clause.page_num
        elif std_code and tid:
            table = kb.table_index.get((std_code, tid))
            if table:
                page_num = table.page_num

    if page_num is None or page_num < 1:
        return []

    # page_num 已是 1-indexed，直接用作印刷页码标签的默认值
    page_label = meta.get("page_label", str(page_num))

    try:
        from knowledge_base.page_image_service import get_page_image_url
        url = get_page_image_url(std_code, page_num, allow_lazy=allow_lazy, source=src,
                                 kb_suffix=kb_suffix)
        if url:
            return [{"url": url, "page_num": page_num, "page_label": page_label}]
    except Exception as e:
        logger.debug(f"获取页面图片 URL 失败 {std_code} p.{page_num}: {e}")

    return []


# ── 图片证据运行时开关（默认关闭，admin可在管理后台开启）──
# 已迁移到 KV 持久化（retrieval/feature_flags.py），多副本一致、重启保留。
# 保持本模块函数签名不变，避免破坏 admin.py 的引用。
def get_image_evidence_enabled() -> bool:
    from retrieval.feature_flags import get_flag
    return get_flag("image_evidence", default=False)


def set_image_evidence_enabled(enabled: bool) -> None:
    from retrieval.feature_flags import set_flag
    set_flag("image_evidence", enabled)
    logger.info(f"图片证据功能: {'已开启' if enabled else '已关闭'}")


def _parallel_map_build(candidates: list[dict], build_fn) -> list[dict]:
    """按候选并发构建图片证据（内部取签名直链为网络 I/O，并发可显著降延迟）。

    保持与输入顺序一致，过滤空结果；0/1 个候选时原地执行免线程池开销。
    """
    items = list(enumerate(candidates))
    if not items:
        return []
    if len(items) == 1:
        out = [build_fn(items[0][0], items[0][1])]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(8, len(items)),
                                thread_name_prefix="page-img-evidence") as ex:
            out = list(ex.map(lambda t: build_fn(t[0], t[1]), items))
    return [e for e in out if e is not None]

def _collect_retrieved_sources(merged_candidates: list, hint=None) -> list:
    """归集检索命中的来源标识（标准号 + 条款号/表号），供来源召回率评测使用

    输出去重后的 [{standard_code, clause_id, table_id}] 列表。
    L1 精确命中时同时纳入推断的表格/条款。
    """
    out: list = []
    seen: set = set()

    def _add(std: str, cid: str, tid: str) -> None:
        std = (std or "").strip()
        if not std:
            return
        key = (std, cid or "", tid or "")
        if key not in seen:
            seen.add(key)
            out.append({"standard_code": std, "clause_id": cid or "", "table_id": tid or ""})

    if hint is not None and getattr(hint, "has_exact_hit", False):
        std = getattr(hint, "standard_code", "") or ""
        for tid in getattr(hint, "inferred_tables", []) or []:
            _add(std, "", tid)
        for cid in getattr(hint, "inferred_clauses", []) or []:
            _add(std, cid, "")
    for c in merged_candidates or []:
        meta = c.get("meta", {}) or {}
        _add(meta.get("standard_code", ""), meta.get("clause_id", ""), meta.get("table_id", ""))
    return out



def _build_page_image_evidence(candidate: dict, kb: PageIndexKB) -> dict:
    """为单个候选构建溯源图片证据（OSS 签名 URL 模式）

    容错设计：任何异常均返回空 dict，绝不影响主问答流程。
    """
    try:
        if not get_image_evidence_enabled():
            return {}
        images = _get_page_image_urls_from_candidate(candidate, kb)
        if not images:
            return {}
        return {"page_images": images}
    except Exception as e:
        logger.debug(f"构建图片证据异常（不影响问答）: {e}")
        return {}


def _attach_page_images_to_candidates(candidates: list[dict], kb: PageIndexKB) -> list[dict]:
    """为每个候选注入 page_images 字段，返回按分块的图片证据列表

    仅在图片证据开关（KV feature_flag: image_evidence）开启时生效。
    容错设计：单个候选的图片获取失败不影响其他候选。
    并发设计：各候选的签名直链获取经线程池并发执行（_parallel_map_build）。

    返回结构：
    [
        {
            "index": 0,
            "standard_code": "GB/T 10002.1-2023",
            "clause_id": "4.1",
            "page_images": [{"url": "...", "page_num": 5, "page_label": "5"}]
        },
        ...
    ]
    """
    if not get_image_evidence_enabled():
        return []

    def _build_one(i: int, c: dict) -> dict | None:
        try:
            images = _get_page_image_urls_from_candidate(c, kb)
            if not images:
                return None
            meta = c.get("meta", {})
            return {
                "index": i,
                "standard_code": meta.get("standard_code", ""),
                "clause_id": meta.get("clause_id") or meta.get("table_id", ""),
                "page_images": images,
            }
        except Exception as e:
            logger.debug(f"分块 {i} 图片证据构建失败（不影响问答）: {e}")
            return None

    return _parallel_map_build(candidates, _build_one)


def _attach_page_images_with_status(candidates: list[dict], kb: PageIndexKB,
                                    enable_oss_url: bool | None = None,
                                    kb_suffix: str | None = None) -> list[dict]:
    """为「来源编号」命中的候选构建图片证据，包含无图占位状态。

    与 _attach_page_images_to_candidates 的区别：即使候选没有可用图片，
    也会返回一条 image_status="pending" 的占位记录（携带 standard_code /
    clause_id / page_label），供前端展示「图片数据待上传」。

    仅在图片证据开关（KV feature_flag: image_evidence）开启时生效。
    容错设计：单个候选失败不影响其他候选。
    并发设计：各候选的签名直链获取经线程池并发执行（_parallel_map_build）。

    返回结构：
    [
        {
            "index": 0,
            "standard_code": "GB/T 10002.1-2023",
            "clause_id": "4.1",
            "page_label": "5",
            "page_images": [{"url": "...", "page_num": 5, "page_label": "5"}],
            "image_status": "ready"   # 或 "pending"（无图占位）
        },
        ...
    ]
    """
    # enable_oss_url 三态：False→不返回图片；True→强制 OSS 渲染并绕过 image_evidence 门禁；
    # None→维持 image_evidence 门禁 + 跟随管理端/配置数据源（source=None 交由下层解析）。
    if enable_oss_url is False:
        return []
    forced = enable_oss_url is True
    source = "oss_render" if forced else None
    if not forced and not get_image_evidence_enabled():
        return []

    def _build_one(i: int, c: dict) -> dict | None:
        try:
            meta = c.get("meta", {}) or {}
            std_code = meta.get("standard_code", "")
            clause_id = meta.get("clause_id") or meta.get("table_id", "")
            page_label = meta.get("page_label", "")
            if not page_label and meta.get("page_num"):
                page_label = str(meta.get("page_num"))

            images = _get_page_image_urls_from_candidate(c, kb, source=source, kb_suffix=kb_suffix)
            # chunk 正文（截断防膨胀）：供前端 💡 高亮按钮做「chunk ↔ PDF 行坐标」匹配
            chunk_text = (c.get("text") or "")[:2000]
            if images:
                return {
                    "index": i,
                    "standard_code": std_code,
                    "clause_id": clause_id,
                    "page_label": images[0].get("page_label", page_label),
                    "page_num": images[0].get("page_num", meta.get("page_num")),
                    "page_images": images,
                    "image_status": "ready",
                    "chunk_text": chunk_text,
                }
            # 无可用图片：发出占位条目，前端展示「图片数据待上传」
            return {
                "index": i,
                "standard_code": std_code,
                "clause_id": clause_id,
                "page_label": page_label,
                "page_num": meta.get("page_num"),
                "page_images": [],
                "image_status": "pending",
                "chunk_text": chunk_text,
            }
        except Exception as e:
            logger.debug(f"分块 {i} 图片证据(含占位)构建失败（不影响问答）: {e}")
            return None

    return _parallel_map_build(candidates, _build_one)


# ────────────────── 标准号归一化 ───────────────────────────────────────────

def _resolve_standard_code(raw_code: str, kb: PageIndexKB) -> str:
    """
    将用户输入的部分标准号归一化为 KB 中的完整标准号。

    示例：
      GB/T 10002.1     → GB/T 10002.1-2023
      GB/T 10002.2     → GB/T 10002.2-2023
      10002.1          → GB/T 10002.1-2023
      GBT10002.1       → GB/T 10002.1-2023

    若 raw_code 已完整或无法匹配，则原样返回。
    """
    if not raw_code:
        return raw_code

    # 1. 精确匹配
    if raw_code in kb.documents:
        return raw_code

    # 2. 归一化后前缀匹配（避免 GB/T 10002.1 误匹配 GB/T 10002.10）
    def _norm(s: str) -> str:
        return (s.upper()
                .replace(" ", "")
                .replace("GBT", "GB/T")
                .replace("GB-T", "GB/T")
                .replace("/", ""))  # 统一成无斜杠: GB/T96-85 == GBT96-85
    raw_norm = _norm(raw_code)
    for code in kb.documents.keys():
        code_norm = _norm(code)
        if code_norm == raw_norm or code_norm.startswith(raw_norm + "-"):
            return code

    # 3. 数字编号兜底匹配（2-5位数字编号，兼容老标准号如 GB 96-85）
    #    用编号部分精确边界匹配，避免 96 误命中 10963
    m = re.search(r'(\d{2,5}(?:\.\d+)?)(?:-(\d{2,4}))?', raw_code)
    if m:
        num = m.group(1)
        yr = m.group(2) or ''
        for code in kb.documents.keys():
            # code 形如 GBT96-85 / GB/T 10002.1-2023，提取编号部分比对
            cm = re.search(r'(\d{2,5}(?:\.\d+)?)(?:-(\d{2,4}))?', code)
            if not cm:
                continue
            cnum = cm.group(1)
            cyr = cm.group(2) or ''
            if cnum == num and (not yr or not cyr or yr == cyr or cyr.endswith(yr) or yr.endswith(cyr)):
                return code

    return raw_code


def _resolve_standard_filter(entities: dict, kb: PageIndexKB):
    """解析 query 中的标准号（支持多个），归一化为 KB 完整标准号并构建过滤条件。

    优先使用 entities["standard_codes"]（多文件），回退到 entities["standard_code"]（单文件）。

    Returns:
        (filter_value, filter_meta)
          filter_value: None | str | list[str]
                        — 单标准号时为 str，多标准号时为 list[str]；
                        — 用于语义查询剥离与 SimpleRAG/关键词硬过滤。
          filter_meta:  None | {"standard_code": str | list[str]}
                        — 用于向量库 where 硬过滤（polar 支持 list → ANY）。
        同时回写 entities["standard_code"] / entities["standard_codes"] 为归一化后的值。
    """
    raw_codes = entities.get("standard_codes")
    if not raw_codes:
        single = entities.get("standard_code")
        raw_codes = [single] if single else []
    if not raw_codes:
        return None, None

    resolved: list[str] = []
    for rc in raw_codes:
        if not rc:
            continue
        r = _resolve_standard_code(rc, kb)
        if r and r not in resolved:
            resolved.append(r)
    if not resolved:
        return None, None

    # 推断标准号防护：关键词规则注入（standard_code_inferred=True）的标准号
    # 只有真实存在于当前 KB 才允许硬过滤；否则整体丢弃过滤条件。
    # 背景：通用属性词（如“外径”“密封”）会被 KEYWORD_INFERENCE_RULES 误推断
    # 为 PVC-U 标准号（GB/T 10002.1-2023），在轴承/品牌手册等库中 where 硬过滤
    # 会把候选清零，导致本可命中的检索直接落入兜底（“L3 合成失败”）。
    # 用户显式给出的标准号不受此限制（保持原有“仅检索该标准”语义）。
    if entities.get("standard_code_inferred"):
        _in_kb = [c for c in resolved if c in kb.documents]
        if not _in_kb:
            logger.info(f"  ⚠ 推断标准号 {resolved} 不在当前知识库，跳过标准号硬过滤")
            return None, None
        if len(_in_kb) != len(resolved):
            logger.info(f"  ⚠ 部分推断标准号不在知识库，过滤收窄：{resolved} → {_in_kb}")
            resolved = _in_kb

    # 回写归一化结果
    entities["standard_code"] = resolved[0]
    entities["standard_codes"] = resolved

    if len(resolved) == 1:
        return resolved[0], {"standard_code": resolved[0]}
    return resolved, {"standard_code": resolved}


# ────────────────── 上下文格式化 ───────────────────────────────────────────

def _format_candidates_context(candidates: list[dict]) -> str:
    """将 top-k 候选格式化为 LLM 上下文"""
    if not candidates:
        return ""
    parts = []
    for i, c in enumerate(candidates, 1):
        meta = c.get("meta", {})
        src  = meta.get("standard_code", "")
        cid  = meta.get("clause_id") or meta.get("table_id", "")
        page = meta.get("page_num", "")
        fname = meta.get("file_name", "")
        page_label = meta.get("page_label", "")
        header = f"〔来源{i}〕 {src} {cid}"
        if page:
            header += f"（p.{page}）"
            if page_label and str(page_label) != str(page):
                header += f"（印刷页{page_label}）"
        if fname:
            header += f"  ⟨{fname}⟩"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _format_simple_context(candidates: list[dict]) -> str:
    """将简单 RAG 候选格式化为 LLM 上下文"""
    if not candidates:
        return ""
    parts = []
    for i, c in enumerate(candidates, 1):
        meta = c.get("meta", {})
        std  = meta.get("standard_code", "")
        idx  = meta.get("chunk_idx", "")
        page_label = meta.get("page_label", "")
        page = meta.get("page_num", "")
        fname = meta.get("file_name", "")
        header = f"[片段{i}] {std} chunk#{idx}（score={c.get('score',0):.3f}）"
        if page:
            header += f"（p.{page}）"
            if page_label and str(page_label) != str(page):
                header += f"（印刷页{page_label}）"
        if fname:
            header += f"  ⟨{fname}⟩"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _format_hint_context(hint) -> str:
    """将 L1 结构化提示中的精确结果格式化为 LLM 上下文
    L1-4：精确结果加显式权威标记前缀，输出在上下文最前
    """
    parts = []

    if hint.exact_row_data:
        row_text = "\n".join(f"{k}: {v}" for k, v in hint.exact_row_data.items())
        header = f"【精确查表结果·高置信】 {hint.standard_code}"
        if hint.dn:
            header += f" dn={hint.dn}"
        if hint.exact_target_column:
            header += f" {hint.exact_target_column}={hint.exact_value}"
        parts.append(f"{header}\n{row_text}")
    elif hint.exact_table_text:
        parts.append(f"【精确查表结果·高置信】\n{hint.exact_table_text}")

    if hint.exact_clause_text:
        parts.append(f"【精确查表结果·高置信】\n{hint.exact_clause_text}")

    return "\n\n---\n\n".join(parts)


# ────────────────── 重排序优化函数群 ──────────────────────────────────────

# ── 页码检索规则 ──
_PAGE_QUERY_PATTERNS = [
    re.compile(r'p\.\s*(\d+)'),
    re.compile(r'第\s*(\d+)\s*页'),
    re.compile(r'印刷页\s*(\d+)'),
    re.compile(r'印刷页\s*([IVXLCDM]+)'),
    re.compile(r'p\.\s*([IVXLCDM]+)', re.IGNORECASE),
]


def _detect_page_query(query: str) -> str | None:
    """检测 query 中是否包含页码引用，返回页码字符串或 None。"""
    for pat in _PAGE_QUERY_PATTERNS:
        m = pat.search(query)
        if m:
            return m.group(1)
    return None


def _handle_page_query(
    page_ref: str,
    filter_standard: str | list | None,
    main_store,
    simple_store,
    kb: PageIndexKB | None = None,
) -> list[dict]:
    """页码检索：返回所有页码匹配的候选块。

    将页码当作标签使用，返回该页的所有块，而非语义检索。
    同时匹配 page_label（印刷页码）和 page_num（PDF顺序页码）。
    kb 显式传入时用于「按请求指定知识库」的作用域（多知识库）。
    filter_standard 可为 str | list[str]（多标准号）。
    """
    candidates: list[dict] = []
    seen_texts: set[str] = set()

    # 允许的标准号集合（支持多标准号）
    allowed_std = None
    if filter_standard:
        allowed_std = (set(filter_standard)
                       if isinstance(filter_standard, (list, tuple, set))
                       else {filter_standard})

    # 1. 从 KB（PageIndex）中获取匹配页码的条款和表格
    if kb is None:
        kb = get_kb()
    for std_code, std_doc in kb.documents.items():
        if allowed_std and std_code not in allowed_std:
            continue
        for cid, clause in std_doc.clauses.items():
            if clause.page_label == page_ref or str(clause.page_num) == page_ref:
                text = clause.to_text()
                if text not in seen_texts:
                    seen_texts.add(text)
                    candidates.append({
                        "text": text,
                        "score": 1.0,
                        "meta": {
                            "standard_code": std_code,
                            "clause_id": cid,
                            "page_num": clause.page_num,
                            "page_label": clause.page_label,
                            "file_name": std_doc.source_file or "",
                        },
                        "source": "多级索引",
                    })
        for tid, table in std_doc.tables.items():
            if table.page_label == page_ref or str(table.page_num) == page_ref:
                text = table.to_text()
                if text not in seen_texts:
                    seen_texts.add(text)
                    candidates.append({
                        "text": text,
                        "score": 1.0,
                        "meta": {
                            "standard_code": std_code,
                            "table_id": tid,
                            "page_num": table.page_num,
                            "page_label": table.page_label,
                            "file_name": std_doc.source_file or "",
                        },
                        "source": "多级索引",
                    })

    # 2. 从 SimpleRAG 向量库中获取匹配页码的块（使用 get 而非 query）
    try:
        where_label = {"page_label": page_ref}
        if filter_standard:
            where_label["standard_code"] = filter_standard
        raw = simple_store.get(where=where_label, include=["documents", "metadatas"])
        if raw.get("ids"):
            for doc, meta in zip(raw.get("documents", []), raw.get("metadatas", [])):
                if doc and doc not in seen_texts:
                    seen_texts.add(doc)
                    candidates.append({
                        "text": doc,
                        "score": 0.8,
                        "meta": meta or {},
                        "source": "SimpleRAG",
                    })
    except Exception as e:
        logger.warning(f"  页码检索 SimpleRAG查询失败: {e}")

    # 3. 也尝试用 page_num 过滤
    try:
        page_num_int = int(page_ref)
        where_num = {"page_num": page_num_int}
        if filter_standard:
            where_num["standard_code"] = filter_standard
        raw = simple_store.get(where=where_num, include=["documents", "metadatas"])
        if raw.get("ids"):
            for doc, meta in zip(raw.get("documents", []), raw.get("metadatas", [])):
                if doc and doc not in seen_texts:
                    seen_texts.add(doc)
                    candidates.append({
                        "text": doc,
                        "score": 0.8,
                        "meta": meta or {},
                        "source": "SimpleRAG",
                    })
    except ValueError:
        # page_ref 不是纯数字（如罗马数字 III），跳过 page_num 过滤
        pass
    except Exception as e:
        logger.warning(f"  页码检索 page_num过滤失败: {e}")

    logger.info(f"  页码检索: 页码={page_ref}, 匹配 {len(candidates)} 个块")
    return candidates


# ── 疑问句归一化规则 ──
_Q_LEADING_PATTERNS = [
    re.compile(r'^(?:请问一下|请问|请看|麻烦问一下|麻烦|我想问|我想知道|帮我问一下|帮我|帮忙)[，,]?\s*'),
    re.compile(r'^(?:是不是对|是不是将|是不是|是否对|是否将|是否|有没有做|有没有对|有没有将|有没有)[，,]?\s*'),
]
_Q_TRAILING_SENTENCE_PATTERNS = [
    re.compile(r'(?:是什么意思|是指什么|是什么|有哪些|包含哪些|包含什么|包括哪些|包括什么|是多少|有多大|有多长|有多少|怎么样|怎么计算|如何计算|如何确定)[？?]?\s*$'),
]
_Q_TRAILING_PARTICLE_RE = re.compile(r'[吗呢啊吧么嘛呀]+[？?。]*\s*$')
_Q_TRAILING_QMARK_RE = re.compile(r'[？?]+\s*$')
_Q_TRAILING_PUNCT_RE = re.compile(r'[；;，,。、：:]+\s*$')


def _normalize_question_form(text: str) -> str:
    """将中文疑问句归一化为陈述句关键词形式，消除疑问词对 embedding 和 n-gram 匹配的污染。"""
    s = text
    for pat in _Q_LEADING_PATTERNS:
        s = pat.sub('', s)
    for pat in _Q_TRAILING_SENTENCE_PATTERNS:
        s = pat.sub('', s)
    s = _Q_TRAILING_PARTICLE_RE.sub('', s)
    s = _Q_TRAILING_QMARK_RE.sub('', s)
    s = _Q_TRAILING_PUNCT_RE.sub('', s)
    return s.strip()


# 结构化标签（「标准文件：X；四级类目：Y；属性：Z」）——语义查询需剥离标签与分隔符
_STRUCT_LABEL_RE = re.compile(
    r'(?:标准文件|标准号|四级类目|三级类目|二级类目|一级类目|类目|品类|属性|牌号|规格)\s*[:：]'
)


def _normalize_std_codes(standard_code) -> list[str]:
    """将 str | list | None 归一化为标准号列表。"""
    if not standard_code:
        return []
    if isinstance(standard_code, (list, tuple, set)):
        return [c for c in standard_code if c]
    return [standard_code]


def _strip_structured_labels(text: str) -> str:
    """剥离结构化标签与分隔符，转为空格分隔的关键词串。
    仅当文本含结构化标签时生效，避免影响普通 query。
    如「四级类目：深沟球轴承；属性：密封防尘形式」→「深沟球轴承 密封防尘形式」。"""
    if not _STRUCT_LABEL_RE.search(text):
        return text
    s = _STRUCT_LABEL_RE.sub(' ', text)
    s = re.sub(r'[；;、,，]', ' ', s)
    s = re.sub(r'\s{2,}', ' ', s).strip()
    return s


def apply_reference_guidance(candidates, reference_codes, kb, query, per_file_min=None):
    """Wiki 软路由确定性引导：参考码（路由 Top K）候选小幅加分＋无候选的参考文件
    从内存 kb 按关键词重叠补召，保证「前端路由展示」与「检索上下文」组成一致
    （软路由仅引导致二者曾完全不一致）。只读内存 kb，零 PG/向量调用；
    不排除非参考候选（软引导，非硬过滤）。

    补召深度 per_file_min：缺省按文件配额均分口径 CONTEXT_MAX_CHUNKS // 文件数
    （与 _select_context_candidates 的 file_quota_codes 保底名额对齐），使每个路由
    文件都有足够达标候选填满配额，避免上下文聚焦单一文件；显式传入可覆盖。
    纯内存遍历已加载 kb，深度增加不引入任何额外 IO/模型调用。"""
    codes = [code for code in (reference_codes or []) if code]
    if not codes:
        return candidates
    depth = per_file_min if per_file_min is not None else max(2, CONTEXT_MAX_CHUNKS // len(codes))
    depth = max(1, depth)
    code_set = set(codes)
    present = set()
    for candidate in candidates:
        code = candidate.get("meta", {}).get("standard_code")
        if code in code_set:
            present.add(code)
            candidate["score"] = candidate.get("score", 0) + 0.05
            candidate.setdefault("meta", {})["wiki_reference"] = True
    tokens = [t for t in re.split(r"[\s,，;；/、()（）]+", query or "") if len(t) >= 2]
    for code in codes:
        if code in present:
            continue
        document = kb.documents.get(code)
        if document is None:
            continue
        pool = []
        for kind, collection in (("clause", document.clauses), ("table", document.tables),
                                 ("figure", document.figures)):
            for ref, item in collection.items():
                text = item.to_text()
                overlap = sum(1 for t in tokens if t in text)
                pool.append((overlap, kind, ref, item, text))
        pool.sort(key=lambda entry: -entry[0])
        for overlap, kind, ref, item, text in pool[:depth]:
            candidates.append({
                "text": text, "score": 0.62 + 0.01 * min(overlap, 8), "source": "多级索引",
                "meta": {"standard_code": code, kind + "_id": ref, "type": kind,
                         "page_num": item.page_num, "page_label": item.page_label,
                         "title": getattr(item, "title", getattr(item, "caption", "")),
                         "file_name": document.source_file, "wiki_reference": True},
            })
    candidates.sort(key=lambda c: c.get("score", 0), reverse=True)
    return candidates


def _build_semantic_query(query: str, standard_code) -> str:
    """
    从原始 query 中剥离【当前过滤的】标准号，生成纯语义查询。
    标准号已在 filter_meta 中用于硬过滤（定位文件），不需要在 embedding/rerank 中重复参与。
    但保留 query 中对其他标准的引用（如 "规范性引用文件包含 GB/T 528" 中的 GB/T 528）。

    支持多标准号：standard_code 可为 str | list[str] | None，列表中全部标准号均被剥离。
    同时剥离结构化标签（「四级类目：X；属性：Y」→「X Y」），消除标签词对 embedding 的污染。

    示例：
      filter="GB/T 10002.1-2023"
      "GB/T 10002.1-2023适用于水温不超过45°C..." → "适用于水温不超过45°C..."
      filter=["GB/T 276-2013", "GB/T 307.1-2017"]
      "标准文件：GB/T 276-2013、GB/T 307.1-2017；四级类目：深沟球轴承；属性：密封防尘形式"
        → "深沟球轴承 密封防尘形式"
    """
    codes = _normalize_std_codes(standard_code)

    if not SEMANTIC_QUERY_STRIP_STD_CODE or not codes:
        # 即使不剥离标准号，也做疑问句归一化 + 结构化标签剥离
        normalized = _strip_structured_labels(_normalize_question_form(query))
        return normalized if len(normalized) >= 4 else query

    semantic = query

    # 1. 剥离全部过滤标准号（含各种格式变体），保留其他标准号引用
    for code in codes:
        std_patterns = [
            re.escape(code),                                    # 完整标准号 "GB/T 10002.1-2023"
        ]
        # 从标准号生成变体
        std_compact = code.replace(" ", "").replace("/", "")
        if std_compact != code:
            std_patterns.append(re.escape(std_compact))                 # "GBT10002.1-2023"
        # 无年份前缀
        std_no_year = re.sub(r'-\d{4}$', '', code)
        if std_no_year != code:
            std_patterns.append(re.escape(std_no_year))                 # "GB/T 10002.1"
            std_patterns.append(re.escape(std_no_year.replace(" ", "")))  # "GB/T10002.1"
            std_patterns.append(re.escape(std_no_year.replace(" ", "").replace("/", "")))  # "GBT10002.1"
        # 纯数字编号
        num_match = re.search(r'(\d{4,5}(?:\.\d+)?)', code)
        if num_match:
            std_patterns.append(re.escape(num_match.group(1)))          # "10002.1"
        for pat in std_patterns:
            semantic = re.sub(pat, '', semantic, flags=re.IGNORECASE)

    # 2. 清理首尾多余空格和标点（不剥离其他标准号）
    semantic = re.sub(r'^[\s,，。、：:【】\[\]]+', '', semantic)
    semantic = semantic.strip()
    # 清理中间多余空格
    semantic = re.sub(r'\s{2,}', ' ', semantic)

    # 疑问句归一化 + 结构化标签剥离
    semantic = _strip_structured_labels(_normalize_question_form(semantic))

    # 如果剥离后过短（<4 字符），退回标签剥离后的原始 query
    if len(semantic) < 4:
        fallback = _strip_structured_labels(_normalize_question_form(query))
        return fallback if len(fallback) >= 4 else query

    return semantic


def _compute_overlap_score(query: str, text: str) -> float:
    """
    计算 query 与候选 text 的 n-gram 重叠率（0~1）。
    中文按字取 n-gram，英文/数字按 token 取 n-gram。
    高重叠率意味着候选包含 query 的原文片段。
    """
    if not query or not text:
        return 0.0

    # 提取中文 n-gram（双字、三字）
    n = OVERLAP_MIN_NGRAM
    query_ngrams: set[str] = set()
    # 中文连续片段
    for m in re.finditer(r'[\u4e00-\u9fff]+', query):
        seg = m.group(0)
        for i in range(len(seg) - n + 1):
            query_ngrams.add(seg[i:i + n])

    # 英文/数字 token n-gram
    for m in re.finditer(r'[A-Za-z0-9]+', query):
        seg = m.group(0).lower()
        if len(seg) >= 2:
            query_ngrams.add(seg)

    if not query_ngrams:
        return 0.0

    # 统计 text 中命中的 n-gram
    text_lower = text.lower()
    hit_count = 0
    for m in re.finditer(r'[\u4e00-\u9fff]+', text_lower):
        seg = m.group(0)
        for i in range(len(seg) - n + 1):
            if seg[i:i + n] in query_ngrams:
                hit_count += 1

    for m in re.finditer(r'[A-Za-z0-9]+', text_lower):
        seg = m.group(0)
        if len(seg) >= 2 and seg in query_ngrams:
            hit_count += 1

    # 上限 1.0（同一 n-gram 可能出现多次导致 hit_count > 总数）
    return min(hit_count / len(query_ngrams), 1.0)


def _apply_overlap_boost(candidates: list[dict], semantic_query: str) -> None:
    """
    对候选列表应用 n-gram 精确匹配加权。
    直接修改 candidates 中每个候选的 score 字段。
    """
    if not OVERLAP_BOOST_WEIGHT or not semantic_query or not candidates:
        return

    for c in candidates:
        overlap = _compute_overlap_score(semantic_query, c.get("text", ""))
        if overlap > 0:
            boost = overlap * OVERLAP_BOOST_WEIGHT
            c["score"] = min(c["score"] + boost, 1.0)
            c["overlap_score"] = round(overlap, 3)


def _apply_identifier_boost(candidates: list[dict], identifiers: list[str] | None) -> None:
    """无标准号场景：候选文本精确包含 query 标识符时加分。

    直接修改 candidates 中每个候选的 score 字段。标识符（如 WINDP48 /
    H0153A0000）是极强的定位信号，命中即加分，避免语义 rerank 把
    「满是代码的正确表格」挤掉。
    """
    if not IDENTIFIER_BOOST_WEIGHT or not identifiers or not candidates:
        return
    idents = [i for i in identifiers if i]
    if not idents:
        return
    idents_lower = [i.lower() for i in idents]
    for c in candidates:
        text = (c.get("text", "") or "").lower()
        if not text:
            continue
        hit = any(il in text for il in idents_lower)
        if hit:
            c["score"] = min(c.get("score", 0.0) + IDENTIFIER_BOOST_WEIGHT, 1.0)
            c["identifier_hit"] = True


# 表格意图触发词：query 命中任一 → 判定为「按型号/条目查表取属性值」类问题
# （轴承内径/中心高度/安装孔直径/主体材质等属性推导，答案通常在规格/参数表中）
_TABLE_INTENT_TRIGGERS = (
    "属性", "取值", "参数", "规格", "尺寸", "数值", "指标", "型号",
    "内径", "外径", "直径", "高度", "厚度", "宽度", "材质", "材料",
    "中心高", "安装孔", "推导", "查表", "对照表", "参数表", "规格表",
    "额定", "公差", "配合", "承载", "重量", "质量", "直径系列",
)


def _detect_table_intent(query: str) -> bool:
    """判定 query 是否为「按型号/条目查表取属性值」类问题（命中触发词即 True）。

    命中后应提升 table 块在检索中的召回与排序权重，使「答案在表格里」的问题
    更可能把表格块纳入最终上下文。
    """
    if not query:
        return False
    q = query.lower()
    return any(t.lower() in q for t in _TABLE_INTENT_TRIGGERS)


def _apply_table_boost(candidates: list[dict], query: str) -> int:
    """表格意图加权：query 含「属性/取值/参数」等字样时，提升 table 候选权重。

    直接修改 candidates 的 score 字段，返回被加权的表格候选数（0=未触发/无表格）。
    两段式加权：
      - 加分：TABLE_INTENT_BOOST_WEIGHT 叠加到原分（提升相对排名，助其挤进融合池）；
      - 保底：不低于 TABLE_INTENT_FLOOR_SCORE —— 关键修复「仅被 BM25 精确命中型号的
        表格，在 RRF 融合中只得 ~0.016 极低分而沉底」以及「跨源 rerank 偏好散文、
        给密集数值表打低分」两类丢失；并置 table_intent_boost 标记，供
        _select_context_candidates 的表格保底槽无条件保留。
    兼容多级索引（meta.type=='table'）与 SimpleRAG（meta.type=='table_chunk'）两种命名。
    """
    if not TABLE_INTENT_BOOST_ENABLED or not candidates or not _detect_table_intent(query):
        return 0
    floor = min(TABLE_INTENT_FLOOR_SCORE, 1.0)
    boosted = 0
    for c in candidates:
        meta = c.get("meta") or {}
        ctype = str(meta.get("type", "") or "").lower()
        if ctype not in ("table", "table_chunk"):
            continue
        base = float(c.get("score", 0.0) or 0.0)
        new = min(base + TABLE_INTENT_BOOST_WEIGHT, 1.0)
        c["score"] = max(new, floor)
        c["table_intent_boost"] = True
        boosted += 1
    return boosted


# ────────────────── 表格意图「定向召回」（关键修复：确保表格进候选池）──────────────────
# 背景：query 带标准号时 filter_meta 生效，候选池极窄（VECTOR_TOP_K=10 / 关键词 top_k=10 /
# RRF 融合上限 16）。尺寸表是密集数值、与查询向量余弦极低，型号（如 FYC516/YAR-210）又根本
# 不在数据中导致 BM25 无法精确命中 —— 表格块几乎不会进入候选池。此时 _apply_table_boost
# 只对「已在池中」的表格加分，池里无表格则无对象可加，故必须绕过向量/BM25 的偶然性，
# 按「query 请求属性词 ↔ 表格列名/标题」直接从 kb.table_index 定向补召相关表格。

_TABLE_ATTR_BRACKET_RE = re.compile(r'【([^】]+)】')
_TABLE_ATTR_SPLIT_RE = re.compile(r'[、,，/;；\s]+')


def _extract_requested_attrs(query: str) -> list[str]:
    """从 query 中提取「请求推导的属性名」列表。

    优先解析【...】/[...] 括号内以顿号分隔的属性清单（本类查表 query 的标准格式，
    如「推导下列属性：【轴承内径、主体材质、中心高度、安装孔位置直径】」），
    回退到 _TABLE_INTENT_TRIGGERS 中出现在 query 的属性词。
    """
    attrs: list[str] = []
    for m in _TABLE_ATTR_BRACKET_RE.finditer(query or ""):
        for part in _TABLE_ATTR_SPLIT_RE.split(m.group(1)):
            p = part.strip().strip("：:）)（(")
            if len(p) >= 2 and p not in attrs:
                attrs.append(p)
    if not attrs:
        for t in _TABLE_INTENT_TRIGGERS:
            if len(t) >= 2 and t in (query or "") and t not in attrs:
                attrs.append(t)
    return attrs


def _norm_col_text(s: str) -> str:
    """归一化列名/属性词：去单位括号、LaTeX、空白，转小写，便于包含/重叠匹配"""
    if not s:
        return ""
    s = re.sub(r'[（(][^）)]*[）)]', '', s)  # 去单位括号，如 "内径 d(mm)" → "内径 d"
    s = s.replace('$', '').replace('_', '').replace(' ', '').replace('\n', '').replace('\t', '')
    return s.lower()


def _char_bigrams(s: str) -> set:
    if len(s) >= 2:
        return {s[i:i + 2] for i in range(len(s) - 1)}
    return {s} if s else set()


def _attr_col_match(attr: str, col: str) -> bool:
    """属性词与列名/标题匹配：归一化后互相包含，或字符二元组重叠率 >= 0.5"""
    na, nc = _norm_col_text(attr), _norm_col_text(col)
    if not na or not nc:
        return False
    if na in nc or nc in na:
        return True
    ba, bc = _char_bigrams(na), _char_bigrams(nc)
    if not ba or not bc:
        return False
    return len(ba & bc) / min(len(ba), len(bc)) >= 0.5


_QUOTED_RE = re.compile(r'["“\'‘]([^"”\'’]+)["”\'’]')


def _extract_product_terms(query: str, entities: dict | None = None) -> list[str]:
    """从 query 提取「产品品类/型号短语」中的中文词，用于匹配表格标题。

    本类查表 query 常把品名放在引号内（如 "FYC516带座轴承"、"轴承 YAR-210-2F"），
    去掉字母数字标识符后保留中文品类词（带座轴承 / 轴承）；再补 entities.category。
    关键：尺寸表列名多为符号（d/H/J…）无中文，属性词无法匹配列名，
    但表标题含品类词（"带立式座轴承—P 系列"），故品类词↔标题是可靠召回信号。
    """
    terms: list[str] = []
    for m in _QUOTED_RE.finditer(query or ""):
        for c in re.findall(r'[\u4e00-\u9fff]{2,}', m.group(1)):
            if c not in terms:
                terms.append(c)
    if not terms:
        for c in re.findall(r'[\u4e00-\u9fff]{2,}', query or ""):
            if c not in terms:
                terms.append(c)
    if entities:
        cat = entities.get("category")
        if cat and cat not in terms:
            terms.append(cat)
    return terms[:8]


def _recall_intent_tables(
    kb,
    filter_standard,
    query: str,
    entities: dict | None = None,
    limit: int | None = None,
) -> list[dict]:
    """表格意图定向召回：从 kb.table_index 枚举【允许标准】下的表格，按两类信号打分补召：
      1) 请求属性词（【…】清单）↔ 表格列名/标题 —— 适用于中文列名表格；
      2) 产品品类词（引号内品名，如"带座轴承"）↔ 表格标题 —— 适用于符号列名
         （d/H/J…）的尺寸表（此类表列名无中文，属性词无法匹配，只能靠品类标题召回）。
    任一信号命中即纳入候选，命中越多分越高；跨标准轮转取样保证每个允许标准都有表格入选。

    仅在能确定允许标准集合（filter_standard 非空）时启用，避免无标准号时全库枚举。
    返回 [{"text","score","meta"}]，score∈[TABLE_INTENT_FLOOR_SCORE,1.0]，meta.type=="table"。
    """
    if kb is None or not TABLE_INTENT_BOOST_ENABLED or TABLE_INTENT_RECALL_LIMIT <= 0:
        return []
    if not _detect_table_intent(query):
        return []
    table_index = getattr(kb, "table_index", None)
    if not table_index:
        return []

    # 允许标准集合
    allowed: set[str] = set()
    if isinstance(filter_standard, (list, tuple, set)):
        allowed = {c for c in filter_standard if c}
    elif filter_standard:
        allowed = {filter_standard}
    if not allowed:
        return []

    attrs = _extract_requested_attrs(query)
    prod_terms = _extract_product_terms(query, entities)
    if not attrs and not prod_terms:
        return []

    cap = limit or TABLE_INTENT_RECALL_LIMIT
    floor = min(TABLE_INTENT_FLOOR_SCORE, 1.0)
    scored: list[dict] = []
    documents = getattr(kb, "documents", {}) or {}
    n_attr = max(1, len(attrs))
    for key, table in table_index.items():
        try:
            std_code, tid = key
        except Exception:
            continue
        if std_code not in allowed:
            continue
        try:
            col_names = [c.name for c in (getattr(table, "columns", None) or [])]
        except Exception:
            col_names = []
        title = getattr(table, "title", "") or ""
        # 信号1：请求属性词 ↔ 列名/标题
        attr_hits = 0
        for a in attrs:
            if _attr_col_match(a, title) or any(_attr_col_match(a, cn) for cn in col_names):
                attr_hits += 1
        # 信号2：产品品类词 ↔ 标题（符号列名尺寸表的唯一有效信号）
        prod_hits = 0
        for p in prod_terms:
            if _attr_col_match(p, title):
                prod_hits += 1
        if attr_hits <= 0 and prod_hits <= 0:
            continue
        score = min(1.0, floor + 0.30 * (attr_hits / n_attr) + 0.15 * min(1.0, prod_hits))
        try:
            text = table.to_text()
        except Exception:
            continue
        if not text:
            continue
        scored.append({
            "text": text,
            "score": score,
            "meta": {
                "type": "table",
                "standard_code": std_code,
                "table_id": tid,
                "page_num": getattr(table, "page_num", 0),
                "page_label": getattr(table, "page_label", ""),
                "title": title,
                "file_name": getattr(documents.get(std_code), "source_file", ""),
                "intent_table_recall": True,
            },
            "_hits": attr_hits * 2 + prod_hits,
        })

    # 命中信号强者优先（属性命中权重更高），其次按分数
    scored.sort(key=lambda c: (c.get("_hits", 0), c.get("score", 0)), reverse=True)
    for c in scored:
        c.pop("_hits", None)

    # 跨标准轮转取样：保证每个允许标准都有表格进入上下文，避免单一标准霸占配额
    std_order: list[str] = []
    by_std: dict[str, list[dict]] = {}
    for c in scored:
        s = c["meta"]["standard_code"]
        if s not in by_std:
            by_std[s] = []
            std_order.append(s)
        by_std[s].append(c)
    result: list[dict] = []
    idx = 0
    while len(result) < cap and any(by_std.get(s) for s in std_order):
        s = std_order[idx % len(std_order)]
        lst = by_std.get(s)
        if lst:
            result.append(lst.pop(0))
        idx += 1
    result.sort(key=lambda c: c.get("score", 0), reverse=True)
    if result:
        logger.info(
            f"  🧭 表格意图定向召回：命中 {len(result)} 张相关表格"
            f"（请求属性 {len(attrs)} 个 + 品类词 {prod_terms}，允许标准 {sorted(allowed)}）"
        )
    return result


def _inject_intent_tables(merged: list[dict], tables: list[dict]) -> list[dict]:
    """将定向召回的表格并入候选池（按 text 去重）：
    - 已存在：仅在原分更低时提升分数，并标记 intent_table_recall；
    - 不存在：直接追加。
    """
    if not tables:
        return merged
    text_to_cand = {c.get("text", ""): c for c in merged}
    added = 0
    for t in tables:
        txt = t.get("text", "")
        if not txt:
            continue
        exist = text_to_cand.get(txt)
        if exist is not None:
            if float(exist.get("score", 0) or 0) < float(t.get("score", 0) or 0):
                exist["score"] = t["score"]
            exist.setdefault("meta", {})["intent_table_recall"] = True
            continue
        merged.append(t)
        text_to_cand[txt] = t
        added += 1
    if added:
        logger.info(f"  🧭 定向召回注入 {added} 张表格到候选池（合计 {len(merged)} 条）")
    return merged


def _force_include_by_identifier(
    semantic_query: str,
    kb,
    merged: list[dict],
    identifiers: list[str] | None,
) -> list[dict]:
    """无标准号且候选池无任一含标识符的候选时，按标识符单独关键词召回并强制并入。

    参照 layer2._force_include_inferred 模式：语义 rerank 可能把满是代码的
    正确表格挤掉，此处用 BM25 精确召回标识符命中片段兜底并入 merged。
    """
    if not identifiers or kb is None:
        return merged
    idents_lower = [i.lower() for i in identifiers if i]
    if not idents_lower:
        return merged

    # 已有候选命中任一标识符 → 无需强制召回
    for c in merged:
        text = (c.get("text", "") or "").lower()
        if any(il in text for il in idents_lower):
            return merged

    # 用标识符拼成查询单独走关键词检索（不受文件过滤，因无标准号）
    id_query = " ".join(identifiers)
    try:
        from retrieval.hybrid_search import keyword_search
        extra = keyword_search(id_query, kb, top_k=KEYWORD_TOP_K_NO_STD) or []
    except Exception as e:
        logger.warning(f"  标识符 force-include 关键词检索失败: {e}")
        return merged

    if not extra:
        return merged

    FORCE_ID_SCORE = 0.78
    existing_texts = {c.get("text", "") for c in merged}
    added = 0
    for cand in extra:
        text = cand.get("text", "") or ""
        tl = text.lower()
        # 仅并入确实含标识符的候选，避免引入噪声
        if not any(il in tl for il in idents_lower):
            continue
        if text in existing_texts:
            continue
        cand = dict(cand)
        cand["score"] = max(cand.get("score", 0.0), FORCE_ID_SCORE)
        cand.setdefault("source", "标识符召回")
        cand["identifier_forced"] = True
        merged.append(cand)
        existing_texts.add(text)
        added += 1

    if added:
        logger.info(f"  🏷 标识符 force-include：并入 {added} 条含标识符候选")
    return merged


def _apply_structural_penalty(candidates: list[dict]) -> None:
    """
    对低信息结构元素降权：_toc / _fallback_* / references。
    这些元素通常包含标准号和目录信息，但在内容问答中信息量低。
    """
    if not STRUCTURAL_PENALTY:
        return

    structural_ids = {"_toc", "references"}
    for c in candidates:
        meta = c.get("meta", {})
        cid = meta.get("clause_id", "")
        if cid in structural_ids or cid.startswith("_fallback_"):
            c["score"] = max(c["score"] - STRUCTURAL_PENALTY, 0.0)


def _unified_rerank(query: str, candidates: list[dict], top_k: int = UNIFIED_RERANK_TOP_K) -> list[dict]:
    """
    对合并后的候选做跨源统一 Rerank。
    将所有候选（不分来源）一起送入 rerank 模型，得到全局排序。
    """
    if not candidates or not UNIFIED_RERANK_AFTER_MERGE:
        return candidates

    llm = get_client()
    docs = [c.get("text", "") for c in candidates]

    try:
        from api.llm_client import rerank_cached
        # llm_fallback=False：rerank 端点不可用时直接按向量原序返回，避免 LLM 重排序拖慢响应
        reranked = rerank_cached(query, docs, top_k=min(top_k, len(docs)), llm_fallback=False)
    except Exception as e:
        logger.warning(f"  跨源统一 Rerank 失败 ({e})，退回原序")
        return candidates[:top_k]

    if not reranked:
        return candidates[:top_k]

    # 构建 text→candidate 映射（用原始 candidate 的 meta 和 source）
    text_to_candidate: dict[str, dict] = {}
    for c in candidates:
        t = c.get("text", "")
        if t and t not in text_to_candidate:
            text_to_candidate[t] = c

    # 用 rerank 分数覆盖全部候选（缺失的保留原分），再做权威/元信息保底
    rerank_score = {r.get("text", ""): r.get("score", 0.0) for r in reranked}
    rescored: list[dict] = []
    for c in candidates:
        merged = dict(c)
        base_meta = c.get("meta", {}) or {}
        score = rerank_score.get(c.get("text", ""), c.get("score", 0.0))
        # L1-4：L1 权威候选分数保底 0.9
        if base_meta.get("l1_authoritative") or any(
            kw in base_meta.get("source", "") for kw in ("属性路由", "条款直查", "表格主键")
        ):
            score = max(score, 0.9)
        merged["score"] = score
        rescored.append(merged)

    return _pin_meta_evidence(rescored, top_k)


def _pin_meta_evidence(candidates: list[dict], top_k: int) -> list[dict]:
    """元信息证据（封面/前言/范围，meta.meta_evidence）保底：

    这些条款承载「标准是什么/名称/适用范围/品类」信息，rerank 易打低分或被 top_k
    截断。保底块分数不低于 0.85 且优先占用配额，确保始终进入最终上下文；
    其余普通候选按分数补足剩余名额。
    """
    if not candidates:
        return []
    pinned, normal = [], []
    for c in candidates:
        if (c.get("meta") or {}).get("meta_evidence"):
            c["score"] = max(c.get("score", 0.0), 0.85)
            pinned.append(c)
        else:
            normal.append(c)
    pinned.sort(key=lambda x: x.get("score", 0), reverse=True)
    normal.sort(key=lambda x: x.get("score", 0), reverse=True)
    n_pin = min(len(pinned), top_k)
    kept = pinned[:n_pin] + normal[:max(0, top_k - n_pin)]
    kept.sort(key=lambda x: x.get("score", 0), reverse=True)
    return kept[:top_k]


# ────────────────── 目录块二次检索 ──────────────────────────────────────────

# TOC 条目正则：匹配 "1  范围 ………………………………………………………………………… 1" 或 "附录 A（资料性）…… 16"
_TOC_ENTRY_RE = re.compile(
    r'^(?:(\d+(?:\.\d+)*)|附录\s*([A-Z]))\s*'           # 章节号 或 附录号
    r'([^.…·\d\n]*?)'                                     # 章节标题
    r'[\s.…·]+\s*'                                        # 省略号/点号
    r'(\d+|[IVXLCDMivxlcdm]+)\s*$',                       # 页码（阿拉伯或罗马数字）
    re.MULTILINE,
)


def _parse_toc_entries(toc_text: str) -> list[dict]:
    """
    解析目录文本，提取章节条目。
    返回 [{"chapter_num": "1", "chapter_title": "范围", "page_label": "1"}, ...]
    """
    entries = []
    for m in _TOC_ENTRY_RE.finditer(toc_text):
        chapter_num = m.group(1) or m.group(2)  # 数字编号 或 附录字母
        if m.group(2):
            chapter_num = f"附录{m.group(2)}"
        chapter_title = m.group(3).strip()
        page_label = m.group(4).strip()
        if chapter_title:
            entries.append({
                "chapter_num": chapter_num,
                "chapter_title": chapter_title,
                "page_label": page_label,
            })
    return entries


def _match_toc_to_query(query: str, toc_entries: list[dict]) -> list[dict]:
    """
    将 query 与 TOC 章节标题匹配，返回按相关度排序的章节列表。
    使用 n-gram 重叠率作为匹配度。
    """
    if not toc_entries:
        return []

    # 提取 query 的中文 n-gram
    n = OVERLAP_MIN_NGRAM
    query_ngrams: set[str] = set()
    for m in re.finditer(r'[\u4e00-\u9fff]+', query):
        seg = m.group(0)
        for i in range(len(seg) - n + 1):
            query_ngrams.add(seg[i:i + n])

    if not query_ngrams:
        return []

    scored = []
    for entry in toc_entries:
        title = entry["chapter_title"]
        title_ngrams: set[str] = set()
        for m in re.finditer(r'[\u4e00-\u9fff]+', title):
            seg = m.group(0)
            for i in range(len(seg) - n + 1):
                title_ngrams.add(seg[i:i + n])

        if not title_ngrams:
            scored.append((0.0, entry))
            continue

        overlap = len(query_ngrams & title_ngrams) / len(title_ngrams)
        scored.append((overlap, entry))

    scored.sort(key=lambda x: x[0], reverse=True)
    # 只返回有匹配的
    return [entry for score, entry in scored if score > 0]


def _handle_toc_secondary_search(
    query: str,
    candidates: list[dict],
    filter_standard: str | list | None = None,
    vector_store=None,
    kb: PageIndexKB | None = None,
    embed_model: str | None = None,
    enabled_override: bool | None = None,
) -> list[dict]:
    """
    目录块二次检索：
    1. 检查候选中是否有 _toc 块
    2. 最多保留一个 _toc 块
    3. 解析 TOC 文本，匹配 query 到相关章节
    4. 用章节标题做二次向量检索（TOP-K）
    5. 用二次检索结果替换 _toc 块
    6. 返回更新后的候选列表

    Args:
        query: 语义查询（已剥离标准号）
        candidates: 合并后的候选列表
        filter_standard: 标准号（用于二次检索过滤）
        vector_store: 向量库实例（用于二次检索）
        kb / embed_model: 多知识库作用域（按请求指定 KB 与 Embedding 模型）
        enabled_override: 请求级开关。None=跟随全局配置 TOC_SECONDARY_SEARCH（默认）；
            True/False=强制开启/关闭（关闭时直接返回原候选，不触发二次向量/关键词检索，
            避免 keyword_index 冷启动重建带来的额外延迟）。
    """
    _enabled = TOC_SECONDARY_SEARCH if enabled_override is None else bool(enabled_override)
    if not _enabled or not candidates:
        return candidates

    # 找到所有 _toc 候选
    toc_indices = [
        i for i, c in enumerate(candidates)
        if c.get("meta", {}).get("clause_id") == "_toc"
    ]

    if not toc_indices:
        return candidates

    # 最多保留一个 _toc 块，多余的直接移除
    toc_idx = toc_indices[0]

    # 解析 TOC 文本
    toc_text = candidates[toc_idx].get("text", "")
    toc_entries = _parse_toc_entries(toc_text)

    if not toc_entries:
        logger.warning("  ⚠ 目录块二次检索：TOC 解析无条目，保留目录块原样")
        # 移除多余的 _toc 块
        if len(toc_indices) > 1:
            remove_set = set(toc_indices[1:])
            candidates = [c for i, c in enumerate(candidates) if i not in remove_set]
        return candidates

    # 匹配 query 到 TOC 章节
    matched = _match_toc_to_query(query, toc_entries)

    if not matched:
        logger.info(f"  ℹ 目录块二次检索：query 未匹配到 TOC 章节，保留目录块")
        # 移除多余的 _toc 块
        if len(toc_indices) > 1:
            remove_set = set(toc_indices[1:])
            candidates = [c for i, c in enumerate(candidates) if i not in remove_set]
        return candidates

    # 取匹配度最高的章节
    best_entry = matched[0]
    logger.info(
        f"  🔍 目录块二次检索：query 匹配到章节 "
        f"'{best_entry['chapter_num']} {best_entry['chapter_title']}'"
        f"（印刷页 {best_entry['page_label']}）"
    )

    # 用章节标题做二次向量检索
    secondary_query = f"{best_entry['chapter_num']} {best_entry['chapter_title']}"
    filter_meta = {"standard_code": filter_standard} if filter_standard else None

    try:
        from retrieval.layer2 import search_layer2
        _, sec_candidates = search_layer2(
            secondary_query,
            kb=kb if kb is not None else get_kb(),
            filter_meta=filter_meta,
            hint=None,
            vector_store=vector_store,
            skip_rerank=True,  # TOC 二次检索跳过 Rerank，避免额外 API 调用
            embed_model=embed_model,
        )
    except Exception as e:
        logger.warning(f"  ⚠ 目录块二次检索失败：{e}")
        # 移除多余的 _toc 块
        if len(toc_indices) > 1:
            remove_set = set(toc_indices[1:])
            candidates = [c for i, c in enumerate(candidates) if i not in remove_set]
        return candidates

    # 取 TOP-K
    sec_candidates = sec_candidates[:TOC_SECONDARY_TOP_K]

    if not sec_candidates:
        logger.info("  ℹ 目录块二次检索：无二次检索结果，保留目录块")
        if len(toc_indices) > 1:
            remove_set = set(toc_indices[1:])
            candidates = [c for i, c in enumerate(candidates) if i not in remove_set]
        return candidates

    # 标注来源
    for c in sec_candidates:
        c.setdefault("source", "TOC二次检索")

    # 移除所有 _toc 块，在原 _toc 位置插入二次检索结果
    remove_set = set(toc_indices)
    new_candidates = []
    inserted = False
    for i, c in enumerate(candidates):
        if i in remove_set:
            if not inserted:
                new_candidates.extend(sec_candidates)
                inserted = True
            # 跳过 _toc 块
        else:
            new_candidates.append(c)

    if not inserted:
        new_candidates.extend(sec_candidates)

    logger.info(
        f"  ✓ 目录块二次检索完成：移除 {len(toc_indices)} 个目录块，"
        f"插入 {len(sec_candidates)} 条二次检索结果"
    )

    return new_candidates

def _fallback_keyword_search(
    query: str,
    kb: PageIndexKB,
    hint: StructuredHint,
    filter_standard: str | list | None,
) -> list[dict]:
    """向量库不可用时的降级策略：仅使用关键词检索 + L1 结构化提示构建候选"""
    from retrieval.hybrid_search import keyword_search

    candidates: list[dict] = []

    # 1. 关键词检索
    # 应急降级路径：向量库不可用时，关键词检索是唯一兜底，故 enable=True
    # 强制启用，不受 keyword_search 全局开关影响（否则关闭开关 + 向量库故障将彻底无结果）。
    filter_std = filter_standard or hint.standard_code
    keyword_candidates = keyword_search(
        query, kb, top_k=15, filter_standard_code=filter_std, enable=True
    )
    if keyword_candidates:
        for kc in keyword_candidates:
            candidates.append({
                "text": kc.get("text", ""),
                "score": kc.get("score", 0.5),
                "meta": kc.get("meta", {}),
                "source": "关键词检索",
            })

    # 2. 从 L1 hint 中提取结构化结果
    if hint.standard_code:
        # 加入推断的条款
        for cid in (hint.inferred_clauses or [])[:5]:
            clause = kb.clause_index.get((hint.standard_code, cid))
            if clause:
                candidates.append({
                    "text": clause.to_text(),
                    "score": 0.6,
                    "meta": {
                        "type": "clause",
                        "standard_code": hint.standard_code,
                        "clause_id": cid,
                        "page_num": clause.page_num,
                    },
                    "source": "L1结构化",
                })

        # 加入推断的表格
        for tid in (hint.inferred_tables or [])[:3]:
            table = kb.table_index.get((hint.standard_code, tid))
            if table:
                candidates.append({
                    "text": table.to_text(),
                    "score": 0.6,
                    "meta": {
                        "type": "table",
                        "standard_code": hint.standard_code,
                        "table_id": tid,
                        "page_num": table.page_num,
                    },
                    "source": "L1结构化",
                })

    # 3. 精确结果直接加入
    if hint.exact_clause_text:
        candidates.append({
            "text": hint.exact_clause_text,
            "score": 0.9,
            "meta": {
                "type": "clause",
                "standard_code": hint.standard_code or "",
                "clause_id": "",
                "page_num": 0,
            },
            "source": "L1精确",
        })

    if hint.exact_table_text:
        candidates.append({
            "text": hint.exact_table_text,
            "score": 0.9,
            "meta": {
                "type": "table",
                "standard_code": hint.standard_code or "",
                "table_id": "",
                "page_num": 0,
            },
            "source": "L1精确",
        })

    # 去重（按文本内容）
    seen = set()
    unique = []
    for c in candidates:
        if c["text"] not in seen:
            seen.add(c["text"])
            unique.append(c)

    return unique[:15]


def _merge_by_ratio(
    l2_candidates: list[dict],
    simple_candidates: list[dict],
    ratio_l2: int = COLLAB_L2_RATIO,
    ratio_simple: int = COLLAB_SIMPLE_RATIO,
    max_total: int = COLLAB_MAX_TOTAL,
    simple_rag_on: bool | None = None,
) -> list[dict]:
    """按比例混合多级索引与 Simple RAG 候选，上限 max_total 条。

    比例 2:1 → 多级索引取 2/3，Simple RAG 取 1/3。
    若某一方不足配额，剩余名额自动让给另一方。

    SimpleRAG 开关关闭时，直接忽略 Simple RAG 候选，仅返回多级索引候选（上限 max_total）。
    simple_rag_on: 开关生效值。None=读全局功能开关 simple_rag（默认开启）；
    True/False=调用方已解析的生效值（含请求级三态覆盖），避免此处重读全局 flag
    导致请求级显式覆盖在合并环节失效。
    """
    # ── SimpleRAG 全局开关：关闭后只检索多级索引 ──
    if simple_rag_on is None:
        try:
            from retrieval.feature_flags import get_flag
            simple_rag_on = get_flag("simple_rag", default=True)
        except Exception:
            simple_rag_on = True
    if not simple_rag_on:
        top_l2 = l2_candidates[:max_total]
        for c in top_l2:
            c.setdefault("source", "多级索引")
        logger.info(
            f"  SimpleRAG 已关闭：仅使用多级索引 {len(top_l2)} 条（上限 {max_total}）"
        )
        return top_l2

    total_ratio = ratio_l2 + ratio_simple
    target_l2     = max_total * ratio_l2     // total_ratio   # 10
    target_simple = max_total * ratio_simple // total_ratio   # 5

    actual_l2     = min(target_l2,     len(l2_candidates))
    actual_simple = min(target_simple, len(simple_candidates))

    # 剩余名额重新分配
    remaining = max_total - actual_l2 - actual_simple
    if remaining > 0:
        if actual_l2 < target_l2:
            # 多级索引不足，让给 Simple RAG
            actual_simple = min(actual_simple + remaining, len(simple_candidates))
        else:
            # Simple RAG 不足，让给多级索引
            actual_l2 = min(actual_l2 + remaining, len(l2_candidates))

    top_l2     = l2_candidates[:actual_l2]
    top_simple = simple_candidates[:actual_simple]

    # 标注来源
    for c in top_l2:
        c.setdefault("source", "多级索引")
    for c in top_simple:
        c.setdefault("source", "SimpleRAG")

    merged = top_l2 + top_simple
    logger.info(
        f"  协作合并：多级索引 {actual_l2} 条 + Simple RAG {actual_simple} 条 "
        f"= {len(merged)} 条（上限 {max_total}）"
    )
    return merged


def _select_context_candidates(candidates: list[dict], max_chunks: int | None = None,
                               file_quota_codes: list[str] | None = None) -> list[dict]:
    """动态上下文选择：基于分数阈值 + 上限控制。

    策略：
    1. 候选已按 score 降序排列
    2. score >= CONTEXT_SCORE_THRESHOLD 的全部保留
    3. 如果达标的候选不足 CONTEXT_MIN_CHUNKS，补齐到最少条数
    4. 总数不超过 max_chunks（默认 CONTEXT_MAX_CHUNKS）上限
    5. 候选为空时返回空列表
    6. file_quota_codes（Wiki 路由选中文件）非空时自然排序优先＋保底覆盖：
       先取全局分数 top-(remaining//2) 条（保证不低于直接检索），再为每个路由
       文件保底 CONTEXT_FILE_FLOOR 条（仅补入、不挤掉高分切块），剩余名额按全局
       分数降序补齐。避免配额硬占满上限而挤掉真正最优切块（含未路由的正确标准）。

    这样宽泛性问题（多个 chunk 高分）能自动扩展上下文，
    精确问题（仅 1-2 条高分）也不会浪费 token。
    """
    if not candidates:
        return []

    cap = max_chunks if max_chunks is not None else CONTEXT_MAX_CHUNKS

    # 按 score 降序确保正确
    sorted_cands = sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)

    # 元信息证据（封面/前言/范围）无条件保留，不受阈值过滤、不被 cap 截掉
    pinned = [c for c in sorted_cands if (c.get("meta") or {}).get("meta_evidence")]
    rest = [c for c in sorted_cands if not (c.get("meta") or {}).get("meta_evidence")]

    # ── 二次召回补充证据保底槽：agentic 二次召回刻意补来的证据（带 agentic_added
    # 标记）不得再被阈值静默裁掉，否则二次召回形同虚设（召回了却进不了上下文）──
    _pinned_ids = {id(c) for c in pinned}
    agentic_pin = [
        c for c in sorted_cands
        if (c.get("meta") or {}).get("agentic_added") and id(c) not in _pinned_ids
    ]
    _pinned_ids |= {id(c) for c in agentic_pin}

    # ── SimpleRAG 协作保底槽：开关开启时无条件保留至多 3 条 SimpleRAG 候选 ──
    # 跨源统一 rerank 对简单切块的打分常低于多级索引条款，若完全按阈值裁剪，
    # SimpleRAG 内容会被整体切掉（协作检索形同虚设、检索上下文看不到简单切块）。
    # 保底槽与元信息保底同机制：不受阈值过滤，但限量避免上下文膨胀。
    try:
        from retrieval.feature_flags import get_flag
        _simple_on = get_flag("simple_rag", default=True)
    except Exception:
        _simple_on = True
    simple_pin: list[dict] = []
    if _simple_on:
        simple_pin = [
            c for c in sorted_cands
            if c.get("source") == "SimpleRAG" and id(c) not in _pinned_ids
        ][:3]
    _pinned_ids |= {id(c) for c in simple_pin}

    # ── 表格意图保底槽：查表取属性值类问题（_apply_table_boost 已打标记）时，
    #    无条件保留至多 N 条 table 候选，防密集数值表被 rerank 低分 + 阈值裁剪整体切掉。
    table_pin: list[dict] = []
    if TABLE_INTENT_PIN_SLOTS > 0:
        table_pin = [
            c for c in sorted_cands
            if c.get("table_intent_boost") and id(c) not in _pinned_ids
        ][:TABLE_INTENT_PIN_SLOTS]
    pinned_all = pinned + agentic_pin + simple_pin + table_pin
    _pinned_all_ids = {id(c) for c in pinned_all}
    rest = [c for c in rest if id(c) not in _pinned_all_ids]

    # 找出 >= 阈值的候选
    above_threshold = [c for c in rest if c.get("score", 0) >= CONTEXT_SCORE_THRESHOLD]
    below_threshold = [c for c in rest if c.get("score", 0) < CONTEXT_SCORE_THRESHOLD]

    # ── 补齐下限：仅允许弱相关（score >= 0.1，同 SIMPLE_RAG_RERANK_CUTOFF）候选补齐最少条数 ──
    # 避免首轮无强证据时，把明显无关的其他标准内容（如问 GB/T 27997 却补进
    # GB/T 10002.1 的低分块）混入上下文误导回答；宁缺毋滥，交由二次召回补救。
    _BACKFILL_FLOOR = 0.1
    backfill_pool = [c for c in below_threshold if c.get("score", 0) >= _BACKFILL_FLOOR]

    # 不足最少条数时（含保底块），从弱相关候选中补齐
    if len(pinned_all) + len(above_threshold) < CONTEXT_MIN_CHUNKS:
        needed = CONTEXT_MIN_CHUNKS - len(pinned_all) - len(above_threshold)
        above_threshold.extend(backfill_pool[:max(0, needed)])

    # 保底块优先占用配额，普通候选补足剩余名额
    n_pin = min(len(pinned_all), cap)
    kept_pin = pinned_all[:n_pin]
    remaining = max(0, cap - n_pin)
    quota_count = 0
    if file_quota_codes:
        # ── Wiki 路由自然排序优先＋保底覆盖：先取全局 top-(remaining//2) 条
        #    （保证不低于直接检索），再为每路由文件保底 floor 条（仅补入、不挤掉
        #    高分切块），剩余名额按全局分数降序补齐。修复配额硬占满上限致目标
        #    表格/未路由正确标准切块被整体挤出。纯内存分组，零额外 IO/嵌入调用。──
        codes = list(dict.fromkeys(code for code in file_quota_codes if code))
        floor = CONTEXT_FILE_FLOOR
        merit_reserve = max(1, remaining // 2)
        by_code: dict = {}
        for c in above_threshold:
            by_code.setdefault((c.get("meta") or {}).get("standard_code"), []).append(c)
        # 1) 自然排序优先：全局 top merit_reserve 条（above_threshold 已降序）
        picked = above_threshold[:merit_reserve]
        picked_ids = {id(c) for c in picked}
        # 2) 每路由文件保底 floor 条（仅 append 补入，不删除自然排序高分切块）
        for code in codes:
            have = sum(1 for c in picked if (c.get("meta") or {}).get("standard_code") == code)
            need = floor - have
            for c in by_code.get(code, []):
                if need <= 0:
                    break
                if id(c) not in picked_ids:
                    picked.append(c); picked_ids.add(id(c)); need -= 1
        # 3) 剩余名额按全局分数降序补齐（可来自任何文件）
        for c in above_threshold:
            if len(picked) >= remaining:
                break
            if id(c) not in picked_ids:
                picked.append(c); picked_ids.add(id(c))
        kept_rest = picked[:remaining]
        _code_set = set(codes)
        quota_count = sum(1 for c in kept_rest
                          if (c.get("meta") or {}).get("standard_code") in _code_set)
    else:
        kept_rest = above_threshold[:remaining]
    selected = kept_pin + kept_rest
    selected.sort(key=lambda x: x.get("score", 0), reverse=True)

    if len(selected) != len(candidates):
        logger.info(
            f"  动态上下文选择：{len(candidates)} 条候选 → "
            f"阈值={CONTEXT_SCORE_THRESHOLD}, 选中 {len(selected)} 条"
            f"（上限={cap}, 最少={CONTEXT_MIN_CHUNKS}, 元信息保底={len(pinned)}, "
            f"二次召回保底={len(agentic_pin)}, SimpleRAG保底={len(simple_pin)}, "
            f"表格保底={len(table_pin)}, 文件保底={quota_count}）"
        )
    return selected


def _format_merged_context(candidates: list[dict]) -> str:
    """将混合候选格式化为 LLM 上下文，标注来源（多级索引/SimpleRAG）

    注意：调用方应先调用 _select_context_candidates 过滤候选，
    确保 context 和 evidence 使用同一份候选列表。
    """
    if not candidates:
        return ""
    parts = []
    for i, c in enumerate(candidates, 1):
        meta = c.get("meta", {})
        src  = c.get("source", "")
        std  = meta.get("standard_code", "")
        cid  = meta.get("clause_id") or meta.get("table_id", "")
        page = meta.get("page_num", "")
        page_label = meta.get("page_label", "")
        fname = meta.get("file_name", "")
        score = c.get("score", 0)
        header = f"〔来源{i}({src})〕 {std} {cid}"
        if page:
            header += f"（p.{page}）"
            if page_label and str(page_label) != str(page):
                header += f"（印刷页{page_label}）"
        if fname:
            header += f"  ⟨{fname}⟩"
        header += f"  score={score:.3f}"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(parts)

# 每次进程启动生成唯一的日志文件路径（tempdir 下，进程结束时自动清理）
_LLM_LOG_FILE: Path | None = None

def _get_llm_log_file() -> Path:
    """获取当前进程的 LLM 调用日志文件路径（首次调用时创建）"""
    global _LLM_LOG_FILE
    if _LLM_LOG_FILE is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = Path(tempfile.gettempdir()) / "hrrag_logs"
        log_dir.mkdir(exist_ok=True)
        _LLM_LOG_FILE = log_dir / f"llm_calls_{ts}.log"
        logger.info(f"LLM 调用日志文件: {_LLM_LOG_FILE}")
    return _LLM_LOG_FILE


def _log_llm_call(query: str, context: str, source: str = "", kb: str = "", model: str = "") -> None:
    """将每次 LLM 调用的检索结果追加写入日志文件
    写入顺序：先 User（用户问题），再 System（检索结果），不记录系统提示词。
    头部同时记录本次问答针对的知识库（kb）与实际使用模型（model），便于溯源核对。
    """
    log_path = _get_llm_log_file()
    sep = "=" * 70
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n{sep}\n")
            f.write(f"[{ts}]  Query: {query}\n")
            if kb:
                f.write(f"         KB: {kb}\n")
            if model:
                f.write(f"         Model: {model}\n")
            if source:
                f.write(f"         Source: {source}\n")
            f.write(f"{sep}\n")
            f.write(f"\n--- USER ---\n{query}\n")
            if context:
                f.write(f"\n--- SYSTEM (检索结果) ---\n{context}\n")
            f.write(f"\n{sep}\n\n")
    except OSError as e:
        logger.warning(f"写入 LLM 日志失败: {e}")


# ────────────────── Layer 3：LLM 合成答案 ─────────────────────────────────

def _search_layer3(
    query: str,
    context: str | None = None,
    source: str = "",
    model: str | None = None,
    kb: str = "",
    images: list[str] | None = None,
) -> RetrievalResult | None:
    """
    Layer 3：将检索到的上下文传给 LLM，生成最终自然语言答案
    若有 tools（Function Calling），尝试多步工具调用；否则直接合成
    images：用户上传图片（多模态问答），有图时无检索上下文也直接生成
    """
    from api.llm_client import build_user_content, normalize_user_images
    from app.prompt_templates import get_active_system_prompt
    user_images = normalize_user_images(images)
    if not context and not user_images:
        return None

    llm = get_client()

    _ctx_text = context or "（本轮无检索结果，请基于用户上传的图片与问题作答）"
    messages = [
        {"role": "system", "content": get_active_system_prompt()},
        {"role": "system", "content": CTX_ANSWER_INSTRUCTION + "\n\n" + _ctx_text},
        {"role": "user",   "content": build_user_content(query, user_images)},
    ]

    # 记录 LLM 调用内容到临时日志文件（先写User再写System，不记录系统提示词）
    # 同时落知识库标识与实际模型，便于核对「问答针对哪个库 / 用了哪个模型」
    from config import MODEL_NAMES as _MN
    _model_disp = _MN.get(model, model) if model else "(单例默认)"
    logger.info(f"  🤖 L3 合成: kb={kb or '-'} model={_model_disp} source={source or '-'} query={query[:40]!r}")
    _log_llm_call(query, context, source=source, kb=kb, model=_model_disp)

    try:
        # model 显式透传（与在线流式 api_query_stream 的 chat_stream(model=actual_model) 一致）：
        # 不传时会退化到全局单例 get_client() 首次创建时固化的旧默认模型，
        # 造成「上下文相同但同步接口答案与在线端不一致」。
        result = llm.chat(messages, model=model, temperature=0.0)
        answer = result.get("answer", "").strip()
        # 采集本轮回答生成的 token 用量（仅回答生成，不含检索阶段 LLM 调用）
        _l3_usage = result.get("usage") or {}
    except Exception as e:
        logger.error(f"  L3 LLM 合成异常: {type(e).__name__}: {e}")
        return None

    # 检查是否返回异常（覆盖 chat() 内部重试耗尽后返回的错误消息）
    if not answer or answer.startswith("[LLM"):
        logger.warning(f"  L3 LLM 合成失败: {answer[:100]}")
        return None

    _ev = {
        "method": "llm_synthesis",
        "context_length": len(context or ""),
        # 保留 L3 实际喂给答题模型的 context，供评测侧复用做 grounding（改法 B）
        # 评判模型拿到的是与答题模型完全一致的原文，消除"评判侧截断/漏 chunk 导致误判幻觉"
        "llm_context": context or "",
    }
    if user_images:
        # 仅记数量标记，图片本体已随用户消息 evidence_json 落库，避免证据体积膨胀
        _ev["user_images_count"] = len(user_images)
    # 本轮问答花费的 tokens 总数（仅回答生成阶段）
    if _l3_usage.get("total_tokens") is not None:
        _ev["tokens"] = _l3_usage.get("total_tokens")
        _ev["llm_usage"] = _l3_usage

    return RetrievalResult(
        layer="L3",
        confidence=0.80,
        answer_text=answer,
        evidence=_ev,
    )


def _execute_tool(fn_name: str, fn_args: dict, kb: PageIndexKB) -> str:
    """执行工具调用，返回字符串结果"""
    if fn_name == "lookup_clause":
        std_code  = fn_args.get("standard_code", "")
        clause_id = fn_args.get("clause_id", "")
        clause = kb.clause_index.get((std_code, clause_id))
        return clause.to_text() if clause else f"条款 {std_code} §{clause_id} 未找到"

    elif fn_name == "lookup_table_row":
        std_code  = fn_args.get("standard_code", "")
        table_id  = fn_args.get("table_id", "")
        key_value = fn_args.get("key_value", "")
        table = kb.table_index.get((std_code, table_id))
        if not table:
            return f"表格 {std_code} {table_id} 未找到"
        row = table.query_row(key_value)
        if row:
            return "\n".join(f"{k}: {v}" for k, v in row.items())
        return f"表格 {table_id} 中未找到 key={key_value} 的行，表格内容：\n{table.to_text()}"

    return f"未知工具：{fn_name}"


# ────────────────── Query 扩展与多路召回融合 ───────────────────────────────

_QUERY_EXPANSIONS: dict[str, list[str]] = {
    "壁厚":    ["公称壁厚", "壁厚系列"],
    "外径":    ["公称外径"],
    "dn":      ["公称外径"],
    "落锤":    ["落锤冲击", "冲击试验"],
    "冲击":    ["落锤冲击", "冲击试验"],
    "液压":    ["液压试验", "静液压"],
    "压力":    ["公称压力", "工作压力"],
    "pn":      ["公称压力"],
    "密封":    ["密封试验", "压力试验"],
    "检验":    ["出厂检验", "型式检验"],
    "维卡":    ["维卡软化温度"],
    "拉伸":    ["拉伸屈服应力"],
    "适用":    ["适用范围", "范围"],
    "范围":    ["适用范围"],
    "水温":    ["温度", "使用温度"],
}

# ── 跨语言术语映射（中文 ↔ 英文）──────────────────────────────────────
# 用于知识库中英文标准（ASME/ISO/BS/JIS/EN等）的跨语言检索
# key = 中文术语，value = 英文等价词列表（按优先级排序）
CROSS_LANG_MAP: dict[str, list[str]] = {
    # ── 紧固件产品类型（中文→英文）──
    "弹簧垫圈":   ["spring lock washer", "helical spring-lock washer", "spring washer"],
    "锁紧垫圈":   ["lock washer"],
    "弹簧垫":     ["spring washer"],
    "平垫圈":     ["plain washer", "flat washer"],
    "齿形垫圈":   ["tooth lock washer"],
    "内齿垫圈":   ["internal tooth lock washer"],
    "外齿垫圈":   ["external tooth lock washer"],
    "沉头垫圈":   ["countersunk washer"],
    "斜垫圈":     ["beveled washer", "bevel washer"],
    "垫圈":       ["washer"],
    "螺栓":       ["bolt", "hexagon bolt", "hex bolt"],
    "螺母":       ["nut", "hexagon nut", "hex nut"],
    "螺柱":       ["stud"],
    "螺钉":       ["screw"],
    "自攻螺钉":   ["tapping screw", "self-tapping screw"],
    # ── 紧固件参数（中文→英文）──
    "硬度":       ["hardness"],
    "抗拉强度":   ["tensile strength"],
    "屈服强度":   ["yield strength"],
    "螺纹":       ["thread"],
    "螺距":       ["pitch"],
    "公称直径":   ["nominal diameter"],
    "公称尺寸":   ["nominal size"],
    "对边宽度":   ["width across flats"],
    "内径":       ["inside diameter"],
    "外径":       ["outside diameter"],
    "厚度":       ["thickness"],
    "性能等级":   ["property class", "performance class"],
    "材料":       ["material"],
    # ── 德语术语（德语→中文，用于查询德语标准）──
    # DIN 标准常见术语
    "Washer":        ["垫圈"],
    "Scheibe":       ["垫圈", "平垫圈"],
    "Bolz":          ["螺栓"],
    "Schraube":      ["螺栓", "螺钉"],
    "Mutter":        ["螺母"],
    "Gewind":        ["螺纹"],
    "Nenngröße":     ["公称尺寸", "公称直径"],
    "Nennmaß":       ["公称尺寸"],
    "Durchmesser":   ["直径"],
    "Bolzendurchmesser": ["螺栓直径"],
    "Gewinde":       ["螺纹"],
    "Steigung":      ["螺距"],
    "Härte":         ["硬度"],
    "Festigkeit":    ["强度"],
    "Zugfestigkeit": ["抗拉强度"],
    "Streckgrenze":  ["屈服强度", "屈服极限"],
    "Dicke":         ["厚度"],
    "Breite":        ["宽度"],
    "Höhe":          ["高度"],
    "Gewicht":       ["重量", "质量"],
    "Oberfläche":    ["表面"],
    "Behandlung":    ["处理", "表面处理"],
    "Edelstahl":     ["不锈钢"],
    "Stahl":         ["钢"],
    "Rundstahl":     ["圆钢"],
    "Flachstahl":    ["扁钢"],
    "Winkelstahl":   ["角钢"],
    "Profil":        ["型材"],
    "Rohr":          ["管材", "管道"],
    "Rohrdurchmesser": ["管外径"],
    "Wanddicke":     ["壁厚"],
    "Innendurchmesser": ["内径"],
    "Außendurchmesser": ["外径"],
    # DIN 标准表格术语
    "Tabelle":       ["表", "表格"],
    "Tabelle 1":     ["表1"],
    "Tabelle 2":     ["表2"],
    "Tabelle 3":     ["表3"],
    "Typ":           ["型号", "类型"],
    "Ausführung":    ["型式", "执行方式"],
    "Maße":          ["尺寸"],
    "Grenzmaß":      ["极限尺寸"],
    "Nennmaß":       ["公称尺寸"],
    "Festigkeitsklasse": ["性能等级"],
    # DIN 垫圈/紧固件特定术语
    "Scheibe":       ["垫圈"],
    "Flachscheibe":  ["平垫圈"],
    "Fächer":        ["齿形"],
    "Sicherung":     ["锁紧"],
    "Feder":         ["弹簧"],
    "Klemmung":      ["夹紧"],
    "Dorn":          ["芯轴"],
    "Buchse":        ["衬套"],
    "Hülse":         ["套筒"],
    "Stift":         ["销"],
    "Nagel":         ["钉"],
    "Klammer":       ["夹"],
    "Halter":        ["支架"],
    "Lager":         ["轴承"],
    "Dichtung":      ["密封"],
    "Dichtring":     ["密封圈"],
    "O-Ring":        ["O型圈"],
    # ── 法语术语（法语→中文，用于查询NF标准）──
    "Rondelle":      ["垫圈"],
    "Vis":           ["螺钉", "螺栓"],
    "Écrou":         ["螺母"],
    "Boulon":        ["螺栓"],
    "Écrou":         ["螺母"],
    "Filetage":      ["螺纹"],
    "Diamètre":      ["直径"],
    "Épaisseur":     ["厚度"],
    "Largeur":       ["宽度"],
    "Longueur":      ["长度"],
    "Hauteur":       ["高度"],
    "Résistance":    ["强度"],
    "Dureté":        ["硬度"],
    "Matière":       ["材料"],
    "Tableau":       ["表", "表格"],
    "Type":          ["类型"],
    "Normale":       ["公称"],
    "Nominal":       ["公称"],
    "Intérieur":     ["内部", "内径"],
    "Extérieur":     ["外部", "外径"],
    "Min":           ["最小"],
    "Max":           ["最大"],
    # ── 反向映射：英文→中文（扩展）──
    "washer":     ["垫圈"],
    "bolt":       ["螺栓"],
    "nut":        ["螺母"],
    "screw":      ["螺钉"],
    "hardness":   ["硬度"],
    "thread":     ["螺纹"],
    "thickness":  ["厚度"],
    "diameter":   ["直径"],
    "width":      ["宽度"],
    "height":     ["高度"],
    "weight":     ["重量", "质量"],
    "material":   ["材料"],
    "grade":      ["等级"],
    "class":      ["等级", "性能等级"],
    "type":       ["类型"],
    "nominal":    ["公称"],
    "minimum":    ["最小"],
    "maximum":    ["最大"],
    "inner":      ["内"],
    "outer":      ["外"],
    "inside":     ["内", "内径"],
    "outside":    ["外", "外径"],
    "plain":      ["平"],
    "flat":       ["平"],
    "spring":     ["弹簧"],
    "lock":       ["锁紧"],
    "tooth":      ["齿"],
    "internal":   ["内"],
    "external":   ["外"],
    "countersunk":["沉头"],
    "beveled":    ["斜"],
    "hexagon":    ["六角"],
    "hex":        ["六角"],
    "property":   ["性能"],
    "performance":["性能"],
    "table":      ["表"],
    "figure":     ["图"],
    "appendix":   ["附录"],
    "annex":      ["附录"],
    "clause":     ["条款"],
    "section":    ["章节"],
    "dimension":  ["尺寸"],
    "dimensions": ["尺寸"],
    "weight":     ["重量"],
    "mass":       ["质量"],
    # ── 欧洲数字格式处理（逗号→点）──
    # 当查询中包含 "3,2" 格式的欧洲数字时，同时生成 "3.2" 变体
    # 此映射在 _expand_query 中单独处理
}


# ── 欧洲数字格式 → 美式转换 ─────────────────────────────────────────
# 匹配 "3,2"（欧洲小数点）格式，转换为 "3.2"
_EURO_DECIMAL_RE = re.compile(r'(\d+),(\d+)')
# 匹配英寸分数格式 "1-1/2", "3/4", "2-3/8"
_INCH_FRACTION_RE = re.compile(r'(\d+)-(\d+)/(\d+)')
_INCH_SIMPLE_FRACTION_RE = re.compile(r'(\d+)/(\d+)')


def _normalize_european_numbers(query: str) -> list[str]:
    """
    将欧洲数字格式（逗号作为小数点）转换为美式格式，生成变体。
    例如："3,2" → "3.2"，"19,9" → "19.9"
    同时处理英寸分数："1-1/2" → "1.5"，"3/4" → "0.75"
    """
    variants = []

    # 1. 欧洲小数点转换
    def _replace_euro_decimal(match: re.Match) -> str:
        return f"{match.group(1)}.{match.group(2)}"

    euro_variant = _EURO_DECIMAL_RE.sub(_replace_euro_decimal, query)
    if euro_variant != query:
        variants.append(euro_variant)

    # 2. 英寸分数转换 (带整数部分)
    def _replace_inch_fraction(match: re.Match) -> str:
        whole = int(match.group(1))
        num = int(match.group(2))
        den = int(match.group(3))
        if den > 0:
            decimal = whole + num / den
            return f"{decimal:.4g}"
        return match.group(0)

    inch_variant = _INCH_FRACTION_RE.sub(_replace_inch_fraction, query)
    if inch_variant != query:
        variants.append(inch_variant)

    # 3. 简单分数转换 (如 3/4，但需避免匹配日期 2023-2024 等)
    # 仅匹配独立的分数（非日期格式）
    if not _INCH_FRACTION_RE.search(query):
        def _replace_simple_fraction(match: re.Match) -> str:
            num = int(match.group(1))
            den = int(match.group(2))
            if den > 0 and num < den * 10:  # 合理的分数值
                decimal = num / den
                return f"{decimal:.4g}"
            return match.group(0)

        simple_variant = _INCH_SIMPLE_FRACTION_RE.sub(_replace_simple_fraction, query)
        if simple_variant != query and simple_variant not in variants:
            variants.append(simple_variant)

    return variants


def _expand_query(query: str, entities: dict | None = None, no_std: bool = False) -> list[str]:
    """
    生成 Query 的同义/补全变体。返回列表包含原始 Query。
    1. 同义扩展：中文→中文同义词（_QUERY_EXPANSIONS）
    2. 跨语言扩展：中文/德文/法文→英文/中文等价词（CROSS_LANG_MAP），用于检索英文标准
    3. 数字格式转换：欧洲逗号小数→美式点小数，英寸分数→小数
    4. 无标准号（no_std）时：优先追加「table_title + key_value」「identifiers」重组变体，
       这些是查表类问题的强定位信号，放在变体前列以占据 6 变体上限内的高价值位置。
    """
    variants = [query]

    # 0'. 无标准号：table_title/key_value/identifiers 重组变体（高优先，置于前列）
    if no_std and entities:
        table_title = (entities.get("table_title") or "").strip()
        key_value = (entities.get("key_value") or "").strip()
        idents = entities.get("identifiers") or []
        # 表名短语 + 主键值
        if table_title and key_value:
            v = f"{table_title} {key_value}"
            if v != query and v not in variants:
                variants.append(v)
        # 表名短语单独
        if table_title and table_title not in query:
            if table_title not in variants:
                variants.append(table_title)
        # 标识符（逐个 + 组合）
        for idt in idents[:3]:
            if idt and idt not in variants:
                variants.append(idt)
        if table_title and idents:
            v = f"{table_title} {idents[0]}"
            if v not in variants:
                variants.append(v)

    lowered = query.lower()

    # 0. 数字格式转换（欧洲逗号 → 美式点，英寸分数 → 小数）
    number_variants = _normalize_european_numbers(query)
    for nv in number_variants:
        if nv not in variants:
            variants.append(nv)

    # 1. 同义扩展（中文→中文）
    for keyword, aliases in _QUERY_EXPANSIONS.items():
        if keyword in lowered:
            for alias in aliases[:1]:  # 每个关键词只取一个主要别名
                variant = query.replace(keyword, alias)
                if variant != query and variant not in variants:
                    variants.append(variant)

    # 2. 跨语言扩展（中文/德文/法文 → 英文/中文）
    # 检测查询中包含的术语，生成等价词查询变体
    cross_lang_terms = []
    for term, translations in CROSS_LANG_MAP.items():
        # 精确匹配（区分大小写的德语/法语术语）
        if term in query:
            cross_lang_terms.append((term, translations[0]))
        # 小写匹配（英文术语）
        elif term.lower() in lowered:
            cross_lang_terms.append((term, translations[0]))

    if cross_lang_terms:
        # 生成替换变体：将检测到的术语替换为等价词
        en_variant = query
        for term, translation in cross_lang_terms:
            if term in en_variant:
                en_variant = en_variant.replace(term, translation)
            elif term.lower() in en_variant.lower():
                # 保留原始大小写进行替换
                idx = en_variant.lower().find(term.lower())
                if idx >= 0:
                    en_variant = en_variant[:idx] + translation + en_variant[idx + len(term):]
        if en_variant != query and en_variant not in variants:
            variants.append(en_variant)

        # 再生成一个混合变体（原始查询 + 关键词追加）
        en_keywords = " ".join(
            t for _, t in cross_lang_terms
        )
        mixed_variant = f"{query} {en_keywords}"
        if mixed_variant not in variants:
            variants.append(mixed_variant)

    # 3. 跨语言反向扩展（英文→中文）
    for en_term, cn_terms in CROSS_LANG_MAP.items():
        en_term_lower = en_term.lower()
        if en_term_lower in lowered and en_term_lower not in lowered.replace(" ", ""):
            for cn_term in cn_terms[:1]:
                variant = query.replace(en_term, cn_term)
                if variant != query and variant not in variants:
                    variants.append(variant)
                    break

    # 限制最多 6 个变体（原始 + 数字格式 + 同义 + 英文 + 混合 + 反向）
    return variants[:6]


def _merge_layer2_results(
    query: str,
    candidate_lists: list[list[dict]],
    hint,
) -> tuple:
    """
    合并多个 Query 变体的 L2 候选，去重并按分数排序。
    若原始 Query 有达标结果则优先返回；否则返回最佳候选及其上下文。
    """
    if not candidate_lists:
        return None, []

    merged: dict[str, dict] = {}
    for candidates in candidate_lists:
        for c in candidates:
            text = c.get("text", "")
            if not text:
                continue
            if text in merged:
                # 取最高分数
                merged[text]["score"] = max(merged[text]["score"], c.get("score", 0))
            else:
                merged[text] = {
                    "text": text,
                    "score": c.get("score", 0),
                    "meta": c.get("meta", {}),
                }

    sorted_candidates = sorted(merged.values(), key=lambda x: x["score"], reverse=True)

    if not sorted_candidates:
        return None, []

    best = sorted_candidates[0]
    best_meta = best.get("meta", {})

    # 复用 L2 置信度计算逻辑
    from retrieval.layer2 import _compute_confidence
    confidence = _compute_confidence(best["score"], best_meta)

    if confidence >= L2_THRESHOLD:
        result = RetrievalResult(
            layer="L2",
            confidence=confidence,
            answer_text=best["text"],
            evidence={
                "type":          best_meta.get("type", ""),
                "standard_code": best_meta.get("standard_code", ""),
                "clause_id":     best_meta.get("clause_id", ""),
                "table_id":      best_meta.get("table_id", ""),
                "page_num":      best_meta.get("page_num", 0),
                "rerank_score":  best["score"],
                "top_results":   [
                    {"text": c["text"][:80], "score": c["score"]}
                    for c in sorted_candidates[:3]
                ],
            },
        )
        return result, sorted_candidates

    return None, sorted_candidates


# ────────────────── 主检索入口 ─────────────────────────────────────────────

def retrieve(query: str, vector_store_backend: str | None = None, kb_scope=None,
             skip_rerank: bool | None = None, enable_simple_rag: bool | None = None,
             enable_keyword_search: bool | None = None,
             enable_secondary_recall: bool | None = None,
             llm_model: str | None = None,
             images: list[str] | None = None) -> RetrievalResult:
    """
    协作检索主入口：
      L1 → 结构化精确查找（产出 StructuredHint）
      L2 → 向量检索 + Rerank（多级索引候选）
      Simple RAG → 协作检索（不再兜底，与 L2 同步召回）
      合并 → 按 2:1 比例混合（多级索引:SimpleRAG），上限 15 条
      L3 → LLM 基于混合上下文合成自然语言答案
      兜底 → L3 合成失败时返回模板

    Args:
        query: 用户问题
        vector_store_backend: 向量库后端（chroma / polar），None 时使用 config 默认值
        kb_scope: 知识库作用域（app.kb_registry.KbScope）；None 时跟随全局活跃库
        skip_rerank: 是否跳过跨源统一 rerank。None=跟随全局（LLM_EARLY_START 早启动
            或系统设置「Rerank 重排」开关关闭时跳过，与 /api/kb/context 口径一致）；
            True=强制跳过（返回粗排候选，更快）；False=强制执行（传参优先于全局设置）。
        enable_simple_rag: SimpleRAG 检索通道。None=跟随平台功能开关 simple_rag
            （默认开启，与现有在线行为一致）；True/False=请求级显式开/关。
        enable_keyword_search: 关键词(BM25)检索。None=跟随平台功能开关 keyword_search
            （默认开启，在线问答走此路径）；True/False=请求级显式开/关。
        enable_secondary_recall: 目录块二次召回。None=跟随全局配置 TOC_SECONDARY_SEARCH
            （默认开启，在线问答走此路径）；True/False=请求级显式开/关。
        llm_model: 指定 L3 合成/agentic 改写使用的 LLM 模型（接口点 ID）。None 时用
            config.LLM_MODEL（已 get_active_profile 同步最新配置），与在线流式端
            actual_model = req.llm_model or _cfg.LLM_MODEL 完全一致。
        images: 用户上传图片列表（多模态问答），透传 L3 合成；有图时无检索
            上下文也直接带图生成，不落兜底模板。
    """
    from vector_store import get_vector_store

    # ── 响应时间计时起点（同步接口口径：检索阶段 vs 总耗时；无首字概念）──
    _retrieve_t0 = time.time()

    # ── 检索开关生效值解析（None=跟随全局，四条路径口径统一）──
    from retrieval.feature_flags import get_flag as _get_flag, resolve_skip_rerank as _resolve_skip_rerank
    _use_simple = _get_flag("simple_rag", default=True) if enable_simple_rag is None else bool(enable_simple_rag)
    _skip_rerank = _resolve_skip_rerank(skip_rerank)

    if kb_scope is None:
        from app.kb_registry import resolve_scope
        kb_scope = resolve_scope(None)
    _kb_suffix = kb_scope.suffix
    _embed_model = kb_scope.embed_model
    # 知识库标识（id+name）：贯穿 L3 合成日志/LLM 调用日志，便于核对问答针对的库
    _kb_label = f"{kb_scope.id}({getattr(kb_scope, 'name', '') or kb_scope.id})"

    # ── LLM 模型解析（与在线流式 api_query_stream 完全对齐）─────────────────
    # 在线端：先 _cfg.get_active_profile() 同步 Nacos/Redis 最新模型配置，再取
    #   actual_model = req.llm_model or _cfg.LLM_MODEL，并显式传给 chat_stream(model=...)。
    # 此前同步 L3 合成走 get_client().chat() 不传 model，用的是全局单例首次创建时
    #   固化的旧默认模型，导致「上下文相同但答案不一致」。此处统一解析并全链路透传。
    import config as _cfg_model
    try:
        _cfg_model.get_active_profile()
    except Exception:
        pass
    _actual_model = llm_model or _cfg_model.LLM_MODEL
    try:
        _actual_model_display = _cfg_model.MODEL_NAMES.get(_actual_model, _actual_model)
    except Exception:
        _actual_model_display = _actual_model

    kb = get_kb(_kb_suffix)
    logger.info(f"Query: {query} (backend={vector_store_backend or 'default'}, kb={kb_scope.id})")

    main_store = get_vector_store(vector_store_backend, collection_name="pvc_u_clauses", suffix=_kb_suffix)
    simple_store = get_vector_store(vector_store_backend, collection_name=SIMPLE_RAG_COLLECTION, suffix=_kb_suffix)

    # Step 0：Query 理解
    entities = parse_query(query)
    logger.info(f"  实体: {entities}")

    # ── 文件过滤：当 Query 明确指定标准号时，全链路硬过滤（支持多标准号）──
    filter_standard, filter_meta = _resolve_standard_filter(entities, kb)
    if filter_meta:
        logger.info(f"  📎 文件过滤已启用：仅检索 {filter_standard}")

    # ── 语义查询提取：剥离标准号与结构化标签，消除嵌入污染 ─────────────
    semantic_query = _build_semantic_query(query, filter_standard)
    if semantic_query != query:
        logger.info(f"  🧹 语义查询提取：'{query[:40]}...' → '{semantic_query[:40]}...'")

    # ── 页码检索：当 query 包含页码引用时，直接按页码过滤 ──────────
    page_ref = _detect_page_query(query)
    if page_ref:
        logger.info(f"  📌 页码检索模式：页码={page_ref}")
        merged_candidates = _handle_page_query(page_ref, filter_standard, main_store, simple_store if _use_simple else None, kb=kb)
        context_parts = []
        hint_context_pg = ""
        merged_context_pg = _format_merged_context(merged_candidates)
        if merged_context_pg:
            context_parts.append(merged_context_pg)
        context_pg = "\n\n---\n\n".join(context_parts) if context_parts else None
        _log_llm_call(query, context_pg or "", source="页码检索", kb=_kb_label, model=_actual_model_display)
        _retrieve_ms_pg = int((time.time() - _retrieve_t0) * 1000)
        l3_result = _search_layer3(query, context=context_pg, source="页码检索", model=_actual_model, kb=_kb_label, images=images)
        if l3_result:
            l3_result.evidence["kb_source"] = "页码检索"
            l3_result.evidence["merged_count"] = len(merged_candidates)
            l3_result.evidence["page_ref"] = page_ref
            l3_result.evidence["retrieved_sources"] = _collect_retrieved_sources(merged_candidates, None)
            l3_result.evidence["llm_model"] = _actual_model
            l3_result.evidence["model"] = _actual_model_display
            # 响应时间拆分（同步接口无首字，仅检索/总计）
            l3_result.evidence["timing"] = {
                "retrieve_ms": _retrieve_ms_pg,
                "total_ms": int((time.time() - _retrieve_t0) * 1000),
            }
            # 溯源数据（同步接口落库用）
            l3_result.context = context_pg or ""
            l3_result.candidates = merged_candidates
            l3_result.hint = None
            return l3_result
        logger.info("  页码检索后继续正常检索流程")

    # ── Query 扩展：生成同义变体 ──
    query_variants = _expand_query(semantic_query, entities=entities, no_std=(filter_meta is None))

    # ── 检索路由补充召回：尽早并行提交（无路由零开销），统一 rerank 前收集 ──
    import concurrent.futures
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
        # 提交 L2 搜索任务（hint=None, skip_rerank=True，L1 完成后再加权）
        # 跳过 per-variant rerank，后续统一 rerank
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
            _, candidates = future.result()
            if candidates:
                if hint:
                    candidates = _force_include_inferred(kb, candidates, hint)
                    _apply_hint_weights(candidates, hint)
                    candidates.sort(key=lambda x: x["score"], reverse=True)
                all_candidates.append(candidates)

        # 收集 SimpleRAG 结果（通道关闭时为空）
        simple_candidates = simple_future.result() if simple_future is not None else []

    l2_result, l2_candidates = _merge_layer2_results(query, all_candidates, hint)

    # 安全网：确保文件过滤在融合后仍然生效（防止 RRF 融合引入非匹配候选，支持多标准号）
    if filter_standard and l2_candidates:
        before = len(l2_candidates)
        _allowed_std = (set(filter_standard)
                        if isinstance(filter_standard, (list, tuple, set))
                        else {filter_standard})
        l2_candidates = [
            c for c in l2_candidates
            if c.get("meta", {}).get("standard_code") in _allowed_std
        ]
        if before != len(l2_candidates):
            logger.info(f"  📎 融合后文件过滤：{before} → {len(l2_candidates)} 条候选")

    # L2 候选后处理：精确匹配加权 + 结构元素降权
    _apply_overlap_boost(l2_candidates, semantic_query)
    # 表格意图加权：查表取属性值类问题时提升 table 候选（含仅被 BM25 低分召回者）
    _apply_table_boost(l2_candidates, semantic_query)
    # 无标准号时：标识符精确命中加权（强定位信号，防语义 rerank 挤掉代码型表格）
    _identifiers = entities.get("identifiers") if filter_meta is None else None
    if _identifiers:
        _apply_identifier_boost(l2_candidates, _identifiers)
    _apply_structural_penalty(l2_candidates)
    l2_candidates.sort(key=lambda x: x["score"], reverse=True)

    # SimpleRAG 候选后处理：精确匹配加权 + 结构元素降权
    if simple_candidates:
        logger.info(f"  ✓ Simple RAG 协作检索命中 {len(simple_candidates)} 条候选")
    _apply_overlap_boost(simple_candidates, semantic_query)
    _apply_table_boost(simple_candidates, semantic_query)
    if _identifiers:
        _apply_identifier_boost(simple_candidates, _identifiers)
    _apply_structural_penalty(simple_candidates)
    simple_candidates.sort(key=lambda x: x["score"], reverse=True)

    # 按比例混合（多级索引 : Simple RAG = 2:1）
    # 无标准号时扩大混合上限，保证正确表格进入统一 rerank 前的候选池
    _merge_max_total = COLLAB_MAX_TOTAL if filter_meta else COLLAB_MAX_TOTAL_NO_STD
    merged_candidates = _merge_by_ratio(
        l2_candidates if l2_candidates else [],
        simple_candidates if simple_candidates else [],
        max_total=_merge_max_total,
        simple_rag_on=bool(_use_simple),
    )

    # 无标准号 + 标识符：候选池无任一含标识符候选时，按标识符强制召回并入
    if filter_meta is None and _identifiers:
        merged_candidates = _force_include_by_identifier(
            semantic_query, kb, merged_candidates, _identifiers
        )

    # ── 向量库为空的降级策略：当 L2 和 Simple RAG 均无结果时 ──────────────
    if not merged_candidates and not l2_candidates:
        logger.warning("  ⚠ 向量库无结果（可能是 profile 切换导致 embedding 模型不兼容），启用关键词检索降级")
        merged_candidates = _fallback_keyword_search(
            semantic_query, kb, hint, filter_standard
        )
        if merged_candidates:
            logger.info(f"  ✓ 关键词降级检索命中 {len(merged_candidates)} 条候选")

    # ── 检索路由补充召回收集：并入候选池（主库优先去重），后续统一 rerank 自然裁剪 ──
    try:
        _ref_candidates = _ref_future.result(timeout=30)
        if _ref_candidates:
            merged_candidates = merge_ref_candidates(merged_candidates, _ref_candidates)
            logger.info(f"  ✓ 检索路由补充召回并入 {len(_ref_candidates)} 条候选")
    except Exception as e:
        logger.warning(f"  检索路由补充召回失败，跳过（不影响主库问答）: {e}")
    finally:
        _ref_executor.shutdown(wait=False)

    # ── 目录块二次检索：检测 _toc 块并替换为二次检索结果 ─────────────────
    merged_candidates = _handle_toc_secondary_search(
        semantic_query, merged_candidates, filter_standard, main_store,
        kb=kb, embed_model=_embed_model,
        enabled_override=enable_secondary_recall,
    )

    # ── 跨源统一重排：合并后对所有候选做一次统一 Rerank ─────────────────
    if UNIFIED_RERANK_AFTER_MERGE and merged_candidates and not _skip_rerank:
        pre_top_score = merged_candidates[0]["score"] if merged_candidates else 0
        # 无标准号时放大 rerank 保留数，保证正确表格进入 LLM 上下文
        _rerank_top_k = UNIFIED_RERANK_TOP_K if filter_meta else UNIFIED_RERANK_TOP_K_NO_STD
        merged_candidates = _unified_rerank(semantic_query, merged_candidates, top_k=_rerank_top_k)
        if merged_candidates:
            post_top_score = merged_candidates[0]["score"] if merged_candidates else 0
            logger.info(f"  🔄 跨源统一重排完成：{len(merged_candidates)} 条候选，"
                        f"top score {pre_top_score:.3f} → {post_top_score:.3f}")

    # ── 表格意图定向召回（关键修复）：带标准号时候选池极窄、尺寸表向量/BM25 难召回，
    #    直接按「请求属性词 ↔ 表格列名/标题」从 kb.table_index 补召相关表格并入池，
    #    再经随后的 _apply_table_boost 保底加分 + 表格保底槽，确保表格块进入最终上下文 ──
    _intent_tables = _recall_intent_tables(kb, filter_standard, semantic_query, entities)
    if _intent_tables:
        merged_candidates = _inject_intent_tables(merged_candidates, _intent_tables)

    # ── 表格意图加权（rerank 后）：rerank 会用模型分覆盖原分且偏好散文，
    #    此处对 table 候选重新加分+保底并置 table_intent_boost 标记，
    #    供 _select_context_candidates 的表格保底槽无条件保留（无论 rerank 是否跳过都生效）──
    if _apply_table_boost(merged_candidates, semantic_query):
        merged_candidates.sort(key=lambda x: x.get("score", 0), reverse=True)

    # ── 动态上下文选择 + 合并 L1 精确结果作为 L3 上下文 ────────────────
    # 在构建 context 之前过滤，确保 context 和 evidence 使用同一份候选
    _ctx_max = CONTEXT_MAX_CHUNKS if filter_meta else CONTEXT_MAX_CHUNKS_NO_STD
    merged_candidates = _select_context_candidates(merged_candidates, max_chunks=_ctx_max)

    context_parts = []

    # L1 精确结果优先放入上下文
    hint_context = _format_hint_context(hint)
    if hint_context:
        context_parts.append(hint_context)

    # 混合候选（多级索引 + Simple RAG）
    merged_context = _format_merged_context(merged_candidates)
    if merged_context:
        context_parts.append(merged_context)

    context = "\n\n---\n\n".join(context_parts) if context_parts else None

    if l2_result:
        logger.info(f"  ✓ L2 检索达标（conf={l2_result.confidence:.2f}），多级索引+SimpleRAG 协作送入 L3")
    elif merged_candidates:
        logger.info(f"  ⚠ L2 检索未达标，但有 {len(merged_candidates)} 条混合候选，送入 L3 合成")

    # ── 章节层级智能二次召回（与流式在线问答 api_query_stream 链路对齐）──────
    # 在线问答（/query/stream）在首轮上下文不足时会先执行 agentic 二次召回补救
    # （maybe_agentic_recall：把被稀释的长 query 改写为聚焦检索词 + 全局二次召回），
    # 而同步 /api/query 此前缺失该步骤，首轮无候选即直接兜底，造成「在线能答、
    # 接口未检索到候选」的链路不一致。此处补齐，由 KV 开关 hierarchy_search 控制
    # （默认开启，与流式一致）。仅在首轮上下文为空/弱（top 分低于阈值）时触发，
    # 避免给健康查询增加额外 LLM 决策开销；此场景正是流式补救实际生效的地方，
    # 最终上下文与流式路径一致。
    try:
        from retrieval.feature_flags import get_flag as _get_flag_agentic
        _agentic_on = _get_flag_agentic("hierarchy_search", default=True)
    except Exception:
        _agentic_on = False
    if _agentic_on:
        try:
            from config import CONTEXT_SCORE_THRESHOLD as _CST
        except Exception:
            _CST = 0.2
        _top_score = max(
            (float(c.get("score", 0.0) or 0.0) for c in (merged_candidates or [])),
            default=0.0,
        )
        _need_recall = (not context) or (not merged_candidates) or _top_score < _CST
        if _need_recall:
            try:
                from retrieval.agentic_recall import maybe_agentic_recall
                _aug_context, _aug_candidates, _aug_trace = maybe_agentic_recall(
                    query, context, merged_candidates, hint, _actual_model,
                    kb_suffix=_kb_suffix, embed_model=_embed_model,
                    enable_simple_rag=enable_simple_rag,
                )
                if _aug_trace:
                    context = _aug_context
                    merged_candidates = _aug_candidates
                    logger.info(
                        f"  🔎 agentic 二次召回补充 {_aug_trace.get('added')} 条证据"
                        f"（同步链路，共 {len(merged_candidates)} 条候选）"
                    )
            except Exception as e:
                logger.warning(f"agentic 二次召回失败，使用原上下文: {e}")

    # ── Layer 3：LLM 合成答案（基于多级索引+SimpleRAG 混合上下文）────────
    _retrieve_ms = int((time.time() - _retrieve_t0) * 1000)
    l3_result = _search_layer3(query, context=context, source="多级索引+SimpleRAG协作", model=_actual_model, kb=_kb_label, images=images)
    if l3_result:
        # 把 L1/L2 的最佳证据附加到 L3 结果
        l3_result.evidence["hint"] = {
            "has_exact_hit":    hint.has_exact_hit,
            "source":           hint.source,
            "inferred_clauses": hint.inferred_clauses,
            "inferred_tables":  hint.inferred_tables,
            "exact_value":      hint.exact_value,
        }
        # L1-7：添加 l1_hit / l1_source 便于监控统计
        l3_result.evidence["l1_hit"] = hint.has_exact_hit
        l3_result.evidence["l1_source"] = hint.source
        # 来源召回评测：归集本次检索命中的全部来源标识（表级/条款级）
        l3_result.evidence["retrieved_sources"] = _collect_retrieved_sources(merged_candidates, hint)
        if l2_result and l2_result.evidence:
            l3_result.evidence["source"] = l2_result.evidence
        elif l2_candidates:
            best = l2_candidates[0]
            best_meta = best.get("meta", {})
            source_evidence = {
                "standard_code": best_meta.get("standard_code", ""),
                "clause_id":     best_meta.get("clause_id", ""),
                "table_id":      best_meta.get("table_id", ""),
                "page_num":      best_meta.get("page_num", 0),
                "rerank_score":  best.get("score", 0),
            }
            source_evidence.update(_build_page_image_evidence(best, kb))
            l3_result.evidence["source"] = source_evidence
        l3_result.evidence["kb_source"] = "多级索引+SimpleRAG协作"
        l3_result.evidence["merged_count"] = len(merged_candidates)
        l3_result.evidence["l2_count"] = sum(1 for c in merged_candidates if c.get("source") == "多级索引")
        l3_result.evidence["simple_count"] = sum(1 for c in merged_candidates if c.get("source") == "SimpleRAG")
        # 本次问答实际使用的 LLM 模型（与在线端溯源信息口径一致，供接口返参展示/核对）
        l3_result.evidence["llm_model"] = _actual_model
        l3_result.evidence["model"] = _actual_model_display
        # 响应时间拆分（同步接口无首字，仅检索/总计）
        l3_result.evidence["timing"] = {
            "retrieve_ms": _retrieve_ms,
            "total_ms": int((time.time() - _retrieve_t0) * 1000),
        }
        # 溯源数据（同步接口落库用，与流式接口 event_stream 落库标准对齐）：
        # candidates 为 _select_context_candidates 过滤后的列表，
        # 与构建 context / 回答中「来源编号：N」同源，证据映射不会错位
        l3_result.context = context or ""
        l3_result.candidates = merged_candidates
        l3_result.hint = hint
        return l3_result

    # ── 兜底 ─────────────────────────────────────────────────────────────
    # 区分两类兜底原因，便于排查（与流式路径的 note 口径对齐）：
    #   context 为空 → 检索阶段无候选（知识库无相关内容或过滤过严）
    #   context 非空 → LLM 合成失败（调用异常或返回空答案）
    if context:
        _fb_note = "L3 合成失败（LLM 调用异常或返回空答案）"
    else:
        _fb_note = "未检索到候选（当前知识库未找到与查询相关的内容）"
    logger.info(f"  ⚠️ {_fb_note}，返回兜底模板")
    return RetrievalResult(
        layer="fallback",
        confidence=0.0,
        answer_text=FALLBACK_RESPONSE,
        evidence={"note": _fb_note, "kb_source": "无"},
    )
