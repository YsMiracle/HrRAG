"""GraphRAG 外部引用文档跨库读取
================================
全品类库通过检索路由 search_refs: [{kb_id, codes}] 引用源库文档（is_ref 虚拟条目，
零数据搬运）。图谱构建/LLM 抽取/图遍历取正文此前只读当前活跃库 PageIndex，
外部文件完全不在图谱链路内。本模块提供统一的跨库读取入口：

  - ref_doc_sources(): 白名单外部文档 code → 源库信息（轻量，不加载正文）
  - iter_ref_docs():   逐文档流式加载源库分片（构图/抽取用，内存 O(单文档)）
  - get_ref_doc():     单文档跨库读取（图遍历 join 正文用）

口径对齐 retrieval.ref_recall：
  - 单跳不递归；源库删除/墓碑/enabled=False 文档剔除；
  - 本库已有同 code 文档时本库优先（外部让位）；
  - 任何源库异常仅 log + 跳过，绝不阻断主库构建/检索。
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Iterator

logger = logging.getLogger(__name__)

# 源库 store 缓存：suffix → (store, 加载时刻)。构建期逐文档读取复用同一 store，
# TTL 60s 摊销索引加载开销；源库文档更新最迟 60s 后可见（构建场景可接受）。
_STORE_CACHE: dict[str, tuple[Any, float]] = {}
_STORE_LOCK = threading.Lock()
_STORE_TTL = 60.0


def _local_doc_codes() -> set[str]:
    """当前活跃库 PageIndex 文档 code 集合（只读 keys，轻量）。"""
    import config as _cfg
    from knowledge_base.page_index import _store_enabled

    kb_path = _cfg.get_kb_json_path()
    try:
        if _store_enabled(kb_path):
            from knowledge_base.page_index_store import open_store
            return set(open_store(kb_path).doc_codes())
        if kb_path.exists():
            import json
            with open(kb_path, "r", encoding="utf-8") as f:
                return set(json.load(f).get("documents", {}).keys())
    except Exception as e:
        logger.warning(f"[graph-ref] 本库文档清单读取失败: {e}")
    return set()


def _source_store(suffix: str):
    """打开源库分片 store（带 TTL 缓存）；不可分片时返回 None。"""
    now = time.monotonic()
    with _STORE_LOCK:
        hit = _STORE_CACHE.get(suffix)
        if hit and now - hit[1] < _STORE_TTL:
            return hit[0]
    from config import KB_DIR
    from knowledge_base.page_index import _store_enabled

    kb_path = KB_DIR / f"page_index{suffix}.json"
    store = None
    if _store_enabled(kb_path):
        from knowledge_base.page_index_store import open_store
        from app.kb_meta_kv import get_kv_key_page_index_doc_prefix
        store = open_store(kb_path)
        try:
            store.merge_cloud_shards(kv_prefix=get_kv_key_page_index_doc_prefix(suffix))
        except Exception as e:
            logger.warning(f"[graph-ref] 源库(suffix={suffix}) 云端分片合并失败（用本地分片）: {e}")
    with _STORE_LOCK:
        _STORE_CACHE[suffix] = (store, time.monotonic())
    return store


def _source_doc_codes(scope) -> set[str]:
    """源库文档 code 集合：分片索引优先，旧单文件/get_kb 回退。"""
    store = _source_store(scope.suffix)
    if store is not None:
        return set(store.doc_codes())
    from retrieval.retriever import get_kb
    return set(get_kb(scope.suffix).documents.keys())


def ref_doc_sources() -> dict[str, dict]:
    """白名单外部文档 code → {kb_id, kb_name, kb_suffix}（轻量，不加载正文）。

    剔除：源库已删除、墓碑/停用文档、源库不存在的 code、本库已有同 code。
    任何源库异常仅 log + 跳过。
    """
    from app.kb_registry import get_search_refs, get_entry, resolve_scope, get_active_id

    try:
        refs = get_search_refs(get_active_id())
    except Exception as e:
        logger.warning(f"[graph-ref] 检索路由读取失败: {e}")
        return {}
    if not refs:
        return {}

    local_codes = _local_doc_codes()
    out: dict[str, dict] = {}
    for ref in refs:
        rid = str(ref.get("kb_id") or "").strip()
        codes = {str(c).strip() for c in (ref.get("codes") or []) if str(c).strip()}
        if not rid or not codes:
            continue
        try:
            if not get_entry(rid):
                logger.info(f"[graph-ref] 源库已删除，跳过: {rid}")
                continue
            scope = resolve_scope(rid)
            from retrieval.ref_recall import _blocked_codes
            allowed = codes - _blocked_codes(scope) - local_codes - set(out.keys())
            if not allowed:
                continue
            available = allowed & _source_doc_codes(scope)
            for code in sorted(available):
                out[code] = {"kb_id": scope.id, "kb_name": scope.name, "kb_suffix": scope.suffix}
            missing = allowed - available
            if missing:
                logger.info(f"[graph-ref] 源库 {rid} 白名单中 {len(missing)} 个文档未解析/不存在，跳过")
        except Exception as e:
            logger.warning(f"[graph-ref] 源库 {rid} 外部文档清单读取失败，跳过: {e}")
    return out


def ref_doc_metas() -> dict[str, dict]:
    """外部文档轻量元信息：code → {kb_id, kb_name, kb_suffix, title, category, source_file}。

    仅读源库分片索引（不加载正文），供图谱构建管理文档列表展示外部条目。
    """
    out: dict[str, dict] = {}
    for code, source in ref_doc_sources().items():
        meta: dict = {}
        try:
            store = _source_store(source.get("kb_suffix", ""))
            if store is not None:
                meta = store.doc_meta(code) or {}
        except Exception as e:
            logger.debug(f"[graph-ref] 外部文档 {code} 元信息读取失败: {e}")
        out[code] = {
            **source,
            "title": meta.get("title", "") or "",
            "category": meta.get("category", "") or "",
            "source_file": meta.get("source_file", "") or "",
            # 条款数（轻量索引字段）：供 LLM 抽取阶段进度 total 估算
            "clause_count": int(meta.get("clause_count", 0) or 0),
        }
    return out


def _load_from_source(code: str, source: dict):
    """按来源信息从源库加载单文档（分片优先，get_kb 回退）。"""
    suffix = source.get("kb_suffix", "")
    store = _source_store(suffix)
    if store is not None:
        return store.get_doc(code)
    from retrieval.retriever import get_kb
    return get_kb(suffix).documents.get(code)


def iter_ref_docs(doc_codes: set[str] | None = None) -> Iterator[tuple[str, Any, dict]]:
    """流式产出 (code, StructuredStandard, 源库信息)。

    doc_codes 非空时仅产出范围内文档（增量构建）；None 为全部外部白名单文档。
    单文档加载失败仅 log + 跳过。
    """
    sources = ref_doc_sources()
    if doc_codes:
        sources = {c: s for c, s in sources.items() if c in doc_codes}
    for code, source in sources.items():
        try:
            std = _load_from_source(code, source)
        except Exception as e:
            logger.warning(f"[graph-ref] 外部文档 {code} 跨库加载失败，跳过: {e}")
            continue
        if std is None:
            continue
        yield code, std, source


def get_ref_doc(code: str) -> tuple[Any, dict] | None:
    """单文档跨库读取（图遍历 join 正文用）；非外部白名单文档返回 None。"""
    source = ref_doc_sources().get(code)
    if not source:
        return None
    try:
        std = _load_from_source(code, source)
    except Exception as e:
        logger.warning(f"[graph-ref] 外部文档 {code} 跨库读取失败: {e}")
        return None
    if std is None:
        return None
    return std, source


def invalidate_source_cache() -> None:
    """源库 store 缓存失效（源库文档更新/删除后可主动调用）。"""
    with _STORE_LOCK:
        _STORE_CACHE.clear()