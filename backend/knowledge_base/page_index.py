"""
PageIndex 序列化/反序列化
将 PageIndexKB 持久化为 JSON，供 build_kb.py 写入、retriever.py 加载
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from dataclasses import asdict

from .models import (
    PageIndexKB, StructuredStandard, ClauseContent,
    StructuredTable, TableColumn, TOCEntry, FigureContent,
)

logger = logging.getLogger(__name__)


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """原子写文本文件：先写同目录临时文件再 os.replace 覆盖。

    构建按文件逐个 checkpoint 落盘，若中断时直接 write_text 可能留下
    截断/半写文件，导致 page_index.json 损坏、已构建文件“丢失”。
    原子替换保证任意时刻文件要么是旧的完整内容、要么是新的完整内容。

    临时文件名必须进程/线程唯一（PID + uuid）：parallel_slots 多子进程并行
    构建时，各自“读整库 → 加本标准 → 写回整库”均落到同一个 page_index 文件；
    若共用固定名 .tmp，多个写者会交错 truncate/写入同一临时文件，os.replace
    落盘后得到“一份完整 JSON + 另一份 JSON 尾部碎片”的损坏内容（实测：
    JSONDecodeError: Extra data）。与 page_index_store._atomic_write_text 同款修复。
    """
    import uuid
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(text, encoding=encoding)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


# 延迟导入 kb_framework.indexer，避免循环依赖
def _rebuild_kb_indexes(kb) -> None:
    """加载后自动重建多级索引"""
    from kb_framework.indexer import rebuild_indexes
    from kb_framework.registry import load_registry
    from knowledge_base.attribute_route import load_routes
    from config import get_registry_file, ROUTES_FILE

    registry = load_registry(get_registry_file())
    routes = load_routes(ROUTES_FILE)
    rebuild_indexes(kb, registry=registry, routes=routes)


# ────────────────── 序列化 ────────────────────────────────────────────────

def _store_enabled(kb_path: Path | None = None) -> bool:
    """分片化存储是否启用：env PAGE_INDEX_SHARDS != '0' 且分片目录存在。

    兼容旧调用方（传旧 page_index.json 路径）；None 时从 config 推导。
    """
    import os as _os
    flag = _os.environ.get("PAGE_INDEX_SHARDS", "1")
    if flag == "0":
        return False
    from knowledge_base.page_index_store import store_exists
    if kb_path is None:
        import config as _cfg
        kb_path = _cfg.get_kb_json_path()
    return store_exists(kb_path)


def save_kb(kb: PageIndexKB, out_path: Path,
            sync_codes: set[str] | None = None) -> None:
    """保存 PageIndexKB：本地文件 + 云端 KV 分片双写。

    云端分片（page_index_doc:{code}）按文档粒度镜像到应用库 KbMetaKV，
    实现多端同步：云端（UAT）构建的文档分片，本地拉取合并后即可
    查看/检索（向量在共享 PolarDB，缺的只是 PageIndex 结构化数据）。
    分片写入失败仅告警，不影响本地文件。

    Args:
        sync_codes: 仅回写这些 code 的云端分片（定向回写）。用于单文件增量
            构建——避免每构建 1 个文档就把 KB 中所有文档分片全量重写一遍
            （N 文档 = N×全量 KV 写）。为 None 时回写全部分片（向后兼容）。
            本地 page_index.json 始终整文件原子写（单文件 replace 开销可接受）。
    """
    # ── 分片化存储优先（P0）──
    if _store_enabled(out_path):
        from knowledge_base.page_index_store import open_store
        store = open_store(out_path)
        if sync_codes is not None:
            # 定向回写：仅写/删 sync_codes 内文档（单文件增量 checkpoint）
            for code in sync_codes:
                if code in kb.documents:
                    store.put_document(code, kb.documents[code])
                else:
                    store.remove_document(code)
        else:
            # 全量 diff：目标集 vs 现有索引 → 增删（管理端删除/全量保存）
            current = set(store.doc_codes())
            target = set(kb.documents)
            for code in current - target:
                store.remove_document(code)
            for code in target:
                store.put_document(code, kb.documents[code])
            # 属性路由全量同步（与旧 _write_kb_file 语义一致）
            store._index["attribute_routes"] = [
                {
                    "category":       r.category,
                    "attr_aliases":   r.attr_aliases,
                    "standard_code":  r.standard_code,
                    "table_id":       r.table_id,
                    "condition_cols": r.condition_cols,
                    "target_column":  r.target_column,
                    "pre_transform":  r.pre_transform,
                    "priority":       r.priority,
                }
                for r in kb.attribute_routes
            ]
        store.rewrite_index()
        logger.info(f"知识库已保存（分片化）→ {store.root}（{len(store.doc_codes())} 份标准）")
        return

    _write_kb_file(kb, out_path)
    _sync_kb_docs_to_kv(kb, sync_codes=sync_codes, suffix=out_path.stem.removeprefix("page_index"))


def _write_kb_file(kb: PageIndexKB, out_path: Path, include_images: bool = True) -> None:
    """将 PageIndexKB 保存为本地 JSON（page_image_refs 分离到 page_images.json）

    include_images=False 用于“合并写回”场景：kb 从文件加载后内存中的
    page_image_refs 已被清空，再写 page_images.json 会把云端已有图片数据
    清掉，故跳过（page_index.json 本身不含图片数据，安全）。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "documents": {
            code: _std_to_dict(std) for code, std in kb.documents.items()
        },
        "attribute_routes": [
            {
                "category":      r.category,
                "attr_aliases":  r.attr_aliases,
                "standard_code": r.standard_code,
                "table_id":      r.table_id,
                "condition_cols": r.condition_cols,
                "target_column": r.target_column,
                "pre_transform": r.pre_transform,
                "priority":      r.priority,
            }
            for r in kb.attribute_routes
        ],
    }
    # 紧凑序列化（去掉 indent 缩进）：page_index.json 全库可达 60-90MB，
    # indent=2 会让 json.dumps 的临时字符串再膨胀 ~1.7 倍，构建子进程每次
    # checkpoint 全量重写时内存峰值显著。紧凑格式 json.loads 完全兼容，
    # 文件更小 → 加载更快、子进程整库驻留（load_kb）也更省。
    _atomic_write_text(out_path, json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    logger.info(f"知识库已保存 → {out_path}（{len(kb.documents)} 份标准）")

    if include_images:
        # 将 page_image_refs 分离存储，避免 page_index.json 过大
        save_page_images(kb, out_path)


def _sync_kb_docs_to_kv(kb: PageIndexKB,
                        sync_codes: set[str] | None = None, suffix: str | None = None) -> bool:
    """逐文档分片镜像到应用库 KV（带 built_at 时间戳，供多端合并时判断新旧）。

    sync_codes 非空时只回写这些 code 的分片（定向回写，单文件增量构建用，
    N→1 省去每文档 N 次全量分片写）；为 None 时回写 KB 中全部分片（向后兼容）。
    """
    try:
        from datetime import datetime, timezone
        from app.kb_meta_kv import (
            kv_save_many, get_kv_key_page_index_doc_prefix,
        )
        now = datetime.now(timezone.utc).isoformat()
        prefix = get_kv_key_page_index_doc_prefix(suffix)
        if sync_codes is not None:
            targets = {c: std for c, std in kb.documents.items() if c in sync_codes}
        else:
            targets = kb.documents
        items = {
            prefix + code: {"built_at": now, "doc": _std_to_dict(std)}
            for code, std in targets.items()
        }
        if not items:
            return True
        ok = kv_save_many(items)
        if ok:
            logger.info(f"知识库分片已镜像到云端 KV（{len(items)} 份标准）")
        return ok
    except Exception as e:
        logger.warning(f"知识库分片镜像云端 KV 失败（仅本地文件生效）: {e}")
        return False


# ── 页面图片分离存储 ──

_page_images_cache: dict | None = None


def save_page_images(kb: PageIndexKB, kb_path: Path) -> None:
    """将所有 clause/table 的 page_image_refs 保存到单独文件（随 embedding 版本隔离）"""
    from config import get_page_images_path
    images_path = get_page_images_path()
    images_data: dict[str, list[str]] = {}
    for code, std in kb.documents.items():
        for cid, clause in std.clauses.items():
            if clause.page_image_refs:
                images_data[f"{code}:{cid}"] = clause.page_image_refs
        for tid, table in std.tables.items():
            if table.page_image_refs:
                images_data[f"{code}:{tid}"] = table.page_image_refs
        for fid, figure in getattr(std, "figures", {}).items():
            if getattr(figure, "image_ref", ""):
                images_data[f"{code}:fig:{fid}"] = [figure.image_ref]
    _atomic_write_text(images_path, json.dumps(images_data, ensure_ascii=False))
    logger.info(f"页面图片已保存 → {images_path}（{len(images_data)} 条）")


def load_page_images(kb_path: Path) -> dict:
    """懒加载页面图片（仅在需要溯源时调用）"""
    global _page_images_cache
    if _page_images_cache is None:
        from config import get_page_images_path
        images_path = get_page_images_path()
        if images_path.exists():
            _page_images_cache = json.loads(images_path.read_text(encoding="utf-8"))
        else:
            _page_images_cache = {}
    return _page_images_cache


def reset_page_images_cache() -> None:
    """清除页面图片缓存（KB重建后调用）"""
    global _page_images_cache
    _page_images_cache = None


def clean_polardb_page_images(dry_run: bool = True) -> dict:
    """清理 PolarDB(应用库 KV) 中早期残留的 base64 页面图片数据。

    背景：图片溯源改为 OTS 快照后，写 KV 时 page_image_refs / image_ref 已强制置空，
    但早期版本构建的 page_index_doc:{code} 分片中可能仍残留大量 base64 字符串，
    占用 KV 存储。本函数遍历所有分片，统计并（非 dry_run 时）清空这些残留。

    Args:
        dry_run: True=仅统计不写回；False=实际清空并回写 KV + 本地 page_images.json
    Returns:
        统计信息 dict：{dry_run, shards, docs_with_data, refs_cleared,
                        bytes_before, bytes_after, saved_bytes, local_file_cleared}
    """
    from app.kb_meta_kv import (
        kv_load_prefix, kv_save_many, get_kv_key_page_index_doc_prefix,
    )

    prefix = get_kv_key_page_index_doc_prefix()
    shards = kv_load_prefix(prefix)

    refs_cleared = 0
    docs_with_data = 0
    bytes_before = 0
    updates: dict[str, object] = {}

    for code, value in shards.items():
        if not isinstance(value, dict):
            continue
        doc = value.get("doc")
        if not isinstance(doc, dict):
            continue
        doc_dirty = False

        def _measure(s: str) -> int:
            return len(s.encode("utf-8")) if isinstance(s, str) else 0

        # clauses[*].page_image_refs
        for c in (doc.get("clauses") or {}).values():
            if not isinstance(c, dict):
                continue
            refs = c.get("page_image_refs")
            if isinstance(refs, list) and refs:
                doc_dirty = True
                for r in refs:
                    refs_cleared += 1
                    bytes_before += _measure(r) if isinstance(r, str) else 0
                c["page_image_refs"] = []
        # tables[*].page_image_refs
        for t in (doc.get("tables") or {}).values():
            if not isinstance(t, dict):
                continue
            refs = t.get("page_image_refs")
            if isinstance(refs, list) and refs:
                doc_dirty = True
                for r in refs:
                    refs_cleared += 1
                    bytes_before += _measure(r) if isinstance(r, str) else 0
                t["page_image_refs"] = []
        # figures[*].image_ref
        for f in (doc.get("figures") or {}).values():
            if not isinstance(f, dict):
                continue
            ir = f.get("image_ref")
            if isinstance(ir, str) and ir:
                doc_dirty = True
                refs_cleared += 1
                bytes_before += _measure(ir)
                f["image_ref"] = ""

        if doc_dirty:
            docs_with_data += 1
            if not dry_run:
                updates[prefix + code] = value

    result = {
        "dry_run": dry_run,
        "shards": len(shards),
        "docs_with_data": docs_with_data,
        "refs_cleared": refs_cleared,
        "bytes_before": bytes_before,
        "saved_bytes": 0 if dry_run else bytes_before,
        "local_file_cleared": False,
    }

    if not dry_run and updates:
        ok = kv_save_many(updates)
        result["kv_written"] = ok
        result["shards_updated"] = len(updates)
        # 同步清空本地 page_images*.json（当前多数已为 {}）
        try:
            from config import get_page_images_path
            images_path = get_page_images_path()
            _atomic_write_text(images_path, json.dumps({}, ensure_ascii=False))
            reset_page_images_cache()
            result["local_file_cleared"] = True
        except Exception as e:
            logger.warning(f"清理本地 page_images 文件失败: {e}")

    logger.info(
        f"[clean-page-images] dry_run={dry_run} 分片={result['shards']} "
        f"含残留文档={docs_with_data} 清理条目={refs_cleared} "
        f"释放字节={result['saved_bytes']}"
    )
    return result



def _std_to_dict(std: StructuredStandard) -> dict:
    return {
        "standard_code": std.standard_code,
        "title":         std.title,
        "version":       std.version,
        "category":      std.category,
        "source_file":   std.source_file,
        "page_count":    std.page_count,
        "metadata":      std.metadata,
        "toc": [
            {"level": t.level, "number": t.number, "title": t.title, "page_num": t.page_num}
            for t in std.toc
        ],
        "clauses": {
            cid: {
                "clause_id":       c.clause_id,
                "title":           c.title,
                "text":            c.text,
                "page_num":        c.page_num,
                "page_label":      c.page_label,
                "modality":        c.modality,
                "related_tables":  c.related_tables,
                "cross_refs":      c.cross_refs,
                "hierarchy_path":  c.hierarchy_path,
                "parent_id":       c.parent_id,
                "ancestor_titles": c.ancestor_titles,
                "page_image_refs": [],  # base64图片单独存储到page_images.json
                "standard_code":   c.standard_code,
            }
            for cid, c in std.clauses.items()
        },
        "tables": {
            tid: {
                "table_id":        t.table_id,
                "title":           t.title,
                "clause_id":       t.clause_id,
                "page_num":        t.page_num,
                "page_label":      t.page_label,
                "standard_code":   t.standard_code,
                "columns": [
                    {"name": col.name, "unit": col.unit,
                     "data_type": col.data_type, "is_key": col.is_key}
                    for col in t.columns
                ],
                "rows":            t.rows,
                "notes":           t.notes,
                "row_index":       t.row_index,
                "page_image_refs": [],  # base64图片单独存储到page_images.json
            }
            for tid, t in std.tables.items()
        },
        "figures": {
            fid: {
                "figure_id":   f.figure_id,
                "caption":     f.caption,
                "description": f.description,
                "page_num":    f.page_num,
                "page_label":  f.page_label,
                "clause_id":   f.clause_id,
                "standard_code": f.standard_code,
                "image_ref":   "",  # base64图片单独存储到page_images.json
            }
            for fid, f in getattr(std, "figures", {}).items()
        },
    }


# ────────────────── 反序列化 ──────────────────────────────────────────────

def load_kb(path: Path) -> PageIndexKB:
    """从本地加载 PageIndexKB（纯本地，不合并云端分片）。

    分片化存储启用时从分片组装（materialize_full，语义与旧整库文件一致）；
    否则回退旧单文件格式。
    """
    if _store_enabled(path):
        from knowledge_base.page_index_store import open_store
        return open_store(path).materialize_full()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _kb_from_raw(raw)


def load_kb_merged(path: Path, kv_prefix: str | None = None,
                   merge_cloud: bool = True) -> tuple[PageIndexKB, bool]:
    """本地 ∪ 云端 KV 分片合并加载（多端同步入口）。

    合并规则（防单侧遮蔽，同 registry KV 同款并集策略）：
    - 本地没有的标准号 → 采用云端分片（如 UAT 构建的 GB/T 70.1-2000）；
    - 两边都有的标准号 → 分片 built_at 晚于本地分片更新时间时采用云端
      （云端更新鲜），否则保留本地；
    - 发生云端合并时把合并结果物化写回本地（后续加载零开销），
      写回不镜像 KV（避免刷新云端分片的 built_at）。

    kv_prefix 显式传入时用于「按请求指定知识库」的云端分片作用域读取
    （page_index_doc{sfx}: 前缀，不依赖全局活跃库）；None 时跟随全局活跃库。

    返回 (kb, merged)：merged 表示是否发生了云端内容合并。
    KV 不可用时降级为纯本地加载，不抛异常。

    merge_cloud=False 时跳过云端合并（纯本地加载，秒级），供首载
    local-first 路径使用：先以本地内容提供服务，云端合并由后台线程
    完成后热替换（见 retriever._bg_cloud_merge）。
    """
    # ── 分片化存储优先（P0）──
    if _store_enabled(path):
        from knowledge_base.page_index_store import open_store
        store = open_store(path)
        # 轻量云端合并（只写变更分片，不组装），保证「本地∪云端」语义
        merged = store.merge_cloud_shards(kv_prefix=kv_prefix) > 0 if merge_cloud else False
        # 对账自愈：分片文件已存在但 index.json 未登记时补登（修复历史分块数为 0）
        store.reconcile_index()
        docs: dict = {}
        for code in store.doc_codes():
            shard = store._shard_path(code)
            if shard.exists():
                try:
                    docs[code] = json.loads(shard.read_text(encoding="utf-8"))
                except Exception as e:
                    logger.warning(f"分片 {code} 读取失败（跳过）: {e}")

        if not docs and not store.index_path.exists():
            raise FileNotFoundError(
                f"知识库不存在且云端无分片：{store.root}\n"
                "请先运行 python build_kb.py --rebuild 构建知识库！"
            )

        kb = _kb_from_raw({"documents": docs,
                           "attribute_routes": store.attribute_routes()})
        if merged:
            logger.info(f"已合并云端分片并物化写回（共 {len(kb.documents)} 份标准）")
        return kb, merged

    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        file_mtime = path.stat().st_mtime
    else:
        raw = {"documents": {}, "attribute_routes": []}
        file_mtime = 0.0

    docs: dict = dict(raw.get("documents", {}))
    fragments: dict = {}
    if merge_cloud:
        try:
            from app.kb_meta_kv import (
                kv_load_prefix, kv_list_keys, kv_prefix_version,
                get_kv_key_page_index_doc_prefix,
            )
            prefix = kv_prefix or get_kv_key_page_index_doc_prefix()
            # 轻量快路径（与 merge_cloud_shards 同款等价判断）：
            # max(updated_at) ≤ 文件 mtime 且云端 code ⊆ 本地 → 无需全量拉取
            cloud_version = kv_prefix_version(prefix)
            skip = cloud_version is None
            if not skip and file_mtime and _iso_to_epoch(cloud_version) <= file_mtime:
                cloud_codes = kv_list_keys(prefix)
                if cloud_codes and cloud_codes.issubset(set(docs.keys())):
                    skip = True
            if not skip:
                fragments = kv_load_prefix(prefix)
        except Exception as e:
            logger.warning(f"云端分片读取失败（降级纯本地加载）: {e}")

    merged = False
    for code, frag in fragments.items():
        if not isinstance(frag, dict):
            continue
        doc = frag.get("doc")
        if not doc:
            continue
        built_at = frag.get("built_at", "")
        if code not in docs:
            docs[code] = doc
            merged = True
        elif built_at and _iso_to_epoch(built_at) > file_mtime:
            docs[code] = doc
            merged = True

    if not docs and not path.exists():
        raise FileNotFoundError(
            f"知识库文件不存在且云端无分片：{path}\n"
            "请先运行 python build_kb.py --rebuild 构建知识库！"
        )

    kb = _kb_from_raw({"documents": docs,
                       "attribute_routes": raw.get("attribute_routes", [])})
    if merged:
        # 物化写回：后续加载直接读本地文件；不动 page_images.json
        _write_kb_file(kb, path, include_images=False)
        logger.info(f"已合并云端分片并写回本地文件（共 {len(kb.documents)} 份标准）")
    return kb, merged


def _iso_to_epoch(iso: str) -> float:
    """ISO 时间串 → epoch 秒；无时区信息时视为 UTC"""
    from datetime import datetime, timezone
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def _kb_from_raw(raw: dict) -> PageIndexKB:
    """从序列化 dict 构建 PageIndexKB（含后处理与索引重建）"""
    kb = PageIndexKB()

    for code, std_data in raw.get("documents", {}).items():
        std = _dict_to_std(std_data)
        kb.add_standard(std)

    for r in raw.get("attribute_routes", []):
        from .models import AttributeRoute
        kb.attribute_routes.append(AttributeRoute(**r))

    # 加载后进行数据质量修复（无需重新搭建知识库）
    _postprocess_kb(kb)

    logger.info(
        f"知识库已加载: {len(kb.documents)}份标准 / "
        f"{len(kb.clause_index)}条款 / {len(kb.table_index)}表格"
    )
    return kb


# ────────────────── 加载后数据质量修复 ───────────────────────────────────

def _normalize_table_id(table_id: str) -> str:
    """
    归一化表格 ID：
      - 去除'表'与编号之间的空格（'表 1' → '表1'）
      - 去除'（续）'、'(续)'等跨页后缀
      - 支持附录表（'表 B.8' → '表B.8'）
    """
    if not table_id:
        return table_id
    # 匹配 "表 X.Y" / "表X.Y" / "表 B.8（续）"
    m = re.search(r'表\s*([A-Z]?\d+(?:\.\d+)?)', table_id)
    if m:
        return f"表{m.group(1)}"
    return table_id


def _clean_table_title(title: str) -> str:
    """去掉标题中的'（续）'后缀"""
    if not title:
        return title
    return re.sub(r'[（(][^）)]*续[^）)]*[）)]', '', title).strip()


def _postprocess_kb(kb: PageIndexKB) -> None:
    """
    知识库加载后修复数据质量问题（无需重新调用 VLM）：
    1. 归一化表格 ID 并合并重复表
    2. 删除异常 clause_id（如标准号）
    3. 扫描条款文本填充 related_tables
    4. 表格行规范化
    5. 确定性推导条款父子层级（parent_id + ancestor_titles）
    6. 图片就近关联条款
    7. 构建 table → clauses 反向索引 + 多级索引
    """
    logger.debug("开始 PageIndex 后处理...")

    # ── 1. 归一化表格 ID ──
    _normalize_table_ids(kb)

    # ── 1.5 跨页续表行修复：续表列名对齐首页 + 去表头残留/重复/脚注 ──
    _repair_cross_page_tables(kb)

    # ── 2. 删除异常 clause_id ──
    _remove_invalid_clauses(kb)

    # ── 3. 填充 related_tables 并构建反向索引 ──
    _fill_related_tables(kb)

    # ── 4. 表格行规范化：脚注行提取 + 合并单元格向下填充 ──
    _normalize_table_rows(kb)

    # ── 5. 确定性推导条款父子层级（旧 KB 免重解析即获层级语义）──
    _build_clause_hierarchy(kb)

    # ── 6. 图片就近关联条款 ──
    _link_figures_to_clauses(kb)

    # ── 7. 构建多级索引（category / keyword / attr_route）──
    _rebuild_kb_indexes(kb)

    logger.debug("PageIndex 后处理完成")


def _build_clause_hierarchy(kb: PageIndexKB) -> None:
    """确定性推导每个条款的父章节编号(parent_id)与祖先链标题(ancestor_titles)。

    仅依赖 clause_id 编号与已解析条款标题，零 LLM、免重解析：
      "6.3.1" → parent_id="6.3"，ancestor_titles=["第6章 <章标题>", "6.3 <节标题>"]
    使 ClauseContent.to_text() 能注入章节层级链，体现大小章节隶属语义。
    """
    for std_code, std in kb.documents.items():
        clauses = std.clauses
        for cid, clause in clauses.items():
            if cid.startswith("_") or cid == "references":
                continue
            parts = [p for p in str(cid).split(".") if p != ""]
            if len(parts) <= 1:
                clause.parent_id = ""
                clause.ancestor_titles = []
                continue
            # 父编号
            parent_id = ".".join(parts[:-1])
            clause.parent_id = parent_id if parent_id in clauses else ""
            # 祖先链：第N章 + 各级编号（含标题，缺失标题则仅编号）
            ancestors: list[str] = []
            top = parts[0]
            top_title = getattr(clauses.get(top), "title", "") if clauses.get(top) else ""
            ancestors.append(f"第{top}章 {top_title}".strip())
            for i in range(2, len(parts)):  # 不含自身
                anc = ".".join(parts[:i])
                anc_title = getattr(clauses.get(anc), "title", "") if clauses.get(anc) else ""
                ancestors.append(f"{anc} {anc_title}".strip())
            clause.ancestor_titles = [a for a in ancestors if a]


def _link_figures_to_clauses(kb: PageIndexKB) -> None:
    """为尚未关联条款的图片就近补全 clause_id（同页或最近的前置条款）。

    兼容旧 KB 与 VLM 未给出关联的情况；已在构建期关联的图片跳过。
    """
    for std_code, std in kb.documents.items():
        figures = getattr(std, "figures", {}) or {}
        if not figures:
            continue
        ordered = sorted(
            ((cid, c) for cid, c in std.clauses.items()
             if not cid.startswith("_") and cid != "references"),
            key=lambda x: x[1].page_num,
        )
        for fid, fig in figures.items():
            if getattr(fig, "clause_id", ""):
                continue
            best = ""
            for cid, clause in ordered:
                if clause.page_num <= fig.page_num:
                    best = cid
                else:
                    break
            if not best and ordered:
                best = ordered[0][0]
            fig.clause_id = best


# 脚注行首字符集合：上标字母/数字（ᵃ ᵇ ¹ ² 等）
_NOTE_MARKER_CHARS = set("ᵃᵇᶜᵉᵍⁱʲˡⁿᵒᵠʳᵗᵘᵛʷˣᶻ¹²³⁴⁵⁶⁷⁸⁹")
_NOTE_TEXT_RE = re.compile(
    r'^(?:[a-zA-Z]{1,2}\s*[)）、．.]\s*)|(?:注\s*[:：])|(?:NOTE\s*[:：])', re.IGNORECASE)


def _is_note_row(row: dict, col_names: list[str]) -> str | None:
    """判断是否为脚注行（仅单个单元格有长文本且带脚注标记）；是则返回文本"""
    vals = [str(row.get(c, "") or "").strip() for c in col_names]
    non_empty = [v for v in vals if v]
    if len(non_empty) != 1:
        return None
    text = non_empty[0]
    if len(text) < 8:
        return None
    if text[0] in _NOTE_MARKER_CHARS or _NOTE_TEXT_RE.match(text):
        return text
    return None


def _normalize_table_rows(kb: PageIndexKB) -> None:
    """表格行数据规范化（无需重新解析 PDF）：

    1. 脚注行提取：仅单个单元格有带脚注标记的长文本的行（如
       "ᵃ 抗拉强度 Rₘ 选取材料标准下限值…"）移入 table.notes；
    2. 合并单元格向下填充：国标表格大量使用纵向合并单元格，
       pdfplumber/VLM 解析后续行为空值（如表2 中 DH 型行的
       标准号/材料名称/试验切应力为空）。按列将空单元格填充为
       上一行的值，使每行自包含，查表/问答不再丢列；
    3. 重建 row_index（清除脚注键与旧索引）。
    """
    filled_tables = 0
    note_tables = 0
    for std_code, std in kb.documents.items():
        for tid, table in std.tables.items():
            col_names = [c.name for c in table.columns]
            if not col_names or len(table.rows) < 2:
                continue
            changed = False

            # 1. 脚注行提取
            kept: list[dict] = []
            for row in table.rows:
                note_text = _is_note_row(row, col_names)
                if note_text is not None:
                    if note_text not in table.notes:
                        table.notes.append(note_text)
                        note_tables += 1
                    changed = True
                else:
                    kept.append(row)
            table.rows = kept

            # 2. 合并单元格向下填充（跨页续表主键已由 1.5 修复 pass 纠正，
            #    此处填充仅作用于 genuine 纵向合并单元格）
            for i in range(1, len(table.rows)):
                prev, cur = table.rows[i - 1], table.rows[i]
                for cn in col_names:
                    cur_val = str(cur.get(cn, "") or "").strip()
                    if not cur_val:
                        above = str(prev.get(cn, "") or "").strip()
                        if above:
                            cur[cn] = above
                            changed = True

            # 3. 重建主键索引
            if changed:
                table.row_index.clear()
                table.build_row_index()
                filled_tables += 1

    if filled_tables or note_tables:
        logger.info(
            f"表格行规范化: {filled_tables} 个表合并单元格填充, "
            f"{note_tables} 条脚注行提取为表注"
        )


def _repair_cross_page_tables(kb: PageIndexKB) -> None:
    """加载期跨页续表修复（无需重解析 PDF）：

    续表（表X（续））由 VLM 独立识别，其列名与首页常有细微差异（下标/ASCII、
    空格、多余表头列），旧版直接 rows.extend 导致续表行落到错误/多余键上，
    切块出现主键错位/重复/表头残留。此处调用 StructuredTable.repair_rows()
    按归一列名对齐 + 去残留/去重/提取表注，就地重建行数据。

    另检测「压平多级表头」表（columns 远宽于数据行有效宽度，组标题行被 VLM
    压平进表头导致行值错位）：可行区残留叶级表头行时就地重建（best-effort）；
    无法可靠重建时输出 warning 清单，交给定向重解析管线处理（存量真值已丢失，
    加载期无法凭空恢复）。
    """
    repaired = 0
    flattened_fixed: list[str] = []
    flattened_broken: list[str] = []
    for std_code, std in kb.documents.items():
        for tid, table in std.tables.items():
            if not table.columns or not table.rows:
                continue
            before = len(table.rows)
            after = table.repair_rows()
            if after != before:
                repaired += 1
                logger.debug(
                    f"跨页表修复 {std_code} {tid}: {before}行 → {after}行"
                )
            # 压平多级表头检测与 best-effort 重建
            if table.is_flattened_header():
                if table.repair_flattened_header():
                    flattened_fixed.append(f"{std_code} {tid}")
                else:
                    flattened_broken.append(
                        f"{std_code} {tid}(p.{table.page_num}, {len(table.columns)}列)"
                    )
    if repaired:
        logger.info(f"跨页续表修复: {repaired} 个表行数据已清洗对齐")
    if flattened_fixed:
        logger.info(f"压平多级表头重建: {len(flattened_fixed)} 个表 → {flattened_fixed}")
    if flattened_broken:
        logger.warning(
            f"压平多级表头无法加载期重建（需定向重解析）: {len(flattened_broken)} 个表 → "
            f"{flattened_broken}"
        )


def _normalize_table_ids(kb: PageIndexKB) -> None:
    """归一化每个标准下的表格 ID，合并归一化后冲突的表格（跨页续表合并行）"""
    for std_code, std in kb.documents.items():
        normalized: dict[str, StructuredTable] = {}
        id_mapping: dict[str, str] = {}  # 原 table_id → 归一化后 table_id

        for tid, table in std.tables.items():
            new_tid = _normalize_table_id(tid)
            table.table_id = new_tid
            id_mapping[tid] = new_tid

            if new_tid not in normalized:
                normalized[new_tid] = table
            else:
                # 冲突：跨页续表，合并行并重新构建索引
                existing = normalized[new_tid]
                existing.rows.extend(table.rows)
                existing.title = _clean_table_title(existing.title) or existing.title
                existing.build_row_index()
                logger.debug(
                    f"表格 ID 归一化合并 {std_code}：'{new_tid}' "
                    f"合并后共 {len(existing.rows)} 行"
                )

        std.tables = normalized

    # 同步更新全局 table_index
    kb.table_index = {}
    for std_code, std in kb.documents.items():
        for tid, table in std.tables.items():
            kb.table_index[(std_code, tid)] = table


# 纯标准号形态的 clause_id（VLM 伪影，如 "GB/T 10781.5—2025"、
# "GB/T 1236—2017/ISO 5801:2007"）。必须整串 fullmatch，禁止子串匹配，
# 避免误伤正文/语义标识中引用标准号的合法条款。
_STD_NUM_CID_RE = re.compile(
    r'(?:GB|JB|QB|HG|NB|YB|SH|DL|TSG|ISO|IEC|EN|ANSI|ASTM|DIN|JIS|BS)'
    r'(?:/[A-Z])?\s*\d[\d.]*(?:[—–\-:]\d{4})?'
    r'(?:\s*/\s*[A-Z]+\s*\d[\d.:—–\-]*)*'
)
# 数字/附录编号形态（"6.3.1"、"2"、"A.1"），用于识别国标类文档
_NUMERIC_CID_RE = re.compile(r'(?:\d+|[A-Z])(?:\.\d+)*')


def _remove_invalid_clauses(kb: PageIndexKB) -> None:
    """删除 clause_id 为异常值的条款（保守策略，防误删）。

    历史教训：旧规则 `"GB/T" in cid or len(cid) > 30` 按国标短编号设计，
    但品牌手册/产品样册使用英文语义标识（如
    FilmTec_HSRO-4040-FF_performance_prediction），长度普遍超 30，
    导致每次加载误删数千条合法条款：检索/溯源失效，且逐条 WARNING
    刷屏阻塞加载。现行规则：
      1. cid == std_code：恒为 VLM 伪影，删除；
      2. 纯标准号形态 cid：仅在「数字编号为主」的国标类文档中清理；
         语义标识文档（品牌手册）一律保留，不做长度/子串判定。
    日志按整库汇总输出，避免加载期上千条 WARNING 同步刷控制台。
    """
    total_removed = 0
    samples: list[str] = []
    for std_code, std in list(kb.documents.items()):
        ids = [
            cid for cid in std.clauses
            if not cid.startswith("_") and cid != "references"
        ]
        numeric = sum(1 for cid in ids if _NUMERIC_CID_RE.fullmatch(cid))
        numeric_doc = bool(ids) and numeric * 2 >= len(ids)

        invalid_ids = [
            cid for cid in std.clauses.keys()
            if cid == std_code
            or (numeric_doc and _STD_NUM_CID_RE.fullmatch(cid))
        ]
        for cid in invalid_ids:
            del std.clauses[cid]
            kb.clause_index.pop((std_code, cid), None)
            total_removed += 1
            if len(samples) < 5:
                samples.append(f"{std_code} §{cid}")
    if total_removed:
        logger.warning(
            f"删除异常 clause_id: 共 {total_removed} 条（示例: {samples}）"
        )


def _extract_table_refs(text: str) -> list[str]:
    """从条款文本中提取表格引用（表1、表 1、表B.1、表 C.1 等）"""
    if not text:
        return []
    # 匹配 "表 X"、"表 X.Y"、"表X.Y" 形式
    refs = re.findall(r'表\s*([A-Z]?\d+(?:\.\d+)?)', text)
    # 归一化为 "表X" 或 "表X.Y" 形式
    normalized = []
    for ref in refs:
        normalized.append(f"表{ref.strip()}")
    return normalized


def _fill_related_tables(kb: PageIndexKB) -> None:
    """扫描条款文本中的表格引用，填充 related_tables 并构建反向索引"""
    kb.clause_table_index = {}

    for std_code, std in kb.documents.items():
        for cid, clause in std.clauses.items():
            # 合并标题和正文进行扫描
            text = f"{clause.title}\n{clause.text}"
            refs = _extract_table_refs(text)
            # 去重并保持顺序
            unique_refs = []
            for r in refs:
                if r not in unique_refs:
                    unique_refs.append(r)
            # 过滤真实存在的表格
            existing_refs = [r for r in unique_refs if (std_code, r) in kb.table_index]

            if existing_refs:
                clause.related_tables = existing_refs
                logger.debug(f"{std_code} §{cid} 关联表格: {existing_refs}")

            # 构建反向索引
            for tid in existing_refs:
                key = (std_code, tid)
                if key not in kb.clause_table_index:
                    kb.clause_table_index[key] = []
                kb.clause_table_index[key].append(cid)


def _dict_to_std(d: dict) -> StructuredStandard:
    toc = [TOCEntry(**t) for t in d.get("toc", [])]
    clauses = {
        cid: ClauseContent(**c) for cid, c in d.get("clauses", {}).items()
    }
    tables = {}
    for tid, t in d.get("tables", {}).items():
        t = dict(t)  # 拷贝，避免原地修改共享 raw（columns 会被替换成对象）
        cols = [TableColumn(**col) for col in t.pop("columns", [])]
        t["columns"] = cols
        tables[tid] = StructuredTable(**t)

    figures = {
        fid: FigureContent(**f) for fid, f in d.get("figures", {}).items()
    }

    return StructuredStandard(
        standard_code=d["standard_code"],
        title=d["title"],
        version=d.get("version", ""),
        category=d.get("category", ""),
        source_file=d.get("source_file", ""),
        page_count=d.get("page_count", 0),
        metadata=d.get("metadata", {}),
        toc=toc,
        clauses=clauses,
        tables=tables,
        figures=figures,
    )
