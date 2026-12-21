"""
分片化 PageIndex 存储（P0：page_index 分片化改造）。

背景
----
旧方案把整库（59MB / 87.6MB）序列化为单个 page_index{_v4}.json：
- OSS 批量导入 130 份 PDF 构建时，构建子进程整库加载/重写，内存峰值突破容器限额 → OOM
- 多子进程并发 checkpoint 全量重写同一个文件，原子写频繁、效率低
- 图谱构建 / 检索 / 直读点都整库加载

新方案（本模块）
----------------
目录布局（root 由旧路径推导：page_index{sfx}.json → page_index{sfx}_shards/）::

    {root}/
    ├── index.json                 # 轻量索引：documents{code: meta} + attribute_routes
    └── docs/
        ├── GB_T_10002_1-2023.json # 每标准独立分片（文件名 = code 安全转义）
        └── ...

并发模型
--------
- 构建子进程（多进程并行）只写 ``docs/{safe}.json`` 分片 + 云端 KV 分片镜像，
  **不写 index.json**（避免多进程竞争；`put_document(update_index=False)`）
- 主进程在导入流程结束统一 ``rebuild_index()``：扫描 docs/ 目录重建 index.json（原子写）
- 管理端 / 兼容层单进程场景走 ``put_document(update_index=True)``（写分片 + 索引 + KV）

能力
----
- get_doc / put_document / remove_document / iter_documents（流式，逐标准加载→处理→释放）
- materialize_full（整库组装，兼容旧 load_kb 语义）
- build_aggregate_indexes（两遍扫描：跨文档聚合索引 category/attr_route/clause_table，
  供 graphRAG 结构化构图使用，全程不驻留全文）
- KV 分片镜像（built_at 时间戳，多端合并语义与旧 save_kb 一致）
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

# 文件名字符转义：Windows/Linux 文件名均非法或易歧义的字符统一替换
_INVALID_NAME_CHARS = re.compile(r'[\\/:*?"<>|\s]+')

# get_doc LRU 容量：检索/构图通常命中少数标准；流式聚合走 _load_doc_nocache 不占缓存
_DOC_LRU_CAPACITY = 64


def _safe_name(code: str) -> str:
    """standard_code → 安全文件名（可逆性不保证，映射记录在 index.json 的 file 字段）"""
    return _INVALID_NAME_CHARS.sub("_", code.strip()) or "doc"


def _default_root(kb_json_path: Path) -> Path:
    """由旧 page_index{sfx}.json 路径推导分片根目录"""
    return kb_json_path.parent / f"{kb_json_path.stem}_shards"


class _StreamDocs:
    """把 store 包装成 kb.documents 兼容的流式视图，供 indexer 复用聚合构建逻辑。

    仅实现 build_category_index / build_attr_route_index 用到的 items()。
    """

    def __init__(self, store: "KbStore"):
        self._store = store

    @property
    def documents(self):
        """兼容 kb.documents 接口：items() 流式遍历，len 返回索引文档数"""
        return self

    def items(self) -> Iterator[tuple[str, Any]]:
        for code in self._store.doc_codes():
            std = self._store.get_doc_nocache(code)
            if std is not None:
                yield code, std

    def __iter__(self):
        return iter(self.items())

    def __len__(self) -> int:
        return len(self._store.doc_codes())


class KbStore:
    """分片化知识库存储。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.suffix = self.root.name.removeprefix("page_index").removesuffix("_shards")
        self.docs_dir = self.root / "docs"
        self.index_path = self.root / "index.json"
        self._index: dict[str, Any] = {}          # {"documents": {code: meta}, "attribute_routes": [...]}
        self._lock = threading.RLock()
        self._doc_lru: OrderedDict[str, Any] = OrderedDict()
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self._load_index()

    # ── 索引 ────────────────────────────────────────────────────────────────

    def _load_index(self) -> None:
        if self.index_path.exists():
            try:
                self._index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"index.json 解析失败（将重建）: {e}")
                self._index = {}
        self._index.setdefault("documents", {})
        self._index.setdefault("attribute_routes", [])

    def doc_codes(self) -> list[str]:
        """当前索引中的标准代码列表（按索引顺序）"""
        return list(self._index.get("documents", {}).keys())

    def has_doc(self, code: str) -> bool:
        return code in self._index.get("documents", {})

    def doc_meta(self, code: str) -> dict | None:
        return self._index.get("documents", {}).get(code)

    def attribute_routes(self) -> list[dict]:
        return list(self._index.get("attribute_routes", []))

    def _set_meta(self, code: str, std: Any) -> None:
        """从 StructuredStandard / dict 提取轻量元信息写入索引（不触发落盘）"""
        _get = lambda k: std[k] if isinstance(std, dict) else getattr(std, k, "")
        _cnt = lambda k: len(std.get(k, {}) or {}) if isinstance(std, dict) else len(getattr(std, k, {}) or {})
        meta = {
            "file": _safe_name(code),
            "title": _get("title"),
            "category": _get("category"),
            "source_file": _get("source_file"),
            "page_count": _get("page_count"),
            "built_at": _now_iso(),
            "size": _std_size_hint(std),
            # 计数字段：供管理端列表/元信息轻量读取分块数，无需加载分片全文
            "clause_count": _cnt("clauses"),
            "table_count": _cnt("tables"),
            "figure_count": _cnt("figures"),
        }
        self._index.setdefault("documents", {})[code] = meta

    def _remove_meta(self, code: str) -> None:
        self._index.get("documents", {}).pop(code, None)

    def rewrite_index(self) -> None:
        """扫描 docs/ 目录重建 index.json（原子写）。

        用于构建子进程只写分片后由主进程统一重建；也用于迁移后的首次固化。
        code 的权威来源为分片文件内的 standard_code（文件名是转义，不可靠反转）。
        """
        docs = {}
        if self.docs_dir.exists():
            for f in sorted(self.docs_dir.glob("*.json")):
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                    code = d.get("standard_code") or _unsafe_name_hint(f.stem)
                    docs[code] = {
                        "file": f.name,
                        "title": d.get("title", ""),
                        "category": d.get("category", ""),
                        "source_file": d.get("source_file", ""),
                        "page_count": d.get("page_count", 0),
                        "built_at": _now_iso(),
                        "size": f.stat().st_size,
                        "clause_count": len(d.get("clauses", {}) or {}),
                        "table_count": len(d.get("tables", {}) or {}),
                        "figure_count": len(d.get("figures", {}) or {}),
                    }
                except Exception as e:
                    logger.warning(f"重建索引跳过异常分片 {f.name}: {e}")
        routes = self._index.get("attribute_routes", [])
        self._index = {"documents": docs, "attribute_routes": routes}
        self._atomic_write_index()
        logger.info(f"index.json 已重建：{len(docs)} 份标准 → {self.index_path}")

    def _atomic_write_index(self) -> None:
        data = json.dumps(self._index, ensure_ascii=False, separators=(",", ":"))
        _atomic_write_text(self.index_path, data)

    def persist_index(self) -> None:
        """把当前内存索引原子落盘（不重扫 docs/）。

        用于增量场景（put/remove 后立即固化、云端合并物化），
        避免每次变更都全量重扫分片目录。
        """
        self._atomic_write_index()

    def reconcile_index(self) -> int:
        """对账自愈：扫描 docs/ 目录，把「分片文件已存在但 index 未登记」的标准补登。

        背景：构建子进程 / merge_cloud_shards 以 update_index=False 写分片后，
        若仅调用 persist_index()，这些分片不会进入内存 index，导致 index.json
        永久缺登记、加载时被忽略（表现为列表分块数为 0 但分片实际存在）。
        本方法只增不删，幂等，返回补齐的条目数；有补齐时落盘。
        """
        if not self.docs_dir.exists():
            return 0
        documents = self._index.setdefault("documents", {})
        added = 0
        for f in sorted(self.docs_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"对账跳过异常分片 {f.name}: {e}")
                continue
            code = d.get("standard_code") or _unsafe_name_hint(f.stem)
            if not code:
                continue
            meta = documents.get(code)
            # 未登记，或登记的文件名与实际不符 → 补登
            if meta is None or meta.get("file") != f.name:
                documents[code] = {
                    "file": f.name,
                    "title": d.get("title", ""),
                    "category": d.get("category", ""),
                    "source_file": d.get("source_file", ""),
                    "page_count": d.get("page_count", 0),
                    "built_at": _now_iso(),
                    "size": f.stat().st_size,
                    "clause_count": len(d.get("clauses", {}) or {}),
                    "table_count": len(d.get("tables", {}) or {}),
                    "figure_count": len(d.get("figures", {}) or {}),
                }
                added += 1
            elif "clause_count" not in meta:
                # 旧索引缺计数字段：就地回填（不读分片时已持有 d）
                meta["clause_count"] = len(d.get("clauses", {}) or {})
                meta["table_count"] = len(d.get("tables", {}) or {})
                meta["figure_count"] = len(d.get("figures", {}) or {})
                added += 1
        if added:
            self._atomic_write_index()
            logger.info(f"index.json 对账补齐：{added} 份已存在但未登记的分片")
        return added

    # ── 文档读写 ────────────────────────────────────────────────────────────

    def _shard_path(self, code: str) -> Path:
        meta = self._index.get("documents", {}).get(code)
        fname = meta.get("file") if meta else None
        if fname:
            fname = fname if fname.endswith(".json") else fname + ".json"
        return self.docs_dir / (fname or _safe_name(code) + ".json")

    def get_doc(self, code: str) -> Any | None:
        """加载单标准（LRU 缓存）"""
        with self._lock:
            if code in self._doc_lru:
                self._doc_lru.move_to_end(code)
                return self._doc_lru[code]
        std = self.get_doc_nocache(code)
        if std is not None:
            with self._lock:
                self._doc_lru[code] = std
                self._doc_lru.move_to_end(code)
                while len(self._doc_lru) > _DOC_LRU_CAPACITY:
                    self._doc_lru.popitem(last=False)
        return std

    def get_doc_nocache(self, code: str) -> Any | None:
        """加载单标准（不占 LRU；流式聚合/重建用）"""
        if not self.has_doc(code):
            return None
        path = self._shard_path(code)
        if not path.exists():
            return None
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return _dict_to_std(d)
        except Exception as e:
            logger.warning(f"分片 {code} 加载失败: {e}")
            return None

    def get_doc_raw(self, code: str) -> dict | None:
        """读单标准分片原始 dict（不做对象转换，不占 LRU）。

        迁移/复制「纯平移」专用：旧路径 get_doc→_dict_to_std 逐切块构造对象、
        put_document→_std_to_dict 再逐切块序列化回 dict，大手册数千切块双倍
        CPU 开销且 GIL 下并发 worker 互相排队；raw dict 直通 put_document
        （已支持 dict 入参）零转换、原样保留全部字段。
        """
        if not self.has_doc(code):
            return None
        path = self._shard_path(code)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"分片 {code} 加载失败: {e}")
            return None

    def put_document(self, code: str, std: Any, update_index: bool = True,
                     mirror_kv: bool = True) -> None:
        """写单标准分片（原子）+ 云端 KV 镜像；update_index=True 时同步更新并落盘索引。

        构建子进程并行场景必须传 update_index=False（不碰 index.json），
        由主进程在导入结束后统一 rebuild_index()。
        mirror_kv=False：仅写本地（云端分片读回物化场景——数据本就来自云端，
        再镜像会刷新 built_at 抬高云端前缀版本，触发其他副本无谓的全量拉取）。
        """
        path = self._shard_path(code)
        try:
            if isinstance(std, dict):
                d = std  # 已是序列化格式（load_kb_merged 云端分片物化）
            else:
                d = _std_to_dict(std)
            _atomic_write_text(path, json.dumps(d, ensure_ascii=False, separators=(",", ":")))
        except Exception as e:
            logger.warning(f"分片写入失败 {code}: {e}")
            return
        if mirror_kv:
            _mirror_doc_to_kv(code, d, self.suffix)
        with self._lock:
            self._doc_lru.pop(code, None)  # 使旧缓存失效
        if update_index:
            with self._lock:
                self._set_meta(code, std)
                self._atomic_write_index()

    def remove_document(self, code: str, update_index: bool = True) -> bool:
        """删除单标准分片 + KV 分片 + 索引条目"""
        path = self._shard_path(code)
        removed = False
        if path.exists():
            try:
                path.unlink()
                removed = True
            except OSError as e:
                logger.warning(f"分片删除失败 {code}: {e}")
        _delete_doc_from_kv(code, self.suffix)
        with self._lock:
            self._doc_lru.pop(code, None)  # 使旧缓存失效
        if update_index:
            with self._lock:
                self._remove_meta(code)
                self._atomic_write_index()
        return removed

    # ── 流式遍历 ────────────────────────────────────────────────────────────

    def iter_documents(self) -> Iterator[Any]:
        """流式遍历所有标准：逐标准加载→yield→释放（不驻留全文）"""
        for code in self.doc_codes():
            std = self.get_doc(code)
            if std is not None:
                yield std

    def iter_doc_items(self) -> Iterator[tuple[str, Any]]:
        for code in self.doc_codes():
            std = self.get_doc(code)
            if std is not None:
                yield code, std

    # ── 整库组装（兼容旧 load_kb 语义）─────────────────────────────────────

    def materialize_full(self):
        """把分片组装回 PageIndexKB（内存占用大，仅检索/管理端兼容路径使用）"""
        from knowledge_base.page_index import _kb_from_raw
        raw = {
            "documents": {
                code: json.loads(self._shard_path(code).read_text(encoding="utf-8"))
                for code in self.doc_codes()
                if self._shard_path(code).exists()
            },
            "attribute_routes": self.attribute_routes(),
        }
        return _kb_from_raw(raw)

    # ── graphRAG 联动：跨文档聚合索引（两遍扫描）──────────────────────────

    def merge_cloud_shards(self, kv_prefix: str | None = None) -> int:
        """把云端 KV 分片并入本地 store（逐分片，只写变更；返回合并数）。

        图谱构建 / load_kb_merged 前调用，实现「本地分片 ∪ 云端分片」语义，
        但不组装 PageIndexKB（避免整库驻留）。合并规则与旧 load_kb_merged 一致：
        - 本地缺失 → 采用云端；两端都有 → built_at 晚于本地索引 mtime 时采用云端
        kv_prefix 显式传入时用于「按请求指定知识库」的作用域读取（不依赖全局
        活跃库后缀）；None 时跟随全局活跃库。
        """
        try:
            from app.kb_meta_kv import (
                kv_load_prefix, kv_list_keys, kv_prefix_version,
                get_kv_key_page_index_doc_prefix,
            )
            prefix = kv_prefix or get_kv_key_page_index_doc_prefix(self.suffix)
            local_updated = self.index_path.stat().st_mtime if self.index_path.exists() else 0.0
            # ── 轻量快路径（启动预加载 ~500s → 毫秒级）──
            # 旧实现每次启动无条件 kv_load_prefix 拉取全部云端分片的完整文档内容
            # （公网 PG 数百 MB），而绝大多数启动云端并无变更（merged=0，纯浪费）。
            # 现先用两条轻量查询判断：max(updated_at) ≤ 本地索引 mtime 且云端 code
            # 集合 ⊆ 本地 ⇒ 任何分片都不满足下方合并规则（updated_at ≥ built_at 恒成立，
            # 两端同为 UTC；缺失 code 由 key 集合检查覆盖），语义与逐分片规则完全等价。
            cloud_version = kv_prefix_version(prefix)
            if cloud_version is None:
                # 无云端分片 / 库不可用 → 纯本地（与旧实现拉空集等价）
                return 0
            if local_updated and _iso_to_epoch(cloud_version) <= local_updated:
                cloud_codes = kv_list_keys(prefix)
                if cloud_codes and cloud_codes.issubset(set(self.doc_codes())):
                    logger.info(f"云端分片无变更（版本 {cloud_version} ≤ 本地索引），跳过全量拉取")
                    return 0
            fragments = kv_load_prefix(prefix)
        except Exception as e:
            logger.warning(f"云端分片读取失败（跳过云端合并）: {e}")
            return 0
        merged = 0
        for code, frag in fragments.items():
            if not isinstance(frag, dict):
                continue
            doc = frag.get("doc")
            if not doc:
                continue
            built_at = frag.get("built_at", "")
            if not self.has_doc(code):
                self.put_document(code, doc, update_index=False)
                merged += 1
            elif built_at and _iso_to_epoch(built_at) > local_updated:
                self.put_document(code, doc, update_index=False)
                merged += 1
        if merged:
            # update_index=False 写入的分片不会进内存 index，必须重扫 docs 对账，
            # 否则 persist_index 写盘后仍缺登记，加载时这些标准被忽略
            self.reconcile_index()
            logger.info(f"已合并云端分片到本地 store：{merged} 份")
        return merged

    def build_aggregate_indexes(self, registry=None, routes=None) -> dict[str, Any]:
        """流式重建跨文档聚合索引（不驻留全文）。

        返回 {category_index, attr_route_index, clause_table_index, cross_refs}。
        - category_index：registry.hierarchy_path 优先，否则从分片 category 推断
        - attr_route_index：复用 kb_framework.indexer 的自动推断 + 人工规则覆盖
        - clause_table_index：条款 → 本标准内真实存在的表格
        - cross_refs：与旧 PageIndexKB 语义一致（未聚合，保持空——见规划 6.3）
        """
        from kb_framework.indexer import (
            build_attr_route_index, build_category_index,
        )

        # ① category_index（registry 优先，零文档加载；无 registry 时流式推断）
        if registry and getattr(registry, "entries", None):
            category_index: dict[str, list[str]] = {}
            for entry in registry.entries:
                path = entry.hierarchy_path
                if path:
                    category_index.setdefault(path, []).append(entry.standard_code)
        else:
            category_index = build_category_index(_StreamDocs(self), None)

        # ② attr_route_index：流式视图直接复刻 indexer 全量逻辑（行为零漂移）
        #    routes 需转为 AttributeRoute 对象（与 _kb_from_raw 语义一致）
        if routes:
            from knowledge_base.models import AttributeRoute
            routes = [
                r if isinstance(r, AttributeRoute) else AttributeRoute(**r)
                for r in routes
            ]
        attr_route_index = build_attr_route_index(_StreamDocs(self), routes)

        # ③ clause_table_index：条款文本引用 → 本标准内真实存在的表格
        # （分片保存时 related_tables 常为空，由加载期 postprocess 填充；
        #  流式聚合复刻 _fill_related_tables 的文本扫描逻辑，语义一致）
        from knowledge_base.page_index import _extract_table_refs
        clause_table_index: dict[tuple[str, str], list[str]] = {}
        for code, std in self.iter_doc_items():
            table_ids = set(std.tables.keys())
            for cid, clause in std.clauses.items():
                text = f"{clause.title}\n{clause.text}"
                refs = _extract_table_refs(text)
                seen = []
                for r in refs:
                    if r not in seen:
                        seen.append(r)
                for tid in seen:
                    if tid not in table_ids:
                        continue
                    key = (code, tid)
                    clause_table_index.setdefault(key, []).append(cid)

        return {
            "category_index": category_index,
            "attr_route_index": attr_route_index,
            "clause_table_index": clause_table_index,
            "cross_refs": {},
        }

    # ── 兼容工具 ────────────────────────────────────────────────────────────

    def table_index_keys(self) -> list[tuple[str, str]]:
        keys = []
        for code, std in self.iter_doc_items():
            for tid in std.tables.keys():
                keys.append((code, tid))
        return keys

    def estimate_memory(self) -> int:
        """估算当前分片总字节数（诊断用）"""
        total = 0
        if self.docs_dir.exists():
            for f in self.docs_dir.glob("*.json"):
                total += f.stat().st_size
        return total


def open_store(kb_json_path: Path | None = None) -> KbStore:
    """打开分片化存储。

    Args:
        kb_json_path: 旧 page_index{sfx}.json 路径（兼容层传入）；
            None 时从 config 推导。
    """
    if kb_json_path is None:
        import config as _cfg
        kb_json_path = _cfg.get_kb_json_path()
    return KbStore(_default_root(kb_json_path))


def store_exists(kb_json_path: Path | None = None) -> bool:
    """分片目录是否存在（兼容层判断"分片化已启用"）"""
    root = _default_root(kb_json_path) if kb_json_path else _default_root(_cfg_kb_path())
    return (root / "docs").exists() or (root / "index.json").exists()


def _cfg_kb_path() -> Path:
    import config as _cfg
    return _cfg.get_kb_json_path()


# ── 序列化辅助（复用 page_index 语义，延迟 import 避免循环依赖）──────────

def _std_to_dict(std: Any) -> dict:
    from knowledge_base.page_index import _std_to_dict as _inner
    return _inner(std)


def _dict_to_std(d: dict) -> Any:
    from knowledge_base.page_index import _dict_to_std as _inner
    return _inner(d)


def _std_size_hint(std: Any) -> int:
    """轻量估算标准体量（条款+表格数），写入索引 meta 供诊断"""
    try:
        if isinstance(std, dict):
            return len(std.get("clauses", {})) + len(std.get("tables", {}))
        return len(std.clauses) + len(std.tables)
    except Exception:
        return 0


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _iso_to_epoch(iso: str) -> float:
    """ISO 时间串 → epoch 秒；无时区信息时视为 UTC（与 page_index 合并规则一致）"""
    from datetime import datetime, timezone
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def _unsafe_name_hint(stem: str) -> str:
    """文件 stem → code 启发式反转（仅重建兜底，准确 code 以分片内容为准）"""
    return stem.replace("_", "/")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _mirror_doc_to_kv(code: str, doc_dict: dict, suffix: str | None = None) -> None:
    """单标准分片镜像到云端 KV（built_at 时间戳，与旧 save_kb 分片格式一致）"""
    try:
        from app.kb_meta_kv import get_kv_key_page_index_doc_prefix, kv_save_many
        prefix = get_kv_key_page_index_doc_prefix(suffix)
        kv_save_many({prefix + code: {"built_at": _now_iso(), "doc": doc_dict}})
    except Exception as e:
        logger.warning(f"分片镜像云端 KV 失败（仅本地分片生效）{code}: {e}")


def _delete_doc_from_kv(code: str, suffix: str | None = None) -> None:
    try:
        from app.kb_meta_kv import get_kv_key_page_index_doc_prefix, kv_delete
        prefix = get_kv_key_page_index_doc_prefix(suffix)
        kv_delete(prefix + code)
    except Exception as e:
        logger.warning(f"删除云端 KV 分片失败 {code}: {e}")
