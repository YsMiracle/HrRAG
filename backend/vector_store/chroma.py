"""ChromaDB 本地嵌入式向量存储实现（开源版默认后端，零外部依赖）。

与 PolarVectorStore 实现同一 VectorStore 接口及扩展方法
（ensure_tables / copy_from / update_standard_code / list_standard_codes），
上层检索/构建/知识库管理代码无需感知后端差异。

数据持久化在 config.CHROMA_PERSIST_DIR（默认 data/chroma/），
集合名与 pgvector 表名同规则（base + 知识库后缀），便于两种后端间迁移对照。
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Any

from config import (
    CHROMA_PERSIST_DIR, POLARDB_MAIN_TABLE, POLARDB_SIMPLE_TABLE,
    get_profile_collection,
)
from vector_store.base import VectorStore

logger = logging.getLogger(__name__)

# ── 进程级 Chroma 客户端与集合缓存（PersistentClient 同路径全进程共享一个）──
_CLIENT = None
_CLIENT_LOCK = threading.Lock()
_COLLECTIONS: dict[str, Any] = {}
_COLLECTIONS_LOCK = threading.Lock()


def _get_client():
    """惰性初始化并返回进程级 Chroma 持久化客户端（双检锁，线程安全）。"""
    global _CLIENT
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                import chromadb
                from chromadb.config import Settings
                from pathlib import Path
                Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
                _CLIENT = chromadb.PersistentClient(
                    path=CHROMA_PERSIST_DIR,
                    settings=Settings(anonymized_telemetry=False, allow_reset=True),
                )
                logger.info(f"Chroma 本地向量库初始化: {CHROMA_PERSIST_DIR}")
    return _CLIENT


def _sanitize_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Chroma metadata 仅接受 str/int/float/bool 标量：
    None 丢弃；嵌套 dict/list 序列化为 JSON 字符串（读取时还原）。"""
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = json.dumps(v, ensure_ascii=False)
    return out


def _restore_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """还原 _sanitize_meta 序列化的嵌套结构（仅尝试 '{'/'[' 开头的字符串）。"""
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if isinstance(v, str) and v[:1] in ("{", "["):
            try:
                out[k] = json.loads(v)
                continue
            except Exception:
                pass
        out[k] = v
    return out


def _chroma_where(where: dict | None) -> dict | None:
    """将上层通用 where（{key: 标量或列表}，多 key 为 AND）转换为 Chroma 过滤语法。

    - 列表值 → {"$in": [...]}（多值过滤，如多标准号）
    - 多 key → {"$and": [...]}；单 key 直接返回
    """
    if not where:
        return None
    conds: list[dict] = []
    for key, value in where.items():
        if isinstance(value, (list, tuple, set)):
            vals = [v for v in value if v not in (None, "")]
            if not vals:
                continue
            conds.append({key: vals[0] if len(vals) == 1 else {"$in": vals}})
        else:
            conds.append({key: value})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


class ChromaVectorStore(VectorStore):
    """ChromaDB 向量存储实现（cosine 距离，返回格式与 PolarVectorStore 对齐）。"""

    def __init__(self, is_simple: bool = False, suffix: str | None = None):
        self.is_simple = is_simple
        # 集合名与 pgvector 表名同规则：base + 知识库存储后缀（""/"_v4"/"_{id}"）
        base = POLARDB_SIMPLE_TABLE if is_simple else POLARDB_MAIN_TABLE
        self.table_name = get_profile_collection(base, suffix=suffix)
        self._collection = None

    @property
    def collection_name(self) -> str:
        """兼容接口：返回当前集合名（与 table_name 同值）。"""
        return self.table_name

    def _ensure_initialized(self) -> None:
        if self._collection is None:
            with _COLLECTIONS_LOCK:
                col = _COLLECTIONS.get(self.table_name)
                if col is None:
                    # embedding_function=None：向量始终由上层显式传入（百炼等 API），
                    # 禁用 Chroma 默认 ONNX 嵌入函数，避免首次启动下载 ~80MB 模型
                    col = _get_client().get_or_create_collection(
                        name=self.table_name,
                        metadata={"hnsw:space": "cosine"},
                        embedding_function=None,
                    )
                    _COLLECTIONS[self.table_name] = col
                self._collection = col

    def ensure_tables(self) -> None:
        """显式建集合（新建知识库时统一调用；Chroma 惰性创建，这里确保存在）。"""
        self._ensure_initialized()

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self._ensure_initialized()
        if not ids:
            return
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=[_sanitize_meta(m) for m in metadatas],
        )

    def delete(self, ids: list[str] | None = None, where: dict | None = None) -> None:
        self._ensure_initialized()
        if ids:
            self._collection.delete(ids=ids)
        elif where:
            w = _chroma_where(where)
            if w:
                self._collection.delete(where=w)

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: dict | None = None,
    ) -> dict[str, Any]:
        self._ensure_initialized()
        res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=_chroma_where(where),
            include=["documents", "metadatas", "distances"],
        )
        # Chroma 原生返回 [[...]] 结构，与接口约定一致；仅还原 metadata 嵌套结构
        metas = [[_restore_meta(m or {}) for m in row] for row in (res.get("metadatas") or [[]])]
        return {
            "ids": res.get("ids") or [[]],
            "documents": res.get("documents") or [[]],
            "metadatas": metas,
            "distances": res.get("distances") or [[]],
        }

    def get(
        self,
        ids: list[str] | None = None,
        where: dict | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        self._ensure_initialized()
        inc = []
        if include is None or "documents" in include:
            inc.append("documents")
        if include is None or "metadatas" in include:
            inc.append("metadatas")
        if include and "embeddings" in include:
            inc.append("embeddings")
        res = self._collection.get(
            ids=ids or None,
            where=_chroma_where(where),
            include=inc or None,
        )
        result: dict[str, Any] = {
            "ids": res.get("ids") or [],
            "documents": res.get("documents") or [],
            "metadatas": [_restore_meta(m or {}) for m in (res.get("metadatas") or [])],
            "embeddings": res.get("embeddings") if res.get("embeddings") is not None else [],
        }
        return result

    def update(
        self,
        ids: list[str],
        embeddings: list[list[float]] | None = None,
        documents: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self._ensure_initialized()
        if not ids:
            return
        if embeddings is None and documents is not None:
            # Chroma 对「有 documents 无 embeddings」的更新会用默认 EF 自动重嵌入
            # （触发 ONNX 模型下载）。与 polar 语义对齐：取回原向量保持不变。
            cur = self._collection.get(ids=ids, include=["embeddings"])
            embeddings = cur["embeddings"]
        self._collection.update(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=[_sanitize_meta(m) for m in metadatas] if metadatas else None,
        )

    def count(self, where: dict | None = None) -> int:
        self._ensure_initialized()
        w = _chroma_where(where)
        if w:
            # Chroma count() 不支持 where：按过滤取 ids 计数
            return len(self._collection.get(where=w, include=[])["ids"])
        return self._collection.count()

    def probe(self) -> bool:
        """轻量探活：本地库 count 即元数据读取，无网络往返。"""
        self._ensure_initialized()
        self._collection.count()
        return True

    def is_empty(self) -> bool:
        """集合是否为空（管理后台自动重建判断用）。"""
        return self.count() == 0

    def copy_from(self, src_table: str, where: dict) -> int:
        """跨集合复制（迁移/复制「平移」链路）：源集合按 where 读出全量记录
        （含 embedding，不重嵌入）→ upsert 到本集合。返回复制行数。

        where 必填（按 standard_code 过滤），避免误复制整集合。
        """
        self._ensure_initialized()
        if not where:
            raise ValueError("copy_from 需要 where 过滤条件（禁止整表复制）")
        src = ChromaVectorStore(is_simple=self.is_simple)
        src.table_name = src_table
        src._ensure_initialized()
        res = src._collection.get(
            where=_chroma_where(where),
            include=["documents", "metadatas", "embeddings"],
        )
        ids = res.get("ids") or []
        if not ids:
            return 0
        self._collection.upsert(
            ids=ids,
            embeddings=res["embeddings"],
            documents=res["documents"],
            metadatas=res["metadatas"],  # 库内已是 sanitize 后格式，原样搬运
        )
        return len(ids)

    def update_standard_code(self, old_code: str, new_code: str) -> int:
        """将本集合中 standard_code=old_code 的所有记录改名为 new_code。

        仅更新 metadata（原地改名，不触碰 embedding/document，无需重嵌入）。
        返回受影响行数。
        """
        self._ensure_initialized()
        res = self._collection.get(
            where={"standard_code": old_code}, include=["metadatas"],
        )
        ids = res.get("ids") or []
        if not ids:
            return 0
        metas = []
        for m in res["metadatas"]:
            m = dict(m or {})
            m["standard_code"] = new_code
            metas.append(_sanitize_meta(m))
        self._collection.update(ids=ids, metadatas=metas)
        return len(ids)

    def list_standard_codes(self) -> set[str]:
        """本集合所有 DISTINCT standard_code（该库真实已构建的文档集）。

        查询失败 → 空集合（调用方自行降级），与 polar 实现口径一致。
        """
        self._ensure_initialized()
        try:
            res = self._collection.get(include=["metadatas"])
            return {
                m["standard_code"] for m in (res.get("metadatas") or [])
                if m and m.get("standard_code")
            }
        except Exception as e:
            logger.warning(f"[chroma] 读取 {self.table_name} DISTINCT standard_code 失败: {e}")
            return set()

    def reset(self) -> None:
        self._ensure_initialized()
        client = _get_client()
        client.delete_collection(self.table_name)
        with _COLLECTIONS_LOCK:
            _COLLECTIONS.pop(self.table_name, None)
        self._collection = None
        self._ensure_initialized()


def list_standard_codes(suffix: str | None = None) -> set[str]:
    """某库（按 suffix）向量集合中所有 DISTINCT standard_code：主集合 ∪ simple 集合。

    与 vector_store.polar.list_standard_codes 同口径。
    任一集合查询失败仅告警并跳过（返回另一集合结果），不抛异常。
    """
    codes: set[str] = set()
    for is_simple in (False, True):
        try:
            store = ChromaVectorStore(is_simple=is_simple, suffix=suffix)
            codes |= store.list_standard_codes()
        except Exception as e:
            logger.warning(f"[chroma] list_standard_codes(suffix={suffix!r}, "
                           f"simple={is_simple}) 失败: {e}")
    return codes