"""向量库存储抽象层：chroma（本地嵌入式，默认）/ polar（PolarDB/PostgreSQL + pgvector）。

后端由 config.VECTOR_STORE_BACKEND 决定（环境变量 VECTOR_STORE_BACKEND 覆盖），
两种后端实现同一 VectorStore 接口，上层代码通过 get_vector_store 工厂获取实例。
"""
from __future__ import annotations

from vector_store.base import VectorStore

__all__ = ["VectorStore", "get_vector_store", "list_standard_codes"]


def _resolve_backend(backend: str | None) -> str:
    """解析后端名：显式传入优先，否则用配置默认；别名归一化。"""
    if not backend:
        from config import VECTOR_STORE_BACKEND
        backend = VECTOR_STORE_BACKEND
    b = (backend or "chroma").strip().lower()
    if b in ("polar", "polardb", "pgvector", "postgres", "postgresql"):
        return "polar"
    return "chroma"


def _new_store(backend: str | None, is_simple: bool, suffix: str | None) -> VectorStore:
    """按后端实例化存储（懒 import：chroma 模式不加载 psycopg2，反之亦然）。"""
    if _resolve_backend(backend) == "polar":
        from vector_store.polar import PolarVectorStore
        return PolarVectorStore(is_simple=is_simple, suffix=suffix)
    from vector_store.chroma import ChromaVectorStore
    return ChromaVectorStore(is_simple=is_simple, suffix=suffix)


def list_standard_codes(suffix: str | None = None) -> set[str]:
    """某库（按 suffix）向量表/集合 DISTINCT standard_code：主表 ∪ simple 表。

    向量存储按 suffix 物理隔离，是各库真实已构建文档集的权威来源，供数据还原
    与隔离校验复用。详见各后端模块的 list_standard_codes。
    """
    if _resolve_backend(None) == "polar":
        from vector_store.polar import list_standard_codes as _lsc
    else:
        from vector_store.chroma import list_standard_codes as _lsc
    return _lsc(suffix)


def get_vector_store(backend: str | None = None, collection_name: str | None = None,
                     suffix: str | None = None) -> VectorStore:
    """
    获取向量存储实例（chroma / polar，由配置或显式 backend 决定）。

    Args:
        backend: 后端名（"chroma"/"polar"），None 时用 config.VECTOR_STORE_BACKEND
        collection_name: 集合/表名，None 时使用配置默认值；
            传入 SimpleRAG 集合名（含带知识库后缀的变体）时返回 simple 表/集合
        suffix: 知识库存储后缀（""/"_v4"/"_{id}"）；显式传入时按请求作用域
            定位表/集合，不依赖全局活跃知识库；None 时跟随全局活跃库
    """
    from config import POLARDB_SIMPLE_TABLE, SIMPLE_RAG_COLLECTION

    is_simple = collection_name in (SIMPLE_RAG_COLLECTION, POLARDB_SIMPLE_TABLE) or (
        bool(collection_name) and collection_name.startswith(POLARDB_SIMPLE_TABLE))
    return _new_store(backend, is_simple=is_simple, suffix=suffix)