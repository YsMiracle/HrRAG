"""向量存储抽象基类。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class VectorStore(ABC):
    """
    统一向量存储接口。
    实现类需保证：
      1. upsert 时顺序与输入一致（用于并发嵌入后按原始顺序落盘）
      2. query 返回的结果按相似度从高到低排序
      3. metadata 可序列化为 JSON
    """

    @abstractmethod
    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """插入或更新向量记录。"""
        raise NotImplementedError

    @abstractmethod
    def delete(self, ids: list[str] | None = None, where: dict | None = None) -> None:
        """
        删除向量记录。
        - ids: 精确删除指定 id
        - where: 按 metadata 过滤删除（如 {"standard_code": "GB/T 10002.1-2023"}）
        """
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: dict | None = None,
    ) -> dict[str, Any]:
        """
        向量相似度查询。
        返回格式与 ChromaDB 对齐：
        {
            "ids": [[id1, id2, ...]],
            "documents": [[doc1, doc2, ...]],
            "metadatas": [[meta1, meta2, ...]],
            "distances": [[dist1, dist2, ...]],
        }
        distances 为 cosine distance（1 - similarity）。
        """
        raise NotImplementedError

    @abstractmethod
    def get(
        self,
        ids: list[str] | None = None,
        where: dict | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        获取记录。
        返回格式：
        {
            "ids": [id1, id2, ...],
            "documents": [doc1, doc2, ...],
            "metadatas": [meta1, meta2, ...],
            "embeddings": [vec1, vec2, ...] (可选),
        }
        """
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        ids: list[str],
        embeddings: list[list[float]] | None = None,
        documents: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """更新指定 id 的向量/文本/元数据。"""
        raise NotImplementedError

    @abstractmethod
    def count(self, where: dict | None = None) -> int:
        """统计记录数。"""
        raise NotImplementedError

    def probe(self) -> bool:
        """轻量连接探活（启动预热用）：验证连接/表可用即可。

        默认实现退化为 count()；后端应覆写为 LIMIT 1 存在性检查，
        避免启动预热对大表做 COUNT(*) 全表扫描。
        """
        self.count()
        return True

    def is_empty(self) -> bool:
        """集合/表是否为空（管理后台自动重建判断用）。"""
        return self.count() == 0

    @abstractmethod
    def reset(self) -> None:
        """清空集合/表（谨慎使用）。"""
        raise NotImplementedError
