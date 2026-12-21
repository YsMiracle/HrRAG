"""PolarDB PostgreSQL + pgvector 向量存储实现。"""
from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any

import psycopg2
from psycopg2 import pool as _pg_pool
from psycopg2.extras import RealDictCursor, execute_values

from config import (
    POLARDB_DATABASE, POLARDB_HOST, POLARDB_MAIN_TABLE, POLARDB_PASSWORD,
    POLARDB_PORT, POLARDB_SCHEMA, POLARDB_SIMPLE_TABLE, POLARDB_USER,
    POLARDB_VECTOR_DIM, POLARDB_VECTOR_POOL_MAX, POLARDB_VECTOR_POOL_MIN,
    POLARDB_VECTOR_POOL_TIMEOUT, SIMPLE_RAG_COLLECTION, _parse_host_port,
    get_profile_collection,
)
from vector_store.base import VectorStore

logger = logging.getLogger(__name__)

# 进程级缓存：已完成「schema/表存在性确认或建表 DDL」的表名集合。
# 轮询接口（import/status、upload-build/status 等）每次请求都会新建 PolarVectorStore，
# 若无缓存则每次都会重连 + 重复存在性检查，导致日志连续刷屏；缓存后每表每进程仅执行一次。
_ENSURED_TABLES: set[str] = set()
_ENSURED_LOCK = threading.Lock()


def _table_already_ensured(table_name: str) -> bool:
    with _ENSURED_LOCK:
        return table_name in _ENSURED_TABLES


def _mark_table_ensured(table_name: str) -> None:
    with _ENSURED_LOCK:
        _ENSURED_TABLES.add(table_name)


# ── 进程级向量库连接池（跨请求复用连接，避免每请求新建→打爆 PolarDB）──
# 旧行为：get_vector_store() 每次 new PolarVectorStore，每实例延迟建一条
# psycopg2 连接并长期持有 → 并发 N 个在途请求时连接数 ~2×N 线性膨胀。
# 新行为：高频操作经 _pooled_cursor() 从池借连接、用完即还，连接总数固定为
# maxconn（可配），与并发解耦。池不可用时不影响运维脚本（_connect 仍走独立连接）。
_VECTOR_POOL: "_pg_pool.ThreadedConnectionPool | None" = None
_VECTOR_POOL_LOCK = threading.Lock()


def _get_vector_pool() -> "_pg_pool.ThreadedConnectionPool":
    """惰性初始化并返回进程级向量库连接池（双检锁，线程安全）。"""
    global _VECTOR_POOL
    if _VECTOR_POOL is None:
        with _VECTOR_POOL_LOCK:
            if _VECTOR_POOL is None:
                host, port = _parse_host_port(POLARDB_HOST, POLARDB_PORT)
                _VECTOR_POOL = _pg_pool.ThreadedConnectionPool(
                    minconn=POLARDB_VECTOR_POOL_MIN,
                    maxconn=POLARDB_VECTOR_POOL_MAX,
                    host=host,
                    port=port,
                    database=POLARDB_DATABASE,
                    user=POLARDB_USER,
                    password=POLARDB_PASSWORD,
                    connect_timeout=10,
                )
                logger.info(
                    f"PolarDB 向量库连接池初始化: min={POLARDB_VECTOR_POOL_MIN}, "
                    f"max={POLARDB_VECTOR_POOL_MAX}, timeout={POLARDB_VECTOR_POOL_TIMEOUT}s"
                )
    return _VECTOR_POOL


def _borrow_conn(pool: "_pg_pool.ThreadedConnectionPool"):
    """从池借连接；池耗尽时按 POLARDB_VECTOR_POOL_TIMEOUT 轮询等待（而非立即报错），
    行为对齐 SQLAlchemy QueuePool 的 pool_timeout；超时仍耗尽则抛 PoolError。"""
    deadline = time.time() + POLARDB_VECTOR_POOL_TIMEOUT
    while True:
        try:
            return pool.getconn()
        except _pg_pool.PoolError:
            if time.time() >= deadline:
                raise
            time.sleep(0.05)


@contextmanager
def _pooled_connection():
    """借出一条池连接（设置 autocommit + search_path），正常完成归还复用，异常丢弃。"""
    pool = _get_vector_pool()
    conn = _borrow_conn(pool)
    ok = False
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(f"SET search_path TO {POLARDB_SCHEMA}, public")
        yield conn
        ok = True
    finally:
        try:
            # 正常完成 → 归还复用；异常/连接已关闭 → close=True 让池丢弃并补新连接
            pool.putconn(conn, close=(not ok or bool(conn.closed)))
        except Exception:
            pass


class PolarVectorStore(VectorStore):
    """
    PolarDB(pgvector) 向量存储实现。
    表结构：
        id TEXT PRIMARY KEY,
        standard_code TEXT,
        chunk_type TEXT,
        clause_id TEXT,
        table_id TEXT,
        page_num INT,
        title TEXT,
        file_name TEXT,
        document TEXT,
        metadata JSONB,
        embedding VECTOR(dim)
    """

    def __init__(self, is_simple: bool = False, suffix: str | None = None):
        self.is_simple = is_simple
        # 表名按「知识库存储后缀」隔离（不含 profile，UAT/PRO 同库共用同表）：
        #   base_v3(suffix="") → 现有无后缀表 pvc_u_clauses / pvc_u_simple
        #   base_v4(suffix="_v4") → pvc_u_clauses_v4 / pvc_u_simple_v4
        #   新建库(suffix="_{id}") → pvc_u_clauses_{id} / pvc_u_simple_{id}
        # suffix 显式传入时用于「按请求指定知识库」的检索作用域（不依赖全局活跃库）；
        # 为 None 时跟随全局活跃知识库（config.get_embed_version_suffix）。
        base = POLARDB_SIMPLE_TABLE if is_simple else POLARDB_MAIN_TABLE
        self.table_name = get_profile_collection(base, suffix=suffix)
        self._conn: psycopg2.extensions.connection | None = None
        self._initialized = False  # 延迟初始化：首次实际使用时才连接 DB

    def ensure_tables(self) -> None:
        """显式建表（连接 DB 并确保 schema/表/索引存在）。

        用于新建知识库时在 PolarDB 统一建表；失败抛异常，调用方据此阻断注册。
        """
        self._ensure_initialized()

    @property
    def collection_name(self) -> str:
        """兼容 ChromaVectorStore 接口：返回当前表名"""
        return self.table_name

    def _connect(self) -> psycopg2.extensions.connection:
        if self._conn is None or self._conn.closed:
            host, port = _parse_host_port(POLARDB_HOST, POLARDB_PORT)
            logger.debug(f"PolarDB 连接: host={host}, port={port}, database={POLARDB_DATABASE}, user={POLARDB_USER}")
            self._conn = psycopg2.connect(
                host=host,
                port=port,
                database=POLARDB_DATABASE,
                user=POLARDB_USER,
                password=POLARDB_PASSWORD,
                connect_timeout=10,
            )
            self._conn.autocommit = True
            with self._conn.cursor() as cur:
                cur.execute(f"SET search_path TO {POLARDB_SCHEMA}, public")
        return self._conn

    @contextmanager
    def _pooled_cursor(self, cursor_factory=None):
        """从进程级连接池借一条连接并 yield cursor，退出时自动归还连接。

        取代「每实例长期持有 self._conn」：高频检索路径每次操作借还，连接跨请求
        复用，避免并发下连接数随请求量线性膨胀打爆 PolarDB。异常时丢弃该连接。
        """
        with _pooled_connection() as conn:
            with conn.cursor(cursor_factory=cursor_factory) as cur:
                yield cur

    def _ensure_initialized(self) -> None:
        """延迟初始化：首次实际使用（query/upsert/count）时才连接 DB 并确保表存在"""
        if not self._initialized:
            self._ensure_schema_and_table()
            self._initialized = True

    def _ensure_schema_and_table(self) -> None:
        """确保 schema 和表存在。

        权限模型（实测）：
        - 应用账号（受限账号）通常**无库级 CREATE 权限**：`CREATE SCHEMA IF NOT EXISTS`
          即便 schema 已存在也会抛 permission denied for database，因此绝不能无条件执行。
        - 但账号通常**有 schema 级 CREATE 权限**：可在已存在的 schema 内 CREATE TABLE。
        故采用「先只读探测、按需 DDL」策略：
          1) 表已存在 → 跳过全部 DDL（零告警、零建表）；
          2) 表不存在且 schema 已存在 → 仅执行 CREATE EXTENSION(尽力) + CREATE TABLE + 索引；
          3) schema 也不存在 → 才尝试 CREATE SCHEMA（无库级权限时给出明确报错）。
        配合进程级缓存，轮询请求不会重复探测/刷屏。
        """
        if _table_already_ensured(self.table_name):
            return
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute(f"SET search_path TO {POLARDB_SCHEMA}, public")

            # 1) 只读探测表是否已存在：存在则跳过全部 DDL（避免无谓的权限告警）
            cur.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = %s AND table_name = %s",
                (POLARDB_SCHEMA, self.table_name),
            )
            if cur.fetchone():
                logger.debug(f"表 {POLARDB_SCHEMA}.{self.table_name} 已存在，跳过 DDL")
                _mark_table_ensured(self.table_name)
                return

            # 2) 表不存在 → 需要建表。先只读探测 schema 是否存在，
            #    存在则绝不执行 CREATE SCHEMA（该语句需库级 CREATE 权限）。
            cur.execute(
                "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s",
                (POLARDB_SCHEMA,),
            )
            schema_exists = cur.fetchone() is not None
            if not schema_exists:
                try:
                    cur.execute(
                        "CREATE SCHEMA IF NOT EXISTS %s",
                        (psycopg2.extensions.AsIs(POLARDB_SCHEMA),),
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"schema {POLARDB_SCHEMA} 不存在，且当前用户无库级 CREATE 权限，"
                        f"无法创建，请用有库级 CREATE 权限的账号先建 schema：{e}"
                    ) from e

            # 3) 在已存在的 schema 内建表（仅需 schema 级 CREATE 权限）
            try:
                try:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                except Exception as e:
                    logger.warning(f"CREATE EXTENSION vector 跳过: {e}")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        id TEXT PRIMARY KEY,
                        standard_code TEXT,
                        chunk_type TEXT,
                        clause_id TEXT,
                        table_id TEXT,
                        page_num INT,
                        title TEXT,
                        file_name TEXT,
                        document TEXT,
                        metadata JSONB,
                        embedding VECTOR({POLARDB_VECTOR_DIM})
                    )
                """)
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_{self.table_name}_embedding
                    ON {self.table_name} USING hnsw (embedding vector_cosine_ops)
                """)
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_{self.table_name}_standard
                    ON {self.table_name} (standard_code)
                """)
            except Exception as ddl_err:
                raise RuntimeError(
                    f"在 schema {POLARDB_SCHEMA} 内创建表 {self.table_name} 失败：{ddl_err}"
                ) from ddl_err
            logger.info(f"建表完成: {POLARDB_SCHEMA}.{self.table_name}")
        _mark_table_ensured(self.table_name)

    def _normalize_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        """将 metadata 扁平化到表字段，并保留原始 metadata JSONB"""
        return {
            "standard_code": meta.get("standard_code", ""),
            "chunk_type": meta.get("type", ""),
            "clause_id": meta.get("clause_id", ""),
            "table_id": meta.get("table_id", ""),
            "page_num": meta.get("page_num", 0) or 0,
            "title": meta.get("title", ""),
            "file_name": meta.get("file_name", ""),
        }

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
        # 批量多行 VALUES + ON CONFLICT（execute_values）：旧实现逐条 execute，
        # 每向量一次网络往返（autocommit），数百切块的品牌手册迁移/构建耗时
        # 数十秒；批量后每页一次往返，网络 IO 压缩两个数量级。
        rows = []
        for i, doc_id in enumerate(ids):
            meta = metadatas[i] if i < len(metadatas) else {}
            flat = self._normalize_meta(meta)
            embedding_list = embeddings[i] if i < len(embeddings) else []
            document = documents[i] if i < len(documents) else ""
            rows.append((
                doc_id,
                flat["standard_code"],
                flat["chunk_type"],
                flat["clause_id"],
                flat["table_id"],
                flat["page_num"],
                flat["title"],
                flat["file_name"],
                document,
                json.dumps(meta, ensure_ascii=False),
                embedding_list,
            ))
        sql = f"""
            INSERT INTO {self.table_name}
            (id, standard_code, chunk_type, clause_id, table_id, page_num,
             title, file_name, document, metadata, embedding)
            VALUES %s
            ON CONFLICT (id) DO UPDATE SET
                standard_code = EXCLUDED.standard_code,
                chunk_type = EXCLUDED.chunk_type,
                clause_id = EXCLUDED.clause_id,
                table_id = EXCLUDED.table_id,
                page_num = EXCLUDED.page_num,
                title = EXCLUDED.title,
                file_name = EXCLUDED.file_name,
                document = EXCLUDED.document,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding
        """
        with self._pooled_cursor() as cur:
            execute_values(cur, sql, rows, page_size=200)

    def copy_from(self, src_table: str, where: dict) -> int:
        """同库服务端跨表复制（INSERT ... SELECT ... ON CONFLICT）。

        迁移/复制「平移」链路专用：源/目标表同处一个 PolarDB 实例，向量与切块
        直接在数据库内部搬运，**零客户端网络传输**。取代旧「get 下载全部 embedding
        文本 → _norm_embedding 逐维解析 → upsert 回传」——大手册数千切块 × 1024 维
        即几十 MB 双向传输 + 解析，单文档耗时数十秒至数分钟；服务端复制仅一次
        SQL 往返，耗时与行数近似线性且无网络放大。返回复制行数。

        where 必填（按 standard_code 过滤），避免误复制整表。src_table 由调用方
        传入同实例的另一张表名（同一 schema/search_path）。
        """
        self._ensure_initialized()
        if not where:
            raise ValueError("copy_from 需要 where 过滤条件（禁止整表复制）")
        clauses, params = self._where_clauses(where)
        cols = ("id, standard_code, chunk_type, clause_id, table_id, page_num, "
                "title, file_name, document, metadata, embedding")
        sql = f"""
            INSERT INTO {self.table_name} ({cols})
            SELECT {cols} FROM {src_table}
            WHERE {' AND '.join(clauses)}
            ON CONFLICT (id) DO UPDATE SET
                standard_code = EXCLUDED.standard_code,
                chunk_type = EXCLUDED.chunk_type,
                clause_id = EXCLUDED.clause_id,
                table_id = EXCLUDED.table_id,
                page_num = EXCLUDED.page_num,
                title = EXCLUDED.title,
                file_name = EXCLUDED.file_name,
                document = EXCLUDED.document,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding
        """
        with self._pooled_cursor() as cur:
            cur.execute(sql, params)
            return cur.rowcount

    def delete(self, ids: list[str] | None = None, where: dict | None = None) -> None:
        self._ensure_initialized()
        with self._pooled_cursor() as cur:
            if ids:
                cur.execute(
                    f"DELETE FROM {self.table_name} WHERE id = ANY(%s)",
                    (ids,),
                )
            elif where:
                clauses, params = self._where_clauses(where)
                sql = f"DELETE FROM {self.table_name} WHERE {' AND '.join(clauses)}"
                cur.execute(sql, params)

    def _where_clauses(self, where: dict) -> tuple[list[str], list[Any]]:
        """将 ChromaDB 风格 where 条件转换为 SQL WHERE 子句。
        值为 list/tuple/set 时生成 `= ANY(%s)`（多值过滤，如多标准号）。"""
        clauses = []
        params = []
        for key, value in where.items():
            is_multi = isinstance(value, (list, tuple, set))
            if key in ("standard_code", "clause_id", "table_id", "chunk_type", "file_name"):
                if is_multi:
                    vals = [v for v in value if v]
                    if not vals:
                        continue
                    if len(vals) == 1:
                        clauses.append(f"{key} = %s")
                        params.append(vals[0])
                    else:
                        clauses.append(f"{key} = ANY(%s)")
                        params.append(vals)
                else:
                    clauses.append(f"{key} = %s")
                    params.append(value)
            else:
                # JSONB 字段匹配
                if is_multi:
                    vals = [str(v) for v in value if v]
                    if not vals:
                        continue
                    clauses.append("metadata->>%s = ANY(%s)")
                    params.extend([key, vals])
                else:
                    clauses.append("metadata->>%s = %s")
                    params.extend([key, str(value)])
        return clauses, params

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: dict | None = None,
    ) -> dict[str, Any]:
        self._ensure_initialized()
        with self._pooled_cursor(cursor_factory=RealDictCursor) as cur:
            if where:
                clauses, params = self._where_clauses(where)
                sql = f"""
                    SELECT id, document, metadata, embedding <=> %s::vector AS distance
                    FROM {self.table_name}
                    WHERE {' AND '.join(clauses)}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                cur.execute(sql, [query_embedding] + params + [query_embedding, n_results])
            else:
                sql = f"""
                    SELECT id, document, metadata, embedding <=> %s::vector AS distance
                    FROM {self.table_name}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                cur.execute(sql, [query_embedding, query_embedding, n_results])

            rows = cur.fetchall()
        # 对齐 ChromaDB 返回格式
        return {
            "ids": [[r["id"] for r in rows]],
            "documents": [[r["document"] for r in rows]],
            "metadatas": [[r["metadata"] for r in rows]],
            "distances": [[float(r["distance"]) for r in rows]],
        }

    def get(
        self,
        ids: list[str] | None = None,
        where: dict | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        self._ensure_initialized()
        select_cols = ["id"]
        if include is None or "documents" in include:
            select_cols.append("document")
        if include is None or "metadatas" in include:
            select_cols.append("metadata")
        if include and "embeddings" in include:
            select_cols.append("embedding")

        sql = f"SELECT {', '.join(select_cols)} FROM {self.table_name}"
        params: list[Any] = []
        conditions = []
        if ids:
            conditions.append("id = ANY(%s)")
            params.append(ids)
        if where:
            clauses, wh_params = self._where_clauses(where)
            conditions.extend(clauses)
            params.extend(wh_params)
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)

        with self._pooled_cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        result: dict[str, Any] = {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
        for r in rows:
            result["ids"].append(r["id"])
            if "document" in r:
                result["documents"].append(r["document"])
            if "metadata" in r:
                result["metadatas"].append(r["metadata"])
            if "embedding" in r:
                result["embeddings"].append(r["embedding"])
        return result

    def update(
        self,
        ids: list[str],
        embeddings: list[list[float]] | None = None,
        documents: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self._ensure_initialized()
        with self._pooled_cursor() as cur:
            for i, doc_id in enumerate(ids):
                sets = []
                params: list[Any] = []
                if embeddings and i < len(embeddings):
                    sets.append("embedding = %s")
                    params.append(embeddings[i])
                if documents and i < len(documents):
                    sets.append("document = %s")
                    params.append(documents[i])
                if metadatas and i < len(metadatas):
                    meta = metadatas[i]
                    flat = self._normalize_meta(meta)
                    sets.extend([
                        "standard_code = %s", "chunk_type = %s", "clause_id = %s",
                        "table_id = %s", "page_num = %s", "title = %s",
                        "file_name = %s", "metadata = %s",
                    ])
                    params.extend([
                        flat["standard_code"], flat["chunk_type"], flat["clause_id"],
                        flat["table_id"], flat["page_num"], flat["title"],
                        flat["file_name"], json.dumps(meta, ensure_ascii=False),
                    ])
                if sets:
                    params.append(doc_id)
                    cur.execute(
                        f"UPDATE {self.table_name} SET {', '.join(sets)} WHERE id = %s",
                        params,
                    )

    def count(self, where: dict | None = None) -> int:
        self._ensure_initialized()
        sql = f"SELECT COUNT(*) FROM {self.table_name}"
        params: list[Any] = []
        if where:
            clauses, wh_params = self._where_clauses(where)
            sql += " WHERE " + " AND ".join(clauses)
            params.extend(wh_params)
        with self._pooled_cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()[0]

    def probe(self) -> bool:
        """轻量探活：LIMIT 1 存在性检查，免 COUNT(*) 大表全扫（启动预热用）。"""
        self._ensure_initialized()
        with self._pooled_cursor() as cur:
            cur.execute(f"SELECT 1 FROM {self.table_name} LIMIT 1")
            cur.fetchone()
        return True

    def update_standard_code(self, old_code: str, new_code: str) -> int:
        """将本表中 standard_code=old_code 的所有行改名为 new_code。

        同时更新 standard_code 列与 metadata->'standard_code' 标签，不触碰
        embedding/document（原地改名，无需重嵌入）。返回受影响行数。
        """
        self._ensure_initialized()
        sql = (
            f"UPDATE {self.table_name} SET standard_code=%s, "
            f"metadata=jsonb_set(coalesce(metadata,'{{}}'::jsonb), "
            f"'{{standard_code}}', to_jsonb(%s::text)) "
            f"WHERE standard_code=%s"
        )
        with self._pooled_cursor() as cur:
            cur.execute(sql, (new_code, new_code, old_code))
            return cur.rowcount

    def list_standard_codes(self) -> set[str]:
        """本表所有 DISTINCT standard_code（该库真实已构建的文档集）。

        供数据还原与隔离校验复用：向量表按 suffix 物理隔离，是各库文档集的
        权威来源。表不存在/查询失败 → 空集合（调用方自行降级）。
        """
        self._ensure_initialized()
        sql = (f"SELECT DISTINCT standard_code FROM {self.table_name} "
               f"WHERE standard_code IS NOT NULL AND standard_code <> ''")
        try:
            with self._pooled_cursor() as cur:
                cur.execute(sql)
                return {r[0] for r in cur.fetchall() if r and r[0]}
        except Exception as e:
            logger.warning(f"[polar] 读取 {self.table_name} DISTINCT standard_code 失败: {e}")
            return set()

    def reset(self) -> None:
        self._ensure_initialized()
        with self._pooled_cursor() as cur:
            cur.execute(f"TRUNCATE TABLE {self.table_name}")


def list_standard_codes(suffix: str | None = None) -> set[str]:
    """某库（按 suffix）向量表中所有 DISTINCT standard_code：主表 ∪ simple 表。

    向量表按 suffix 物理隔离，是各库「真实已构建文档集」的权威来源，供
    数据还原（restore_kb_registries）与隔离校验（--verify-isolation）复用。
    suffix=None → 跟随全局活跃库；显式 suffix（""/"_v4"/"_{id}"）→ 按库定位。
    任一表查询失败仅告警并跳过（返回另一表结果），不抛异常。
    """
    codes: set[str] = set()
    for is_simple in (False, True):
        try:
            store = PolarVectorStore(is_simple=is_simple, suffix=suffix)
            codes |= store.list_standard_codes()
        except Exception as e:
            logger.warning(f"[polar] list_standard_codes(suffix={suffix!r}, "
                           f"simple={is_simple}) 失败: {e}")
    return codes

