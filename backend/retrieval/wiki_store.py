from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from retrieval.wiki_contracts import WikiCard, WikiError, check_scope, digest, materials

logger = logging.getLogger("HrRAG.wiki_store")

# 品牌信号停用词：材质/规格体系与泛产品词不是品牌/系列/型号标识，即使标题索引
# df≤5 也不得触发 BRAND_MATCH_FLOOR 兜底（如「JIS」df=1 误兜底 N00 日文样册、
# 「UPVC」df=4 误兜底全部 UPVC 型录，挤掉真正命中品牌词的目标样册）。
_BRAND_SIGNAL_STOPWORDS = {
    "upvc", "pvc", "cpvc", "pp", "ppr", "pe", "pert", "pex", "hdpe", "pvdf", "abs",
    "jis", "din", "gb", "iso", "en", "sch", "pn", "dn",
    "品牌", "型号", "规格", "参数", "压力", "壁厚", "材质", "标准", "执行",
    "连接", "承插", "粘接", "螺纹",
}

# document() 预取参数哨兵：区分「未提供（自行读库）」与「显式传入 None（本地模式无 registry）」
_UNSET = object()

# 文档 raw 进程缓存：(prefix, code) -> (updated_at_iso, raw, digest)。命中前必须经 row_versions
# 轻量校验（只读 updated_at 列，毫秒级）；版本读在全量 get 之前，读后若发生变更
# updated_at 必刷新 → 下次校验不匹配重新拉取，新鲜性 sound。内容变更 ⇒ value 变更 ⇒
# updated_at 刷新（KbMetaKV onupdate），故版本匹配 ⇒ 内容未变。LRU 上限控制内存。
# digest 随冷读一次性计算缓存：避免 rehydrate/终检每请求对数 MB 文档重复
# json.dumps(sort_keys)+sha256（品牌手册大文档单次序列化即数百毫秒）。
_DOC_RAW_CACHE = OrderedDict()
_DOC_RAW_CACHE_LOCK = threading.Lock()
_DOC_RAW_CACHE_MAX = 24

# 解析后 StructuredStandard 进程缓存：(prefix, code) -> (updated_at_iso, std)。
# 与 raw 缓存同版本基线：版本匹配 ⇒ raw 未变 ⇒ 解析结果可复用，消除每请求
# 对大文档重复 _dict_to_std（数千条款/表格对象重建）。下游（rehydrate/
# search_document）对解析对象只读（add_standard 仅建 kb 索引），共享安全。
_DOC_STD_CACHE = OrderedDict()
_DOC_STD_CACHE_MAX = 24

# 源指纹轻缓存：(prefix, code) -> (updated_at_iso, source_hash)。与 raw 缓存同版本
# 基线（版本匹配 ⇒ 内容未变 ⇒ 指纹可复用），但只存版本串＋64 字符哈希，不驻留
# 数 MB 文档大对象。供后台源同步高频巡检：稳态零全量读零 digest 重算，消除
# 每 30s 逐 code document()+source_digest 的 PG 全量读风暴（启动期内存/GIL 告警根因）。
_DOC_HASH_CACHE = OrderedDict()
_DOC_HASH_CACHE_MAX = 4096


def _doc_cache_get(prefix, code):
    with _DOC_RAW_CACHE_LOCK:
        entry = _DOC_RAW_CACHE.get((prefix, code))
        if entry is not None:
            _DOC_RAW_CACHE.move_to_end((prefix, code))
        return entry


def _doc_cache_put(prefix, code, version, raw, doc_digest):
    with _DOC_RAW_CACHE_LOCK:
        _DOC_RAW_CACHE[(prefix, code)] = (version, raw, doc_digest)
        _DOC_RAW_CACHE.move_to_end((prefix, code))
        while len(_DOC_RAW_CACHE) > _DOC_RAW_CACHE_MAX:
            _DOC_RAW_CACHE.popitem(last=False)


def _std_cache_get(prefix, code):
    with _DOC_RAW_CACHE_LOCK:
        entry = _DOC_STD_CACHE.get((prefix, code))
        if entry is not None:
            _DOC_STD_CACHE.move_to_end((prefix, code))
        return entry


def _std_cache_put(prefix, code, version, std):
    with _DOC_RAW_CACHE_LOCK:
        _DOC_STD_CACHE[(prefix, code)] = (version, std)
        _DOC_STD_CACHE.move_to_end((prefix, code))
        while len(_DOC_STD_CACHE) > _DOC_STD_CACHE_MAX:
            _DOC_STD_CACHE.popitem(last=False)


def _hash_cache_put(prefix, code, version, source_hash):
    with _DOC_RAW_CACHE_LOCK:
        _DOC_HASH_CACHE[(prefix, code)] = (version, source_hash)
        _DOC_HASH_CACHE.move_to_end((prefix, code))
        while len(_DOC_HASH_CACHE) > _DOC_HASH_CACHE_MAX:
            _DOC_HASH_CACHE.popitem(last=False)


def invalidate_doc_cache():
    with _DOC_RAW_CACHE_LOCK:
        _DOC_RAW_CACHE.clear()
        _DOC_STD_CACHE.clear()
        _DOC_HASH_CACHE.clear()

# 进程内 rank 库句柄缓存：(namespace, 路径) -> _RankDB。本地 SQLite＋FTS5 索引承担
# 十万量级 BM25（单 JSON 文件 100MB 全量加载/逐查分词/发布重写均不可行）；
# 热路径零 PG 读取，TTL 后台增量同步保新鲜。
_RANK_DB = {}
_RANK_SYNC_STATE = {}
_RANK_DB_LOCK = threading.RLock()
_RANK_SYNC_INTERVAL = 30.0

_RANK_SCHEMA = """
CREATE TABLE IF NOT EXISTS rank(
 code TEXT PRIMARY KEY, revision TEXT NOT NULL, title TEXT NOT NULL DEFAULT '',
 source_file TEXT NOT NULL DEFAULT '', text TEXT NOT NULL DEFAULT '',
 materials TEXT NOT NULL DEFAULT '[]', exclude TEXT NOT NULL DEFAULT '[]',
 description TEXT NOT NULL DEFAULT '', warnings TEXT NOT NULL DEFAULT '[]',
 live INTEGER NOT NULL DEFAULT 1, category TEXT NOT NULL DEFAULT '');
CREATE VIRTUAL TABLE IF NOT EXISTS rank_fts USING fts5(code UNINDEXED, tokens);
CREATE VIRTUAL TABLE IF NOT EXISTS rank_title_fts USING fts5(code UNINDEXED, tokens);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def invalidate_rank_cache():
    with _RANK_DB_LOCK:
        for db in _RANK_DB.values():
            try:
                db.connection.close()
            except Exception:
                pass
        _RANK_DB.clear()
        _RANK_SYNC_STATE.clear()


class _RankDB:
    """每库一个本地 SQLite：rank 行表＋FTS5 全文索引（中文 bigram 预切词入库）。
    十万量级单行 upsert O(1)、索引检索毫秒级；连接进程内复用，锁串行化读写。"""

    def __init__(self, path):
        self.lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path), check_same_thread=False)
        try:
            self.connection.executescript(_RANK_SCHEMA)
        except sqlite3.DatabaseError:
            # 文件损坏：重建空库，由同步从 PG slim 行增量回填
            self.connection.close()
            path.unlink(missing_ok=True)
            self.connection = sqlite3.connect(str(path), check_same_thread=False)
            self.connection.executescript(_RANK_SCHEMA)
        try:
            # 存量库补 category 列（标准/品牌双车道召回依据）；新建库 schema 已含
            self.connection.execute("ALTER TABLE rank ADD COLUMN category TEXT NOT NULL DEFAULT ''")
        except sqlite3.OperationalError:
            pass


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class SqlKV:
    def __init__(self, session_factory=None, row_type=None):
        self.shared = session_factory is None
        if session_factory is None:
            from app.database import SessionLocal, engine
            from app.models import KbMetaKV
            if engine.dialect.name != "postgresql":
                raise WikiError("wiki_shared_postgresql_required")
            session_factory, row_type = SessionLocal, KbMetaKV
        self.session_factory = session_factory
        self.row_type = row_type

    def get(self, key):
        from sqlalchemy import text
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    # 与 scan 同口径：单键读取也受 6s 语句超时保护，
                    # 避免写争用/网络异常时无限挂起拖死问答链路（异常由路由降级）。
                    session.execute(text("SET LOCAL statement_timeout = '6s'"))
                row = session.get(self.row_type, key)
                return json.loads(row.value) if row is not None else None
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc

    def scan(self, prefix, offset=0, limit=None):
        from sqlalchemy import text
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    # 读失败快返：构建期写争用下重扫描不再无限挂起拖死前端轮询（前端 8s 守卫）
                    session.execute(text("SET LOCAL statement_timeout = '6s'"))
                query = session.query(self.row_type).filter(
                    self.row_type.key.startswith(prefix, autoescape=True)).order_by(self.row_type.key).offset(offset)
                if limit is not None:
                    query = query.limit(limit)
                return {row.key: json.loads(row.value) for row in query.all()}
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc

    def scan_fields(self, prefix, fields):
        """服务端 JSON 字段提取扫描：只返回指定字段（str 或 None，布尔→'true'/'false'），
        不传输全值。card:/vector: 全值扫描（含向量的巨大 JSON）公网传输数十 MB，
        超 6s statement_timeout 后连接被杀（psycopg2.OperationalError: server closed
        the connection unexpectedly）→ coverage 缓存永不刷新；字段提取后传输量极小。"""
        from sqlalchemy import text
        fields = list(fields)
        if not fields or any(not field.isidentifier() for field in fields):
            raise ValueError("scan_fields: invalid field names")

        def scalar(item):
            if isinstance(item, bool):
                return "true" if item else "false"
            return None if item is None else str(item)

        try:
            with self.session_factory() as session:
                dialect = session.bind.dialect.name
                if dialect == "postgresql":
                    session.execute(text("SET LOCAL statement_timeout = '6s'"))
                    extract = ", ".join(f"(value::json ->> '{field}') AS f{i}" for i, field in enumerate(fields))
                else:
                    extract = ", ".join(f"json_extract(value, '$.{field}') AS f{i}" for i, field in enumerate(fields))
                table = session.bind.dialect.identifier_preparer.format_table(self.row_type.__table__)
                pattern = prefix.replace("\\", "\\\\").replace("_", "\\_").replace("%", "\\%") + "%"
                rows = session.execute(text(
                    f"SELECT key, {extract} FROM {table} WHERE key LIKE :pattern ESCAPE '\\' ORDER BY key"),
                    {"pattern": pattern}).all()
                return {row[0]: {field: scalar(row[i + 1]) for i, field in enumerate(fields)} for row in rows}
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc

    def mget(self, keys):
        """批量主键读（分片 IN）：批次进度只读本批任务键，不再全量扫描 job 表
        （大库历史任务累积＋1.5s 高频轮询下，全表扫描是状态读取超时根因之一）。"""
        from sqlalchemy import text
        keys = list(dict.fromkeys(keys))
        output = {}
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    session.execute(text("SET LOCAL statement_timeout = '6s'"))
                for start in range(0, len(keys), 200):
                    chunk = keys[start:start + 200]
                    rows = session.query(self.row_type).filter(self.row_type.key.in_(chunk)).all()
                    output.update({row.key: json.loads(row.value) for row in rows})
            return output
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc

    def row_versions(self, keys):
        """批量只读 updated_at 列（不传输 value）：文档 raw 缓存的毫秒级新鲜性轻校验。
        数 MB fragment 全量 get 公网往返 2-4s/次，版本轻读仅数十字节/行。"""
        from sqlalchemy import text
        updated_at = getattr(self.row_type, "updated_at", None)
        if updated_at is None:
            return {}
        keys = list(dict.fromkeys(keys))
        output = {}
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    session.execute(text("SET LOCAL statement_timeout = '6s'"))
                for start in range(0, len(keys), 200):
                    chunk = keys[start:start + 200]
                    rows = session.query(self.row_type.key, updated_at).filter(
                        self.row_type.key.in_(chunk)).all()
                    output.update({key: value.isoformat() for key, value in rows if value is not None})
            return output
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc

    def clock_now(self):
        """DB 时钟基线（与 updated_at 同口径的无时区库钟）：源新鲜性比较禁用本地时钟，
        避免 PG 会话时区/应用与库钟差导致误判。失败返回 None → 降级全量校验。"""
        from sqlalchemy import text
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    session.execute(text("SET LOCAL statement_timeout = '6s'"))
                    value = session.execute(text("SELECT now()::timestamp")).scalar()
                else:
                    value = session.execute(text("SELECT CURRENT_TIMESTAMP")).scalar()
                return value.isoformat() if value is not None else None
        except Exception:
            return None

    def changed_since(self, prefix, keys, since):
        """库内新鲜性判定：前缀＋指定键任一行 updated_at > since → True；无变更 → False。
        比较在库内完成（与写入同口径），禁用本地时钟/ISO 字符串比较，避免会话时区/
        微秒格式差异误判。异常 → None（调用方降级全量校验）。"""
        from sqlalchemy import text
        updated_at = getattr(self.row_type, "updated_at", None)
        if updated_at is None:
            return None
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    session.execute(text("SET LOCAL statement_timeout = '6s'"))
                table = session.bind.dialect.identifier_preparer.format_table(self.row_type.__table__)
                pattern = prefix.replace("\\", "\\\\").replace("_", "\\_").replace("%", "\\%") + "%"
                row = session.execute(text(
                    f"SELECT 1 FROM {table} WHERE (key LIKE :pattern ESCAPE '\' OR key IN :keys) "
                    f"AND updated_at > :since LIMIT 1"),
                    {"pattern": pattern, "keys": tuple(keys), "since": since}).first()
                return row is not None
        except Exception:
            return None

    def create_if_absent(self, key, value):
        """单键不存在则创建：INSERT ... ON CONFLICT DO NOTHING（原子、无表锁）。
        入队/发布高频新建键不再走 compare_swap(None) 的 SHARE ROW EXCLUSIVE 表锁，
        避免构建期间集群范围写串行化（状态/进度读取超时根因之一）。"""
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    stmt = (pg_insert(self.row_type).values(key=key, value=encode(value))
                            .on_conflict_do_nothing(index_elements=["key"]))
                    inserted = session.execute(stmt).rowcount == 1
                    session.commit()
                    return inserted
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc
        return self.compare_swap(key, None, value)

    def keys(self, prefix):
        try:
            with self.session_factory() as session:
                rows = session.query(self.row_type.key).filter(
                    self.row_type.key.startswith(prefix, autoescape=True)).all()
                return [row[0] for row in rows]
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc

    def compare_swap(self, key, expected, value):
        return self.compare_swaps([(key, expected, value)])

    def compare_swaps(self, changes, guards=()):
        from sqlalchemy import text
        from sqlalchemy.exc import IntegrityError
        try:
            with self.session_factory() as session:
                if session.bind.dialect.name == "postgresql":
                    session.execute(text("SET LOCAL lock_timeout = '2s'"))
                    session.execute(text("SET LOCAL statement_timeout = '5s'"))
                    if any(expected is None for key, expected in guards):
                        table = session.bind.dialect.identifier_preparer.format_table(self.row_type.__table__)
                        session.execute(text(f"LOCK TABLE {table} IN SHARE ROW EXCLUSIVE MODE"))
                operations = {key: (expected, value) for key, expected, value in changes}
                guard_values = {key: expected for key, expected in guards}
                for key in sorted(set(operations) | set(guard_values)):
                    row = session.query(self.row_type).filter(
                        self.row_type.key == key).with_for_update().first()
                    actual = json.loads(row.value) if row is not None else None
                    if key in guard_values:
                        expected = guard_values[key]
                        if actual != expected or (isinstance(expected, dict)
                                and "lease_until" in expected and expected["lease_until"] <= time.time()):
                            session.rollback()
                            return False
                    if key not in operations:
                        continue
                    expected, value = operations[key]
                    if actual != expected:
                        session.rollback()
                        return False
                    if row is None:
                        session.add(self.row_type(key=key, value=encode(value)))
                    else:
                        changed = session.query(self.row_type).filter(
                            self.row_type.key == key, self.row_type.value == row.value).update(
                                {self.row_type.value: encode(value)}, synchronize_session=False)
                        if changed != 1:
                            session.rollback()
                            return False
                session.commit()
                return True
        except IntegrityError:
            return False
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc


def source_digest(document):
    return digest({key: document.get(key) for key in (
        "standard_code", "title", "version", "source_file", "category", "page_count", "toc",
        "clauses", "tables", "figures")})


def create_if_absent(storage, key, value):
    """不存在则创建（无表锁快路径）：存储未实现 create_if_absent 时降级 compare_swap。"""
    creator = getattr(storage, "create_if_absent", None)
    if creator is not None:
        return creator(key, value)
    return storage.compare_swap(key, None, value)


class SourceRepository:
    def __init__(self, scope, storage=None, kb_dir=None):
        check_scope(scope)
        if kb_dir is None:
            from config import KB_DIR
            kb_dir = KB_DIR
        self.scope = scope
        self.storage = storage or SqlKV()
        self.root = Path(kb_dir) / f"page_index{scope.suffix}_shards"
        self.prefix = f"page_index_doc{scope.suffix}:"
        self.allow_local = not getattr(self.storage, "shared", False)

    def registered_codes(self):
        registry = self.storage.get(f"standards_registry{self.scope.suffix}")
        if registry is None and not self.allow_local:
            raise WikiError("wiki_registry_unavailable")
        if registry is not None:
            return sorted({entry["standard_code"] for entry in registry.get("entries", [])
                           if entry.get("standard_code") and not entry["standard_code"].startswith("UPLOAD")})
        return self.codes()

    def source_guards(self, hashes):
        guards = []
        for code, expected in hashes.items():
            fragment = self.storage.get(self.prefix + code)
            if fragment is None:
                if not self.allow_local:
                    raise WikiError("wiki_source_not_shared", 409)
                continue
            if source_digest(fragment.get("doc", {})) != expected:
                raise WikiError("wiki_source_changed", 409)
            guards.append((self.prefix + code, fragment))
        for key in (f"registry_tombstones{self.scope.suffix}", f"doc_meta{self.scope.suffix}",
                    f"standards_registry{self.scope.suffix}"):
            guards.append((key, self.storage.get(key)))
        self.validate(hashes)
        return guards

    def _local_index(self):
        path = self.root / "index.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("documents", {}) if path.exists() else {}
        except (OSError, ValueError) as exc:
            raise WikiError("wiki_source_index_unavailable") from exc

    def _blocked(self):
        tombstones = self.storage.get(f"registry_tombstones{self.scope.suffix}") or {}
        metadata = self.storage.get(f"doc_meta{self.scope.suffix}") or {}
        return set(tombstones) | {code for code, item in metadata.items()
                                  if isinstance(item, dict) and item.get("enabled") is False}

    def codes(self, registry=_UNSET, blocked=_UNSET):
        cloud = {key[len(self.prefix):] for key in self.storage.keys(self.prefix)}
        local = set(self._local_index()) if self.allow_local else set()
        if blocked is _UNSET:
            blocked = self._blocked()
        available = (local | cloud) - blocked
        if registry is _UNSET:
            registry = self.storage.get(f"standards_registry{self.scope.suffix}")
        if registry is not None:
            available &= {entry["standard_code"] for entry in registry.get("entries", []) if entry.get("standard_code")}
        elif not self.allow_local:
            raise WikiError("wiki_registry_unavailable")
        return sorted(available)

    def access_snapshot(self):
        """批量入队预取：registry＋禁用/墓碑集合一次读取，供多次 document() 复用
        （千文件入队每文件省 3 次 PG 往返）。入队期间新增删除由 process() 新鲜读兜底。"""
        return self.storage.get(f"standards_registry{self.scope.suffix}"), self._blocked()

    def category_map(self):
        """文档类别投影（标准文件/品牌手册双车道召回依据）：registry.doc_category →
        doc_meta.doc_category → 所在库类别兜底（跨库迁移随文档平移保留原标签）。
        仅发布/后台同步调用（PG 读）；问答热路径读 rank.category 列（零 PG）。"""
        try:
            from app.kb_registry import get_entry
            kb_cat = (get_entry(self.scope.id) or {}).get("category") or "standard_files"
        except Exception:
            kb_cat = "standard_files"
        registry = self.storage.get(f"standards_registry{self.scope.suffix}")
        metadata = self.storage.get(f"doc_meta{self.scope.suffix}") or {}
        output = {}
        for entry in (registry or {}).get("entries", []):
            code = entry.get("standard_code")
            if not code:
                continue
            output[code] = (entry.get("doc_category")
                            or (metadata.get(code) or {}).get("doc_category") or kb_cat)
        if not output:
            # registry 缺失（离线/本地 KV）：按可用码集兜底投影，类别取 doc_meta/库类别
            for code in self.codes():
                output[code] = (metadata.get(code) or {}).get("doc_category") or kb_cat
        return output

    def document(self, code, registry=_UNSET, blocked=_UNSET):
        if registry is _UNSET:
            registry = self.storage.get(f"standards_registry{self.scope.suffix}")
        if registry is not None and code not in {entry.get("standard_code") for entry in registry.get("entries", [])}:
            raise WikiError("document_not_registered", 409)
        if registry is None and not self.allow_local:
            raise WikiError("wiki_registry_unavailable")
        if blocked is _UNSET:
            blocked = self._blocked()
        if code in blocked:
            raise WikiError("document_deleted_or_disabled", 409)
        fragment = self.storage.get(self.prefix + code)
        if fragment is not None:
            document = fragment.get("doc")
        else:
            if not self.allow_local:
                raise WikiError("wiki_source_not_shared", 409)
            meta = self._local_index().get(code)
            if not meta:
                raise WikiError("document_not_found", 422)
            filename = str(meta.get("file", ""))
            if not filename.endswith(".json"):
                filename += ".json"
            path = (self.root / "docs" / filename).resolve()
            if path.parent != (self.root / "docs").resolve():
                raise WikiError("invalid_source_path", 422)
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise WikiError("wiki_source_unavailable") from exc
        if not isinstance(document, dict) or document.get("standard_code") != code:
            raise WikiError("wiki_source_identity_mismatch", 409)
        return document

    def fetch_documents(self, codes, registry=_UNSET, blocked=_UNSET):
        """批量并行文档预取：registry/墓碑一次读取＋updated_at 轻校验命中进程缓存
        （零全量传输），冷 code 并行全量读（每 code 仅 1 次 fragment get）。
        返回 (results, errors)：逐 code WikiError 保留，由调用方按原语义处置。"""
        codes = list(dict.fromkeys(codes))
        if registry is _UNSET:
            registry = self.storage.get(f"standards_registry{self.scope.suffix}")
        if blocked is _UNSET:
            blocked = self._blocked()
        results, errors, pending = {}, {}, []
        registered = ({entry.get("standard_code") for entry in registry.get("entries", [])}
                      if registry is not None else None)
        for code in codes:
            if registered is not None and code not in registered:
                errors[code] = WikiError("document_not_registered", 409)
            elif registry is None and not self.allow_local:
                errors[code] = WikiError("wiki_registry_unavailable")
            elif code in blocked:
                errors[code] = WikiError("document_deleted_or_disabled", 409)
            else:
                pending.append(code)
        if not pending:
            return results, errors
        versions = {}
        version_reader = getattr(self.storage, "row_versions", None)
        if version_reader is not None:
            try:
                versions = version_reader([self.prefix + code for code in pending])
            except WikiError:
                versions = {}  # 轻校验失败降级全量拉取（存储真不可用时由 document() 抛出）
        cold = []
        for code in pending:
            version = versions.get(self.prefix + code)
            entry = _doc_cache_get(self.prefix, code) if version else None
            if entry is not None and entry[0] == version:
                results[code] = entry[1]
            else:
                cold.append(code)
        if cold:
            started = time.monotonic()

            def load(code):
                try:
                    return code, self.document(code, registry=registry, blocked=blocked), None
                except WikiError as exc:
                    return code, None, exc

            with ThreadPoolExecutor(max_workers=min(6, len(cold))) as executor:
                for code, raw, exc in executor.map(load, cold):
                    if exc is not None:
                        errors[code] = exc
                        continue
                    results[code] = raw
                    version = versions.get(self.prefix + code)
                    if version:
                        _doc_cache_put(self.prefix, code, version, raw, source_digest(raw))
            logger.info("wiki fetch_documents: cold=%d cached=%d elapsed=%.0fms",
                        len(cold), len(pending) - len(cold), (time.monotonic() - started) * 1000)
        return results, errors

    def source_hashes(self, codes, registry=_UNSET, blocked=_UNSET):
        """批量源指纹轻校验（后台巡检专用）：row_versions 版本命中进程指纹缓存 →
        零全量读零 digest 重算；仅版本缺失/变更的 code 才全量读一次并回填。
        返回 (hashes, errors)，错误语义与 fetch_documents 一致。
        与 fetch_documents 的区别：不在内存驻留 raw 大对象（指纹缓存仅版本串＋
        哈希），稳态下每轮巡检仅一次批量 updated_at 轻读，消除源同步全量读风暴。"""
        codes = list(dict.fromkeys(codes))
        if registry is _UNSET:
            registry = self.storage.get(f"standards_registry{self.scope.suffix}")
        if blocked is _UNSET:
            blocked = self._blocked()
        hashes, errors, pending = {}, {}, []
        registered = ({entry.get("standard_code") for entry in registry.get("entries", [])}
                      if registry is not None else None)
        for code in codes:
            if registered is not None and code not in registered:
                errors[code] = WikiError("document_not_registered", 409)
            elif registry is None and not self.allow_local:
                errors[code] = WikiError("wiki_registry_unavailable")
            elif code in blocked:
                errors[code] = WikiError("document_deleted_or_disabled", 409)
            else:
                pending.append(code)
        if not pending:
            return hashes, errors
        versions = {}
        version_reader = getattr(self.storage, "row_versions", None)
        if version_reader is not None:
            try:
                versions = version_reader([self.prefix + code for code in pending])
            except WikiError:
                versions = {}  # 轻校验失败降级全量拉取（与 fetch_documents 同口径）
        cold = []
        for code in pending:
            version = versions.get(self.prefix + code)
            if version:
                with _DOC_RAW_CACHE_LOCK:
                    entry = _DOC_HASH_CACHE.get((self.prefix, code))
                    if entry is not None and entry[0] == version:
                        _DOC_HASH_CACHE.move_to_end((self.prefix, code))
                        hashes[code] = entry[1]
                        continue
                raw_entry = _doc_cache_get(self.prefix, code)
                if raw_entry is not None and raw_entry[0] == version:
                    hashes[code] = raw_entry[2]
                    _hash_cache_put(self.prefix, code, version, raw_entry[2])
                    continue
            cold.append(code)
        if cold:
            started = time.monotonic()

            def load(code):
                try:
                    raw = self.document(code, registry=registry, blocked=blocked)
                    return code, source_digest(raw), None
                except WikiError as exc:
                    return code, None, exc

            with ThreadPoolExecutor(max_workers=min(6, len(cold))) as executor:
                for code, fingerprint, exc in executor.map(load, cold):
                    if exc is not None:
                        errors[code] = exc
                        continue
                    hashes[code] = fingerprint
                    version = versions.get(self.prefix + code)
                    if version:
                        _hash_cache_put(self.prefix, code, version, fingerprint)
            logger.info("wiki source_hashes: cold=%d cached=%d elapsed=%.0fms",
                        len(cold), len(pending) - len(cold), (time.monotonic() - started) * 1000)
        return hashes, errors

    def digest(self, code, raw):
        """文档 digest（缓存感知）：raw 与进程缓存同一对象且版本未变 → 复用冷读时
        一次性计算的 digest；否则实时计算（本地文件/未缓存路径，语义不变）。"""
        entry = _doc_cache_get(self.prefix, code)
        if entry is not None and entry[1] is raw:
            return entry[2]
        return source_digest(raw)

    def structured(self, code, raw):
        """解析后 StructuredStandard（版本缓存）：raw 在进程缓存且版本匹配 → 复用
        已解析对象（零重复 _dict_to_std）；否则新鲜解析，仅版本已知时回填缓存。
        下游对返回对象只读（rehydrate 取条款/表格文本，add_standard 仅建 kb 索引）。"""
        entry = _doc_cache_get(self.prefix, code)
        version = entry[0] if entry is not None and entry[1] is raw else None
        if version:
            std_entry = _std_cache_get(self.prefix, code)
            if std_entry is not None and std_entry[0] == version:
                return std_entry[1]
        from knowledge_base.page_index import _dict_to_std
        std = _dict_to_std(raw)
        if version:
            _std_cache_put(self.prefix, code, version, std)
        return std

    def validate(self, hashes, doc_cache=None, registry=_UNSET, blocked=_UNSET):
        """源快照校验（缓存感知）：请求级 doc_cache 命中零 PG 直接 digest 比对；
        缺失 code 走 fetch_documents（轻校验＋进程缓存＋并行冷读），错误语义不变。"""
        missing = {}
        for code, expected in hashes.items():
            raw = (doc_cache or {}).get(code)
            if raw is not None:
                if self.digest(code, raw) != expected:
                    raise WikiError("wiki_source_changed", 409)
            else:
                missing[code] = expected
        if missing:
            results, errors = self.fetch_documents(list(missing), registry=registry, blocked=blocked)
            for code, expected in missing.items():
                if code in errors:
                    raise errors[code]
                raw = results[code]
                if self.digest(code, raw) != expected:
                    raise WikiError("wiki_source_changed", 409)
                if doc_cache is not None:
                    doc_cache[code] = raw

    def changed_since(self, since):
        """源新鲜性快路径：文档前缀＋registry/墓碑/doc_meta 任一行在 since（DB 钟基线）
        之后变更 → True（需全量校验）；无变更 → False（零全量）。
        存储不支持/异常 → None 降级全量校验。"""
        if not since:
            return None
        checker = getattr(self.storage, "changed_since", None)
        if checker is None:
            return None
        keys = [f"standards_registry{self.scope.suffix}",
                f"registry_tombstones{self.scope.suffix}", f"doc_meta{self.scope.suffix}"]
        try:
            return checker(self.prefix, keys, since)
        except Exception:
            return None


class WikiRepository:
    def __init__(self, scope, environment, profile, storage=None, rank_dir=None):
        check_scope(scope)
        self.scope = scope
        self.environment = environment
        self.profile = profile
        self.storage = storage or SqlKV()
        self._rank_dir = rank_dir
        self.namespace = digest(["wiki-v2", scope.id, scope.suffix])[:20]
        self.prefix = f"wiki:{self.namespace}:"
        self.runtime_prefix = f"wiki:{digest(['wiki-runtime-v2', environment, profile, scope.id, scope.suffix])[:20]}:"
        self.legacy_prefix = f"wiki:{digest([environment, profile, scope.id, scope.suffix])[:20]}:"

    def key(self, kind, identifier=""):
        prefix = self.runtime_prefix if kind in ("settings", "vector", "vector-state") else self.prefix
        return f"{prefix}{kind}:{digest(identifier)[:24]}"

    def manifest(self):
        return self.storage.get(self.key("manifest")) or {"revision": "0", "documents": {}}

    def card(self, code, revision=None):
        revision = revision or self.manifest()["documents"].get(code)
        if not revision:
            return None
        value = self.storage.get(self.key("card", [code, revision]))
        if value is None:
            raise WikiError("wiki_revision_unavailable")
        return WikiCard.model_validate(value)

    def cards(self):
        manifest = self.manifest()
        return manifest["revision"], [self.card(code, revision) for code, revision
                                      in manifest["documents"].items()]

    def ranking_cards(self):
        """排序用轻量卡片：只读发布/回填时预存的 slim 小行（证据仅 id/kind/ref/title）。
        全量卡片每卡 2-3MB，无论公网传输还是服务端实时解析数百卡 JSON（实测 14-29s）
        都会拖死问答链路；预存摘要后排序扫描仅数 MB 小行。存量无摘要时返回空集，
        由路由快速降级，需先执行 backfill_ranking() 一次性回填。"""
        manifest = self.manifest()
        slim = self.storage.scan(f"{self.prefix}slim:")
        sql = getattr(self.storage, "session_factory", None) is not None
        output = []
        for code, revision in manifest["documents"].items():
            value = slim.get(self.slim_key(code, revision))
            if value is None and not sql:
                # 无 SQL 能力的存储（离线测试/本地 KV）且摘要缺失：全量读后本地裁剪，语义一致；
                # 已预存 slim（publish 即写）时直接复用，排序/评分全程不精读全量卡片。
                value = self._slim_payload(self.card(code, revision))
            if value is not None:
                output.append(WikiCard.model_validate(dict(value, revision=revision)))
        return manifest["revision"], output

    def slim_key(self, code, revision):
        return f"{self.prefix}slim:{digest([code, revision])[:24]}"

    @property
    def rank_path(self):
        """每库一个本地 rank 库（KB_DIR/wiki_rank/<namespace>.db）：路由排序/评分
        只读本地 SQLite＋FTS5 索引（毫秒级），十万量级不再全量加载/扫描 PG。"""
        base = self._rank_dir
        if base is None:
            from config import KB_DIR
            base = Path(KB_DIR) / "wiki_rank"
        return Path(base) / f"{self.namespace}.db"

    def _rank_db(self):
        key = (self.namespace, str(self.rank_path))
        with _RANK_DB_LOCK:
            db = _RANK_DB.get(key)
            if db is None:
                db = _RankDB(self.rank_path)
                _RANK_DB[key] = db
            return db

    @staticmethod
    def _rank_payload(card, category=None):
        """rank 行投影（plain dict，无 pydantic）：发布时预计算排序/评分所需全部信息——
        BM25 文本（card_text 截断 600 字符，词法信号集中在 code/标题/scope 前部）、
        材质/排除集合（incompatible 过滤）、≤100 字符评分描述。每行约 1KB，
        十万文档本地库约 100-200MB（索引检索，不全量载入内存）。"""
        from retrieval.wiki_cards import card_materials, card_text, card_title, effective_annotations
        annotations = effective_annotations(card)
        title = card_title(card)
        scope = "；".join(a.text for a in annotations if a.kind in ("scope", "material"))
        return {"code": card.code, "revision": card.revision, "title": title,
                "source_file": card.source_file, "text": card_text(card)[:600],
                "materials": card_materials(card),
                "exclude": sorted({m for a in annotations if a.kind == "exclude" for m in materials(a.text)}),
                "description": f"{title}；{scope}"[:100],
                "warnings": list(card.quality_warnings),
                "category": category}

    @staticmethod
    def _rank_upsert(db, row, live=1):
        from retrieval.wiki_cards import tokenize
        # category 为 None 时保留旧值（无 sources 的同步不覆盖已投影类别）
        category = row.get("category")
        db.connection.execute(
            "INSERT INTO rank(code,revision,title,source_file,text,materials,exclude,description,warnings,live,category) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(code) DO UPDATE SET revision=excluded.revision,title=excluded.title,"
            "source_file=excluded.source_file,text=excluded.text,materials=excluded.materials,"
            "exclude=excluded.exclude,description=excluded.description,warnings=excluded.warnings,"
            "live=excluded.live,category=CASE WHEN ? IS NULL THEN rank.category ELSE ? END",
            (row["code"], row["revision"], row["title"], row["source_file"], row["text"],
             json.dumps(row["materials"], ensure_ascii=False), json.dumps(row["exclude"], ensure_ascii=False),
             row["description"], json.dumps(row["warnings"], ensure_ascii=False), live,
             category or "", category, category))
        db.connection.execute("DELETE FROM rank_fts WHERE code=?", (row["code"],))
        db.connection.execute("INSERT INTO rank_fts(code,tokens) VALUES(?,?)",
                              (row["code"], " ".join(tokenize(row["text"]))))
        # 标题专用索引（品牌/型号快车道）：品牌样册/手册的品牌词集中在标题/文件名，
        # 正文卡（code＋标题＋scope 标注）常不含产品词，body BM25 会被泛词命中的
        # 标准挤出 Top12；标题索引让品牌词（稀有大 IDF）直接命中文件。
        # 索引 title＋code：卡片标题可能回落章节标题（如「119型避火服套装」），
        # 品牌词仅存于 code（文件名），仅索引标题会使快车道失效。
        db.connection.execute("DELETE FROM rank_title_fts WHERE code=?", (row["code"],))
        db.connection.execute("INSERT INTO rank_title_fts(code,tokens) VALUES(?,?)",
                              (row["code"], " ".join(tokenize(f"{row['title']} {row['code']}"))))

    def search_rows(self, query, intent, category=None):
        """问答热路径（毫秒级、零 PG）：本地 FTS5 三段式召回 → 存活/材质过滤 → Top12。
        AND 全词命中优先（高精度）→ 品牌/型号标题快车道（稀有大 IDF）→ OR 任意词补齐（保召回）；
        纯 OR 会让仅共享个别泛词（压力/外径）的无关文档挤掉全词命中的正确标准。
        category 非 None 时仅召回该类别（标准文件/品牌手册双车道分开召回＋分开评分）。
        十万量级走索引检索，不再全量加载/逐查分词；语义相关性交由决策模型评分。"""
        from retrieval.wiki_cards import tokenize
        db = self._rank_db()
        tokens = sorted(set(tokenize(query)))
        cat_sql = " AND code IN (SELECT code FROM rank WHERE category=?)" if category else ""
        cat_params = (category,) if category else ()
        with db.lock:
            revision = (db.connection.execute("SELECT value FROM meta WHERE key='revision'").fetchone() or ("0",))[0]
            if not tokens:
                return revision, []
            quoted = ['"' + token.replace('"', '""') + '"' for token in tokens]
            codes: list[str] = []
            seen: set[str] = set()

            def collect(match, limit):
                for (code,) in db.connection.execute(
                        "SELECT code FROM rank_fts WHERE rank_fts MATCH ?" + cat_sql +
                        " ORDER BY bm25(rank_fts) LIMIT ?",
                        (match, *cat_params, limit)):
                    if code not in seen:
                        seen.add(code)
                        codes.append(code)

            collect(" AND ".join(quoted), 300)
            # 稀有词标题直命中（品牌/型号词，df≤5）：仅命中单个稀有词的品牌样册会被
            # 「OR 全词」标题快车道/bm25 泛词（型号/规格/参数）总分挤出 Top12
            # （如「科恒」df=1 但原始 FTS 序 21）。取产品段 token（排除回答格式指令词）
            # 逐词计 df 后以稀有词直命中标题索引，保障文件名含品牌词的样册必进候选池。
            if len(codes) < 300:
                try:
                    product_tokens = sorted(set(tokenize((intent or {}).get("product") or query)))
                    rare_quoted = []
                    for token in product_tokens:
                        if len(token) < 2:
                            continue
                        rq = '"' + token.replace('"', '""') + '"'
                        df = db.connection.execute(
                            "SELECT COUNT(*) FROM rank_title_fts WHERE rank_title_fts MATCH ?",
                            (rq,)).fetchone()[0]
                        if 0 < df <= 5:
                            rare_quoted.append(rq)
                    if rare_quoted:
                        for (code,) in db.connection.execute(
                                "SELECT code FROM rank_title_fts WHERE rank_title_fts MATCH ?" + cat_sql +
                                " ORDER BY bm25(rank_title_fts) LIMIT 6",
                                (" OR ".join(rare_quoted), *cat_params)):
                            if code not in seen:
                                seen.add(code)
                                codes.append(code)
                except sqlite3.OperationalError:
                    pass  # 旧库无标题索引：降级仅 body 召回（后台同步补齐后恢复）
            # 品牌/型号标题快车道：插在 AND 全词命中之后、OR 补齐之前——
            # 品牌查询（如「代尔塔…安全鞋」）无全词命中文档，标题/文件名（code）
            # 含品牌词的样册/手册凭稀有大 IDF 进入决策模型候选池，不被泛词标准挤出
            # （标题索引含 code，见 _rank_upsert）。
            if len(codes) < 300:
                try:
                    for (code,) in db.connection.execute(
                            "SELECT code FROM rank_title_fts WHERE rank_title_fts MATCH ?" + cat_sql +
                            " ORDER BY bm25(rank_title_fts) LIMIT 6", (" OR ".join(quoted), *cat_params)):
                        if code not in seen:
                            seen.add(code)
                            codes.append(code)
                except sqlite3.OperationalError:
                    pass  # 旧库无标题索引：降级仅 body 召回（后台同步补齐后恢复）
            if len(codes) < 300:
                collect(" OR ".join(quoted), 300)
            if not codes:
                return revision, []
            records = db.connection.execute(
                "SELECT code,title,source_file,materials,exclude,description,warnings,category FROM rank "
                f"WHERE live=1 AND code IN ({','.join('?' * len(codes))})", codes).fetchall()
        by_code = {r[0]: {"code": r[0], "title": r[1], "source_file": r[2],
                          "materials": json.loads(r[3]), "exclude": json.loads(r[4]),
                          "description": r[5], "warnings": json.loads(r[6]),
                          "category": r[7] or "standard_files"} for r in records}
        required = set(intent["materials"])
        output = []
        for code in codes:  # 保持 FTS5 BM25 序
            row = by_code.get(code)
            if row is None:
                continue
            known, excluded = set(row["materials"]), set(row["exclude"])
            if required.intersection(excluded) or (known and required and known.isdisjoint(required)):
                continue
            output.append(row)
            if len(output) >= 12:
                break
        return revision, output

    def brand_signal_codes(self, query, rows, max_df=5):
        """确定性品牌匹配信号：返回文件名/标题命中查询「稀有词」的品牌候选 code 集合。

        稀有词＝查询与候选文件名/标题共享、且标题索引文档频率≤max_df 的词
        （稀有大 IDF 即品牌/系列/型号词，如「代尔塔」；泛词「型号/产品/安全」df 高被排除）。
        决策模型可能因卡片标题回落章节标题而低估品牌样册（如「2026年代尔塔电子样册」
        标题回落「119型避火服套装」，正文卡不含产品词），稀有词命中作为兜底信号
        保障其进入路由。仅对共享词做 FTS 计数（毫秒级、零 PG），不额外全量扫描。
        查询侧仅取产品段 token（与 parse_intent 同口径，排除回答格式指令词
        「输出/标签/满足」等伪稀有词），并剔除材质/规格体系停用词（JIS/UPVC 等
        df 虽低但非品牌标识，误兜底会抬高无关样册挤掉真品牌样册）。"""
        from retrieval.wiki_cards import tokenize
        product = re.split(r"已知条件|推导下列|回答格式", query, maxsplit=1)[0]
        qtokens = set(tokenize(product)) - _BRAND_SIGNAL_STOPWORDS
        row_tokens: dict = {}
        shared: set = set()
        for row in rows:
            rt = set(tokenize(f"{row['code']} {row['title']}"))
            row_tokens[row["code"]] = rt
            shared |= rt & qtokens
        shared = {t for t in shared if len(t) >= 2}
        if not shared:
            return set()
        db = self._rank_db()
        rare: set = set()
        with db.lock:
            for token in shared:
                quoted = '"' + token.replace('"', '""') + '"'
                try:
                    df = db.connection.execute(
                        "SELECT COUNT(*) FROM rank_title_fts WHERE rank_title_fts MATCH ?",
                        (quoted,)).fetchone()[0]
                except sqlite3.OperationalError:
                    continue  # 旧库无标题索引：无稀有词信号，降级仅决策评分
                if 0 < df <= max_df:
                    rare.add(token)
        return {code for code, rt in row_tokens.items() if rt & rare}

    def sync_rank(self, sources=None):
        """增量同步（启动预热/后台 TTL/维护调用，不在问答热路径）：manifest 逐文档
        revision 比对，仅对新增/变更文档 mget slim 小行投影 upsert（分片 50 键），
        删除已移除文档；sources 提供时刷新存活标记（十万量级 codes() 重读移入同步期）。"""
        manifest = self.manifest()
        documents = manifest["documents"]
        cat_map = {}
        if sources is not None:
            try:
                cat_map = sources.category_map()
            except Exception as exc:
                logger.warning("wiki rank 类别投影失败（沿用旧类别）: %s", exc)
        db = self._rank_db()
        with db.lock:
            local = dict(db.connection.execute("SELECT code, revision FROM rank"))
            delta = {code: rev for code, rev in documents.items() if local.get(code) != rev}
            removed = set(local) - set(documents)
            if delta:
                sql = getattr(self.storage, "session_factory", None) is not None
                keys = [self.slim_key(code, rev) for code, rev in delta.items()]
                values = {}
                for start in range(0, len(keys), 50):
                    values.update(self.storage.mget(keys[start:start + 50]))
                missing = [code for code, rev in delta.items()
                           if values.get(self.slim_key(code, rev)) is None]
                if missing and sql:
                    # 存量卡无 slim 行（未跑回填/历史发布未预存）：后台同步期服务端
                    # 单语句自动补齐后重读，不再静默跳过（否则本地 rank 库永不补齐，
                    # 决策模型只能在残缺卡集里评分）。失败仅告警，缺失卡下轮 TTL 重试。
                    try:
                        self._backfill_slim_keys(
                            [self.key("card", [code, delta[code]]) for code in missing])
                        retry = [self.slim_key(code, delta[code]) for code in missing]
                        for start in range(0, len(retry), 50):
                            values.update(self.storage.mget(retry[start:start + 50]))
                    except Exception as exc:
                        logger.warning("wiki rank slim 自动补齐失败（本地缓存仍可用）: %s", exc)
                for code, rev in delta.items():
                    value = values.get(self.slim_key(code, rev))
                    if value is None and not sql:
                        # 无 SQL 能力的存储（离线测试/本地 KV）且 slim 缺失：全量读后投影
                        card = self.card(code, rev)
                        value = self._slim_payload(card) if card else None
                    if value is not None:
                        self._rank_upsert(db, self._rank_payload(
                            WikiCard.model_validate(dict(value, revision=rev)), cat_map.get(code)))
            for code in removed:
                db.connection.execute("DELETE FROM rank WHERE code=?", (code,))
                db.connection.execute("DELETE FROM rank_fts WHERE code=?", (code,))
                db.connection.execute("DELETE FROM rank_title_fts WHERE code=?", (code,))
            # 类别存量补齐/刷新：升级前 rank 行无 category（双车道召回依据），
            # 且文档改类别不变更 revision（delta 不覆盖）；仅写不一致行，开销毫秒级。
            if cat_map:
                for code, cat in cat_map.items():
                    db.connection.execute("UPDATE rank SET category=? WHERE code=? AND category!=?",
                                          (cat, code, cat))
            # 标题索引存量补齐（升级前发布的行无标题索引，或旧版仅索引标题）：
            # title_schema 版本守卫＋计数检查，仅读本地 rank，零 PG；版本一致且
            # 计数齐时跳过，避免每次同步全表扫描。索引含 code（文件名）：品牌样册
            # 卡片标题可能回落章节标题，品牌词仅存于 code，仅索引标题快车道失效。
            title_schema = (db.connection.execute(
                "SELECT value FROM meta WHERE key='title_schema'").fetchone() or ("",))[0]
            title_count = db.connection.execute("SELECT COUNT(*) FROM rank_title_fts").fetchone()[0]
            rank_count = db.connection.execute("SELECT COUNT(*) FROM rank").fetchone()[0]
            if title_schema != "2" or title_count < rank_count:
                from retrieval.wiki_cards import tokenize
                db.connection.execute("DELETE FROM rank_title_fts")
                for code, title in db.connection.execute("SELECT code, title FROM rank").fetchall():
                    db.connection.execute("INSERT INTO rank_title_fts(code,tokens) VALUES(?,?)",
                                          (code, " ".join(tokenize(f"{title} {code}"))))
                db.connection.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('title_schema','2')")
            if sources is not None:
                live = set(sources.codes())
                current = {code for (code,) in db.connection.execute("SELECT code FROM rank WHERE live=1")}
                for code in current - live:
                    db.connection.execute("UPDATE rank SET live=0 WHERE code=?", (code,))
                for code in live - current:
                    db.connection.execute("UPDATE rank SET live=1 WHERE code=?", (code,))
            db.connection.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('revision',?)", (manifest["revision"],))
            db.connection.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('synced_at',?)", (str(time.time()),))
            db.connection.commit()
        _RANK_SYNC_STATE.setdefault(self.namespace, {})["last"] = time.monotonic()
        return {"delta": len(delta), "removed": len(removed)}

    def ensure_rank_sync(self, sources):
        """热路径非阻塞触发：TTL 到期且无在飞同步时后台线程增量同步，问答立即用本地数据。
        同副本 publish 即时续写；跨副本新鲜度≤TTL（路由是软引导 codes=None，
        原链路检索期仍校验新鲜性）。失败也退避，避免每问答重试风暴。"""
        state = _RANK_SYNC_STATE.setdefault(self.namespace, {})
        if state.get("running"):
            return
        last = state.get("last")
        if last is not None and time.monotonic() - last < _RANK_SYNC_INTERVAL:
            return
        state["running"] = True

        def run():
            try:
                self.sync_rank(sources)
            except Exception as exc:
                logger.warning("wiki rank 后台同步失败（本地缓存仍可用）: %s", exc)
                state["last"] = time.monotonic()
            finally:
                state["running"] = False
        threading.Thread(target=run, daemon=True, name=f"wiki-rank-sync-{self.namespace}").start()

    def rank_stats(self):
        db = self._rank_db()
        with db.lock:
            docs = db.connection.execute("SELECT COUNT(*) FROM rank").fetchone()[0]
            live = db.connection.execute("SELECT COUNT(*) FROM rank WHERE live=1").fetchone()[0]
            meta = dict(db.connection.execute("SELECT key,value FROM meta"))
        return {"documents": docs, "live": live, "revision": meta.get("revision", "0"),
                "synced_at": meta.get("synced_at", ""),
                "db_bytes": self.rank_path.stat().st_size if self.rank_path.exists() else 0}

    @staticmethod
    def _slim_payload(card):
        """排序/评分摘要：保留全部标注（card_text BM25 需标注文本）与「仅 scope/material
        标注引用的证据」（id/kind/ref/title，丢弃 quote）。card_materials 只读 scope/material
        标注引用且标题匹配范围|材料|原料|分类的证据，attribute 标注引用的数百条表格证据
        无需传输。全量证据＋完整标注使摘要达 13.8MB（616 卡）超 6s 超时；仅留 scope/material
        证据（约 0.35MB）后摘要约 5.7MB。证据按 id 排序保证与回填 SQL 一致（幂等 CAS）。"""
        referenced = {ref for annotation in list(card.automatic) + list(card.overrides)
                      if annotation.kind in ("scope", "material") for ref in annotation.evidence_ids}
        return {"code": card.code, "title": card.title, "source_file": card.source_file,
                "source_hash": card.source_hash,
                "evidence": [{"id": p.id, "kind": p.kind, "ref": p.ref, "title": p.title,
                              "quote": "", "source_hash": ""}
                             for p in sorted(card.evidence, key=lambda item: item.id)
                             if p.id in referenced],
                "automatic": [a.model_dump() for a in card.automatic],
                "overrides": [a.model_dump() for a in card.overrides],
                "review_required": card.review_required,
                "quality_warnings": card.quality_warnings}

    def backfill_ranking(self):
        """一次性回填/迁移存量卡片的排序摘要。PG：服务端单语句 INSERT...SELECT 从 card 行
        直接计算 slim 小行（键为 card 键 :card:→:slim: 替换，证据仅留标注引用子集），
        ON CONFLICT 覆盖迁移——单语句完成，无逐键数百次公网往返（逐键 CAS 迁移曾超 300s）。
        维护操作非问答路径，语句超时放宽到 90s。返回 upsert 行数。"""
        from sqlalchemy import text
        manifest = self.manifest()
        if getattr(self.storage, "session_factory", None) is None:
            count = 0
            for code, revision in manifest["documents"].items():
                key = self.slim_key(code, revision)
                payload = self._slim_payload(self.card(code, revision))
                current = self.storage.get(key)
                if current == payload:
                    continue
                if self.storage.compare_swap(key, current, payload):
                    count += 1
            self.sync_rank()  # 同步重建本地 rank 库
            return count
        keys = [self.key("card", [code, revision]) for code, revision in manifest["documents"].items()]
        if not keys:
            return 0
        try:
            count = self._backfill_slim_keys(keys)
            # 回填后同步重建本地 rank 库（逐文档 mget slim 投影，一次性维护开销）
            self.sync_rank()
            return count
        except WikiError:
            raise
        except Exception as exc:
            raise WikiError("wiki_storage_unavailable") from exc

    def _backfill_slim_keys(self, keys):
        """按 card 键列表服务端单语句补齐 slim 摘要行（仅 PG，ON CONFLICT 幂等覆盖）。
        不触发本地同步（由调用方决定），供 backfill_ranking 与 sync_rank 自愈复用；
        分片 2000 键/语句，避免十万量级单语句 ANY 数组过大。返回 upsert 行数。"""
        from sqlalchemy import text
        keys = list(keys)
        if not keys:
            return 0
        total = 0
        for start in range(0, len(keys), 2000):
            batch = keys[start:start + 2000]
            with self.storage.session_factory() as session:
                if session.bind.dialect.name != "postgresql":
                    raise WikiError("wiki_backfill_requires_postgresql")
                session.execute(text("SET LOCAL statement_timeout = '90s'"))
                table = session.bind.dialect.identifier_preparer.format_table(self.storage.row_type.__table__)
                # slim 键与 card 键共用同一 digest 后缀：replace(':card:', ':slim:') 即得，无需 SQL 重算哈希。
                # 证据仅取标注引用子集（quote/source_hash 置空）并按 id 排序，与 _slim_payload 一致。
                result = session.execute(text(
                    f"INSERT INTO {table} (key, value, updated_at) "
                    f"SELECT replace(k.key, ':card:', ':slim:'), ("
                    f"json_build_object('code', j.doc ->> 'code', 'title', j.doc ->> 'title', "
                    f"'source_file', j.doc ->> 'source_file', 'source_hash', j.doc ->> 'source_hash', "
                    f"'review_required', (j.doc ->> 'review_required')::boolean, "
                    f"'quality_warnings', j.doc -> 'quality_warnings', "
                    f"'automatic', j.doc -> 'automatic', 'overrides', j.doc -> 'overrides', "
                    f"'evidence', COALESCE((SELECT json_agg(json_build_object('id', e ->> 'id', 'kind', e ->> 'kind', "
                    f"'ref', e ->> 'ref', 'title', e ->> 'title', 'quote', '', 'source_hash', '') ORDER BY e ->> 'id') "
                    f"FROM json_array_elements(j.doc -> 'evidence') AS e "
                    f"WHERE e ->> 'id' IN (SELECT json_array_elements_text(a -> 'evidence_ids') "
                    f"FROM json_array_elements(j.doc -> 'automatic') AS a WHERE a ->> 'kind' IN ('scope', 'material') "
                    f"UNION SELECT json_array_elements_text(o -> 'evidence_ids') "
                    f"FROM json_array_elements(j.doc -> 'overrides') AS o WHERE o ->> 'kind' IN ('scope', 'material'))), '[]'::json))::text), now() "
                    f"FROM {table} k, LATERAL (SELECT k.value::json AS doc) j "
                    f"WHERE k.key = ANY(:keys) "
                    f"ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at"), {"keys": batch})
                session.commit()
                total += result.rowcount
        return total

    def publish(self, card, expected_revision, sources, guards=()):
        sources.validate({card.code: card.source_hash})
        payload = card.model_dump(exclude={"revision"})
        card = card.model_copy(update={"revision": digest(payload)})
        card_key = self.key("card", [card.code, card.revision])
        stored = self.storage.get(card_key)
        if stored is None and not create_if_absent(self.storage, card_key, card.model_dump()):
            if self.storage.get(card_key) != card.model_dump():
                raise WikiError("wiki_revision_conflict", 409)
        manifest_key = self.key("manifest")
        for attempt in range(4):
            original = self.storage.get(manifest_key)
            previous = original or {"revision": "0", "documents": {}}
            if previous["documents"].get(card.code) != expected_revision:
                raise WikiError("wiki_revision_conflict", 409)
            documents = dict(previous["documents"], **{card.code: card.revision})
            updated = {"revision": digest(documents), "documents": documents}
            sources.validate({card.code: card.source_hash})
            source_guards = sources.source_guards({card.code: card.source_hash})
            if self.storage.compare_swaps([(manifest_key, original, updated)], list(guards) + source_guards):
                # 发布即预存排序摘要：新卡片无需回填即可参与路由排序（幂等，
                # 同 revision 重复发布不重写）。slim 行丢弃 quote 原文，排序扫描仅数 MB。
                create_if_absent(self.storage, self.slim_key(card.code, card.revision),
                                 self._slim_payload(card))
                # 发布即续写/改写本地 rank 行（单行 upsert O(1)，十万量级不重写全库）：
                # 新文件无需回填即可参与路由，本副本下次问答零 PG 数据读。
                # 尽力而为：失败不影响发布（后台 TTL 同步兜底）。
                try:
                    db = self._rank_db()
                    try:
                        category = sources.category_map().get(card.code)
                    except Exception:
                        category = None
                    with db.lock:
                        self._rank_upsert(db, self._rank_payload(card, category))
                        db.connection.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('revision',?)",
                                              (updated["revision"],))
                        db.connection.commit()
                except Exception as exc:
                    logger.warning("wiki rank 本地库续写失败（发布不受影响）: %s", exc)
                return card
        raise WikiError("wiki_revision_conflict", 409)

    def settings(self):
        current = self.storage.get(self.key("settings"))
        if current is None:
            legacy = self.storage.get(f"{self.legacy_prefix}settings:{digest('')[:24]}")
            if legacy is not None:
                self.storage.compare_swap(self.key("settings"), None, legacy)
                current = self.storage.get(self.key("settings"))
        return current or {"enabled": False, "revision": "0"}

    def configure(self, enabled, expected_revision, editor):
        self.settings()
        key = self.key("settings")
        current = self.storage.get(key)
        if (current or {"revision": "0"})["revision"] != expected_revision:
            raise WikiError("wiki_settings_conflict", 409)
        value = {"enabled": enabled, "editor": editor,
                 "revision": digest([enabled, expected_revision, editor])}
        if not self.storage.compare_swap(key, current, value):
            raise WikiError("wiki_settings_conflict", 409)
        return value

    def vector_record(self, card, model):
        return self.storage.get(self.key("vector", [card.code, card.revision, model]))

    def with_vectors(self, cards, model):
        # 批量主键读向量（分片 IN）：逐卡 vector_record get 数百次公网往返
        # 会拖死问答链路（616 卡实测 177s）；mget 一次取回全部向量键，仅数次往返。
        keyed = [(card, self.key("vector", [card.code, card.revision, model])) for card in cards]
        records = self.storage.mget([key for _, key in keyed]) if keyed else {}
        output = []
        for card, key in keyed:
            record = records.get(key)
            vector = record.get("vector", []) if record else []
            if record and (record.get("model") != model or record.get("dimension") != len(vector)):
                vector = []
            output.append(card.model_copy(update={"vector": vector, "embed_model": model if vector else ""}))
        return output

    def store_vector(self, card, model, vector, guards=()):
        key = self.key("vector", [card.code, card.revision, model])
        previous = self.storage.get(key)
        value = {"revision": card.revision, "model": model, "dimension": len(vector), "vector": vector}
        if not self.storage.compare_swaps([(key, previous, value)], guards):
            raise WikiError("wiki_vector_publish_conflict", 409)

    def prepare_transfer(self, code, new_code, target, sources):
        target_manifest = self.storage.get(target.key("manifest"))
        if (target_manifest or {}).get("documents", {}).get(new_code):
            raise WikiError("wiki_identity_target_conflict", 409)
        source_manifest = self.storage.get(self.key("manifest"))
        previous = self.card(code)
        raw = None
        try:
            raw = sources.document(code)
        except WikiError as exc:
            if exc.reason not in ("wiki_source_not_shared", "document_not_found", "document_deleted_or_disabled"):
                raise

        def rename(value):
            if isinstance(value, dict):
                return {(new_code if key == code else key): rename(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rename(item) for item in value]
            return new_code if value == code else value

        # 历史版本：先轻量字段扫描找键，再 mget 全值（避免 card: 全值扫描超时）
        version_keys = [key for key, fields in self.storage.scan_fields(self.prefix + "card:", ("code",)).items()
                        if fields.get("code") == code]
        value = {"code": new_code, "origin_kb_id": self.scope.id, "origin_code": code,
                 "origin_registry": f"standards_registry{self.scope.suffix}",
                 "source_hash": source_digest(rename(raw)) if raw else None,
                 "card": previous.model_dump() if previous else None,
                 "versions": list(self.storage.mget(version_keys).values())}
        key = target.key("lineage", new_code)
        current = self.storage.get(key)
        if current is not None and current != value:
            raise WikiError("wiki_identity_target_conflict", 409)
        guards = [(self.key("manifest"), source_manifest), (target.key("manifest"), target_manifest)]
        if not self.storage.compare_swaps([(key, current, value)], guards):
            raise WikiError("wiki_identity_target_conflict", 409)
        return value

    def identity_source(self, code, raw):
        value = self.storage.get(self.key("lineage", code))
        if value is None:
            return None
        if value.get("source_hash") != source_digest(raw):
            raise WikiError("wiki_identity_source_conflict", 409)
        registry = self.storage.get(value["origin_registry"]) or {}
        if value["origin_code"] in {entry.get("standard_code") for entry in registry.get("entries", [])}:
            raise WikiError("wiki_identity_transfer_pending", 409)
        return value

    def inherited_card(self, code, raw):
        lineage = self.identity_source(code, raw)
        return WikiCard.model_validate(lineage["card"]) if lineage and lineage.get("card") else None

    def migrate_legacy(self, sources):
        conflicts, imported, archived_jobs = [], 0, 0
        candidates = {}
        fields = {"vector", "embed_model", "revision", "editor", "model", "build_job_id"}
        for environment in ("uat", "pro", "UAT", "PRO"):
            for profile in ("uat", "pro"):
                prefix = f"wiki:{digest([environment, profile, self.scope.id, self.scope.suffix])[:20]}:"
                manifest = self.storage.get(f"{prefix}manifest:{digest('')[:24]}") or {}
                for old_key, value in self.storage.scan(prefix + "job:").items():
                    key = self.key("legacyjob", old_key)
                    if self.storage.compare_swap(key, None, {"legacy_key": old_key, "job": value}):
                        archived_jobs += 1
                versions = self.storage.scan(prefix + "card:")
                for value in versions.values():
                    card = WikiCard.model_validate(value)
                    key = self.key("card", [card.code, card.revision])
                    current = self.storage.get(key)
                    if current is None:
                        self.storage.compare_swap(key, None, value)
                for code, revision in manifest.get("documents", {}).items():
                    value = self.storage.get(self.key("card", [code, revision]))
                    if value is None:
                        conflicts.append(code)
                        continue
                    card = WikiCard.model_validate(value)
                    previous = candidates.get(code) or self.card(code)
                    if previous and previous.model_dump(exclude=fields) != card.model_dump(exclude=fields):
                        conflicts.append(code)
                    else:
                        candidates[code] = card
        for code, card in candidates.items():
            if code in conflicts or self.card(code):
                continue
            try:
                self.publish(card.model_copy(update={"vector": [], "embed_model": ""}), None, sources)
                imported += 1
            except WikiError:
                conflicts.append(code)
        return {"imported": imported, "archived_jobs": archived_jobs, "conflicts": sorted(set(conflicts))}


def prewarm_rank_files():
    """启动预热：逐库校验本地 rank 库与 PG manifest 的逐文档 revision，增量补齐。
    后台线程调用，失败仅告警不阻塞启动（首查仍会懒校验）。返回成功预热的库数。"""
    from app.kb_registry import list_kbs
    from retrieval.wiki_contracts import resolve_scope
    from retrieval.wiki_gateway import GatewayConfig
    settings = GatewayConfig.capture()
    warmed = 0
    for entry in list_kbs():
        try:
            scope = resolve_scope(entry["id"])
            repository = WikiRepository(scope, settings.environment, settings.profile)
            repository.sync_rank(SourceRepository(scope, repository.storage))
            warmed += 1
        except Exception as exc:
            logger.warning("wiki rank 库预热失败 kb=%s: %s", entry.get("id"), exc)
    return warmed
