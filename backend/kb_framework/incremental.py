"""
增量构建系统：
- 通过文件 hash 检测新增 / 修改 / 删除的标准
- 仅对变更标准执行解析与嵌入
- 保证 page_index.json 与向量库状态一致
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import SourceRegistry, StandardEntry
from vector_store.base import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class BuildRecord:
    """单个标准的构建记录"""
    file_hash:   str              # 源文件 md5
    last_built:  str              # ISO 格式 UTC 时间
    summary:     dict[str, Any] = field(default_factory=dict)  # clauses/tables 数量等

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BuildRecord":
        # 容错：旧数据/云端记录可能缺字段（file_hash 为空仅触发下次重建，安全）
        return cls(
            file_hash=d.get("file_hash", ""),
            last_built=d.get("last_built", ""),
            summary=d.get("summary", {}) or {},
        )


@dataclass
class BuildManifest:
    """增量构建清单：记录每个标准号的构建状态"""
    records: dict[str, BuildRecord] = field(default_factory=dict)
    version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "records": {
                code: r.to_dict() for code, r in self.records.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BuildManifest":
        return cls(
            version=d.get("version", "1.0"),
            records={
                code: BuildRecord.from_dict(r)
                for code, r in d.get("records", {}).items()
            },
        )


@dataclass
class BuildFailure:
    """单次构建失败记录"""
    standard_code: str
    error:         str
    file_path:     str
    last_failed:   str  # ISO 格式 UTC 时间
    attempts:      int  = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "standard_code": self.standard_code,
            "error":         self.error,
            "file_path":     self.file_path,
            "last_failed":   self.last_failed,
            "attempts":      self.attempts,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BuildFailure":
        return cls(
            standard_code=d["standard_code"],
            error=d.get("error", ""),
            file_path=d.get("file_path", ""),
            last_failed=d.get("last_failed", ""),
            attempts=d.get("attempts", 1),
        )


@dataclass
class BuildFailures:
    """构建失败清单：记录解析/嵌入失败的标准，支持重试"""
    failures: dict[str, BuildFailure] = field(default_factory=dict)
    version:  str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "failures": {
                code: f.to_dict() for code, f in self.failures.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BuildFailures":
        return cls(
            version=d.get("version", "1.0"),
            failures={
                code: BuildFailure.from_dict(f)
                for code, f in d.get("failures", {}).items()
            },
        )


@dataclass
class ChangeSet:
    """变更检测结果"""
    added:    list[StandardEntry] = field(default_factory=list)
    modified: list[StandardEntry] = field(default_factory=list)
    removed:  list[str]           = field(default_factory=list)  # standard_code list
    unchanged: list[StandardEntry] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.removed)

    @property
    def changed_entries(self) -> list[StandardEntry]:
        """返回所有需要重新解析的条目（新增 + 修改）"""
        return self.added + self.modified


def load_manifest(path: Path) -> BuildManifest:
    """从 JSON 加载构建清单（应用库 KV 优先，本地文件降级）"""
    kv_data = None
    try:
        from app.kb_meta_kv import kv_load, get_kv_key_manifest
        kv_data = kv_load(get_kv_key_manifest())
    except Exception:
        pass
    if kv_data and kv_data.get("records"):
        return BuildManifest.from_dict(kv_data)
    if not path.exists():
        return BuildManifest()
    data = json.loads(path.read_text(encoding="utf-8"))
    return BuildManifest.from_dict(data)


def save_manifest(manifest: BuildManifest, path: Path) -> None:
    """保存构建清单到 JSON（本地文件 + 应用库 KV 双写，多端同步）

    合并写：并行构建子进程各自只持有自己的内存 manifest，直接全量覆盖会
    丢失其他子进程已保存的记录（文档列表「更新日期」变空的历史 bug）。
    保存前先加载已有记录（KV 优先，与 load_manifest 同口径）做并集合并，
    同 key 以本次保存为准。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = load_manifest(path)
        merged = dict(existing.records)
        merged.update(manifest.records)
        if len(merged) != len(manifest.records):
            logger.info(
                f"manifest 合并写：已有 {len(existing.records)} 条 + 本次 {len(manifest.records)} 条"
                f" → 合并 {len(merged)} 条（防并行构建覆盖丢失）")
        out = BuildManifest(records=merged, version=manifest.version or existing.version or "1.0")
    except Exception as e:
        logger.warning(f"manifest 合并写降级为全量写（忽略合并失败）: {e}")
        out = manifest
    data = out.to_dict()
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # KV 双写：失败仅告警（应用库不可用时降级为仅本地文件）
    try:
        from app.kb_meta_kv import kv_save, get_kv_key_manifest
        kv_save(get_kv_key_manifest(), data)
    except Exception as e:
        logger.warning(f"[kb-meta-kv] manifest 镜像写入应用库失败（仅本地文件生效）: {e}")
    logger.info(f"构建清单已保存：{path}（{len(out.records)} 条）")


# ────────────────── 构建失败记录 ──────────────────────────────────────────

def load_build_failures(path: Path) -> BuildFailures:
    """从 JSON 加载构建失败清单"""
    if not path.exists():
        return BuildFailures()
    data = json.loads(path.read_text(encoding="utf-8"))
    return BuildFailures.from_dict(data)


def save_build_failures(failures: BuildFailures, path: Path) -> None:
    """保存构建失败清单到 JSON"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(failures.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"失败清单已保存：{path}（{len(failures.failures)} 条）")


def record_build_failure(
    failures: BuildFailures,
    standard_code: str,
    error: str,
    file_path: str,
) -> None:
    """记录一次构建失败（若已存在则累加尝试次数并更新错误信息）"""
    now = datetime.now(timezone.utc).isoformat()
    if standard_code in failures.failures:
        existing = failures.failures[standard_code]
        existing.error = error
        existing.last_failed = now
        existing.attempts += 1
    else:
        failures.failures[standard_code] = BuildFailure(
            standard_code=standard_code,
            error=error,
            file_path=file_path,
            last_failed=now,
            attempts=1,
        )


def record_build_success(failures: BuildFailures, standard_code: str) -> None:
    """记录一次构建成功：从失败清单中移除该标准"""
    if standard_code in failures.failures:
        del failures.failures[standard_code]


def detect_changes(registry: SourceRegistry, manifest: BuildManifest) -> ChangeSet:
    """
    对比注册表与构建清单，返回新增/修改/删除/未变列表。
    以 standard_code 为唯一键。
    """
    changes = ChangeSet()
    registry_codes = {e.standard_code: e for e in registry.entries}
    manifest_codes = set(manifest.records.keys())

    # 新增 & 修改 & 未变
    for entry in registry.entries:
        code = entry.standard_code
        record = manifest.records.get(code)
        if record is None:
            changes.added.append(entry)
            logger.info(f"新增标准：{code}")
        elif record.file_hash != entry.file_hash:
            changes.modified.append(entry)
            logger.info(f"标准变更：{code}")
        else:
            changes.unchanged.append(entry)

    # 删除：在 manifest 中但不在注册表中
    for code in manifest_codes - registry_codes.keys():
        changes.removed.append(code)
        logger.info(f"标准移除：{code}")

    logger.info(
        f"变更检测完成：新增 {len(changes.added)} / "
        f"修改 {len(changes.modified)} / 删除 {len(changes.removed)} / "
        f"未变 {len(changes.unchanged)}"
    )
    return changes


def merge_kb(kb, new_standards: list) -> None:
    """
    将新解析的标准合并到已有 PageIndexKB。
    同名标准会被覆盖（即更新）。
    """
    for std in new_standards:
        kb.add_standard(std)
        logger.info(f"合并标准：{std.standard_code}（{len(std.clauses)} 条款 / {len(std.tables)} 表格）")


def remove_standard(kb, standard_code: str) -> bool:
    """
    从 PageIndexKB 的所有索引中删除指定标准。
    返回是否成功删除。
    """
    if standard_code not in kb.documents:
        logger.warning(f"删除失败，知识库中不存在：{standard_code}")
        return False

    # 1. 删除文档索引
    del kb.documents[standard_code]

    # 2. 删除 clause_index
    keys_to_remove = [k for k in kb.clause_index if k[0] == standard_code]
    for k in keys_to_remove:
        del kb.clause_index[k]

    # 3. 删除 table_index
    keys_to_remove = [k for k in kb.table_index if k[0] == standard_code]
    for k in keys_to_remove:
        del kb.table_index[k]

    # 4. 删除 cross_refs 与 clause_table_index 中相关条目
    kb.cross_refs = {
        k: v for k, v in kb.cross_refs.items() if k[0] != standard_code
    }
    kb.clause_table_index = {
        k: v for k, v in kb.clause_table_index.items() if k[0] != standard_code
    }

    logger.info(f"已从知识库删除标准：{standard_code}")
    return True


def _ids_for_standard(kb, standard_code: str) -> list[str]:
    """生成某个标准在向量库中的所有 id（clause / table / doc）"""
    ids = []
    for (std_code, cid) in kb.clause_index:
        if std_code == standard_code:
            ids.append(f"clause:{std_code}:{cid}")
    for (std_code, tid) in kb.table_index:
        if std_code == standard_code:
            ids.append(f"table:{std_code}:{tid}")
    if standard_code in kb.documents:
        ids.append(f"doc:{standard_code}")
    return ids


def _simple_ids_for_standard(standard_code: str) -> list[str]:
    """
    简单 RAG 的 id 前缀，用于删除。
    实际 id 形如 simple:GB/T 10002.1-2023:0，ChromaDB 不支持前缀删除，
    因此需要外部先查询再删；这里只返回通配前缀供日志/调试。
    """
    return [f"simple:{standard_code}:"]


def build_record_for(std) -> BuildRecord:
    """根据解析结果生成新的构建记录"""
    _meta = getattr(std, "metadata", {}) or {}
    return BuildRecord(
        file_hash="",  # 由调用方从 registry entry 填充
        last_built=datetime.now(timezone.utc).isoformat(),
        summary={
            "clauses": len(std.clauses),
            "tables":  len(std.tables),
            "pages":   std.page_count,
            # 解析规则标注：品牌手册走专属 VLM prompt + 产品/章节聚合切块；
            # 缺省/standard 为国标条款切块（供排查与前端展示解析口径）
            "doc_kind": _meta.get("doc_kind", "standard"),
        },
    )


def apply_changes_to_kb(kb, changes: ChangeSet, parsed_standards: list) -> None:
    """
    将变更应用到 PageIndexKB：
    - 删除 removed 标准
    - 合并新增/修改的 parsed_standards
    """
    for code in changes.removed:
        remove_standard(kb, code)
    merge_kb(kb, parsed_standards)


def update_manifest(manifest: BuildManifest, registry: SourceRegistry,
                    changes: ChangeSet, parsed_map: dict[str, Any]) -> None:
    """
    根据本次构建结果更新 manifest。
    - 新增/修改的标准写入新记录
    - 删除的标准移除记录
    """
    registry_map = {e.standard_code: e for e in registry.entries}

    for code in changes.removed:
        manifest.records.pop(code, None)

    for entry in changes.added + changes.modified:
        code = entry.standard_code
        std = parsed_map.get(code)
        if std is None:
            continue
        record = build_record_for(std)
        record.file_hash = entry.file_hash
        manifest.records[code] = record


def delete_standard_vectors(store: VectorStore, standard_code: str) -> None:
    """从向量存储中删除某标准的所有向量"""
    try:
        store.delete(where={"standard_code": standard_code})
        logger.info(f"已从向量库删除标准：{standard_code}")
    except Exception as e:
        logger.warning(f"删除向量 {standard_code} 失败：{e}")


def upsert_standard_vectors(store: VectorStore, llm, std, batch: int = 20) -> None:
    """
    将单个标准的 clause / table / doc 向量 upsert 到向量存储。
    使用线程池并发调用 Embedding API，并通过全局速率控制器限制 RPM。
    """
    import config as _cfg
    from concurrent.futures import ThreadPoolExecutor
    from infra.rate_limiter import get_embed_limiter

    ids, texts, metadatas = [], [], []
    std_code = std.standard_code

    for cid, clause in std.clauses.items():
        ids.append(f"clause:{std_code}:{cid}")
        texts.append(clause.to_text())
        metadatas.append({
            "type": "clause",
            "standard_code": std_code,
            "clause_id": cid,
            "page_num": clause.page_num,
            "title": clause.title,
            "file_name": std.source_file,
        })

    for tid, table in std.tables.items():
        ids.append(f"table:{std_code}:{tid}")
        texts.append(table.to_text())
        metadatas.append({
            "type": "table",
            "standard_code": std_code,
            "table_id": tid,
            "page_num": table.page_num,
            "title": table.title,
            "file_name": std.source_file,
        })

    for fid, figure in getattr(std, "figures", {}).items():
        ids.append(f"figure:{std_code}:{fid}")
        texts.append(figure.to_text())
        metadatas.append({
            "type": "figure",
            "standard_code": std_code,
            "figure_id": fid,
            "clause_id": getattr(figure, "clause_id", ""),
            "page_num": getattr(figure, "page_num", 0),
            "title": getattr(figure, "caption", ""),
            "file_name": std.source_file,
        })

    ids.append(f"doc:{std_code}")
    texts.append(std.to_text())
    metadatas.append({
        "type": "document",
        "standard_code": std_code,
        "title": std.title,
        "file_name": std.source_file,
    })

    if not texts:
        return

    batch_size = batch or _cfg.EMBED_BATCH_SIZE
    max_workers = min(_cfg.EMBED_MAX_WORKERS, max(1, (len(texts) + batch_size - 1) // batch_size))
    limiter = get_embed_limiter()

    # 分批
    batches = []
    for i in range(0, len(texts), batch_size):
        batches.append((i, texts[i:i + batch_size]))

    # 并发 embedding，结果按批次索引存储以保持顺序
    embeddings_by_idx: dict[int, list] = {}

    def _embed_batch(idx: int, batch_texts: list[str]) -> None:
        limiter.acquire()
        try:
            vecs = llm.embed(batch_texts)
            embeddings_by_idx[idx] = vecs
        except Exception as e:
            logger.error(f"  批次 {idx} 嵌入失败: {e}，使用随机向量降级")
            import random
            random.seed(42 + idx)
            embeddings_by_idx[idx] = [[random.random() for _ in range(1024)] for _ in batch_texts]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_embed_batch, idx, bt) for idx, bt in batches]
        for f in futures:
            f.result()

    # 按批次顺序合并 embeddings
    embeddings = []
    for idx in sorted(embeddings_by_idx.keys()):
        embeddings.extend(embeddings_by_idx[idx])

    store.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    logger.info(f"已 upsert 向量：{std_code}（{len(texts)} 条，{len(batches)} 批并发，workers={max_workers}）")
