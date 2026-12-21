# -*- coding: utf-8 -*-
"""
KB 元数据 KV 读写（应用库镜像）—— 轻量模块
═══════════════════════════════════════════════════════════════════
standards_registry / doc_meta / build_manifest / oss_import_manifest
四份元数据 JSON 以 KV 形式镜像到应用库（PolarDB 优先，SQLite 降级），
实现多端（本地开发 / K8s 多副本）文档列表与构建状态同步。

独立成轻量模块的原因：kb_framework 的 save_registry / save_manifest
（构建脚本 build_kb.py 调用）也需要双写 KV，不能依赖 FastAPI 路由层
（app.routers.knowledge_base），否则形成循环导入。

读 = kv_load；写 = kv_save；库不可用时读返回 None / 写返回 False，
调用方自行降级本地文件，不影响主流程。
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

logger = logging.getLogger(__name__)

# KV 键名（与 app.routers.knowledge_base 中的常量保持一致）
KV_KEY_REGISTRY = "standards_registry"
KV_KEY_DOC_META = "doc_meta"
KV_KEY_MANIFEST = "build_manifest"
KV_KEY_OSS_MANIFEST = "oss_import_manifest"

# 删除墓碑（跨库污染/多副本删除复活防护）：每库一份 {code: 删除时间ISO}。
# 删除条目时写墓碑；registry 加载/并集合并时丢弃「墓碑 ts 晚于条目 updated_at」
# 的 code，杜绝陈旧一侧（其他副本文件/KV 旧值）把已删条目并回复活。
KV_KEY_TOMBSTONES = "registry_tombstones"

# page_index 文档分片前缀：每份标准一个 KV 片段（page_index_doc:{standard_code}），
# 值为 {"built_at": ISO时间, "doc": 该标准的 PageIndex 序列化 dict}。
# per-doc 粒度保证多端互不覆盖：本地重建只刷新本地文档的片段，
# 云端构建的文档片段（本地无源文件）不受影响。
KV_KEY_PAGE_INDEX_DOC_PREFIX = "page_index_doc:"

# 知识图谱分片键（读写逻辑在 graph_rag/graph_kv.py）：
#   graph_rag_meta      → {"version": ISO时间, "shards": 分片数, "bytes": 字节数}
#   graph_rag_data:{i}  → 图谱 JSON 文本第 i 片（256KB/片）
# 构建端保存后双写；部署端/多副本在本地文件缺失或版本落后时自动恢复。
KV_KEY_GRAPH_META = "graph_rag_meta"
KV_KEY_GRAPH_DATA_PREFIX = "graph_rag_data:"


# ── 版本化 KV key 取值（按 embedding 版本隔离：v3 无后缀 / v4 带 _v4）──────
# 构建产物与构建状态的云端 KV 须随 embedding 版本隔离，避免 v3/v4 互相覆盖。
# 后缀取自 config.get_embed_version_suffix()，与向量表/文件命名同源。
# 通用读写函数（kv_load/kv_save/kv_load_prefix/...）接收 key 参数无需改动；
# 调用方一律通过下列函数取「当前版本」的 key，禁止直接用上面的基名常量。
def _sfx() -> str:
    from config import get_embed_version_suffix
    return get_embed_version_suffix()


def get_kv_key_registry() -> str:
    return f"{KV_KEY_REGISTRY}{_sfx()}"


def get_kv_key_doc_meta() -> str:
    return f"{KV_KEY_DOC_META}{_sfx()}"


def get_kv_key_manifest() -> str:
    return f"{KV_KEY_MANIFEST}{_sfx()}"


def get_kv_key_oss_manifest() -> str:
    return f"{KV_KEY_OSS_MANIFEST}{_sfx()}"


def get_kv_key_tombstones(suffix: str | None = None) -> str:
    """删除墓碑 KV key：registry_tombstones{sfx}。

    suffix 显式传入时用于「按请求指定知识库」的作用域删除（不依赖全局活跃库）。
    """
    sfx = _sfx() if suffix is None else suffix
    return f"{KV_KEY_TOMBSTONES}{sfx}"


def get_kv_key_page_index_doc_prefix(suffix: str | None = None) -> str:
    """page_index 文档分片前缀：page_index_doc: / page_index_doc_v4:

    suffix 显式传入时用于「按请求指定知识库」的作用域读取（不依赖全局活跃库）。
    """
    sfx = _sfx() if suffix is None else suffix
    return f"{KV_KEY_PAGE_INDEX_DOC_PREFIX.rstrip(':')}{sfx}:"


def get_kv_key_graph_meta() -> str:
    return f"{KV_KEY_GRAPH_META}{_sfx()}"


def get_kv_key_graph_data_prefix() -> str:
    """图谱分片前缀：graph_rag_data: / graph_rag_data_v4:"""
    return f"{KV_KEY_GRAPH_DATA_PREFIX.rstrip(':')}{_sfx()}:"


def kv_load(key: str):
    """从应用库读取 KB 元数据 JSON；库不可用或未初始化时返回 None（降级文件）"""
    _, value = kv_load_ex(key)
    return value


# ── 原始 JSON 文本 TTL 缓存（列表/计数高频读提速）───────────────────────
# 每次列表/计数请求都要读 registry/doc_meta/manifest/墓碑等多份大 JSON，
# 逐次 PG 往返 + 传输是列表加载慢的主因。缓存原始文本（非解析后对象）：
# 命中时调用方自行 json.loads 得到全新对象，杜绝跨请求共享引用被原地
# 修改污染缓存；写路径（kv_save_many/kv_delete）成功后立即失效，本进程
# 写后读强一致；跨副本写靠短 TTL（秒级）最终一致。DB 异常不缓存，下次重试。
_KV_RAW_CACHE_TTL = 3.0  # seconds
_kv_raw_cache: dict[str, tuple[float, str | None]] = {}
_kv_invalidate_hooks: list[Callable[[str], None]] = []


def register_kv_invalidate_hook(fn: Callable[[str], None]) -> None:
    """注册写失效回调（如路由层合并结果缓存），kv 写入/删除后同步失效。"""
    _kv_invalidate_hooks.append(fn)


def kv_cache_invalidate(key: str) -> None:
    _kv_raw_cache.pop(key, None)
    for fn in _kv_invalidate_hooks:
        try:
            fn(key)
        except Exception:
            logger.debug(f"[kb-meta-kv] 失效回调异常（忽略）key={key}", exc_info=True)


def kv_load_raw_cached(key: str, ttl: float = _KV_RAW_CACHE_TTL) -> str | None:
    """TTL 缓存读取 KV 原始 JSON 文本；key 不存在返回 None（短缓存防穿透），
    DB 异常也返回 None 但不缓存（降级文件，下次请求重试）。"""
    now = time.monotonic()
    hit = _kv_raw_cache.get(key)
    if hit is not None and now - hit[0] < ttl:
        return hit[1]
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        db = SessionLocal()
        try:
            row = db.get(KbMetaKV, key)
            raw = row.value if row is not None else None
        finally:
            db.close()
    except Exception as e:
        logger.debug(f"[kb-meta-kv] 读取 {key} 失败（降级本地文件）: {e}")
        return None
    _kv_raw_cache[key] = (now, raw)
    return raw


def kv_load_ex(key: str) -> tuple[str, object | None]:
    """带状态读取：区分「key 不存在」与「DB 读取异常」，返回 (status, value)。

    status:
    - "ok"      查询成功且 key 存在（value 为反序列化后的值）
    - "missing" 查询成功但 key 不存在（value=None）
    - "error"   DB 异常/反序列化失败（value=None）

    调用方据此决定是否允许首次初始化落库：仅 missing 可写种子；
    error（瞬时故障）绝不回写，避免把真实注册表覆盖为降级快照
    （kb_registry 历史 bug：DB 抖动 → 种子两库覆盖写回 KV → 用户建库丢失）。
    """
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        db = SessionLocal()
        try:
            row = db.get(KbMetaKV, key)
            if row is None:
                return "missing", None
            try:
                return "ok", json.loads(row.value)
            except Exception as e:
                logger.warning(f"[kb-meta-kv] {key} 值反序列化失败: {e}")
                return "error", None
        finally:
            db.close()
    except Exception as e:
        logger.debug(f"[kb-meta-kv] 读取 {key} 失败（降级本地文件）: {e}")
        return "error", None


def kv_save(key: str, data) -> bool:
    """将 KB 元数据 JSON 镜像到应用库；失败仅告警，不影响本地文件写入"""
    return kv_save_many({key: data})


def kv_save_many(items: dict[str, object], batch_size: int | None = None) -> bool:
    """批量 upsert 多个 KV 键；失败仅告警返回 False。

    batch_size=None（默认）：单事务提交，保持原有原子性语义；
    batch_size=N：每 N 个键提交一次并释放会话内已提交对象，适用于
    大分片镜像（如图谱分片），避免单事务过大导致长耗时、内存膨胀
    与连接超时。调用方须把「版本/元数据键」放在 items 末尾，
    部分失败时读取端仍按旧版本读取，不会看到半成品。
    """
    if not items:
        return True
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        db = SessionLocal()
        try:
            pairs = list(items.items())
            step = batch_size if batch_size and batch_size > 0 else len(pairs)
            for start in range(0, len(pairs), step):
                chunk = pairs[start:start + step]
                for key, data in chunk:
                    row = db.get(KbMetaKV, key)
                    payload = json.dumps(data, ensure_ascii=False)
                    if row:
                        row.value = payload
                    else:
                        db.add(KbMetaKV(key=key, value=payload))
                db.commit()
                for key, _ in chunk:
                    kv_cache_invalidate(key)
                if step < len(pairs):
                    db.expunge_all()  # 释放已提交对象，防 identity map 累积
            return True
        finally:
            db.close()
    except Exception as e:
        logger.warning(f"[kb-meta-kv] 批量写入 {len(items)} 个键失败（仅本地文件生效）: {e}")
        return False


def kv_load_prefix(prefix: str) -> dict[str, object]:
    """读取所有以 prefix 开头的 KV，返回 {去掉前缀的 key: value}；失败返回 {}（降级）"""
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        db = SessionLocal()
        try:
            rows = db.query(KbMetaKV).filter(
                KbMetaKV.key.like(f"{prefix}%")).all()
            out = {}
            for row in rows:
                try:
                    out[row.key[len(prefix):]] = json.loads(row.value)
                except Exception:
                    continue
            return out
        finally:
            db.close()
    except Exception as e:
        logger.debug(f"[kb-meta-kv] 前缀读取 {prefix} 失败（降级本地文件）: {e}")
        return {}


def kv_list_keys(prefix: str) -> set[str]:
    """只取 key（不拉取/解析 value）列出前缀下所有键，返回去掉前缀后的 code 集合。

    用于「云端精确」的文档 code 集合统计：page_index 分片的 code 内嵌在 key
    （page_index_doc{sfx}:{code}），仅需 SELECT key 即可得到全量 code，成本远低于
    kv_load_prefix（后者会拉取并 json.loads 每个分片的完整内容）。失败降级返回空集合。
    """
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        db = SessionLocal()
        try:
            rows = db.query(KbMetaKV.key).filter(
                KbMetaKV.key.like(f"{prefix}%")).all()
            return {(r[0][len(prefix):]) for r in rows if r and r[0]}
        finally:
            db.close()
    except Exception as e:
        logger.debug(f"[kb-meta-kv] 前缀键列举 {prefix} 失败（降级本地）: {e}")
        return set()


def kv_prefix_version(prefix: str) -> str | None:
    """返回前缀下所有行的 max(updated_at)（ISO 字符串），作为轻量版本号供轮询。
    无行或库不可用时返回 None（调用方视为无云端数据，降级本地文件）。"""
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        from sqlalchemy import func
        db = SessionLocal()
        try:
            latest = db.query(func.max(KbMetaKV.updated_at)).filter(
                KbMetaKV.key.like(f"{prefix}%")).scalar()
            return latest.isoformat() if latest is not None else None
        finally:
            db.close()
    except Exception as e:
        logger.debug(f"[kb-meta-kv] 版本号查询 {prefix} 失败: {e}")
        return None


def kv_delete(key: str) -> bool:
    """删除单个 KV 键（文档删除时同步清理云端分片）；失败仅告警"""
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        db = SessionLocal()
        try:
            row = db.get(KbMetaKV, key)
            if row:
                db.delete(row)
                db.commit()
            kv_cache_invalidate(key)
            return True
        finally:
            db.close()
    except Exception as e:
        logger.warning(f"[kb-meta-kv] 删除 {key} 失败（忽略）: {e}")
        return False


def kv_delete_many(keys: list[str], batch_size: int = 500) -> bool:
    """批量删除 KV 键（单事务 IN 删除，免逐键 SELECT+DELETE 网络往返）。

    用于图谱压缩分片升级后清理旧版残留分片等场景；失败仅告警返回 False。
    """
    if not keys:
        return True
    try:
        from app.database import SessionLocal
        from app.models import KbMetaKV
        db = SessionLocal()
        try:
            for start in range(0, len(keys), batch_size):
                chunk = keys[start:start + batch_size]
                db.query(KbMetaKV).filter(KbMetaKV.key.in_(chunk)).delete(
                    synchronize_session=False)
                db.commit()
                for k in chunk:
                    kv_cache_invalidate(k)
            return True
        finally:
            db.close()
    except Exception as e:
        logger.warning(f"[kb-meta-kv] 批量删除 {len(keys)} 个键失败（忽略）: {e}")
        return False
