# -*- coding: utf-8 -*-
"""
知识图谱云端 KV 同步 —— 分片镜像模块
═══════════════════════════════════════════════════════════════════
图谱 JSON（knowledge_graph.json，数百 KB）长期只存构建机本地盘：
data/ 目录被 .gitignore 排除、不入镜像，部署后 Pod 内无图谱文件，
浏览图谱显示"图谱未构建"。

参照 page_index 分片同步方案（app/kb_meta_kv.py），针对数百 MB 大图
（如 all_labels 602MB）做了流式 + 压缩改造：
  - 写 = 本地文件 + KV 双写：save_graph_to_kv() 流式读文件（每次 4MB
    原始块），逐块 gzip 压缩 + base64 后存入 KV（graph_rag_data:{序号}），
    按 ~8MB 压缩载荷/批提交（带重试与进度日志），meta 键最后写入
    （版本号/分片数/逐片 sha256）。全程内存只驻留当前块，不整读文件。
  - 读 = 本地文件优先、云端恢复降级：sync_graph_from_cloud() 在本地
    文件缺失或版本落后时，逐片下载→校验 sha256→解压→流式写盘，
    不做整文件 json.loads（600MB 解析会爆内存/超时）；旧版未压缩
    分片格式仍兼容读取。
  - KV 不可用时全部静默降级（返回 False / None），不影响本地流程

版本号 = 上传时间 ISO 字符串，落在 meta 键的 version 字段；本地用
knowledge_graph.json.cloud_version 标记文件记录已同步的版本，避免
每次请求都下载分片。
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# KV 键：统一走 app/kb_meta_kv.py 的版本化取值函数（按 embedding 版本隔离）：
#   get_kv_key_graph_meta()       → graph_rag_meta / graph_rag_meta_v4
#   get_kv_key_graph_data_prefix()→ graph_rag_data: / graph_rag_data_v4:
# 不在本模块定义基名常量，避免误用未版本化 key。

# 旧版未压缩分片大小（仅用于兼容读取历史格式；新上传统一走压缩分片）
_SHARD_SIZE = 256 * 1024

# 压缩分片：每次流式读取 4MB 原始字节 → gzip → base64（JSON 压缩比约
# 10:1，单片压缩后数百 KB，PolarDB 单行无压力）。602MB 大图 ≈ 150 片。
_RAW_SHARD = 4 * 1024 * 1024
_GZIP_LEVEL = 6

# 云端镜像体积上限：0/负值 = 不限制（默认）。流式 + 压缩 + 分批提交后
# 数百 MB 大图也可安全上传（内存恒定、单事务 ≤ ~8MB）；仍可用环境变量
# GRAPH_KV_MAX_BYTES 设上限跳过超大图。
_MAX_SYNC_BYTES = int(os.getenv("GRAPH_KV_MAX_BYTES", "0"))
# 每批提交的压缩载荷目标（~8MB）：避免单事务过大导致长耗时/连接超时；
# meta 键最后写入，部分失败不暴露半成品版本。
_BATCH_PAYLOAD_BYTES = 8 * 1024 * 1024
# 单批写入/单片读取失败重试次数（公网 PolarDB 瞬时抖动容错）
_KV_RETRIES = 3

# ── 进程内节流/短路状态（按图谱路径隔离，多知识库浏览互不抑制）──
# get_kg() 每次问答/可视化请求都会调 sync_graph_from_cloud()，
# 版本检查限频 60s，避免每请求一次 KV 查询；多副本间构建结果
# 最多 60s 后传播，可接受。
_CHECK_INTERVAL_SEC = 60.0
_last_check_ts: dict[str, float] = {}
# 云端从未构建过图谱（meta 键不存在）时短路后续恢复尝试，
# 避免"图谱未构建"部署环境下每次 is_kg_available() 都打 KV
_no_cloud_data: dict[str, bool] = {}

# 恢复在途锁（按图谱路径隔离）：启动预热、is_kg_available 后台触发、
# get_kg 云端对齐可能同时发现本地缺失 → 无锁会各自并行下载全部分片
# （PG 读风暴＋重复写盘）。锁内串行，拿锁后双检版本标记，同伴已完成
# 则立即跳过（调用方均为后台线程，等锁不阻塞请求）。
_restore_locks: dict[str, threading.Lock] = {}
_restore_locks_guard = threading.Lock()


def _version_marker_path(graph_path: str | Path | None = None) -> str:
    """本地版本标记文件路径（与图谱 JSON 同目录，随 embedding 版本隔离）"""
    if graph_path is None:
        from graph_rag import get_graph_json_path
        graph_path = get_graph_json_path()
    return str(graph_path) + ".cloud_version"


def _read_local_marker() -> str | None:
    try:
        with open(_version_marker_path(), "r", encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def _write_local_marker(version: str, graph_path: str | Path | None = None) -> None:
    try:
        with open(_version_marker_path(graph_path), "w", encoding="utf-8") as f:
            f.write(version)
    except OSError as e:
        logger.debug(f"[graph-kv] 版本标记写入失败（忽略）: {e}")


# ────────────────── 上传（构建端双写） ──────────────────────────────

def _kv_save_retry(items: dict[str, object]) -> bool:
    """带重试的批量写入（公网 PolarDB 瞬时抖动容错，递增退避）"""
    from app.kb_meta_kv import kv_save_many
    for attempt in range(1, _KV_RETRIES + 1):
        if kv_save_many(items):
            return True
        if attempt < _KV_RETRIES:
            time.sleep(2.0 * attempt)
    return False


def save_graph_to_kv(
    graph_path: str | Path | None = None,
    progress_cb=None,
) -> bool:
    """将本地图谱 JSON 流式压缩分片上传到云端 KV。

    构建保存成功后调用；KV 不可用时仅告警返回 False，不影响构建结果。
    数百 MB 大图安全：内存只驻留当前 4MB 块，每 ~8MB 压缩载荷提交一次。

    Args:
        graph_path: 指定图谱文件（默认当前活跃库路径，供补传脚本复用）
        progress_cb: 可选进度回调 fn(msg: str)，逐批上报上传进度
    """
    from graph_rag import get_graph_json_path
    graph_path = Path(graph_path) if graph_path is not None else get_graph_json_path()
    if not graph_path.exists():
        return False

    def _progress(msg: str) -> None:
        logger.info(f"[graph-kv] {msg}")
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except Exception:
                pass

    try:
        size = graph_path.stat().st_size
    except OSError:
        size = 0
    if _MAX_SYNC_BYTES > 0 and size > _MAX_SYNC_BYTES:
        _progress(
            f"图谱 {size / 1048576:.1f}MB 超过云端镜像上限 "
            f"{_MAX_SYNC_BYTES / 1048576:.0f}MB，跳过 KV 双写（仅本地文件生效）"
        )
        return False

    from app.kb_meta_kv import (
        kv_load, kv_delete_many, get_kv_key_graph_meta, get_kv_key_graph_data_prefix,
    )
    meta_key = get_kv_key_graph_meta()
    data_prefix = get_kv_key_graph_data_prefix()
    # 旧版本分片数：新版分片更少时，上传成功后清理残留旧片（尽力而为）
    old_meta = kv_load(meta_key)
    old_shards = int(old_meta.get("shards") or 0) if isinstance(old_meta, dict) else 0

    version = datetime.now(timezone.utc).isoformat()
    hashes: list[str] = []
    batch: dict[str, object] = {}
    batch_payload = 0
    total_payload = 0
    n = 0
    raw_done = 0
    t0 = time.monotonic()

    def _flush() -> bool:
        nonlocal batch, batch_payload, total_payload
        if not batch:
            return True
        if not _kv_save_retry(batch):
            return False
        total_payload += batch_payload
        batch = {}
        batch_payload = 0
        return True

    _progress(f"开始云端同步: {graph_path.name} ({size / 1048576:.1f}MB)，流式压缩分片上传")
    try:
        with open(graph_path, "rb") as f:
            while True:
                chunk = f.read(_RAW_SHARD)
                if not chunk:
                    break
                comp = gzip.compress(chunk, compresslevel=_GZIP_LEVEL)
                payload = base64.b64encode(comp).decode("ascii")
                hashes.append(hashlib.sha256(comp).hexdigest())
                batch[f"{data_prefix}{n}"] = payload
                batch_payload += len(payload)
                n += 1
                raw_done += len(chunk)
                if batch_payload >= _BATCH_PAYLOAD_BYTES:
                    if not _flush():
                        _progress(f"分片批次写入失败（已重试 {_KV_RETRIES} 次），放弃云端同步")
                        return False
                    _progress(
                        f"已上传 {n} 片 | 原始 {raw_done / 1048576:.0f}/{size / 1048576:.0f}MB"
                        f" → 压缩 {total_payload / 1048576:.1f}MB | 耗时 {time.monotonic() - t0:.0f}s"
                    )
    except OSError as e:
        _progress(f"读取图谱文件失败，放弃云端同步: {e}")
        return False
    if not _flush():
        _progress(f"末尾分片批次写入失败（已重试 {_KV_RETRIES} 次），放弃云端同步")
        return False

    # 分片在前、meta 在后：中途失败不会发布新版本号，读取端仍按旧版本读
    meta = {
        "version": version,
        "shards": n,
        "bytes": size,
        "encoding": "gzip+b64",
        "raw_shard": _RAW_SHARD,
        "sha256": hashes,
    }
    if not _kv_save_retry({meta_key: meta}):
        _progress("meta 键写入失败，放弃云端同步（旧版本仍可用）")
        return False

    # 清理旧版残留分片（新分片数 < 旧分片数时；失败仅告警，不影响新版本）
    if old_shards > n:
        try:
            kv_delete_many([f"{data_prefix}{i}" for i in range(n, old_shards)])
        except Exception as e:
            logger.debug(f"[graph-kv] 旧分片清理失败（忽略）: {e}")

    _write_local_marker(version, graph_path)
    _no_cloud_data[str(graph_path)] = False
    _last_check_ts.pop(str(graph_path), None)  # 下次 get_kg 重新拉取版本（多副本场景无关，本进程已最新）
    _progress(
        f"图谱已同步云端: {n} 分片, 原始 {size / 1048576:.1f}MB → 压缩 "
        f"{total_payload / 1048576:.1f}MB, 总耗时 {time.monotonic() - t0:.0f}s, version={version}"
    )
    return True


# ────────────────── 下载（部署端恢复） ──────────────────────────────

def get_cloud_version() -> str | None:
    """云端图谱版本号（轻量单键查询）；无云端数据或 KV 不可用返回 None"""
    from graph_rag import get_graph_json_path
    path_key = str(get_graph_json_path())
    try:
        from app.kb_meta_kv import kv_load, get_kv_key_graph_meta
        meta = kv_load(get_kv_key_graph_meta())
        if isinstance(meta, dict) and meta.get("version"):
            _no_cloud_data[path_key] = False
            return str(meta["version"])
        _no_cloud_data[path_key] = True
    except Exception as e:
        logger.debug(f"[graph-kv] 云端版本查询失败: {e}")
    return None


def _restore_compressed(meta: dict, n_shards: int, tmp_path: str) -> bool:
    """新版压缩分片恢复：逐片下载 → sha256 校验 → 解压 → 流式写盘。

    不做整文件 json.loads（602MB 解析会爆内存）；完整性由逐片 sha256
    + gzip CRC + 总字节数三重校验保证。单片读取失败重试 _KV_RETRIES 次。
    """
    from app.kb_meta_kv import kv_load, get_kv_key_graph_data_prefix
    prefix = get_kv_key_graph_data_prefix()
    hashes = meta.get("sha256") or []
    expect_bytes = int(meta.get("bytes") or 0)
    written = 0
    t0 = time.monotonic()
    with open(tmp_path, "wb") as out:
        for i in range(n_shards):
            piece: bytes | None = None
            for attempt in range(1, _KV_RETRIES + 1):
                val = kv_load(f"{prefix}{i}")
                if isinstance(val, str):
                    try:
                        comp = base64.b64decode(val)
                        if i < len(hashes) and hashlib.sha256(comp).hexdigest() != hashes[i]:
                            logger.warning(f"[graph-kv] 云端分片 {i} 校验不一致（第 {attempt} 次）")
                        else:
                            piece = gzip.decompress(comp)
                            break
                    except Exception as e:
                        logger.warning(f"[graph-kv] 云端分片 {i} 解码/解压失败（第 {attempt} 次）: {e}")
                if attempt < _KV_RETRIES:
                    time.sleep(1.0 * attempt)
            if piece is None:
                logger.warning(f"[graph-kv] 云端分片 {i} 缺失/损坏，放弃恢复")
                return False
            out.write(piece)
            written += len(piece)
            if (i + 1) % 20 == 0 or i + 1 == n_shards:
                logger.info(
                    f"[graph-kv] 云端恢复进度: {i + 1}/{n_shards} 片, "
                    f"{written / 1048576:.0f}MB, 耗时 {time.monotonic() - t0:.0f}s"
                )
    if expect_bytes and written != expect_bytes:
        logger.warning(f"[graph-kv] 恢复字节数不一致: 期望 {expect_bytes}, 实际 {written}")
        return False
    return True


def restore_graph_from_kv() -> bool:
    """从云端 KV 下载分片并原子写回本地图谱文件。成功返回 True。

    新版 gzip+b64 压缩分片：逐片流式解压写盘（内存恒定，支持数百 MB）；
    旧版未压缩分片：保留原整拉拼接 + json.loads 校验路径（小图兼容）。
    同一路径的并发恢复由在途锁串行化，拿锁后双检版本标记避免重复下载。
    """
    from graph_rag import get_graph_json_path
    path_key = str(get_graph_json_path())
    with _restore_locks_guard:
        lk = _restore_locks.get(path_key)
        if lk is None:
            lk = threading.Lock()
            _restore_locks[path_key] = lk
    with lk:
        return _restore_graph_from_kv_impl()


def _restore_graph_from_kv_impl() -> bool:
    from graph_rag import GRAPH_DATA_DIR, get_graph_json_path
    graph_path = get_graph_json_path()
    tmp_path = str(graph_path) + ".tmp"
    try:
        from app.kb_meta_kv import (
            kv_load, kv_load_prefix,
            get_kv_key_graph_meta, get_kv_key_graph_data_prefix,
        )
        meta = kv_load(get_kv_key_graph_meta())
        if not isinstance(meta, dict) or not meta.get("version"):
            return False
        # 双检：等锁期间同伴线程可能已完成恢复（标记已对齐）→ 零重复下载
        if graph_path.exists() and _read_local_marker() == str(meta["version"]):
            return False
        n_shards = int(meta.get("shards") or 0)
        if n_shards <= 0:
            return False

        GRAPH_DATA_DIR.mkdir(parents=True, exist_ok=True)

        if meta.get("encoding") == "gzip+b64":
            # 新版压缩分片：流式恢复，不整文件解析
            if not _restore_compressed(meta, n_shards, tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                return False
            os.replace(tmp_path, str(graph_path))
            _write_local_marker(str(meta["version"]))
            # stats sidecar：尾段提取（免整文件读取）+ 回写，/graph/status 概况秒出
            stats = None
            try:
                from graph_rag.graph_overview import read_graph_stats_fast
                stats = read_graph_stats_fast(graph_path)
            except Exception:
                pass
            logger.info(
                f"[graph-kv] 图谱已从云端恢复: "
                f"{(stats or {}).get('total_nodes', '?')} 节点, "
                f"{n_shards} 分片(压缩), {int(meta.get('bytes') or 0) / 1048576:.1f}MB, "
                f"version={meta['version']}"
            )
            return True

        # 旧版未压缩分片（历史格式兼容）
        shards = kv_load_prefix(get_kv_key_graph_data_prefix())
        parts = []
        for i in range(n_shards):
            piece = shards.get(str(i))
            if not isinstance(piece, str):
                logger.warning(f"[graph-kv] 云端分片 {i} 缺失，放弃恢复")
                return False
            parts.append(piece)
        text = "".join(parts)
        data = json.loads(text)  # 校验完整性（分片缺失/损坏会在此抛出）

        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, str(graph_path))

        _write_local_marker(str(meta["version"]))
        # 顺手写 stats sidecar：/graph/status 概况接口免整文件读取（失败忽略）
        try:
            from graph_rag.graph_overview import write_stats_sidecar
            if isinstance(data.get("stats"), dict):
                write_stats_sidecar(graph_path, data["stats"])
        except Exception:
            pass
        logger.info(
            f"[graph-kv] 图谱已从云端恢复: {len(data.get('nodes', []))} 节点, "
            f"{n_shards} 分片, version={meta['version']}"
        )
        return True
    except Exception as e:
        logger.warning(f"[graph-kv] 云端恢复失败（降级本地文件）: {e}")
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return False


def sync_graph_from_cloud(force: bool = False) -> bool:
    """本地文件与云端版本对齐：缺失或落后时下载恢复。

    Args:
        force: True = 跳过版本比较强制恢复（本地文件缺失场景）；
               云端确认无数据后短路，不重复打 KV

    Returns:
        本次是否执行了恢复（下载并写回本地文件）
    """
    global _last_check_ts
    import time
    from graph_rag import get_graph_json_path

    graph_path = get_graph_json_path()
    path_key = str(graph_path)
    local_exists = graph_path.exists() and graph_path.stat().st_size > 10
    if local_exists and not force:
        # 版本检查限频：60s 内不重复查 KV（按路径隔离，跨库浏览互不抑制）
        now = time.monotonic()
        if now - _last_check_ts.get(path_key, 0.0) < _CHECK_INTERVAL_SEC:
            return False
        _last_check_ts[path_key] = now
        cloud_ver = get_cloud_version()
        if cloud_ver is None:
            return False  # 无云端数据，本地即最新
        if cloud_ver == _read_local_marker():
            return False  # 版本一致，无需下载
        # 安全护栏：本地文件比云端版本更新（刚构建完但云端镜像跳过/未生效）
        # 时，绝不用旧云端分片覆盖本地新成果
        try:
            _cloud_ts = datetime.fromisoformat(cloud_ver).timestamp()
            if graph_path.stat().st_mtime > _cloud_ts:
                logger.info(
                    "[graph-kv] 本地图谱新于云端版本，跳过云端恢复（保护本地构建成果）"
                )
                return False
        except (ValueError, TypeError, OSError):
            pass
        logger.info(
            f"[graph-kv] 检测到云端图谱更新（本地标记={_read_local_marker()}, "
            f"云端={cloud_ver}），开始同步"
        )
    elif force and _no_cloud_data.get(path_key):
        return False  # 云端确认从未构建过，短路重试
    return restore_graph_from_kv()
