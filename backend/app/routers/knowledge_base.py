"""
知识库文档管理路由
提供文档列表、分块查看/编辑、重建、上传、下载、删除等管理接口
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, quote, unquote, urlparse

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from app.deps import get_current_user, require_admin
from app import memory_guard  # noqa: E402  内存水位守卫（OSS 批量导入等并发场景）

logger = logging.getLogger(__name__)
router = APIRouter(tags=["knowledge_base"])

# ─── 路径配置 ─────────────────────────────────────────────────────────────────
from config import DATA_DIR, ROUTES_FILE, STANDARDS_DIR, PAGE_IMAGE_MAX_CONCURRENT, get_registry_file, get_manifest_file, get_doc_meta_file  # noqa: E402

# doc_meta.json 路径随 embedding 版本隔离，运行时求值：见 config.get_doc_meta_file()
# 上传目录统一放到 STANDARDS_DIR 下，与原有 61 个标准文件共居同一目录树
UPLOAD_DIR = STANDARDS_DIR / "上传文档"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_source_file(file_path: str) -> Path | None:
    """将 registry 中存储的文件路径解析为实际可访问的 Path。

    兼容以下场景：
    - 相对路径（泵、阀及管路/.../xxx.pdf）→ 拼接到 STANDARDS_DIR
    - Windows 绝对路径（C:/Users/.../dataset/xxx.pdf）→ 提取 dataset/ 后的相对部分，拼接到 STANDARDS_DIR
    - Linux 绝对路径（/app/dataset/xxx.pdf）→ 同上
    - 仅文件名 → 在 STANDARDS_DIR 和 UPLOAD_DIR 中查找
    """
    if not file_path:
        return None

    p = Path(file_path)

    # 1. 原始路径直接存在（本地开发环境或已是正确路径）
    if p.exists():
        return p

    # 2. 相对路径拼接到 STANDARDS_DIR（registry 中存储的相对路径）
    alt = STANDARDS_DIR / p
    if alt.exists():
        return alt

    # 3. 尝试 STANDARDS_DIR / 文件名（仅文件名时）
    alt = STANDARDS_DIR / p.name
    if alt.exists():
        return alt

    # 4. 尝试 UPLOAD_DIR / 文件名
    alt = UPLOAD_DIR / p.name
    if alt.exists():
        return alt

    # 5. 提取 dataset/ 之后的相对路径，拼接到 STANDARDS_DIR
    #    处理 Windows 绝对路径 C:/Users/.../dataset/泵、阀及管路/xxx.pdf
    #    处理 Linux 绝对路径   /app/dataset/泵、阀及管路/xxx.pdf
    parts = p.parts
    for i, part in enumerate(parts):
        if part.lower() == "dataset" and i + 1 < len(parts):
            rel = Path(*parts[i + 1:])
            alt = STANDARDS_DIR / rel
            if alt.exists():
                return alt
            break  # 只匹配第一个 dataset/

    return None


# ─── 元数据多端同步（应用库 KV 镜像）──────────────────────────────────────
# registry / doc_meta / manifest 历来是实例本地 JSON：在线端（K8s 容器）上传
# 后只更新容器内文件，本地/其他实例的文档列表永远看不到新文件；而向量数据
# 在共享 PolarDB，造成“能基于新文件问答、但文件列表没有”的割裂。
# 方案：三份 JSON 以 KV 形式镜像到应用库（PolarDB 优先，SQLite 降级）：
#   读 = KV 优先、文件降级；写 = 文件 + KV 双写；
#   首次发现 KV 缺失时以本地文件做种子同步（幂等），完成首次迁移。
# registry / doc_meta / manifest / oss_import_manifest 的 KV key 随 embedding 版本隔离，
# 统一走 app/kb_meta_kv.py 的版本化取值函数（get_kv_key_registry() 等），不在此定义基名常量。


# KV 读写统一走轻量模块 app/kb_meta_kv.py（kb_framework 的 save_registry /
# save_manifest 也依赖它双写，避免循环导入路由层）
from app.kb_meta_kv import (
    kv_load as _kv_load, kv_save as _kv_save,
    kv_load_raw_cached as _kv_load_raw_cached,
    register_kv_invalidate_hook,
    get_kv_key_registry, get_kv_key_doc_meta, get_kv_key_manifest,
    get_kv_key_oss_manifest, get_kv_key_tombstones,
)


def _deep_merge_kv_file(kv: dict, file: dict) -> tuple[dict, int]:
    """递归字段级合并：KV 值优先，KV 缺失/空值用文件值补，文件独有 key 追加。
    返回 (合并结果, 补齐字段数)；无需补齐时返回原 dict（零拷贝，供调用方判断是否回写）。
    递归支持多层嵌套（如 build_manifest 的 records→标准号→字段）。"""
    out: dict | None = None  # 惰性拷贝：无补齐不产生新对象
    patched = 0
    for k, v in file.items():
        if k not in kv or kv[k] is None or kv[k] == "":
            if out is None:
                out = dict(kv)
            out[k] = v
            patched += 1
        elif isinstance(kv[k], dict) and isinstance(v, dict):
            sub, p = _deep_merge_kv_file(kv[k], v)
            if p:
                if out is None:
                    out = dict(kv)
                out[k] = sub
                patched += p
    return (out if out is not None else kv), patched


def _merge_meta_data(kv_data: dict, file_data: dict, key: str) -> dict:
    """KB 元数据并集合并：KV 与本地文件两侧都存在时按 key 合并，
    防止单侧被污染/落后时另一侧的记录被遮蔽（如 KV 被测试数据覆盖、
    容器重启后文件丢失）。

    - registry（entries 列表）：按 standard_code 合并，同 code 取 KV（多端权威），
      文件独有条目追加；KV 条目 oss_url/oss_key 为空时从文件补充；
    - doc_meta / build_manifest（dict）：按 key 合并，同 key 字段级合并
      （KV 值优先，KV 缺失/空值用文件值补），文件独有条目追加。
    """
    out = kv_data
    if "entries" in kv_data or "entries" in file_data:
        kv_entries = {e.get("standard_code", ""): e for e in kv_data.get("entries", []) if e.get("standard_code")}
        file_entries = {e.get("standard_code", ""): e for e in file_data.get("entries", []) if e.get("standard_code")}
        added = [e for code, e in file_entries.items() if code not in kv_entries]
        patched = 0
        # 同 code 条目：KV 的 oss_url/oss_key 为空时从本地文件补充
        # （match_oss_files.py 等独立脚本只更新本地文件，此处确保不被 KV 旧数据遮蔽）
        for code, kv_e in kv_entries.items():
            if code in file_entries:
                file_e = file_entries[code]
                for field in ("oss_url", "oss_key"):
                    if not kv_e.get(field) and file_e.get(field):
                        kv_e[field] = file_e[field]
                        patched += 1
        if added or patched:
            out = dict(kv_data)
            if added:
                out["entries"] = list(kv_data.get("entries", [])) + added
            if patched:
                logger.info(
                    "[kb-meta-kv] KV %s 补齐 %d 个 oss_url/oss_key 字段（来自本地文件）（key=%s）",
                    key, patched, key)
            if added:
                logger.warning(
                    "[kb-meta-kv] KV %s 缺少本地文件中的 %d 条记录，已自动合并回写（key=%s）",
                    key, len(added), key)
        return out
    # dict 型元数据（doc_meta / build_manifest）：递归字段级合并
    merged, patched = _deep_merge_kv_file(kv_data, file_data)
    if patched:
        # 降级为 DEBUG：UAT/PRO 与本地共用同一 KV 时，多副本各自本地文件不同，
        # 该差异合并每次读都会命中、WARNING 会每请求刷屏（噪声但不影响正确性，
        # 合并结果仍立即返回、KV 回写带节流）。排查时调低日志级别即可看到。
        logger.debug(
            "[kb-meta-kv] KV %s 与本地文件存在差异（补齐 %d 个字段/条目），已自动合并回写（key=%s）",
            key, patched, key)
    return merged


# KV 合并回写节流：导入/构建期间本地文件与 KV 持续分叉，若每次读都回写
# 会产生“补齐 800+ 条目回写 PolarDB”的洪水（日志每几秒一条），严重拖慢
# 请求与构建。按 key 限流：同一 key 的回写间隔不低于该阈值（最终一致，
# 合并结果仍立即返回给调用方，仅 KV 落盘延后）。
_META_MERGE_SAVE_INTERVAL = 30.0  # seconds
_meta_merge_save_last: dict[str, float] = {}

# ── 元数据合并结果短 TTL 缓存（列表/计数提速）─────────────────────────
# 每次列表/计数请求都要读 registry/doc_meta/manifest/墓碑多份大 JSON，
# 逐次 PG 往返是加载慢的主因。缓存「KV∪文件」合并后的原始 JSON 文本：
# - 命中条件：TTL 内且本地文件 mtime/size 未变（构建/上传写文件即失效）；
# - 命中时 json.loads 得到全新对象，跨请求不共享引用，过滤/原地修改不污染缓存；
# - keep_entry/drop_keys 过滤逐次应用（墓碑/归属变更即时生效，CPU 廉价）；
# - 本进程 KV 写经 kb_meta_kv 失效钩子立即弹出；跨副本写靠短 TTL 最终一致。
_META_MERGED_CACHE_TTL = 3.0  # seconds
_meta_merged_cache: dict[str, tuple[float, tuple[float, int], str]] = {}
_TOMBSTONE_CACHE_TTL = 3.0  # seconds
_tombstone_cache: dict[str, tuple[float, dict[str, str]]] = {}
_WIKI_PUB_CACHE_TTL = 5.0  # seconds
_wiki_pub_cache: dict[str, tuple[float, frozenset]] = {}


def _invalidate_meta_caches(key: str) -> None:
    _meta_merged_cache.pop(key, None)
    _tombstone_cache.pop(key, None)


register_kv_invalidate_hook(_invalidate_meta_caches)


def _cache_meta_merged(key: str, payload: dict, f_sig: tuple[float, int], now: float) -> None:
    try:
        _meta_merged_cache[key] = (now, f_sig, json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


def _load_meta_json(file: Path, key: str, keep_entry=None, drop_keys=None):
    """KB 元数据统一读取：应用库 KV 优先（多端同步），本地文件降级；
    库中无记录而文件有内容时，以文件为种子写入库（首次迁移）；
    两侧都有数据时按 key 并集合并自愈（防单侧污染/落后遮蔽另一侧记录）。

    合并回写带节流（_META_MERGE_SAVE_INTERVAL）：避免构建期间高频读触发
    大量全量 KV 回写；种子同步（首次）与纯 KV 读不受节流影响。

    keep_entry（可选，仅对 registry 型 entries 生效）：条目级过滤器，
    返回 False 的条目从合并结果中剔除（跨库归属过滤 + 删除墓碑）；被剔除
    视为一次变更，同样触发节流回写，逐步清洗 KV/文件中的异库与已删条目。

    drop_keys（可选，仅对 dict 型元数据 doc_meta/build_manifest 生效）：顶层键
    集合（build_manifest 同时作用于 records 子键），命中的键无条件剔除——
    用于删除墓碑：已删 code 的陈旧键不得经「KV∪文件」并集合并回种复活
    （多副本本地文件残留是并集复活源头）。剔除同样视为变更触发节流回写，
    逐步清洗 KV 与本地文件中的已删键。

    提速：合并结果（过滤前）按 key 短 TTL 缓存（_META_MERGED_CACHE_TTL），
    命中时跳过 PG 读 + 文件读 + 合并，仅 json.loads 缓存文本 + 逐次过滤；
    本地文件变更（mtime/size）与 KV 写（失效钩子）均即时穿透缓存。
    """
    now = time.monotonic()
    try:
        st = file.stat()
        f_sig = (st.st_mtime, st.st_size)
    except OSError:
        f_sig = (-1.0, -1)
    data = None
    file_data = None
    from_cache = False
    hit = _meta_merged_cache.get(key)
    if hit is not None and now - hit[0] < _META_MERGED_CACHE_TTL and hit[1] == f_sig:
        try:
            data = json.loads(hit[2])
            from_cache = data is not None
        except Exception:
            data = None
    if not from_cache:
        raw = _kv_load_raw_cached(key)
        if raw is not None:
            try:
                data = json.loads(raw)
            except Exception as e:
                logger.warning(f"[kb-meta-kv] KV {key} 反序列化失败: {e}")
                data = None
        if f_sig[1] >= 0:
            try:
                with open(file, encoding="utf-8") as f:
                    file_data = json.load(f)
            except Exception as e:
                logger.warning(f"[kb-meta-kv] 本地文件 {file.name} 解析失败: {e}")
                file_data = None

    def _throttled_save(payload: dict) -> None:
        now = time.monotonic()
        if now - _meta_merge_save_last.get(key, 0.0) >= _META_MERGE_SAVE_INTERVAL:
            _meta_merge_save_last[key] = now
            _kv_save(key, payload)

    def _filtered(src: dict) -> tuple[dict, bool]:
        """对 entries 型数据应用 keep_entry 过滤，返回 (结果, 是否剔除过)。"""
        if keep_entry is None or not isinstance(src, dict) or "entries" not in src:
            return src, False
        entries = src.get("entries", []) or []
        kept = [e for e in entries if keep_entry(e)]
        if len(kept) == len(entries):
            return src, False
        out = dict(src)
        out["entries"] = kept
        return out, True

    def _dropped(src):
        """对 dict 型数据（doc_meta / build_manifest）应用 drop_keys 剔除，
        返回 (结果, 是否剔除过)。顶层键与 records 子键均过滤。"""
        if not drop_keys or not isinstance(src, dict):
            return src, False
        hit_top = [k for k in src if k in drop_keys]
        recs = src.get("records")
        hit_rec = [k for k in recs if k in drop_keys] if isinstance(recs, dict) else []
        if not hit_top and not hit_rec:
            return src, False
        out = dict(src)
        for k in hit_top:
            out.pop(k, None)
        if hit_rec:
            out["records"] = {k: v for k, v in recs.items() if k not in drop_keys}
        return out, True

    if data is not None:
        if file_data:
            merged = _merge_meta_data(data, file_data, key)
            if not from_cache:
                _cache_meta_merged(key, merged, f_sig, now)
            merged, dropped = _filtered(merged)
            merged, dropped2 = _dropped(merged)
            if merged is not data or dropped or dropped2:
                _throttled_save(merged)  # 文件独有条目并入 / 剔除异库+墓碑后回写
            return merged
        if not from_cache:
            _cache_meta_merged(key, data, f_sig, now)
        data, dropped = _filtered(data)
        data, dropped2 = _dropped(data)
        if dropped or dropped2:
            _throttled_save(data)
        return data
    if not file_data:
        return None
    if file_data:
        if not from_cache:
            _cache_meta_merged(key, file_data, f_sig, now)
        file_data, _filtered_hit = _filtered(file_data)
        file_data, _dropped_hit = _dropped(file_data)
        _kv_save(key, file_data)  # 种子同步（库中已有则上面已 return，此处必为首次）
        _meta_merge_save_last[key] = time.monotonic()
    return file_data


def _load_meta_file_only(file: Path):
    """直接读本地文件（绕过 KV），用于子进程刚写完文件后的回同步"""
    if not file.exists():
        return None
    try:
        with open(file, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _registry_scope(kb_id: str | None = None) -> tuple[Path, str, str, str]:
    """一次性原子解析 registry 作用域，返回 (file, kv_key, sfx, owner_kb_id)。

    文件路径与 KV key 由**同一 sfx** 派生，杜绝「读 A 库→写 B 库」的读写错位
    （历史上 get_registry_file()/get_kv_key_registry() 各自独立解析 suffix，
    快速切库时一次读-改-写可跨越两个库）。
    - 显式 kb_id：sfx 由该库决定，owner=kb_id（不依赖也不切换全局活跃库）；
    - kb_id 空：sfx=当前活跃库后缀，owner=活跃库 id。
    kb_id 不存在时抛 ValueError（调用方转 404）。
    """
    kb_id = (kb_id or "").strip()
    if kb_id:
        sfx = _scope_suffix(kb_id)  # 不存在 → ValueError
        owner = kb_id
    else:
        import config as _cfg
        sfx = _cfg.get_embed_version_suffix()
        from app import kb_registry
        owner = kb_registry.get_active_id() or ""
    file = DATA_DIR / f"standards_registry{sfx}.json"
    kv_key = f"standards_registry{sfx}"
    return file, kv_key, (sfx or ""), owner


def _tombstone_key(sfx: str) -> str:
    return get_kv_key_tombstones(sfx)


def _tombstone_file(sfx: str) -> Path:
    """墓碑本地镜像文件：KV 抖动/不可用时墓碑不丢失（删除复活防护的兜底持久层）。"""
    return DATA_DIR / f"registry_tombstones{sfx}.json"


def _parse_iso_ts(s: str):
    """ISO 时间字符串 →  aware datetime（无法解析返回 None）。

    墓碑 ts 与条目 updated_at 历史上存在不同格式/时区（UTC isoformat、
    北京时间 +08:00、无时区等），直接字符串比较会误判先后，导致墓碑
    失效复活或合法条目被误压制。统一解析后按真实时间比较。"""
    if not s or not isinstance(s, str):
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def _ts_newer(a: str, b: str) -> bool:
    """a 是否严格晚于 b（先按解析后时间比较，解析失败回退字符串比较）。"""
    da, db = _parse_iso_ts(a), _parse_iso_ts(b)
    if da is not None and db is not None:
        return da > db
    return bool(a) and a > b


def _load_tombstones(sfx: str) -> dict[str, str]:
    """读取某库删除墓碑 {code: 删除时间ISO} = 云端 KV ∪ 本地镜像（同 code 取较新 ts）。

    此前仅读 KV：KV 抖动/不可用时返回 {} → 所有墓碑瞬间失效，已删文档经
    「KV∪文件」并集合并立即复活（删除不稳定的根因之一）。本地镜像兜底后，
    单侧故障不再影响墓碑有效性。

    提速：结果按 KV key 短 TTL 缓存（_TOMBSTONE_CACHE_TTL）；返回副本防
    调用方（_tombstone_add 等）原地修改污染缓存；写路径经失效钩子 +
    _save_tombstones 显式弹出即时生效。
    """
    tk = _tombstone_key(sfx)
    now = time.monotonic()
    hit = _tombstone_cache.get(tk)
    if hit is not None and now - hit[0] < _TOMBSTONE_CACHE_TTL:
        return dict(hit[1])
    merged: dict[str, str] = {}
    try:
        data = _kv_load(_tombstone_key(sfx))
        if isinstance(data, dict):
            merged.update({k: v for k, v in data.items() if isinstance(v, str)})
    except Exception:
        pass
    try:
        f = _tombstone_file(sfx)
        if f.exists():
            with open(f, encoding="utf-8") as fh:
                local = json.load(fh)
            if isinstance(local, dict):
                for k, v in local.items():
                    if not isinstance(v, str):
                        continue
                    if k not in merged or _ts_newer(v, merged[k]):
                        merged[k] = v
    except Exception:
        pass
    _tombstone_cache[tk] = (now, merged)
    return dict(merged)


def _save_tombstones(sfx: str, ts: dict[str, str]) -> bool:
    """墓碑双写：本地镜像（原子替换）+ 云端 KV。返回是否至少一侧持久化成功。"""
    # 写前显式失效（本地镜像写入不经过 KV 钩子，两侧任一成功都须穿透缓存）
    _tombstone_cache.pop(_tombstone_key(sfx), None)
    file_ok = kv_ok = False
    try:
        f = _tombstone_file(sfx)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(ts, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, f)
        file_ok = True
    except Exception as e:
        logger.warning(f"[kb-tombstone] 墓碑本地镜像写入失败（sfx={sfx!r}）: {e}")
    try:
        kv_ok = bool(_kv_save(_tombstone_key(sfx), ts))
    except Exception as e:
        logger.warning(f"[kb-tombstone] 墓碑云端写入失败（sfx={sfx!r}）: {e}")
    if not (file_ok or kv_ok):
        logger.error(f"[kb-tombstone] 墓碑两侧均写入失败（sfx={sfx!r}），删除复活防护失效")
    return file_ok or kv_ok


def _tombstone_add(sfx: str, codes) -> None:
    """为删除的 code 落墓碑（ts=当前时间），阻止陈旧一侧并集复活。

    两侧均持久化失败时抛错（调用方中止删除）：无墓碑的删除在多副本/并集
    自愈下必然复活，宁可报错让用户重试，不可静默"成功"。
    """
    codes = [c for c in (codes or []) if c]
    if not codes:
        return
    ts = _load_tombstones(sfx)
    now = datetime.now(timezone.utc).isoformat()
    for c in codes:
        ts[c] = now
    if not _save_tombstones(sfx, ts):
        raise RuntimeError(f"删除墓碑持久化失败（sfx={sfx!r}），为防数据复活已中止删除，请重试")


def _tombstone_clear(sfx: str, codes=None) -> None:
    """清理墓碑：codes=None 清全部（成功还原/重建后）；否则仅清指定 code（条目复活）。"""
    ts = _load_tombstones(sfx)
    if not ts:
        return
    if codes is None:
        _save_tombstones(sfx, {})
        return
    changed = False
    for c in codes:
        if c in ts:
            ts.pop(c, None)
            changed = True
    if changed:
        _save_tombstones(sfx, ts)


def _tombstone_drop_keys(sfx: str | None) -> set[str] | None:
    """某库删除墓碑的 code 键集合（供 dict 型元数据 drop_keys 过滤）；无墓碑 → None。

    sfx=None（活跃库默认口径）时取当前 embedding 版本后缀，与 doc_meta/manifest
    的 KV key / 文件后缀同源，保证墓碑与元数据作用域一致。
    """
    try:
        if sfx is None:
            import config as _cfg
            sfx = _cfg.get_embed_version_suffix()
        ts = _load_tombstones(sfx or "")
        return set(ts.keys()) if ts else None
    except Exception:
        return None


def _keep_entry_for(owner: str, sfx: str):
    """构造 registry 条目过滤器（跨库归属 + 删除墓碑），供 _load_meta_json 使用。

    丢弃规则（二者任一命中即剔除）：
    1. 归属过滤：条目已标记 kb_id 且 != owner（异库污染条目）。未标记条目保留
       （避免还原前误删历史数据，由还原脚本统一补章）。
    2. 删除墓碑：code 存在墓碑且条目 updated_at 不严格晚于墓碑 ts（该条目已被
       删除，陈旧一侧不得复活）。时间比较经 _ts_newer 解析归一，避免时区/格式
       差异导致字符串比较误判。
    """
    tombstones = _load_tombstones(sfx)

    def _keep(e: dict) -> bool:
        if not isinstance(e, dict):
            return False
        e_kb = (e.get("kb_id") or "").strip()
        if e_kb and owner and e_kb != owner:
            return False
        code = e.get("standard_code", "")
        ts = tombstones.get(code)
        if ts:
            updated = e.get("updated_at", "") or ""
            if not _ts_newer(updated, ts):
                return False
        return True

    return _keep


def _load_registry_data(kb_id: str | None = None) -> dict:
    """按作用域原子加载 registry（含归属过滤 + 墓碑剔除），返回 {version, entries}。

    读与写共用 _registry_scope 解析的同一 sfx，深层不再各自解析活跃库后缀。
    """
    file, kv_key, sfx, owner = _registry_scope(kb_id)
    keep = _keep_entry_for(owner, sfx)
    data = _load_meta_json(file, kv_key, keep_entry=keep)
    return data or {"entries": []}


# registry「读-改-写」全局互斥锁：删除/自愈回补/构建回同步/刷新签名等并发
# 写者各自持有旧快照读-改-写时，后写者会把已删条目写回（丢失删除→复活）。
# 所有 registry RMW 临界区统一持本锁（RLock：临界区内可再入读/写函数）。
_registry_lock = threading.RLock()


def _write_registry(reg_data: dict, kb_id: str | None = None) -> None:
    """registry 原子双写：本地文件 + 应用库 KV，二者由同一 sfx 派生（多端同步）。

    写入后仅清理「合法复活」条目的墓碑：条目 updated_at 严格晚于墓碑 ts
    （重新上传/显式重建等真实新写入）才清。此前无条件清理所有现存 code 的
    墓碑——任何持有陈旧快照的并发写者把已删条目写回时，墓碑被一并清除，
    删除被永久撤销（删后复活的根因之一）。收紧后陈旧写回仍被墓碑压制。
    """
    file, kv_key, sfx, _owner = _registry_scope(kb_id)
    with open(file, "w", encoding="utf-8") as f_reg:
        json.dump(reg_data, f_reg, ensure_ascii=False, indent=2)
    _kv_save(kv_key, reg_data)
    entries = [e for e in (reg_data or {}).get("entries", [])
               if isinstance(e, dict) and e.get("standard_code")]
    if not entries:
        return
    tomb = _load_tombstones(sfx)
    if not tomb:
        return
    revived = [e["standard_code"] for e in entries
               if e["standard_code"] in tomb
               and _ts_newer(e.get("updated_at", "") or "", tomb[e["standard_code"]])]
    if revived:
        _tombstone_clear(sfx, revived)



def _extract_oss_key_from_url(url: str) -> str:
    """从签名 URL 中提取 OSS 对象 key。

    示例：
        https://your-bucket.oss-cn-hangzhou.aliyuncs.com/PROD/STANDARD_FILE/GB_T_10002.1-2023.pdf?OSSAccessKeyId=...
        → PROD/STANDARD_FILE/GB_T_10002.1-2023.pdf
    """
    if not url:
        return ""
    from urllib.parse import urlparse, unquote
    parsed = urlparse(url)
    # path 以 / 开头且可能百分号编码（空格/中文文件名），去前导 / 并解码还原真实 key
    return unquote(parsed.path).lstrip("/")


# ── 主 OSS 源文件 Bucket 单例与直读/重签助手 ────────────────────────
# registry 中 oss_url 为签名直链（有有效期），过期后下载/重定向均 403；
# 统一改用 oss_key + 当前凭证：直读对象字节或现场重签，永久有效。
_oss_src_bucket = None
_oss_src_bucket_lock = threading.Lock()


def _get_oss_source_bucket():
    """懒初始化主 OSS Bucket（线程安全单例），用于源文件直读/重签。

    凭证与 refresh_oss_urls 同源（OSS_ACCESS_KEY/OSS_BUCKET 等）；
    OSS 未配置或初始化失败返回 None（调用方降级旧 oss_url）。
    """
    global _oss_src_bucket
    if _oss_src_bucket is not None:
        return _oss_src_bucket
    with _oss_src_bucket_lock:
        if _oss_src_bucket is not None:
            return _oss_src_bucket
        try:
            import config as _cfg
            if not all([_cfg.OSS_BUCKET, _cfg.OSS_ACCESS_KEY, _cfg.OSS_ACCESS_SECRET]):
                return None
            import oss2
            try:
                # 并发导入/签名刷新时默认 10 连接池频繁 pool full 丢弃连接，扩容
                if getattr(oss2.defaults, "connection_pool_size", 0) < 64:
                    oss2.defaults.connection_pool_size = 64
            except Exception:
                pass
            _oss_src_bucket = oss2.Bucket(
                oss2.Auth(_cfg.OSS_ACCESS_KEY, _cfg.OSS_ACCESS_SECRET),
                _cfg.OSS_ENDPOINT, _cfg.OSS_BUCKET)
            return _oss_src_bucket
        except Exception as e:
            logger.warning(f"[oss-source] 初始化主 OSS Bucket 失败: {e}")
            return None


def _entry_oss_key(entry: dict) -> str:
    """条目 OSS key：优先 oss_key 字段，其次从 oss_url 解析"""
    return entry.get("oss_key", "") or _extract_oss_key_from_url(entry.get("oss_url", ""))


def _fresh_oss_url(entry: dict) -> str:
    """为 registry 条目现场重签源文件下载直链（失败返回 ""）。

    有效期取 OSS_SIGNED_URL_EXPIRES（默认 1 年）；key 不可解析或 OSS
    未配置时返回 ""，调用方回退存量 oss_url。

    bucket 按 key 前缀选择（与 re_sign_page_image / _delete_physical_file 一致）：
    hrrag-upload/ → 上传专用 bucket（本地上传持久化）；其余 → 主 OSS bucket
    （OSS 批量导入拉取的 PROD/STANDARD_FILE/ 源文件）。
    """
    try:
        import config as _cfg
        oss_key = _entry_oss_key(entry)
        if not oss_key:
            return ""
        if oss_key.startswith(_UPLOAD_OSS_PREFIX):
            bucket = _get_oss_bucket(upload=True)
        else:
            bucket = _get_oss_source_bucket()
        if not bucket:
            return ""
        return bucket.sign_url("GET", oss_key, _cfg.OSS_SIGNED_URL_EXPIRES) or ""
    except HTTPException as e:
        logger.debug(f"[oss-source] 上传 bucket 重签跳过（未配置）{entry.get('standard_code', '')}: {e.detail}")
        return ""
    except Exception as e:
        logger.debug(f"[oss-source] 重签失败 {entry.get('standard_code', '')}: {e}")
        return ""


def _download_oss_source_bytes(entry: dict) -> bytes | None:
    """按 oss_key 从 OSS 直读源文件字节（永久有效，不受签名 URL 过期影响）；失败返回 None。

    bucket 按 key 前缀选择（与 _fresh_oss_url / re_sign_page_image 一致）：
    hrrag-upload/ → 上传专用 bucket（本地上传持久化）；其余 → 主 OSS bucket。
    """
    try:
        oss_key = _entry_oss_key(entry)
        if not oss_key:
            return None
        if oss_key.startswith(_UPLOAD_OSS_PREFIX):
            bucket = _get_oss_bucket(upload=True)
        else:
            bucket = _get_oss_source_bucket()
        if not bucket:
            return None
        return bucket.get_object(oss_key).read()
    except HTTPException as e:
        logger.debug(f"[oss-source] 上传 bucket 直读跳过（未配置）{entry.get('standard_code', '')}: {e.detail}")
        return None
    except Exception as e:
        logger.debug(f"[oss-source] 直读失败 {entry.get('standard_code', '')}: {e}")
        return None


# ── 候选附加对外返参：sourceType / paragraphNo / fileUrl ─────────────────
# context 与 query 两个接口共用同一口径：
#   sourceType   源知识库类型（standard_files→标准文件 / brand_manual→品牌手册）
#   paragraphNo  完整章节/表格名称（clause_id/table_id/figure_id + title，如 "3.1.1 结构型式代号"）
#   fileUrl      切块所属源文件的签名下载直链（registry 按文件名优先、standard_code 兜底解析）
_SOURCE_TYPE_LABELS = {"standard_files": "标准文件", "brand_manual": "品牌手册"}


def source_type_label(category: str) -> str:
    """知识库类别 → 对外 sourceType 展示名（动态类别注册表）；
    未知类别（已删除）原样返回 id，空则空串；注册表异常回退内置映射。"""
    c = (category or "").strip()
    if not c:
        return ""
    try:
        from app import doc_categories
        return doc_categories.label_of(c)
    except Exception:
        return _SOURCE_TYPE_LABELS.get(c, c)


def _parse_category_filter(category: str) -> set[str]:
    """解析类别筛选参数：逗号分隔多选（空 → 空集=全部）。

    每个值须在动态类别注册表内，非法值抛 400；列表/计数/全量编号同口径。
    """
    raw = (category or "").strip()
    if not raw:
        return set()
    vals = {v.strip() for v in raw.split(",") if v.strip()}
    from app import doc_categories
    bad = vals - doc_categories.category_ids()
    if bad:
        raise HTTPException(status_code=400,
                            detail=f"非法类别筛选值: {', '.join(sorted(bad))}")
    return vals


def build_paragraph_no(meta: dict) -> str:
    """从候选 meta 组装完整章节/表格名称（paragraphNo）。

    id 取 clause_id / table_id / figure_id 之一；title 为切块标题（向量库入库时写入）。
    规则：id 与 title 均有且 title 未以 id 开头 → "{id} {title}"，否则去重取其一。
    例：clause_id="3.1.1", title="结构型式代号" → "3.1.1 结构型式代号"；
        table_id="表8", title="表8" → "表8"（去重）。
    """
    m = meta or {}
    pid = (m.get("clause_id") or m.get("table_id") or m.get("figure_id") or "").strip()
    title = (m.get("title") or "").strip()
    if pid and title:
        if title == pid or title.startswith(pid):
            return title
        return f"{pid} {title}"
    return pid or title


def effective_page_num(page_num) -> int:
    """候选页码归一化：约定 page_num=0 ≡ page_num=1。

    切块 meta 的 page_num=0 表示「未显式标注页码」（如文档级/封面切块），
    但其物理位置即源文件第一页，语义与 page_num=1 一致。为避免页码为空
    导致页面图片直链（oss_url）缺失、对外页码返参空缺，context 候选与
    /api/query used_sources 的对外返参及页面图片解析统一经本函数把
    0/负数/缺失归一为 1。仅 L1_hint 虚拟候选（结构化查表命中、无物理
    页码）保留 0 且不附加 oss_url。
    """
    try:
        p = int(page_num or 0)
    except (TypeError, ValueError):
        p = 0
    return p if p > 0 else 1


# standard_code / 规范化文件名 → 源文件签名直链 的按库缓存（60s TTL）。
# 签名 URL 有效期默认 1 年，短 TTL 缓存不影响可用性，避免每请求重载整份 registry。
_FILE_URL_IDX_CACHE: dict[str, tuple[float, dict[str, str], dict[str, str]]] = {}
_FILE_URL_IDX_TTL = 60.0
_FILE_URL_IDX_LOCK = threading.Lock()


def _build_file_url_index(kb_id: str = "") -> tuple[dict[str, str], dict[str, str]]:
    """构建 (code_map, name_map)：standard_code / 规范化文件名 → 源文件签名直链。

    - 带 60s TTL 缓存，避免每请求重载 registry（高并发承载关键）。
    - 同 code / 同文件名多条记录：优先取带 oss_key/oss_url 的登记记录（构建产物记录常缺 URL）。
    - code 可能因历史误推断错配，故同时按文件名建索引，fileUrl 解析优先用文件名匹配。
    """
    key = (kb_id or "").strip()
    now = time.time()
    with _FILE_URL_IDX_LOCK:
        ent = _FILE_URL_IDX_CACHE.get(key)
        if ent and (now - ent[0]) < _FILE_URL_IDX_TTL:
            return ent[1], ent[2]
    try:
        entries = _load_registry_scoped(key or None)
    except Exception:
        entries = []

    def _has_url(e: dict) -> bool:
        return bool(_entry_oss_key(e) or (e.get("oss_url") or "").strip())

    best_by_code: dict[str, dict] = {}
    best_by_name: dict[str, dict] = {}
    for e in entries:
        if not isinstance(e, dict):
            continue
        code = (e.get("standard_code") or "").strip()
        if code:
            cur = best_by_code.get(code)
            if cur is None or (_has_url(e) and not _has_url(cur)):
                best_by_code[code] = e
        for v in (_reg_basename(e.get("file_path")), _reg_basename(e.get("oss_key"))):
            nk = _norm_file_key(v)
            if not nk:
                continue
            cur = best_by_name.get(nk)
            if cur is None or (_has_url(e) and not _has_url(cur)):
                best_by_name[nk] = e

    code_map: dict[str, str] = {}
    for code, e in best_by_code.items():
        url = _fresh_oss_url(e) or (e.get("oss_url") or "").strip()
        if url:
            code_map[code] = url
    name_map: dict[str, str] = {}
    for nk, e in best_by_name.items():
        url = _fresh_oss_url(e) or (e.get("oss_url") or "").strip()
        if url:
            name_map[nk] = url
    with _FILE_URL_IDX_LOCK:
        _FILE_URL_IDX_CACHE[key] = (now, code_map, name_map)
    return code_map, name_map


def resolve_file_url(meta: dict, standard_code: str = "", kb_id: str = "") -> str:
    """解析候选切块所属源文件的签名直链（fileUrl）。

    优先按规范化文件名（meta.file_name / meta.oss_key basename）匹配，回退 standard_code，
    规避历史 standard_code 误推断错配导致的错链。无匹配返回 ""。
    """
    code_map, name_map = _build_file_url_index(kb_id)
    m = meta or {}
    for v in (_reg_basename(m.get("file_name")), _reg_basename(m.get("oss_key"))):
        nk = _norm_file_key(v)
        if nk and nk in name_map:
            return name_map[nk]
    sc = (standard_code or m.get("standard_code") or "").strip()
    if sc and sc in code_map:
        return code_map[sc]
    return ""


def lookup_block_title(kb_id: str, standard_code: str, clause_id: str = "", table_id: str = "") -> str:
    """从作用域 page_index 查条款/表格标题（供 L1_hint 虚拟候选补 paragraphNo）。

    虚拟候选不带 meta.title，用其在库内的 clause_id/table_id 回查标题；失败返回 ""。
    """
    try:
        kb = _scoped_kb(kb_id)
        if not kb or not standard_code:
            return ""
        if clause_id:
            c = kb.clause_index.get((standard_code, clause_id))
            if c is not None:
                return getattr(c, "title", "") or ""
        if table_id:
            t = kb.table_index.get((standard_code, table_id))
            if t is not None:
                return getattr(t, "title", "") or ""
    except Exception:
        pass
    return ""


def refresh_oss_urls(full: bool | None = None) -> dict:
    """刷新 registry 中所有源文件的 OSS 签名 URL（不重建知识库）。

    对每个有 oss_key 或可解析出 key 的条目，重新生成签名 URL 并写回 registry。
    返回统计信息。

    刷新范围（按 embedding 版本自动判定，可用 full 显式覆盖）：
    - v3（默认 full=None → False）：跳过本地文件构建的条目（无 oss_key/oss_url
      → skipped），保持「仅刷新 OSS 链接文件」的语义；
    - v4（full=None → True）：知识库完全基于 OSS 链接构建，全量刷新——有
      oss_url 但解析不出 oss_key 的条目记 failed（不静默跳过），仅纯本地
      文件（无 oss_url）才计入 skipped。
    """
    import config as _cfg

    if full is None:
        full = _cfg.get_embed_version_suffix() == "_v4"

    bucket_name = _cfg.OSS_BUCKET
    access_key = _cfg.OSS_ACCESS_KEY
    access_secret = _cfg.OSS_ACCESS_SECRET
    endpoint = _cfg.OSS_ENDPOINT
    expires = _cfg.OSS_SIGNED_URL_EXPIRES

    if not all([bucket_name, access_key, access_secret]):
        logger.warning("[refresh-oss] OSS 未配置，跳过签名刷新")
        return {"refreshed": 0, "failed": 0, "skipped": 0, "error": "OSS 未配置"}

    try:
        import oss2
        auth = oss2.Auth(access_key, access_secret)
        bucket = oss2.Bucket(auth, endpoint, bucket_name)
    except Exception as e:
        logger.warning(f"[refresh-oss] OSS 连接失败: {e}")
        return {"refreshed": 0, "failed": 0, "skipped": 0, "error": str(e)}

    from app import kb_registry as _kbr
    _scope_kb = _kbr.get_active_id() or None  # 固定本次读-改-写作用域，避免中途切库读写错位
    with _registry_lock:
        reg_data = _load_registry_data(_scope_kb)
        if not reg_data.get("entries"):
            return {"refreshed": 0, "failed": 0, "skipped": 0}

        entries = reg_data.get("entries", [])
        refreshed = failed = skipped = removed_local = 0
        import re as _re
        stale_codes: list[str] = []

        kept_entries: list[dict] = []
        for entry in entries:
            # 优先用 oss_key，其次从 oss_url 解析
            oss_key = entry.get("oss_key", "") or _extract_oss_key_from_url(entry.get("oss_url", ""))
            if not oss_key:
                if full:
                    # v4 全量模式：纯本地残留（无 oss_url/oss_key，v3 时代本地上传）
                    # v4 知识库完全基于 OSS，这类记录直接从 registry 清理
                    stale_codes.append(entry.get("standard_code", ""))
                    removed_local += 1
                    continue
                skipped += 1
                continue

            # 图片溯源：为缺失 doc_id 的现有条目从 oss_key 补全（PROD/STANDARD_FILE/{docId}/...）
            if not entry.get("doc_id"):
                _m = _re.search(r"STANDARD_FILE/(\d+)/", oss_key)
                if _m:
                    entry["doc_id"] = _m.group(1)

            try:
                new_url = bucket.sign_url("GET", oss_key, expires)
                entry["oss_url"] = new_url
                # 同时存储 oss_key 以便下次刷新
                if not entry.get("oss_key"):
                    entry["oss_key"] = oss_key
                refreshed += 1
            except Exception as e:
                logger.debug(f"[refresh-oss] 签名失败 {oss_key}: {e}")
                failed += 1
            kept_entries.append(entry)

        # v4 全量模式：清掉纯本地残留记录
        if full and removed_local > 0:
            reg_data["entries"] = kept_entries
            logger.info(f"[refresh-oss] v4 清理 {removed_local} 条本地残留记录: {stale_codes[:10]}{'...' if len(stale_codes)>10 else ''}")

        if refreshed > 0 or removed_local > 0:
            _write_registry(reg_data, _scope_kb)
            # registry 变更后失效图片溯源 docId 索引
            try:
                from knowledge_base.page_snapshot_service import invalidate_registry_index
                invalidate_registry_index()
            except Exception:
                pass

    logger.info(f"[refresh-oss] 完成: {refreshed} 刷新, {failed} 失败, {skipped} 跳过, {removed_local} 清理本地残留")
    return {"refreshed": refreshed, "failed": failed, "skipped": skipped, "removed_local": removed_local}


def _write_manifest_records(records: dict) -> None:
    """manifest 双写：本地文件 + 应用库 KV（多端同步）"""
    with open(get_manifest_file(), "w", encoding="utf-8") as f_m:
        json.dump({"records": records}, f_m, ensure_ascii=False, indent=2)
    _kv_save(get_kv_key_manifest(), {"records": records})


# ─── doc_meta 持久化 ──────────────────────────────────────────────────────────
# 并行构建（批量重建 / OSS 并行导入）下多线程会对 doc_meta 做「读-改-写」，
# 用可重入锁把整个临界区包住，避免后写者覆盖先写者写入的其它文档状态。
# 用 RLock：_do_rebuild 在持锁临界区内还会调用 _save_doc_meta（同线程再次持锁）。
_doc_meta_lock = threading.RLock()


def _set_wiki_auto(codes, enabled: bool, kb_id: str = "") -> None:
    """置「入库时构建 Wiki」开关（doc_meta.wiki_auto，缺省视为 True）。

    False＝解析成功后不自动入队 Wiki，且周期 sync_sources 也跳过该文档；
    显式构建（wiki/build）会清除开关恢复自动维护。codes=None 表示库内全部文档。
    必须走 doc_meta「文件+KV」双写：仅写 KV 会被「KV∪文件」合并从本地文件回种旧开关。
    """
    changed = False
    with _doc_meta_lock:
        meta = _load_doc_meta_scoped(kb_id)
        targets = list(meta.keys()) if codes is None else list(codes)
        for c in targets:
            m = meta.setdefault(c, {})
            if enabled:
                if m.get("wiki_auto") is False:
                    m.pop("wiki_auto", None)
                    changed = True
            elif m.get("wiki_auto") is not False:
                m["wiki_auto"] = False
                changed = True
        if changed:
            _save_doc_meta_scoped(meta, kb_id)
    if changed:
        _invalidate_meta_cache(_scoped_suffix_safe(kb_id))


def _enqueue_wiki_ingest(code: str, kb_id: str = "") -> None:
    """解析成功后立即入队 Wiki 构建（入库时构建）；失败由周期 sync_sources 兜底。"""
    from retrieval.wiki_contracts import resolve_scope
    from retrieval.wiki_router import create_services
    from retrieval.wiki_jobs import WikiJobs
    service = create_services(resolve_scope(kb_id))
    WikiJobs(service.repository, service.sources, service.gateway).enqueue([code], "ingest")


def _load_doc_meta() -> dict[str, dict]:
    # drop_keys=墓碑：已删 code 的 doc_meta 键不得经「KV∪文件」并集回种复活
    data = _load_meta_json(get_doc_meta_file(), get_kv_key_doc_meta(),
                           drop_keys=_tombstone_drop_keys(None))
    return data or {}


def _save_doc_meta(meta: dict[str, dict]) -> None:
    with _doc_meta_lock:
        with open(get_doc_meta_file(), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        _kv_save(get_kv_key_doc_meta(), meta)


def _doc_meta_entry(code: str, meta: dict, in_kb: bool) -> dict:
    e = meta.get(code, {})
    parse_status = e.get("parse_status", "completed" if in_kb else "pending")

    # 僵尸构建检测：parse_status="building" 但本进程无活跃构建线程，
    # 且已超过超时阈值 → 视为 Pod 重启/OOM 残留的僵尸状态，展示为 failed。
    # 多副本安全：若另一个 Pod 正在构建，_rebuild_started_at 会有近期时间戳。
    if parse_status == "building" and code not in _rebuild_locks:
        started = _rebuild_started_at.get(code, 0)
        if started == 0 or (time.monotonic() - started) > _STALE_BUILD_TIMEOUT:
            parse_status = "failed"
            e["error_msg"] = "构建中断（服务重启或超时），请重新触发解析"

    return {
        "enabled": e.get("enabled", True),
        "parse_status": parse_status,
        "slice_method": e.get("slice_method", "HrRAG"),
        "error_msg": e.get("error_msg", ""),
    }


# ─── 辅助工具 ─────────────────────────────────────────────────────────────────
def _load_registry() -> list[dict]:
    """加载当前活跃库 registry（含跨库归属过滤 + 删除墓碑剔除）。"""
    return _load_registry_data().get("entries", [])


def _load_registry_scoped(kb_id: str | None = None) -> list[dict]:
    """按外部指定 kb_id 加载 registry（空 → 当前活跃库，与 _load_registry 同口径）。

    供对外接口按库访问非活跃库（GET /files 文件清单、/document/download 指定 kb_id）；
    读写共用 _registry_scope 解析的同一 sfx（原子作用域），并应用归属过滤 + 墓碑剔除。
    kb_id 不存在时返回空列表（调用方自行决定 404 语义）。
    """
    kb_id = (kb_id or "").strip()
    try:
        return _load_registry_data(kb_id or None).get("entries", [])
    except ValueError:
        return []



def _scope_suffix(kb_id: str | None) -> str | None:
    """kb_id → 存储后缀；空/None → None（表示活跃库默认路径）；不存在 → ValueError（调用方转 404）。"""
    kb_id = (kb_id or "").strip()
    if not kb_id:
        return None
    from app import kb_registry
    entry = kb_registry.get_entry(kb_id)
    if not entry:
        raise ValueError(kb_id)
    return entry.get("suffix", "")


def _load_manifest_scoped(kb_id: str = "") -> dict[str, dict]:
    """按 kb_id 作用域读构建清单；kb_id 空 → 活跃库（与 _load_manifest 同口径）。不存在 → 空。"""
    try:
        sfx = _scope_suffix(kb_id)
    except ValueError:
        return {}
    if sfx is None:
        return _load_manifest()
    data = _load_meta_json(DATA_DIR / f"build_manifest{sfx}.json", f"build_manifest{sfx}",
                           drop_keys=_tombstone_drop_keys(sfx))
    return (data or {}).get("records", {})


def _load_doc_meta_scoped(kb_id: str = "") -> dict[str, dict]:
    """按 kb_id 作用域读文档元信息；kb_id 空 → 活跃库（与 _load_doc_meta 同口径）。不存在 → 空。"""
    try:
        sfx = _scope_suffix(kb_id)
    except ValueError:
        return {}
    if sfx is None:
        return _load_doc_meta()
    return _load_meta_json(DATA_DIR / f"doc_meta{sfx}.json", f"doc_meta{sfx}",
                           drop_keys=_tombstone_drop_keys(sfx)) or {}


def _scoped_kb(kb_id: str = ""):
    """按 kb_id 取 page_index 知识库对象；kb_id 空 → 活跃库默认单例。不存在 → None。

    非活跃库走 retriever.get_kb(suffix) 的作用域缓存（page_index{sfx}.json ∪ 云端分片），
    新建库尚未构建时降级为空 KB，保证文档列表按库独立、不混入其他库。
    """
    from retrieval.retriever import get_kb
    try:
        sfx = _scope_suffix(kb_id)
    except ValueError:
        return None
    try:
        return get_kb() if sfx is None else get_kb(sfx)
    except Exception:
        return None


def _scoped_kb_name(kb_id: str = "") -> tuple[str, str]:
    """返回 (kb_id, kb_name) 用于 /meta 头部展示；kb_id 空 → 活跃库。"""
    from app import kb_registry
    kb_id = (kb_id or "").strip()
    entry = kb_registry.get_entry(kb_id) if kb_id else kb_registry.get_active_entry()
    if not entry:
        return (kb_id or "hrrag", "HrRAG知识库")
    return (entry.get("id", kb_id or "hrrag"), entry.get("name", "") or "HrRAG知识库")


# ── 轻量作用域元信息（管理端计数/列表专用；不触发整库 page_index 加载）──
# 切换非活跃库时 get_kb(suffix) 会拉取该库全部分片全文（秒级）；而文件数量/清单
# 只需 code 集合与 index.json 轻量元数据。下列辅助经 retriever.list_scoped_doc_meta
# 走「本地 index ∪ 云端 keys」并集，云端精确且零分片全文加载，大幅提速切库。
_counts_backfill_spawned: set[str] = set()


def _scoped_suffix_safe(kb_id: str = "") -> str | None:
    """kb_id → 存储后缀（空 → None 活跃库；不存在 → None，调用方已先行 404 校验）。"""
    try:
        return _scope_suffix(kb_id)
    except ValueError:
        return None


def _maybe_backfill_counts(sfx: str | None, meta: dict[str, dict]) -> None:
    """旧索引缺 clause_count 时，后台一次性 reconcile 回填计数并落盘（不阻塞当前请求）。

    仅对本地分片（非 cloud_only）缺计数者触发；用 spawned 集合去重避免重复起线程。
    回填完成后失效轻量缓存，下次请求即从 index.json 直读计数（永久提速）。
    """
    key = "__active__" if sfx is None else f"sfx:{sfx}"
    if key in _counts_backfill_spawned:
        return
    need = any(("clause_count" not in (m or {}))
               for m in meta.values() if not (m or {}).get("cloud_only"))
    if not need:
        return
    _counts_backfill_spawned.add(key)

    def _run():
        try:
            from retrieval.retriever import _scoped_kb_path, invalidate_scoped_kb
            from knowledge_base.page_index_store import open_store, store_exists
            kb_path = _scoped_kb_path(sfx)
            if store_exists(kb_path):
                store = open_store(kb_path)
                if store.reconcile_index() > 0:
                    invalidate_scoped_kb(sfx)
                    logger.info(f"[kb-list] index 计数后台回填完成（suffix={sfx!r}）")
        except Exception as e:
            logger.warning(f"[kb-list] index 计数后台回填失败（忽略）: {e}")
        finally:
            _counts_backfill_spawned.discard(key)

    threading.Thread(target=_run, daemon=True, name="kb-counts-backfill").start()


def _scoped_doc_meta(kb_id: str = "") -> dict[str, dict]:
    """{code: 轻量元信息}（本地 index ∪ 云端 keys，云端精确）；顺带触发旧索引计数后台回填。"""
    from retrieval.retriever import list_scoped_doc_meta
    sfx = _scoped_suffix_safe(kb_id)
    meta = list_scoped_doc_meta(sfx)
    try:
        _maybe_backfill_counts(sfx, meta)
    except Exception:
        pass
    return meta


def _scoped_routes_count(kb_id: str = "") -> int:
    """属性路由规则数（轻量，取自 index.json；按 kb_id 作用域）。"""
    from retrieval.retriever import scoped_routes_count
    try:
        return scoped_routes_count(_scoped_suffix_safe(kb_id))
    except Exception:
        return 0


def _load_manifest() -> dict[str, dict]:
    # drop_keys=墓碑：已删 code 的构建记录不得经「KV∪文件」并集回种复活
    data = _load_meta_json(get_manifest_file(), get_kv_key_manifest(),
                           drop_keys=_tombstone_drop_keys(None))
    return (data or {}).get("records", {})


def _count_simple_rag_chunks(code: str, suffix: str | None = None) -> int:
    """轻量统计 SimpleRAG 向量库中指定标准的切块数（仅取 id，不拉文档内容）。

    suffix 非 None 时按该库后缀定位向量表（作用域统计）；None → 活跃库默认口径。
    """
    try:
        from vector_store import get_vector_store
        from config import SIMPLE_RAG_COLLECTION
        store = get_vector_store(None, collection_name=SIMPLE_RAG_COLLECTION, suffix=suffix)
        result = store.get(where={"standard_code": code}, include=[])
        return len(result.get("ids", []) or [])
    except Exception as e:
        logger.debug(f"统计 SimpleRAG 切块数失败 {code}: {e}")
        return 0


def _count_main_rag_chunks(code: str) -> int:
    """轻量统计主向量库（pvc_u_clauses）中指定标准的分块数：
    仅计 clause/table/figure（document 摘要块不计入展示口径）。
    用于内存 KB（page_index）缺失该标准时的兜底计数，避免列表分块数显示 0
    （向量库有数据时问答本就可用，展示口径必须与之一致）。"""
    try:
        from vector_store import get_vector_store
        store = get_vector_store(None, collection_name="pvc_u_clauses")
        result = store.get(where={"standard_code": code}, include=["metadatas"])
        ids = result.get("ids", []) or []
        metas = result.get("metadatas") or []
        if metas and len(metas) == len(ids):
            n = sum(1 for m in metas if (m or {}).get("type") in ("clause", "table", "figure"))
            if n:
                return n
        return len(ids)
    except Exception as e:
        logger.debug(f"统计主向量库分块数失败 {code}: {e}")
        return 0


def _fmt_size(b: int) -> str:
    if b >= 1024 * 1024:
        return f"{b / 1024 / 1024:.2f} MB"
    if b >= 1024:
        return f"{b / 1024:.1f} KB"
    return f"{b} B"


def _fix_cjk_encoding(name: str) -> str:
    """尝试修复文件名中的 CJK 编码乱码。
    若名字已含有效中文字符则直接返回；
    否则尝试将 cp437/latin-1 错误解码的字节重新以 GBK 解码。
    适用于修复 python-multipart 或 zipfile 对非 UTF-8 文件名的错误解码。
    """
    # 已含 CJK 基本区字符，认为已正确解码
    if any('\u4e00' <= ch <= '\u9fff' for ch in name):
        return name
    # 依次尝试 cp437 和 latin-1 回转字节序列，再以 GBK 解码
    for src_enc in ('cp437', 'latin-1'):
        try:
            raw = name.encode(src_enc)
            decoded = raw.decode('gbk')
            if any('\u4e00' <= ch <= '\u9fff' for ch in decoded):
                return decoded
        except (UnicodeDecodeError, UnicodeEncodeError):
            continue
    return name


def _beijing_now_str() -> str:
    """返回当前北京时间 ISO 字符串（含时区信息），可直接存入 JSON"""
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def _fmt_dt(iso: str) -> str:
    """将 ISO 时间字符串格式化为可读北京时间，自动处理时区转换"""
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is not None:
            # 有时区信息 → 转换为北京时间（UTC+8）
            dt = dt.astimezone(timezone(timedelta(hours=8)))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso


# ─── Pydantic 模型 ────────────────────────────────────────────────────────────
class KBMeta(BaseModel):
    kb_id: str
    name: str
    total_files: int
    total_chunks: int
    total_clauses: int
    total_tables: int
    total_routes: int
    slice_method: str
    engine: str
    owner: str
    creator: str
    created_at: str
    updated_at: str


class KBDocument(BaseModel):
    code: str
    source_file: str
    title: str
    category: str
    # 文件类型标签（standard_files→标准文件 / brand_manual→品牌手册）：
    # 注册时按所在库类别打标，跨库迁移随文档平移保留原标签（品牌手册迁入
    # 标准文件库后仍显示「品牌手册」），与库类别解耦。
    doc_category: str = "standard_files"
    clause_count: int
    table_count: int
    figure_count: int
    page_count: int
    chunk_count: int
    slice_method: str
    enabled: bool
    parse_status: str   # completed | failed | pending | building
    file_type: str
    file_size: int
    file_size_str: str
    created_at: str
    updated_at: str
    error_msg: str
    oss_url: str = ""   # 源文件 OSS 链接（OSS 模式下下载直接使用该链接，为空表示仅本地存储）
    # 已发布 Wiki 卡片（共享 manifest 口径，5s TTL 缓存）：构建逐文件实时 publish，
    # 前端构建期间轻刷列表即可逐文件看到完成状态，不必等批次结束
    wiki_built: bool = False
    # 来源库（迁移/复制件打标）：非空时前端列表展示「来源: X」；
    # 删除保护亦据此识别共享物理文件，删目标副本不毁源库源文件
    source_kb_id: str = ""
    source_kb_name: str = ""
    # 引用迁移虚拟条目：数据在源库（search_refs 白名单），本库仅登记引用，
    # 零向量/分片搬运；只读，不参与物理批量操作，删除=移除引用
    is_ref: bool = False


class KBChunk(BaseModel):
    chunk_id: str
    chunk_type: str   # clause | table | figure
    title: str
    text: str
    page_num: int
    page_label: str = ""  # 印刷页码（如 "20"、"III"）


class EditChunkRequest(BaseModel):
    text: str


class SetSliceRequest(BaseModel):
    slice_method: str   # "HrRAG" | "SimpleRAG"


# ─── 后台重建 ─────────────────────────────────────────────────────────────────
_rebuild_locks: set[str] = set()
# 构建子进程句柄（code → Popen）：支持用户中断正在执行的构建
_rebuild_procs: dict[str, "subprocess.Popen"] = {}
# 构建子进程终止控制文件（code → Path）：子进程 VLM 分段边界读取，收到 terminate
# 优雅退出（清理临时分段文件）；OSS 导入终止时写入并配合 kill 兜底
_rebuild_control_files: dict[str, "Path"] = {}
# 构建线程句柄（code → Thread）：中断时 join 等待收尾，避免新旧线程竞态
_rebuild_threads: dict[str, "threading.Thread"] = {}
# 已请求取消的构建（code 集合）：_do_rebuild 检测到后跳过状态写入与回同步，
# 由新一轮构建接管（避免旧线程把新一轮的 building 状态覆盖为 failed）
_rebuild_cancelled: set[str] = set()
# 构建开始时间（code → monotonic timestamp）：用于检测僵尸构建
# （Pod OOM/重启后线程消失但 doc_meta 残留 building 状态）
_rebuild_started_at: dict[str, float] = {}
# 构建子进程最长运行时间（proc.wait 超时后 kill）：品牌手册大文件（数十~上百 MB、
# 上百页 VLM 逐页识别）在网关限速/重试退避下可能远超 30 分钟，旧硬编码 1800s
# 会在构建途中把子进程 kill 成 failed（SKF/NTN/INA 总耗时 1811s 撞 1800s 即此）。
# 放宽到可配置（默认 3600s），配合聚合并发封顶后构建可在阈值内跑完。
_BUILD_SUBPROCESS_TIMEOUT = int(os.environ.get("BUILD_SUBPROCESS_TIMEOUT", "3600"))
# 跨实例场景（多 Pod / 本地开发共用同一 PolarDB）依赖该时间门禁保护
# 其他实例上真实运行的构建（_rebuild_locks 仅进程级可见）。
# stale 锁接管阈值须 > 子进程超时（子进程被 kill 后锁才释放，接管才有意义）。
_STALE_BUILD_TIMEOUT = _BUILD_SUBPROCESS_TIMEOUT + 300


def _is_stale_building(entry: dict) -> bool:
    """building 新鲜度判定：仅当 building_since 缺失或超阈值才视为僵尸候选。

    跨实例安全：_rebuild_locks 是进程级的，多 Pod / 本地开发共用同一 PolarDB 时，
    实例 A 的巡检/启动清理感知不到实例 B 上真实运行的构建，会把 B 的进行中任务
    误改写为 failed 僵尸（实测：OSS 导入构建 SKF/NTN/INA 三文件期间被另一实例
    巡检 60s 内误杀）。故加时间门禁：单次构建最长 _STALE_BUILD_TIMEOUT 秒，
    阈值内一律视为「可能仍有实例在构建」而跳过清理。
    """
    since = (entry or {}).get("building_since") or ""
    if not since:
        return True  # 无开始时间戳（旧残留 / 升级前写入）→ 按原逻辑处理
    try:
        dt = datetime.fromisoformat(since)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
    except Exception:
        return True
    return (datetime.now(timezone.utc) - dt).total_seconds() > _STALE_BUILD_TIMEOUT
# 全局 KB 内存单例重载锁：并行构建成功后多线程会重置 retrieval._kb 并重载，
# 用该锁把「置空 → get_kb() → 分块数校验」段串行化，避免并发重载竞态。
_kb_reload_lock = threading.Lock()

# ─── 批量重新解析进度状态（类似 OSS 导入进度跟踪）─────────────────────────
_batch_rebuild_state: dict = {
    "running": False, "paused": False, "cancelled": False,
    "total": 0, "done": 0, "failed": 0, "skipped": 0,
    "current": "", "logs": [], "started_at": "", "finished_at": "",
    "heartbeat": 0.0, "terminate_at": 0.0, "targets": [], "kb_id": "",
}
_KV_KEY_BATCH_REBUILD_STATE = "batch_rebuild_state"
# 多 worker 部署（Linux 默认 workers=4）下进度状态只存在于执行 worker 的进程内存，
# GET status / POST 409 检查落到其他 worker 时会误判「没有进行中的任务」。
# 执行 worker 定期把 heartbeat（epoch 秒）随进度写入 KV；其他 worker 以
# 「KV running=True 且心跳新鲜」判断任务是否真的在执行（进程崩溃后心跳停更，
# 超过阈值即视为已中断，不再阻塞新任务发起）。
_BATCH_HEARTBEAT_INTERVAL = 15.0
_BATCH_HEARTBEAT_STALE = 90.0
# 批量重建并行化：进度状态累加锁 + 在飞文档集合（供 current 展示与终止参考）
_batch_rebuild_lock = threading.Lock()
_batch_active: set[str] = set()
# 批量重新解析「代际」：每次新任务启动与强制清理时自增。worker 线程启动时捕获
# 当前代际，挂死被强制清理后恢复的残留线程发现代际已变 → 视为孤儿，不再写
# 进度/状态（防止污染强制清理后发起的新任务）。
_batch_gen = 0
# 终止宽限期（秒）：请求终止后 worker 超过该时长仍未退出（线程挂在下载/
# 子进程等待/连接池等）→ 强制清理状态，避免 running=True 永久阻塞新任务
_BATCH_TERMINATE_GRACE = 120.0


def _batch_rebuild_kv_running() -> tuple[bool, dict | None]:
    """检查 KV 中是否有「其他 worker 正在执行」的批量重新解析。

    返回 (是否在新鲜执行中, KV 状态副本)。心跳缺失（旧版本写入）或超过
    _BATCH_HEARTBEAT_STALE 未更新 → 视为执行进程已崩溃/重启，判定不在执行。
    """
    try:
        saved = _kv_load(_KV_KEY_BATCH_REBUILD_STATE)
    except Exception:
        return False, None
    if not isinstance(saved, dict) or not saved.get("running"):
        return False, saved if isinstance(saved, dict) else None
    try:
        hb = float(saved.get("heartbeat") or 0.0)
    except Exception:
        hb = 0.0
    fresh = hb > 0 and (time.time() - hb) < _BATCH_HEARTBEAT_STALE
    return fresh, saved


def _batch_rebuild_clear_stuck_mem() -> bool:
    """自愈：内存 running=True 但已无存活的批量重建线程 → 复位残留状态。

    历史 bug：POST 端点把 running 置 True 并持久化后，若 to_build 为空
    （目标文档全部被「分块数>0」过滤或正在解析中）则不启动 worker 线程，
    running 永远无人复位 → 后续请求一直 409、进度窗常驻、终止也无效。
    线程名以 batch-rebuild- 开头（心跳线程为 batch-rebuild-heartbeat）。
    """
    try:
        _batch_rebuild_force_release_if_overdue()
    except Exception as e:
        logger.warning(f"[batch-rebuild] 终止超期强制释放检查失败（忽略）: {e}")
    if not _batch_rebuild_state.get("running"):
        return False
    alive = any(
        t.name.startswith("batch-rebuild-") and t.is_alive()
        for t in threading.enumerate()
    )
    if alive:
        return False
    with _batch_rebuild_lock:
        _batch_rebuild_state["running"] = False
        _batch_rebuild_state["paused"] = False
        _batch_rebuild_state["cancelled"] = False
        _batch_rebuild_state["current"] = ""
        _batch_rebuild_state["finished_at"] = _beijing_now_str()
        _batch_rebuild_state["heartbeat"] = 0.0
    logger.warning("[batch-rebuild] 检测到残留的 running 状态（无存活工作线程），已自动复位")
    return True


def _batch_rebuild_kv_stuck_reset() -> bool:
    """自愈：KV running=True 但心跳过期/缺失（写入进程已消失）→ 复位后返回 True。"""
    try:
        kv_fresh, saved = _batch_rebuild_kv_running()
        if saved and saved.get("running") and not kv_fresh:
            fixed = dict(saved)
            fixed.update({"running": False, "paused": False, "cancelled": False,
                          "current": "", "heartbeat": 0.0,
                          "finished_at": _beijing_now_str()})
            fixed.setdefault("logs", []).append("残留状态已自动清理（原执行进程已消失）")
            _kv_save(_KV_KEY_BATCH_REBUILD_STATE, fixed)
            logger.warning("[batch-rebuild] KV 残留 running 状态（心跳过期），已自动复位")
            return True
    except Exception as e:
        logger.warning(f"[batch-rebuild] KV 残留状态自愈失败（忽略）: {e}")
    return False


def _batch_cancel_request_ts() -> float:
    """终止请求最早发起时间（内存 terminate_at 与 KV ctrl cancel_at 取最小非零）；0=无终止请求。"""
    ts = 0.0
    try:
        ts = float(_batch_rebuild_state.get("terminate_at") or 0.0)
    except Exception:
        ts = 0.0
    try:
        ctrl = _kv_load(_KV_KEY_BATCH_REBUILD_CTRL)
        if isinstance(ctrl, dict):
            c = float(ctrl.get("cancel_at") or 0.0)
            if c > 0 and (ts == 0 or c < ts):
                ts = c
    except Exception:
        pass
    return ts


def _batch_rebuild_force_release_if_overdue() -> bool:
    """终止超期强制释放：worker 挂死超过宽限期仍未退出时强制清理状态。

    历史 bug：终止后若有 worker 线程挂死（OSS 下载无超时/子进程等待/连接池
    耗尽等），running=True 且线程存活，_batch_rebuild_clear_stuck_mem 不敢复位
    → 后续新任务永远 409、前端进度窗常驻（「再次重新解析还是弹出旧界面」）。
    此处超期后强制复位、回滚 building 文档，并用 _batch_gen 隔离残留线程。
    """
    global _batch_gen
    st = _batch_rebuild_state
    ts = _batch_cancel_request_ts()
    if not ts or (time.time() - ts) < _BATCH_TERMINATE_GRACE:
        return False
    changed = False
    if st.get("running"):
        targets = list(st.get("targets") or [])
        kb_id = (st.get("kb_id") or "").strip()
        with _batch_rebuild_lock:
            st["running"] = False
            st["paused"] = False
            st["cancelled"] = True  # 保留「已终止」语义供前端展示
            st["current"] = ""
            st["finished_at"] = _beijing_now_str()
            st["heartbeat"] = 0.0
            _batch_active.clear()
        _batch_gen += 1  # 孤儿化残留线程
        changed = True
        _batch_rebuild_log(
            f"终止超过 {_BATCH_TERMINATE_GRACE:.0f}s worker 仍未退出（疑似挂死），"
            f"强制清理批量重新解析状态（残留线程已孤儿化）"
        )
        # 回滚仍处于 building 的目标文档（与正常终止收尾同语义）
        try:
            if targets:
                dm = _load_doc_meta_scoped(kb_id)
                rolled = 0
                for c in targets:
                    if dm.get(c, {}).get("parse_status") == "building":
                        dm[c]["parse_status"] = "failed"
                        dm[c]["error_msg"] = "批量重新解析被终止（挂死任务强制清理）"
                        rolled += 1
                if rolled:
                    _save_doc_meta_scoped(dm, kb_id)
                    _invalidate_meta_cache(_scoped_suffix_safe(kb_id))
                    _batch_rebuild_log(f"强制清理已回滚 {rolled} 个 building 文档为失败")
        except Exception as e:
            logger.warning(f"[batch-rebuild] 强制清理回滚 building 文档失败（忽略）: {e}")
    # 多 worker：执行端挂死时其心跳可能仍往 KV 写 running=True，此处覆盖清理
    try:
        saved = _kv_load(_KV_KEY_BATCH_REBUILD_STATE)
        if isinstance(saved, dict) and saved.get("running"):
            fixed = dict(saved)
            fixed.update({"running": False, "paused": False, "cancelled": True,
                          "current": "", "heartbeat": 0.0,
                          "finished_at": _beijing_now_str()})
            fixed.setdefault("logs", []).append("终止超期，系统已强制清理残留状态")
            _kv_save(_KV_KEY_BATCH_REBUILD_STATE, fixed)
            changed = True
    except Exception as e:
        logger.warning(f"[batch-rebuild] 强制清理 KV 回写失败（忽略）: {e}")
    if changed:
        _batch_rebuild_persist()
    return changed


# 跨 worker 控制信号（pause/cancel）独立 KV 键：执行 worker 在文档边界检查点
# 与暂停等待循环中轮询读取；控制请求落到非执行 worker 时写入此键转发意图。
_KV_KEY_BATCH_REBUILD_CTRL = "batch_rebuild_ctrl"


def _batch_rebuild_save_ctrl(**flags) -> None:
    """写入跨 worker 控制信号（只更新传入的旗标，其余保留）。"""
    try:
        cur = _kv_load(_KV_KEY_BATCH_REBUILD_CTRL)
        cur = dict(cur) if isinstance(cur, dict) else {}
        cur.update(flags)
        _kv_save(_KV_KEY_BATCH_REBUILD_CTRL, cur)
    except Exception as e:
        logger.warning(f"[batch-rebuild] 控制信号写入 KV 失败（跨进程控制可能不生效）: {e}")


def _batch_rebuild_load_ctrl() -> dict:
    try:
        cur = _kv_load(_KV_KEY_BATCH_REBUILD_CTRL)
        return cur if isinstance(cur, dict) else {}
    except Exception:
        return {}


def _batch_rebuild_apply_remote_ctrl() -> None:
    """执行 worker 轮询控制信号 KV，把其他 worker 收到的暂停/终止转发到本地状态。

    本地状态仍是唯一事实源（暂停阻塞/终止 kill 子进程都只读本地旗标），
    远端信号只是「意图传递」；任务结束后残留信号由下一次任务启动时清除。
    """
    ctrl = _batch_rebuild_load_ctrl()
    if not ctrl:
        return
    st = _batch_rebuild_state
    if ctrl.get("cancel") and st.get("running") and not st.get("cancelled"):
        st["cancelled"] = True
        st["paused"] = False
        st["terminate_at"] = st.get("terminate_at") or time.time()
        # 本 worker 即执行端：立即 kill 在飞构建子进程（与 terminate 端点同逻辑）
        for _c, _p in list(_rebuild_procs.items()):
            if _p is not None and _p.poll() is None:
                try:
                    _p.kill()
                except Exception:
                    pass
        _batch_rebuild_log("收到终止信号（来自其他服务进程），正在终止构建")
    elif ctrl.get("pause") and st.get("running") and not st.get("paused"):
        st["paused"] = True
        _batch_rebuild_log("收到暂停信号（来自其他服务进程）")
    elif ctrl.get("pause") is False and st.get("running") and st.get("paused"):
        st["paused"] = False
        _batch_rebuild_log("收到继续信号（来自其他服务进程）")


def _batch_rebuild_wait_if_paused() -> bool:
    """批量重新解析的暂停/终止检查点（worker 每处理一个文档前调用）。

    暂停期间阻塞等待（每 2s 轮询一次跨 worker 控制信号，其他进程收到的
    继续/终止指令也能生效）；被终止时返回 False，由调用方回滚未处理文档并退出。
    """
    _last_ctrl = 0.0
    while True:
        now = time.time()
        if now - _last_ctrl >= 2.0:
            _last_ctrl = now
            try:
                _batch_rebuild_apply_remote_ctrl()
            except Exception:
                pass
        if not (_batch_rebuild_state.get("paused") and not _batch_rebuild_state.get("cancelled")):
            break
        _batch_rebuild_state["current"] = "（已暂停）"
        time.sleep(0.5)
    return not _batch_rebuild_state.get("cancelled")


def _batch_rebuild_persist() -> None:
    """将批量重建进度写入 KV（多端可见）"""
    try:
        _kv_save(_KV_KEY_BATCH_REBUILD_STATE, dict(_batch_rebuild_state))
    except Exception as e:
        logger.warning(f"[batch-rebuild] 进度持久化失败（忽略）: {e}")


def _batch_rebuild_log(msg: str) -> None:
    _batch_rebuild_state["logs"].append(msg)
    if len(_batch_rebuild_state["logs"]) > 200:
        del _batch_rebuild_state["logs"][:-200]
    logger.info(f"[batch-rebuild] {msg}")


def _sync_rebuild_meta_to_kv(kb_id: str = "") -> None:
    """构建完成后回同步本地文件到应用库 KV（多端可见）

    不能直接用本地文件覆盖 KV——多端场景 KV 可能含其他端的条目
    （OSS 导入/其他实例上传），而子进程写入的文件可能不含（容器重启后
    文件丢失重写）。按 key 合并：同 code 以本地文件为准（刚构建的最新状态），
    KV 独有条目保留追加，再双写两侧。

    作用域原子化：进入即固定目标库 kb_id（空 → 活跃库），读文件/读 KV/回写共用
    同一 sfx；合并结果再经归属过滤 + 墓碑剔除，避免把异库/已删条目并回本库。
    """
    from app import kb_registry as _kbr
    kb_id = (kb_id or "").strip()
    _scope_kb = kb_id or (_kbr.get_active_id() or None)
    file, kv_key, sfx, owner = _registry_scope(_scope_kb)
    with _registry_lock:
        reg_data = _load_meta_file_only(file)
        if reg_data:
            kv_reg = _kv_load(kv_key) or {"entries": []}
            kv_map = {e.get("standard_code", ""): e
                      for e in kv_reg.get("entries", []) if e.get("standard_code")}
            file_map = {e.get("standard_code", ""): e
                        for e in reg_data.get("entries", []) if e.get("standard_code")}
            merged_entries = list(reg_data.get("entries", []))
            kv_only = [e for c, e in kv_map.items() if c not in file_map]
            if kv_only:
                merged_entries.extend(kv_only)
                logger.info("[rebuild] 回同步保留 KV 独有条目 %d 条（本地文件不含，可能为其他端写入）",
                            len(kv_only))
            # 归属过滤 + 墓碑剔除：清洗异库污染与已删条目（跨库污染防护）
            keep = _keep_entry_for(owner, sfx)
            merged_entries = [e for e in merged_entries if keep(e)]
            _write_registry({"version": reg_data.get("version", "1.0"),
                             "entries": merged_entries}, _scope_kb)
    # manifest 与 registry 同 sfx（子进程经 HRRAG_KB_SCOPE 写入目标库后缀文件）
    manifest_data = _load_meta_file_only(DATA_DIR / f"build_manifest{sfx}.json")
    if manifest_data:
        kv_mf = _kv_load(f"build_manifest{sfx}") or {"records": {}}
        merged_records = dict(kv_mf.get("records", {}))
        merged_records.update(manifest_data.get("records", {}))
        # 墓碑剔除：构建期间被删除的 code，子进程陈旧 manifest 不得回种复活
        _tomb = _tombstone_drop_keys(sfx)
        if _tomb:
            merged_records = {k: v for k, v in merged_records.items() if k not in _tomb}
        _write_manifest_records_scoped(merged_records, _scope_kb)


def _ensure_registry_entry(code: str, final_code: str, snapshot: dict | None, kb_id: str = "") -> None:
    """构建结束后校验 registry 条目未被丢弃，缺失则用构建开始时的快照回补。

    sync_registry 仅保留「扫描到 / oss_url 非空 / 有构建历史 / 新上传」条目，
    历史版本曾把新上传本地文件（OSS 持久化失败、首次构建未完成）在构建子进程
    中整条丢弃，导致文档列表丢失文档大小/创建日期/更新日期（只能走 KB 补齐
    分支显示空值）。此处作为最后保险：无论何种原因丢条目都能回补。
    """
    if not snapshot:
        return
    from app import kb_registry as _kbr
    kb_id = (kb_id or "").strip()
    _scope_kb = kb_id or (_kbr.get_active_id() or None)
    _file, _kv, _sfx, owner = _registry_scope(_scope_kb)
    with _registry_lock:
        # 墓碑守卫：构建期间该文档被删除（另一副本/另一请求）时，绝不能用
        # 构建前的旧快照回补——否则删除被撤销且墓碑被清（删后复活根因之一）。
        _tomb = _load_tombstones(_sfx or "")
        if code in _tomb or final_code in _tomb:
            logger.info(f"[rebuild] {final_code} 存在删除墓碑，跳过 registry 快照回补")
            return
        reg_data = _load_registry_data(_scope_kb)
        entries = list((reg_data or {}).get("entries", []))
        codes = {code, final_code}
        if any(e.get("standard_code") in codes for e in entries):
            return
        entry = dict(snapshot)
        entry["standard_code"] = final_code
        if owner and not (entry.get("kb_id") or "").strip():
            entry["kb_id"] = owner  # 落归属库章
        entry["updated_at"] = datetime.now(timezone.utc).isoformat()
        entries.append(entry)
        _write_registry({"version": (reg_data or {}).get("version", "1.0"), "entries": entries}, _scope_kb)

    logger.warning(
        f"[rebuild] registry 条目 {final_code} 在构建期间被丢弃，已用快照回补"
        "（保留文档大小/上传时间）")


def _heal_registry_entry(code: str, std, file_size: int, uploaded_iso: str, file_path: str = "", kb_id: str = "") -> None:
    """registry 缺失条目自愈：KB 有数据但 registry 无记录时回补最小条目（双写 KV）。

    仅在列表补齐分支命中（条目确实缺失）时触发；回补后后续列表走正常
    registry 路径，文档大小/创建日期/更新日期不再永久空白。

    必须按调用方（列表请求）的 kb_id 作用域回补：否则非活跃库的孤儿会被写入
    全局活跃库 registry（重新引入跨库污染），且目标库始终缺该条目 → 每次列表
    请求重复自愈、日志刷屏。kb_id 空时回退活跃库（与列表默认口径一致）。
    """
    try:
        _scope_kb = (kb_id or "").strip() or None
        _file, _kv, _sfx, owner = _registry_scope(_scope_kb)
        from app import kb_registry as _kbr_selfheal
        with _registry_lock:
            # 墓碑守卫：该 code 已被用户删除（各副本本地 page_index 陈旧残留造成的
            # "孤儿"），绝不能自愈回补——否则删除后每次列表请求都复活（删不掉的根因）。
            if code in _load_tombstones(_sfx or ""):
                logger.info(f"[kb-list] code {code} 存在删除墓碑，跳过 registry 自愈")
                return
            reg_data = _load_registry_data(_scope_kb) or {"entries": []}
            entries = list(reg_data.get("entries", []))
            if any(e.get("standard_code") == code for e in entries):
                return
            # std 可为 StructuredStandard 对象或轻量 index 元信息 dict（两者均只有
            # source_file/title/category 被用到），统一取字段避免依赖完整分片对象。
            def _f(name: str) -> str:
                if isinstance(std, dict):
                    return std.get(name, "") or ""
                return getattr(std, name, "") or ""
            entries.append({
                "file_path": file_path or _f("source_file") or "",
                "standard_code": code,
                "title": _f("title"),
                "level1": "", "level2": "", "level3": "", "level4": "",
                "category": _f("category"),
                # 自愈回补按当前库类别打标（孤儿文档从未迁移，库类别即其类型）
                "doc_category": _kbr_selfheal.get_category(_scope_kb),
                "file_hash": "", "file_size": file_size,
                "status": "built", "last_built": "",
                "error_msg": "", "aliases": [],
                "oss_url": "", "uploaded_at": uploaded_iso or "",
                "kb_id": owner or "",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            _write_registry({"version": reg_data.get("version", "1.0"), "entries": entries}, _scope_kb)
        logger.warning(f"[kb-list] registry 缺失条目 {code} 已自愈回补（file_size={file_size}）")
    except Exception as e:
        logger.warning(f"[kb-list] registry 条目自愈失败（忽略）: {e}")



def _do_rebuild(code: str, source_file: str, parallel_slots: int = 1, kb_id: str = "",
                progress_hook: Optional[Callable[[str], None]] = None) -> str:
    """后台线程：执行 build_kb.py --files {source_file}

    支持用户中断（_cancel_rebuild）：被取消的构建跳过状态写入与 KV 回同步，
    由新一轮构建接管状态管理。

    Args:
        parallel_slots: 文档级并行构建槽位数（批量重建 / OSS 并行导入的并发数）。
            >1 时把 VLM/Embedding 速率类参数按槽位均分注入子进程，使 K 个并行
            子进程的聚合并发 ≈ 全局预算（避免叠加超出模型 RPM）。=1 时与原行为一致。
        kb_id: 目标知识库 ID（非空时全程按该库作用域构建，不依赖也不切换全局
            活跃库；通过 HRRAG_KB_SCOPE 环境变量传递给构建子进程）。为空 → 活跃库。
        progress_hook: 构建子进程 stdout 行级实时回调（可选）。流式读取子进程
            输出逐行回调，OSS 导入侧据此把页级构建进度回写导入进度日志，
            解决大文件构建期间「长时间无任何进展」的可见性问题。
    """
    kb_id = (kb_id or "").strip()
    _rebuild_started_at[code] = time.monotonic()
    _my_started = _rebuild_started_at[code]
    # 起始置 building：load→改→save 整段加锁，避免并行构建互相覆盖状态
    with _doc_meta_lock:
        meta = _load_doc_meta_scoped(kb_id)
        meta.setdefault(code, {})["parse_status"] = "building"
        meta[code]["error_msg"] = ""
        # building 起始时间戳：僵尸判定（巡检/启动清理）的时间门禁依据，
        # 保护其他实例上真实运行的构建不被跨实例误杀
        meta[code]["building_since"] = _beijing_now_str()
        _save_doc_meta_scoped(meta, kb_id)
    proc = None
    cancelled = False
    _meta_locked = False
    final_code = code  # code 对齐后 KB 实际使用的 code（上传进度钩子按此查最终状态）
    # registry 条目快照：构建子进程的 sync_registry 可能丢弃新上传条目（历史 bug），
    # finally 中校验缺失时用快照回补，保证文档大小/上传时间不丢
    try:
        _reg_entry_snapshot = next(
            (e for e in _load_registry_scoped(kb_id) if e.get("standard_code") == code), None)
    except Exception:
        _reg_entry_snapshot = None
    build_t0 = time.monotonic()
    logger.info(f"[rebuild] 开始构建：{code}（{Path(source_file).name}）")
    # ── 云端持久化后本地副本兜底：本地源文件缺失（Pod 重建/构建后已清理）
    #    时从 registry oss_url 下载暂存，构建完成自动删除（源以 OSS 为准）
    _src_path = Path(source_file)
    _tmp_download = False
    if not _src_path.exists():
        _entry = next((e for e in _load_registry_scoped(kb_id) if e.get("standard_code") == code), None)
        _oss_url = (_entry or {}).get("oss_url", "") or ""
        if _oss_url:
            try:
                _download_file_to_path(_oss_url, _src_path)
                _tmp_download = True
                logger.info(f"[rebuild] 本地源文件缺失，已从 OSS 下载暂存：{_src_path.name}")
            except Exception as e:
                logger.warning(f"[rebuild] 从 OSS 下载源文件失败（按原路径继续，可能构建失败）: {e}")
    try:
        # PDF 魔数预检：源文件为透明加密产物或损坏文件时（文件头非 %PDF-），
        # 若配置了解密服务（DECRYPT_API_BASE）先尝试自动解密并原地覆写；仍无法解密才快速失败，
        # 给出一致、可行动的真实原因（避免子进程秒失败 + 并行构建下
        # build_failures{sfx}.json 互相覆盖导致错误时对时错；临时副本由下方
        # finally 统一清理，失败状态由 except 分支统一落盘）。
        if str(source_file).lower().endswith(".pdf") and _src_path.exists() and not _pdf_magic_ok(_src_path):
            if _decrypt_local_pdf(_src_path):
                logger.info(f"[rebuild] 加密源文件已经解密服务自动解密，继续构建：{_src_path.name}")
            else:
                raise RuntimeError(
                    "源文件无法解析（文件头非 %PDF，疑似被企业加密系统透明加密或已损坏，"
                    "解密服务未能解密）：请在本机解密/另存为未加密 PDF 后重新上传，直接重试无效")
        build_script = Path(__file__).parent.parent.parent / "build_kb.py"
        # 从 KV 读取构建参数，注入子进程环境变量（按并行槽位均分速率类参数）
        from app.build_config import get_build_env_vars, get_build_config
        build_params = get_build_config(refresh=True)
        child_env = os.environ.copy()
        child_env.update(get_build_env_vars(parallel_slots))
        child_env["HRRAG_WIKI_MANAGED"] = "1"
        if kb_id:
            # 构建子进程定向到目标库：get_embed_version_suffix 优先读该 env，
            # 使 registry/page_index/manifest/向量表全部落到目标库后缀（不切换全局活跃库）
            child_env["HRRAG_KB_SCOPE"] = kb_id
        # 权威标准号注入：OSS 暂存/上传文件名带毫秒时间戳前缀，且把标准号里的空格、
        # 斜杠替换成下划线或短横（JB/T 9010-2025 → 1790074093848_JB_T_9010-2025.pdf）。
        # build_kb.py 的 _infer_entry_from_filename 会把时间戳前 5 位误当标准号，导致
        # 「所有文件都构建成 GB/T 17900」——子进程 returncode=0、日志「成功 1/1」，但目标
        # 文档永远进不了知识库（前端「解析成功但未进入知识库，请重试」）。单文件重建时
        # 主进程已知正确 code，直接下发覆盖，杜绝文件名推断错误。
        if code:
            child_env["HRRAG_FORCE_STD_CODE"] = code
            _force_title = (_reg_entry_snapshot or {}).get("title") or ""
            if _force_title:
                child_env["HRRAG_FORCE_STD_TITLE"] = str(_force_title)
        # per-code 终止控制文件：子进程 VLM 分段边界读取（FULL_REBUILD_CONTROL），
        # 收到 terminate 优雅退出并清理临时分段文件；kill 作为快速兜底
        _ctrl_path = Path(__file__).parent.parent.parent / "data" / f".rebuild_control_{_safe_ctrl_name(code)}"
        try:
            _ctrl_path.parent.mkdir(parents=True, exist_ok=True)
            _ctrl_path.write_text("run", encoding="utf-8")
            child_env["FULL_REBUILD_CONTROL"] = str(_ctrl_path)
            _rebuild_control_files[code] = _ctrl_path
        except Exception as _ce:
            logger.warning(f"[rebuild] {code} 控制文件创建失败（终止依赖 kill 兜底）: {_ce}")
        _split_keys = ("VLM_MAX_WORKERS", "VLM_PAGE_DELAY", "VLM_RPM_LIMIT",
                       "EMBED_MAX_WORKERS", "EMBED_RPM_LIMIT")
        logger.info(f"[rebuild] 构建参数（KV，全局聚合预算）: {build_params}")
        logger.info(
            f"[rebuild] parallel_slots={parallel_slots}，全局预算按槽均分后子进程预算"
            f"（聚合≈配置值）: "
            + ", ".join(f"{k}={child_env.get(k)}" for k in _split_keys)
        )
        # 整文件超时改「动态兜底」：分段构建后不再用固定值对整个文件限时（大文件
        # 段数多总时长必然超阈），改为按 段数×单段限时×安全系数 估算并以
        # _BUILD_SUBPROCESS_TIMEOUT 为下限；单段限时保证子进程不在单段 hang，
        # 整文件超时仅作防僵死兜底。
        _seg_pages = max(1, int(build_params.get("vlm_segment_pages", 100) or 100))
        _seg_to = float(build_params.get("vlm_segment_timeout", 600) or 0)
        _dyn_timeout = float(_BUILD_SUBPROCESS_TIMEOUT)
        try:
            # 页数探测委托隔离子进程（pdf_native_worker）：重建流程运行在 API 主
            # 进程内，fitz.open 直接打开损坏 PDF 可能触发 SIGSEGV 杀死整个服务
            # （退出码 139，try/except 捕不到）；失败时跳过动态超时估算即可。
            from knowledge_base.pdf_native_worker import run_pdf_op as _run_pdf_op
            _npages = _run_pdf_op("page_count", (str(source_file),), timeout=60.0)
            if _npages:
                _npages = int(_npages)
                if _seg_to > 0 and _npages > _seg_pages:
                    _nseg = (_npages + _seg_pages - 1) // _seg_pages
                    _dyn_timeout = max(_dyn_timeout, _nseg * _seg_to * 1.5 + 600)
                logger.info(
                    f"[rebuild] {code} 页数={_npages}，整文件兜底超时={_dyn_timeout:.0f}s"
                    f"（单段限时 {_seg_to:.0f}s）")
        except Exception:
            pass
        proc = subprocess.Popen(
            # -u：子进程 stdout 无缓冲，页级/段级进度日志实时到达 progress_hook
            # （否则管道块缓冲按 8KB 攒批发送，前端进度严重滞后）
            [sys.executable, "-X", "utf8", "-u", str(build_script), "--files", source_file],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=child_env,
        )
        _rebuild_procs[code] = proc
        # ── 流式读取子进程输出（修复「长时间无任何进展」）──
        # 旧 communicate() 在子进程结束才一次性收输出：品牌手册/大文件构建数十
        # 分钟期间主进程拿不到任何中间输出，前端进度停在「构建中」无法区分
        # 「活着但慢」与「死卡」。改为两个守护线程流式 readline 收集，stdout
        # 行经 progress_hook 实时回调（OSS 导入侧据此推送页级进度到导入日志）。
        _out_lines: list[str] = []
        _err_lines: list[str] = []

        # Windows 输出可能是 GBK 编码，优先尝试 UTF-8，失败则用 GBK
        def _decode(b: bytes) -> str:
            for enc in ("utf-8", "gbk", "gb18030", "latin-1"):
                try:
                    return b.decode(enc)
                except Exception:
                    pass
            return b.decode("latin-1")

        def _drain(stream, sink: list[str], hook) -> None:
            try:
                for raw in iter(stream.readline, b""):
                    line = _decode(raw).rstrip("\r\n")
                    sink.append(line)
                    if hook is not None:
                        try:
                            hook(line)
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        _th_out = threading.Thread(
            target=_drain, args=(proc.stdout, _out_lines, progress_hook), daemon=True)
        _th_err = threading.Thread(
            target=_drain, args=(proc.stderr, _err_lines, None), daemon=True)
        _th_out.start()
        _th_err.start()
        try:
            proc.wait(timeout=_dyn_timeout)
        except subprocess.TimeoutExpired:
            logger.warning(f"[rebuild] {code} 构建超时（{_dyn_timeout:.0f}s），强制终止")
            proc.kill()
            try:
                proc.wait(timeout=10)  # 回收子进程，设置 returncode 且避免残留僵尸进程
            except Exception:
                pass
        # 等流式读取线程收尾（有界：管道被残留孙进程占用时也不无限阻塞）
        _th_out.join(timeout=5)
        _th_err.join(timeout=5)
        stdout_text = "\n".join(_out_lines)
        stderr_text = "\n".join(_err_lines)
        build_elapsed = time.monotonic() - build_t0
        logger.info(f"[rebuild] build_kb 输出: {stdout_text[-300:]}")
        logger.info(f"[rebuild] {code} 子进程完成, returncode={proc.returncode}, 耗时 {build_elapsed:.1f}s")
        if proc.returncode != 0:
            logger.warning(f"[rebuild] build_kb 错误: {stderr_text[-300:]}")

        # ── 用户取消：新一轮构建已接管状态，跳过状态写入与回同步 ──
        if code in _rebuild_cancelled:
            cancelled = True
            logger.info(f"[rebuild] {code} 构建已被用户中断，状态由新一轮构建接管")
            return "cancelled"

        # 结束置 completed/failed：load→改→save 整段加锁，避免并行覆盖状态
        _doc_meta_lock.acquire()
        _meta_locked = True
        meta = _load_doc_meta_scoped(kb_id)
        meta.setdefault(code, {})
        if proc.returncode == 0:
            meta[code]["parse_status"] = "completed"
            meta[code]["error_msg"] = ""
            # 子进程已更新 page_index.json，重置内存单例让主进程重新加载
            # 全局 _kb 单例重载段加 _kb_reload_lock，避免并发重载竞态
            _kb_reload_lock.acquire()
            try:
                import retrieval.retriever as _retriever
                from knowledge_base.page_index import reset_page_images_cache
                reset_page_images_cache()
                from app import kb_registry as _kbr
                _is_active_scope = (not kb_id) or (kb_id == (_kbr.get_active_id() or ""))
                if _is_active_scope:
                    # 活跃库：不再置空全局 _kb（置空会让并发请求线程落入同步首载
                    # 被阻塞 10-15s）；改用 reload_kb_blocking() 持锁全量加载并原子
                    # 替换 _kb，请求线程全程可读旧 KB，不阻塞。
                    new_kb = _retriever.reload_kb_blocking()
                else:
                    # 非活跃库（会话库上传构建）：加载目标库作用域 KB（TTL 缓存），
                    # 不重载全局单例，避免污染活跃库检索数据。
                    _sfx = _scoped_suffix_safe(kb_id)
                    new_kb = _retriever.get_kb(_sfx)
                logger.info(f"[rebuild] 知识库已重载，标准 {code} 可查询")


                # 检查 KB 是否把该文件存在不同的 code 下
                src_name = Path(source_file).name
                actual_code = None
                for kcode, std in new_kb.documents.items():
                    if std.source_file and Path(std.source_file).name == src_name:
                        actual_code = kcode
                        break

                if actual_code and actual_code != code:
                    final_code = actual_code
                    # 更新 registry：将注册的 code 改为 KB 实际使用的 code
                    # （子进程刚写完 registry 文件，直接读文件即为最新；双写同步 KV）
                    logger.info(f"[rebuild] code 对齐：{code} -> {actual_code}")
                    from app import kb_registry as _kbr
                    _scope_kb = kb_id or (_kbr.get_active_id() or None)
                    _rfile, _rkv, _rsfx, _rowner = _registry_scope(_scope_kb)
                    reg_data = _load_meta_file_only(_rfile)
                    if reg_data:
                        for entry in reg_data.get("entries", []):
                            if entry.get("standard_code") == code:
                                entry["standard_code"] = actual_code
                                entry["title"] = new_kb.documents[actual_code].title or entry.get("title", "")
                                entry["updated_at"] = datetime.now(timezone.utc).isoformat()
                                break
                        _write_registry(reg_data, _scope_kb)

                    # 同步更新 doc_meta
                    meta[actual_code] = meta.pop(code)
                    meta[actual_code]["parse_status"] = "completed"

                # 分块数验证：HrRAG 模式下，若文档存在但分块为 0，标记为失败
                check_code = actual_code if actual_code else code
                slice_method = meta.get(check_code, {}).get("slice_method", "HrRAG")
                if slice_method == "HrRAG":
                    actual_doc = new_kb.documents.get(check_code)
                    if actual_doc is not None:
                        chunk_count = len(actual_doc.clauses) + len(actual_doc.tables) + len(getattr(actual_doc, "figures", {}) or {})
                        if chunk_count == 0:
                            meta.setdefault(check_code, {})["parse_status"] = "failed"
                            meta[check_code]["error_msg"] = "解析完成但未生成任何分块，请重试或检查文件"
                            logger.warning(f"[rebuild] {check_code} 分块数为 0，标记为失败")
                    elif check_code not in new_kb.documents:
                        # build 返回 0 但文档不在 KB 中：优先透传子进程写入
                        # build_failures 的真实错误（如 FileDataError/同步异常），
                        # 避免笼统的「未进入知识库」误导用户反复无效重试
                        meta.setdefault(check_code, {})["parse_status"] = "failed"
                        _real_err = ""
                        try:
                            import config as _cfg_f
                            _sfx_f = _scoped_suffix_safe(kb_id) or _cfg_f.get_embed_version_suffix() or ""
                            _f_file = DATA_DIR / f"build_failures{_sfx_f}.json"
                            if _f_file.exists():
                                _f_data = json.loads(_f_file.read_text(encoding="utf-8"))
                                for _ck in (check_code, code):
                                    _rec = (_f_data.get("failures") or {}).get(_ck)
                                    if _rec and (_rec.get("error") or "").strip():
                                        _real_err = _rec["error"].strip()
                                        break
                        except Exception:
                            _real_err = ""
                        if "FileDataError" in _real_err:
                            _fmsg = ("源文件无法解析（非有效 PDF，疑似被加密系统加密或已损坏）："
                                     "请解密/修复后重新上传，重试无效")
                        elif _real_err:
                            _fmsg = f"构建失败：{_real_err[:180]}"
                        else:
                            _fmsg = "解析返回成功但文档未进入知识库，请重试"
                        meta[check_code]["error_msg"] = _fmsg
                        logger.warning(f"[rebuild] {check_code} build返回 0 但文档不在 KB，标记为失败：{_fmsg}")
            except Exception as reload_err:
                logger.warning(f"[rebuild] 重载 KB 失败（已忽略）: {reload_err}")
            finally:
                _kb_reload_lock.release()

            # OSS 模式：构建成功后删除本地暂存源文件（源文件以 OSS 为准，无需本地保存）
            try:
                reg_entries = _load_registry_scoped(kb_id)
                oss_entry = next(
                    (e for e in reg_entries
                     if e.get("oss_url") and Path(e.get("file_path", "")).name == Path(source_file).name),
                    None,
                )
                if oss_entry:
                    src_path = Path(source_file)
                    if src_path.exists():
                        src_path.unlink()
                        logger.info(f"[rebuild] OSS 模式：构建完成，已删除本地暂存源文件 {src_path.name}")
            except Exception as del_err:
                logger.warning(f"[rebuild] OSS 模式删除本地源文件失败（忽略）: {del_err}")
        else:
            meta[code]["parse_status"] = "failed"
            meta[code]["error_msg"] = (stderr_text or "未知错误")[-500:]
    except Exception as e:
        # 用户取消（kill 引发的异常等）：由新一轮构建接管，不覆盖状态
        if code in _rebuild_cancelled:
            cancelled = True
            logger.info(f"[rebuild] {code} 构建中断退出（异常），状态由新一轮构建接管")
            return "cancelled"
        if not _meta_locked:
            _doc_meta_lock.acquire()
            _meta_locked = True
        meta = _load_doc_meta_scoped(kb_id)
        meta.setdefault(code, {})
        meta[code]["parse_status"] = "failed"
        meta[code]["error_msg"] = str(e)
    finally:
        # 下载的临时源文件：无论成败均清理（源以 OSS 为准，不留本地副本）
        if _tmp_download and _src_path.exists():
            try:
                _src_path.unlink()
            except Exception:
                pass
        _rebuild_locks.discard(code)
        # 清理 per-code 终止控制文件（子进程已结束，不再需要）
        _cp = _rebuild_control_files.pop(code, None)
        if _cp is not None:
            try:
                if _cp.exists():
                    _cp.unlink()
            except Exception:
                pass
        # 条件清理：仅当记录仍是自己时才移除，避免误删新一轮构建的条目
        if _rebuild_procs.get(code) is proc:
            _rebuild_procs.pop(code, None)
        th = _rebuild_threads.get(code)
        if th is None or th is threading.current_thread():
            _rebuild_threads.pop(code, None)
        _rebuild_cancelled.discard(code)
        # 条件清理 started_at：仅当仍是自己的时间戳时才移除
        if _rebuild_started_at.get(code) == _my_started:
            _rebuild_started_at.pop(code, None)
        # 终态收敛：清除 building 新鲜度时间戳（避免残留影响后续僵尸判定）；
        # 被取消时不清——那会误删新一轮构建登记的 building_since
        if not cancelled:
            for _bc in {code, final_code}:
                _be = meta.get(_bc)
                if isinstance(_be, dict):
                    _be.pop("building_since", None)
        # 墓碑守卫：构建期间该文档被删除（另一副本/另一请求）时，不得把
        # doc_meta 状态写回复活（重新上传会先清墓碑，不影响合法重建）。
        _tomb_keys = _tombstone_drop_keys(_scoped_suffix_safe(kb_id))
        if _tomb_keys:
            for _bc in {code, final_code}:
                if _bc in _tomb_keys:
                    meta.pop(_bc, None)
        _save_doc_meta_scoped(meta, kb_id)
        if _meta_locked:
            _doc_meta_lock.release()
            _meta_locked = False
        # 子进程 build_kb.py 直接更新 registry / manifest 文件（容器内本地文件），
        # 主进程在此回同步到应用库 KV，确保其他实例（本地/其他容器）的
        # 文档列表、构建状态同步可见。
        # 被取消的构建跳过回同步（子进程可能只写入部分数据，
        # 新一轮构建完成后会做完整回同步）。
        if not cancelled:
            _sync_rebuild_meta_to_kv(kb_id)
            # 回补校验：registry 条目在构建期间被丢弃时用快照恢复（防列表字段丢失）
            try:
                _ensure_registry_entry(code, final_code, _reg_entry_snapshot, kb_id)
            except Exception as reg_err:
                logger.warning(f"[rebuild] registry 条目回补校验失败（忽略）: {reg_err}")
        _invalidate_meta_cache(_scoped_suffix_safe(kb_id))
        # 上传构建进度钩子：通知进度状态机该文档构建结果（仅上传触发的构建在跟踪时生效）
        if not cancelled:
            try:
                _m = meta.get(final_code) or meta.get(code) or {}
                _upload_build_note(
                    code,
                    _m.get("parse_status") == "completed",
                    _m.get("error_msg", "") or "",
                )
            except Exception as _note_err:
                logger.warning(f"[upload-build] 进度钩子失败（忽略）: {_note_err}")
        # 入库时构建 Wiki 钩子：开关勾选（默认）时解析成功立即入队；
        # 未勾选（wiki_auto=False）跳过；入队失败不影响解析结果，同步兜底。
        if not cancelled:
            try:
                _mw = meta.get(final_code) or meta.get(code) or {}
                if _mw.get("parse_status") == "completed" and _mw.get("wiki_auto") is not False:
                    _enqueue_wiki_ingest(final_code or code, kb_id)
            except Exception as _wiki_err:
                logger.warning(f"[rebuild] 入库 Wiki 入队失败（忽略，同步兜底）: {_wiki_err}")

    # 返回最终解析状态供调用方精确计数（OSS 导入据此区分 done/failed，修复
    # 「子进程超时被 kill / returncode≠0 写成 failed，但函数正常返回却被计 done」
    # 的状态失真）。cancelled 路径已提前 return，不经过此处。
    try:
        _fm = meta.get(final_code) or meta.get(code) or {}
        return _fm.get("parse_status", "") or ""
    except Exception:
        return ""


def _cancel_rebuild(code: str) -> bool:
    """中断指定文档正在进行的构建（kill 子进程 + 等待线程收尾），返回是否发生了中断

    中断后由调用方启动新一轮构建；旧线程检测 _rebuild_cancelled 标记后
    跳过状态写入与 KV 回同步，避免覆盖新一轮的 building 状态。
    """
    if code not in _rebuild_locks:
        return False
    _rebuild_cancelled.add(code)
    proc = _rebuild_procs.get(code)
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
            logger.info(f"[rebuild] 已终止 {code} 的构建子进程（PID={proc.pid}）")
        except Exception as kill_err:
            logger.warning(f"[rebuild] 终止 {code} 构建子进程失败: {kill_err}")
    th = _rebuild_threads.get(code)
    if th is not None and th is not threading.current_thread() and th.is_alive():
        th.join(timeout=15)
        if th.is_alive():
            logger.warning(f"[rebuild] {code} 旧构建线程 15s 未退出，强制释放锁（由新一轮接管）")
    # 兼底清理（线程未正常退出时仍强制释放，避免死锁状态）
    _rebuild_locks.discard(code)
    _rebuild_procs.pop(code, None)
    _rebuild_threads.pop(code, None)
    _rebuild_cancelled.discard(code)
    return True


def _safe_ctrl_name(code: str) -> str:
    """把 standard_code 转为可作控制文件名的安全字符串。"""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", code or "doc")[:80]


def _signal_rebuild_control(code: str | None = None, action: str = "terminate") -> None:
    """向指定 code（None=全部在飞）的构建子进程控制文件写入指令（run/pause/terminate）。

    子进程在 VLM 分段边界读取该文件感知终止并优雅退出（清理临时分段文件）。
    控制文件写入为进程级内存 dict 驱动，仅影响本实例在飞的构建子进程。
    """
    for c, path in list(_rebuild_control_files.items()):
        if code is not None and c != code:
            continue
        try:
            path.write_text(action, encoding="utf-8")
        except Exception:
            pass


def cleanup_stale_builds() -> None:
    """启动时清理残留的 building 状态（Pod OOM/重启后遗留）。

    服务重启后所有构建线程已消失，任何 "building" 状态必然是上一次
    崩溃遗留的僵尸状态。清理范围覆盖**全部知识库作用域**（活跃库 + 各
    会话库）：非活跃库的僵尸状态若不清理，前端将永久卡顿在「解析中」。
    将它们重置为 failed，让前端可以看到错误提示并允许用户重新触发构建。

    此函数仅在 server.py lifespan 启动期调用，此时无活跃构建线程，
    不存在竞态。
    """
    try:
        from app import kb_registry
        kb_ids = [""] + [e.get("id", "") for e in (kb_registry.list_kbs() or [])
                        if e.get("id")]
        for kb_id in dict.fromkeys(kb_ids):
            meta = _load_doc_meta_scoped(kb_id)
            stale_codes = [
                code for code, entry in meta.items()
                if entry.get("parse_status") == "building" and _is_stale_building(entry)
            ]
            live_codes = [
                code for code, entry in meta.items()
                if entry.get("parse_status") == "building" and not _is_stale_building(entry)
            ]
            if live_codes:
                # building_since 仍在阈值内：可能正被其他实例构建（共用 PolarDB），
                # 本次重启不清理，避免跨实例误杀
                logger.info(
                    f"[startup] 跳过 {len(live_codes)} 个 building_since 仍在阈值的 building 状态"
                    f"（可能正被其他实例构建）（kb={kb_id or '活跃库'}）: {live_codes}")
            if stale_codes:
                for code in stale_codes:
                    meta[code]["parse_status"] = "failed"
                    meta[code]["error_msg"] = "构建中断（服务重启），请重新触发解析"
                _save_doc_meta_scoped(meta, kb_id)
                logger.info(
                    f"[startup] 已清理 {len(stale_codes)} 个僵尸构建状态"
                    f"（kb={kb_id or '活跃库'}）: {stale_codes}")
    except Exception as e:
        logger.warning(f"[startup] 清理僵尸构建状态失败: {e}")
    # 上传构建进度 KV 残留 running=True → 进程重启导致构建中断，标记 interrupted 供前端展示
    try:
        saved = _kv_load(_KV_KEY_UPLOAD_BUILD_STATE)
        if saved and saved.get("running"):
            saved["running"] = False
            saved["interrupted"] = True
            saved.setdefault("logs", []).append("构建被中断（服务重启），未完成文件可在文档列表中重新触发解析")
            if len(saved["logs"]) > 200:
                del saved["logs"][:-200]
            _kv_save(_KV_KEY_UPLOAD_BUILD_STATE, saved)
            logger.info("[startup] 上传构建进度残留 running 状态，已标记为被中断")
    except Exception as e:
        logger.warning(f"[startup] 清理上传构建进度残留状态失败: {e}")


def start_zombie_build_sweeper(interval: float = 60.0) -> None:
    """后台巡检线程：把「无存活构建任务」的 building 状态重置为 failed。

    兜底运行期异常场景（构建线程意外退出 / 服务重启清理遗漏等）：
    parse_status == building 但 code 不在 _rebuild_locks 中且 building_since
    超过阈值（_is_stale_building）即为僵尸状态——所有构建路径（单文档重建 /
    批量重建 / OSS 导入 / 上传构建 / 跨库迁移重建）都在启动线程前登记
    _rebuild_locks、_do_rebuild finally 中释放，因此「building 且无锁」必然无
    存活任务；时间门禁则进一步保护其他实例（多 Pod / 本地开发共用同一
    PolarDB）上真实运行的构建不被跨实例误杀。覆盖全部知识库作用域，避免
    前端永久卡顿在「解析中」。
    """
    def _loop() -> None:
        while True:
            time.sleep(interval)
            try:
                from app import kb_registry
                kb_ids = [""] + [e.get("id", "") for e in (kb_registry.list_kbs() or [])
                                if e.get("id")]
                for kb_id in dict.fromkeys(kb_ids):
                    with _doc_meta_lock:
                        meta = _load_doc_meta_scoped(kb_id)
                        zombies = [
                            c for c, m in meta.items()
                            if m.get("parse_status") == "building"
                            and c not in _rebuild_locks
                            and _is_stale_building(m)
                        ]
                        if not zombies:
                            continue
                        for c in zombies:
                            meta[c]["parse_status"] = "failed"
                            meta[c]["error_msg"] = "解析任务已不存在（僵尸状态自动清理），请重新触发解析"
                        _save_doc_meta_scoped(meta, kb_id)
                    _invalidate_meta_cache(_scoped_suffix_safe(kb_id))
                    logger.info(
                        f"[sweeper] 已清理僵尸构建状态（kb={kb_id or '活跃库'}）: {zombies}")
            except Exception as e:
                logger.warning(f"[sweeper] 僵尸构建巡检失败（忽略）: {e}")

    threading.Thread(target=_loop, daemon=True, name="zombie-build-sweeper").start()
    logger.info(f"[sweeper] 僵尸构建状态巡检线程已启动（间隔 {interval:.0f}s）")


def _start_rebuild_thread(code: str, source_file: str, kb_id: str = "") -> None:
    """启动后台构建线程（统一登记线程句柄，供中断时 join）"""
    _rebuild_locks.add(code)
    t = threading.Thread(target=_do_rebuild, args=(code, source_file, 1, kb_id), daemon=True)
    _rebuild_threads[code] = t
    t.start()


def _trigger_build(code: str, src_file: str, kb_id: str = "") -> str:
    """触发异步构建，返回初始状态（供 upload / upload-url 接口共用）"""
    if code in _rebuild_locks:
        return "building"
    resolved = _resolve_source_file(src_file)
    if not resolved:
        meta = _load_doc_meta_scoped(kb_id)
        meta.setdefault(code, {})["parse_status"] = "failed"
        meta[code]["error_msg"] = f"源文件不存在：{src_file}"
        _save_doc_meta_scoped(meta, kb_id)
        return "failed"
    _start_rebuild_thread(code, str(resolved), kb_id)
    return "building"


# ─── Endpoints ────────────────────────────────────────────────────────────────

# /meta 轻量缓存（10s TTL，按知识库作用域独立）：避免短时间内重复加载 registry/manifest/doc_meta + KV
# 键为解析后的存储后缀（活跃库用 "__active__"），保证切换知识库时各库文件数互不串数。
_meta_cache: dict[str, KBMeta] = {}
_meta_cache_time: dict[str, float] = {}
_META_CACHE_TTL = 10  # seconds

# ── /context 检索结果缓存（复用 infra.cache 双层 LRU + Redis）──
# 对 (query, 知识库, 检索开关) 相同的请求，直接复用上次 build_context 产物，
# 跳过整条 Embedding/L1/L2/SimpleRAG/Rerank 链路（单请求约 11s）——高并发下命中
# 缓存的请求近乎零延迟、零上游调用，是不扩容承载 QPS 的关键手段。
# 缓存值内含写入时间戳，读取时按 TTL 二次校验（进程内 LRU 无 TTL，靠此保证不过期）；
# 构建/删除文档时经 _invalidate_meta_cache 联动清空 Redis 侧命名空间。
# TTL=0 可整体关闭该缓存。key 采用「解析后」的 skip_rerank / simple_rag 生效值，
# 使管理端切换开关后自动落到不同 key，避免脏读。
_KB_CONTEXT_CACHE_NS = "kb_context"
_KB_CONTEXT_CACHE_TTL = int(os.environ.get("KB_CONTEXT_CACHE_TTL", "900"))


def _norm_cache_query(q: str) -> str:
    """归一化查询串用于缓存 key（仅影响命中判定，不改变检索语义）。

    全角→半角（NFKC）、大小写折叠、去除全部空白：使 "GB/T 10002.1  管材 " 与
    "gb/t 10002.1 管材" 等等价写法共享同一缓存条目，提升高并发下命中率。
    """
    s = unicodedata.normalize("NFKC", q or "")
    s = s.casefold()
    return re.sub(r"\s+", "", s)


def _kb_context_cache_key(query: str, kb_id: str, skip_rerank: bool,
                          simple_rag_enabled: bool, keyword_enabled: bool,
                          backend, secondary_recall_enabled: bool = True) -> str:
    """生成 /context 结果缓存 key（对所有影响检索产物的入参做稳定 hash）。"""
    from infra.cache import stable_hash
    return stable_hash({
        "q": _norm_cache_query(query),
        "kb": kb_id,
        "sr": bool(skip_rerank),
        "sr2": bool(simple_rag_enabled),
        "kw": bool(keyword_enabled),
        "sr3": bool(secondary_recall_enabled),
        "be": backend or "",
    })


def _invalidate_meta_cache(suffix: str | None = None) -> None:
    """构建完成/失败/删除文档时调用，强制下次 /meta 重新计算，并失效检索上下文缓存。

    同时失效轻量作用域缓存（_kb_scoped / _scoped_meta_cache），杜绝 300s/30s TTL 陈旧：
    写路径均作用于活跃库，而活跃库在缓存中可能同时以 "__active__" 与 "sfx:{sfx}" 两个键
    存放（前端是否传 kb_id 决定），故默认清空全部作用域缓存以覆盖两种键；
    能明确取到目标库 suffix 时可传入以精确失效。
    """
    _meta_cache.clear()
    _meta_cache_time.clear()
    # 失效轻量作用域元信息缓存（管理端计数/列表专用）
    try:
        from retrieval.retriever import invalidate_scoped_kb
        invalidate_scoped_kb(suffix)
    except Exception:
        pass
    # 联动清空 /context 结果缓存（Redis 侧跨副本；本地 LRU 靠读取时 TTL 校验兜底）
    try:
        from infra.cache import invalidate_namespace
        invalidate_namespace(_KB_CONTEXT_CACHE_NS)
    except Exception:
        pass


@router.get("/meta", response_model=KBMeta, summary="知识库元信息")
def get_kb_meta(kb_id: str = "", current_user=Depends(get_current_user)):
    # kb_id 可选：指定时按对应知识库作用域统计（配合前端会话级选库，保证各库文件数独立）；
    # 为空保持既有行为（当前活跃库）。不存在的 kb_id → 404。
    kb_id = (kb_id or "").strip()
    if kb_id:
        from app import kb_registry
        if not kb_registry.get_entry(kb_id):
            raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    sfx = _scope_suffix(kb_id)
    cache_key = "__active__" if sfx is None else f"sfx:{sfx}"

    # 缓存命中：10s 内直接返回（按库独立缓存，避免切库串数）
    now = time.monotonic()
    cached = _meta_cache.get(cache_key)
    if cached is not None and (now - _meta_cache_time.get(cache_key, 0.0)) < _META_CACHE_TTL:
        return cached

    try:
        # 口径与 /documents/count 完全一致（_visible_doc_codes：以 page_index 快照为准，
        # 统计真实「已构建」文档数、排除墓碑、天然涵盖 UPLOAD/ 上传文件），
        # 且同按 kb_id 作用域，避免预览栏文件数量与计数端点不一致。
        total_files = len(_visible_doc_codes("", kb_id))
        scoped = _scoped_doc_meta(kb_id)
        total_clauses = sum(int((m or {}).get("clause_count", 0) or 0) for m in scoped.values())
        total_tables = sum(int((m or {}).get("table_count", 0) or 0) for m in scoped.values())
        total_routes = _scoped_routes_count(kb_id)
    except Exception:
        total_files = total_clauses = total_tables = total_routes = 0

    # 修复时间不更新问题：将时间解析为 datetime 对象进行比较，避免时区导致的字典序比较错误
    manifest = _load_manifest_scoped(kb_id)
    tz_bj = timezone(timedelta(hours=8))
    parsed_times = []
    for r in manifest.values():
        iso = r.get("last_built", "")
        if iso:
            try:
                dt = datetime.fromisoformat(iso)
                # 如果是 naive datetime，默认赋予北京时间
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=tz_bj)
                parsed_times.append(dt)
            except Exception:
                pass

    if parsed_times:
        latest_dt = max(parsed_times)
        earliest_dt = min(parsed_times)
        updated_at = latest_dt.astimezone(tz_bj).strftime("%Y-%m-%d %H:%M:%S")
        first_time = earliest_dt.astimezone(tz_bj).strftime("%Y-%m-%d %H:%M:%S")
    else:
        updated_at = ""
        first_time = ""

    # 动态获取切片方法：从 doc_meta 中读取实际使用的切片方法并去重
    doc_meta = _load_doc_meta_scoped(kb_id)
    slice_methods = {v.get("slice_method", "HrRAG") for v in doc_meta.values()}
    # 如果有多个切片方法，用 " / " 拼接展示
    slice_method_str = " / ".join(sorted(list(slice_methods))) if slice_methods else "HrRAG"
    engine_str = "HrRAG Engine"

    real_id, real_name = _scoped_kb_name(kb_id)
    result = KBMeta(
        kb_id=real_id,
        name=real_name,
        total_files=total_files,
        total_chunks=total_clauses + total_tables,
        total_clauses=total_clauses,
        total_tables=total_tables,
        total_routes=total_routes,
        slice_method=slice_method_str,
        engine=engine_str,
        owner="admin",
        creator="system",
        created_at=first_time,
        updated_at=updated_at,
    )
    _meta_cache[cache_key] = result
    _meta_cache_time[cache_key] = time.monotonic()
    return result


@router.get("/documents", response_model=list[KBDocument], summary="文档列表")
def list_documents(
    search: str = "",
    page: int = 1,
    page_size: int = 20,
    sort_key: str = "",
    sort_asc: bool = True,
    kb_id: str = "",
    category: str = "",
    wiki_status: str = "",
    origin: str = "",
    current_user=Depends(get_current_user),
):
    # kb_id 可选：指定时按对应知识库作用域取 registry/page_index（配合前端会话级选库，
    # 保证各库文件列表独立、不混入其他库）；为空保持既有行为（当前活跃库）。不存在 → 404。
    kb_id = (kb_id or "").strip()
    if kb_id:
        from app import kb_registry
        if not kb_registry.get_entry(kb_id):
            raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    # 文件类别筛选（动态类别 id，逗号分隔多选，空 → 全部）：按文档自身标签过滤，
    # 而非库类别——品牌手册迁入标准文件库后仍可按「品牌手册」筛出。
    # 注意：循环内 category 变量被占用于产品品类，此处另名 category_filter。
    category_filter = _parse_category_filter(category)
    # Wiki 构建状态筛选（built=已发布卡片 / missing=未发布，空 → 全部）：
    # 口径为共享 build_manifest 的已发布 code 集合，与 Wiki 覆盖统计同源。
    wiki_filter = (wiki_status or "").strip()
    if wiki_filter and wiki_filter not in ("built", "missing"):
        raise HTTPException(status_code=400, detail=f"非法 Wiki 状态筛选值: {wiki_filter}")
    # 来源筛选（local=本库原生 / external=迁入・复制件+引用条目，空 → 全部）：
    # 口径与前端「外部文件」徽标一致——registry 有 source_kb_id 打标或引用虚拟条目。
    origin_filter = (origin or "").strip()
    if origin_filter and origin_filter not in ("local", "external"):
        raise HTTPException(status_code=400, detail=f"非法来源筛选值: {origin_filter}")
    # 逐文件 wiki_built 徽标需要已发布集合：无筛选时也取（5s TTL 缓存廉价）；
    # 共享存储不可达时无筛选降级（wiki_built 全 False，不影响列表），显式筛选仍 503 保口径
    try:
        wiki_published = _wiki_published_codes(kb_id)
    except HTTPException:
        if wiki_filter:
            raise
        wiki_published = None
    from app import kb_registry as _kbr_cat
    _kb_default_cat = _kbr_cat.get_category(kb_id or None)
    # 轻量作用域元信息（本地 index ∪ 云端 keys，云端精确）：替代整库 page_index 加载，
    # 使切换/翻页仅读 index.json；分片全文只对当前页缺计数者按需懒加载。
    scoped_meta = _scoped_doc_meta(kb_id)
    sfx = _scoped_suffix_safe(kb_id)
    lazy_codes: set[str] = set()  # index 缺计数（cloud_only/旧索引）→ 分页后按需懒加载

    def _meta_counts(c: str, m: dict | None) -> tuple[int, int, int]:
        """从 index 元信息取 (clause,table,figure) 计数；缺失则登记懒加载并暂返回 0。"""
        if not m:
            return (0, 0, 0)
        if "clause_count" in m:
            return (int(m.get("clause_count", 0) or 0),
                    int(m.get("table_count", 0) or 0),
                    int(m.get("figure_count", 0) or 0))
        lazy_codes.add(c)
        return (0, 0, 0)

    registry = _load_registry_scoped(kb_id)
    manifest = _load_manifest_scoped(kb_id)
    doc_meta = _load_doc_meta_scoped(kb_id)

    docs: list[KBDocument] = []
    seen_codes: set[str] = set()
    for entry in registry:
        code = entry.get("standard_code", "")
        if not code:
            continue
        # 同 code 多条 registry 记录只显示一条（OSS 导入 + 本地上传各写一条时去重）
        if code in seen_codes:
            continue
        seen_codes.add(code)
        if search:
            s = search.lower()
            if (s not in code.lower()
                    and s not in entry.get("title", "").lower()
                    and s not in entry.get("category", "").lower()
                    and s not in (entry.get("file_path") or "").lower()):
                continue
        if wiki_filter and ((code in wiki_published) != (wiki_filter == "built")):
            continue
        # 来源筛选：有 source_kb_id 打标 = 外部（迁入/复制件），否则本库原生
        if origin_filter and (bool((entry.get("source_kb_id") or "").strip())
                              != (origin_filter == "external")):
            continue

        m = scoped_meta.get(code)
        in_kb = m is not None

        # code 找不到时，尝试按文件名匹配（用 index 元信息的 source_file）
        if m is None:
            src_name = Path(entry.get("file_path", "")).name
            if src_name:
                for _kc, _km in scoped_meta.items():
                    _ksf = (_km or {}).get("source_file") or ""
                    if _ksf and Path(_ksf).name == src_name:
                        m = _km
                        in_kb = True
                        break
        clause_count, table_count, figure_count = _meta_counts(code, m)
        page_count = (m or {}).get("page_count", 0) or 0
        # 仅展示末级文件名：doc_meta.source_file 可能是完整绝对路径，
        # 直接展示会过长且暴露本地路径隐私（如 C:\\Users\\...\\dataset\\上传文档\\xxx.pdf）。
        # 注意：底层存储仍保留完整路径，_resolve_source_file / 重解析 / 迁移依赖它。
        _sf_raw = (m or {}).get("source_file") or entry.get("file_path", "") or ""
        source_file = Path(_sf_raw).name if _sf_raw else ""
        title = (m or {}).get("title") or entry.get("title", "")
        category = (m or {}).get("category") or entry.get("category", "")
        # 文件类型标签：registry/doc_meta 显式标签优先，存量无标签条目回落当前库类别
        doc_category = (entry.get("doc_category")
                        or (m or {}).get("doc_category")
                        or _kb_default_cat)
        if category_filter and doc_category not in category_filter:
            continue

        mf = manifest.get(code, {})
        built_time = _fmt_dt(mf.get("last_built", ""))
        dm = _doc_meta_entry(code, doc_meta, in_kb)

        # 分块数按当前切片方法统计，切换切片规则后分块数相应变化：
        # - HrRAG：多级索引（条款+表格+图片）计数
        # - SimpleRAG：简单切块向量库计数（新上传文件切到 SimpleRAG 时不再显示 0）
        if dm["slice_method"] == "SimpleRAG":
            chunk_count = _count_simple_rag_chunks(code)
        else:
            chunk_count = clause_count + table_count + figure_count
            if chunk_count == 0 and m is None:
                # page_index 未同步该标准但向量库已有向量（问答可用）：
                # 用主向量库兜底计数，避免列表分块数显示 0
                chunk_count = _count_main_rag_chunks(code)
        file_size = entry.get("file_size", 0)
        file_ext = Path(entry.get("file_path", "file.pdf")).suffix.lstrip(".").lower() or "pdf"
        # uploaded_at 优先作为创建时间，应建时间即 last_built
        ua_str = _fmt_dt(entry.get("uploaded_at", ""))
        display_created = ua_str or built_time

        # 状态修正：标记为 failed 但实际有分块 → partial（基本完成）
        # 只有 chunk_count == 0 才是真正的"失败"
        parse_status = dm["parse_status"]
        if parse_status == "failed" and chunk_count > 0:
            parse_status = "partial"

        docs.append(KBDocument(
            code=code,
            source_file=source_file,
            title=title,
            category=category,
            doc_category=doc_category,
            clause_count=clause_count,
            table_count=table_count,
            figure_count=figure_count,
            page_count=page_count,
            chunk_count=chunk_count,
            slice_method=dm["slice_method"],
            enabled=dm["enabled"],
            parse_status=parse_status,
            file_type=file_ext,
            file_size=file_size,
            file_size_str=_fmt_size(file_size),
            created_at=display_created,
            updated_at=built_time,
            error_msg=dm["error_msg"],
            oss_url=entry.get("oss_url", ""),
            wiki_built=(code in wiki_published) if wiki_published is not None else False,
            source_kb_id=entry.get("source_kb_id", "") or "",
            source_kb_name=entry.get("source_kb_name", "") or "",
        ))

    # 补齐：page_index 里有数据但 registry 无记录的标准（历史构建残留）
    # 已落删除墓碑的 code（用户已删除，仅各副本本地 page_index 陈旧残留）
    # 不展示、不自愈——否则删除后每次列表请求都会复活（删不掉的根因）。
    _tombstoned = _load_tombstones(sfx or "") if sfx is not None else _load_tombstones("")
    for code, m in scoped_meta.items():
        if code in seen_codes:
            continue
        if code in _tombstoned:
            continue
        if search:
            s = search.lower()
            if s not in code.lower() and s not in ((m or {}).get("title", "") or "").lower():
                continue
        if wiki_filter and ((code in wiki_published) != (wiki_filter == "built")):
            continue
        if origin_filter == "external":
            continue  # 孤儿条目无 registry 来源打标，视为本库原生
        _orphan_doc_cat = (m or {}).get("doc_category") or _kb_default_cat
        if category_filter and _orphan_doc_cat not in category_filter:
            continue
        seen_codes.add(code)
        # 自愈数据：registry 条目缺失（历史上被 sync_registry 丢弃）时，
        # 用本地源文件 stat + manifest 构建时间回填大小/日期，并回补 registry 条目
        mf_fb = manifest.get(code, {})
        built_fb = _fmt_dt(mf_fb.get("last_built", ""))
        # index 元信息的 source_file 可能仅为文件名（相对路径），需解析到实际磁盘路径
        _msf = (m or {}).get("source_file") or ""
        src_fb = None
        if _msf:
            _rs = _resolve_source_file(_msf)
            src_fb = Path(_rs) if _rs else Path(_msf)
        size_fb = 0
        uploaded_iso_fb = mf_fb.get("last_built", "")
        created_fb = built_fb
        if src_fb is not None and src_fb.exists():
            try:
                st_fb = src_fb.stat()
                size_fb = st_fb.st_size
                # 本地副本写入时间 ≈ 上传时间（本地上传文件构建后仍保留）
                uploaded_iso_fb = datetime.fromtimestamp(
                    st_fb.st_mtime, timezone(timedelta(hours=8))).isoformat(timespec='seconds')
                created_fb = _fmt_dt(uploaded_iso_fb) or built_fb
            except Exception:
                pass
        # 仅对本地存在的孤儿自愈回补 registry（cloud_only 占位无本地源文件，不回补避免污染）
        # 必须按本次列表请求的 kb_id 作用域回补（否则孤儿会写入全局活跃库，跨库污染）
        if not (m or {}).get("cloud_only"):
            _heal_registry_entry(
                code, m, size_fb, uploaded_iso_fb,
                str(src_fb) if src_fb else (_msf or ""), kb_id)
        clause_count, table_count, figure_count = _meta_counts(code, m)
        chunk_count = clause_count + table_count + figure_count
        docs.append(KBDocument(
            code=code,
            source_file=(Path(_msf).name if _msf else code),
            title=(m or {}).get("title") or code,
            category=(m or {}).get("category") or "",
            doc_category=_orphan_doc_cat,
            clause_count=clause_count,
            table_count=table_count,
            figure_count=figure_count,
            page_count=(m or {}).get("page_count", 0) or 0,
            chunk_count=chunk_count,
            slice_method="HrRAG",
            enabled=True,
            parse_status="completed" if (chunk_count > 0 or code in lazy_codes) else "failed",
            file_type="pdf",
            file_size=size_fb,
            file_size_str=_fmt_size(size_fb),
            created_at=created_fb,
            updated_at=built_fb,
            error_msg="",
            oss_url="",
            wiki_built=(code in wiki_published) if wiki_published is not None else False,
        ))

    # ── 引用迁移虚拟条目（search_refs 白名单，零数据搬运）─────────────────
    # 数据在源库：读源库 registry/index 轻量元信息构造只读行（is_ref=True），
    # 源库墓碑/停用文档自动剔除（与 ref_recall 口径一致）；同 code 物理条目优先。
    from app import kb_registry as _kbr_ref
    try:
        # 引用条目恒为外部文件：筛选「本库文件」时整体跳过虚拟条目注入
        _ref_routes = (_kbr_ref.get_search_refs(kb_id or None)
                       if origin_filter != "local" else [])
    except Exception as _ref_e:
        logger.warning(f"[ref-list] 检索路由读取失败，跳过虚拟条目: {_ref_e}")
        _ref_routes = []
    for _rr in _ref_routes:
        _src_id = (_rr.get("kb_id") or "").strip()
        _src_kb = _kbr_ref.get_entry(_src_id)
        if not _src_kb:
            continue  # 源库已删除 → 路由失效（与 ref_recall 一致）
        _want = [c for c in (_rr.get("codes") or []) if c and c not in seen_codes]
        if not _want:
            continue
        try:
            _src_reg = {e.get("standard_code"): e for e in _load_registry_scoped(_src_id)
                        if e.get("standard_code")}
            _src_meta = _scoped_doc_meta(_src_id)
            _src_sfx = _scoped_suffix_safe(_src_id)
            _src_tomb = _load_tombstones(_src_sfx or "") if _src_sfx is not None else _load_tombstones("")
            _src_dm = _load_doc_meta_scoped(_src_id)
            _src_cat = _kbr_ref.get_category(_src_id)
            _src_pub = _wiki_published_codes(_src_id) if wiki_filter else None
        except Exception as _src_e:
            logger.warning(f"[ref-list] 源库 {_src_id} 元信息读取失败，跳过虚拟条目: {_src_e}")
            continue
        for code in _want:
            if code in _src_tomb:
                continue
            _sdm = _src_dm.get(code) or {}
            if _sdm.get("enabled") is False:
                continue
            _sreg = _src_reg.get(code) or {}
            _sm = _src_meta.get(code) or {}
            if search:
                s = search.lower()
                if (s not in code.lower()
                        and s not in (_sm.get("title") or _sreg.get("title") or "").lower()
                        and s not in (_sm.get("category") or _sreg.get("category") or "").lower()
                        and s not in (_sm.get("source_file") or _sreg.get("file_path") or "").lower()):
                    continue
            _ref_cat = (_sreg.get("doc_category") or _sm.get("doc_category") or _src_cat)
            if category_filter and _ref_cat not in category_filter:
                continue
            _ref_built = (_src_pub is not None and code in _src_pub)
            if wiki_filter and (_ref_built != (wiki_filter == "built")):
                continue
            seen_codes.add(code)
            _c = int(_sm.get("clause_count", 0) or 0)
            _t = int(_sm.get("table_count", 0) or 0)
            _f = int(_sm.get("figure_count", 0) or 0)
            _sf_raw = _sm.get("source_file") or _sreg.get("file_path", "") or ""
            _fs = _sreg.get("file_size", 0) or 0
            docs.append(KBDocument(
                code=code,
                source_file=Path(_sf_raw).name if _sf_raw else code,
                title=_sm.get("title") or _sreg.get("title", "") or code,
                category=_sm.get("category") or _sreg.get("category", ""),
                doc_category=_ref_cat,
                clause_count=_c,
                table_count=_t,
                figure_count=_f,
                page_count=int(_sm.get("page_count", 0) or 0),
                chunk_count=_c + _t + _f,
                slice_method=_sdm.get("slice_method", "HrRAG"),
                enabled=True,
                parse_status="completed",
                file_type=Path(_sreg.get("file_path", "file.pdf")).suffix.lstrip(".").lower() or "pdf",
                file_size=_fs,
                file_size_str=_fmt_size(_fs),
                created_at=_fmt_dt(_sreg.get("uploaded_at", "")),
                updated_at="",
                error_msg="",
                oss_url=_sreg.get("oss_url", ""),
                wiki_built=_ref_built,
                source_kb_id=_src_id,
                source_kb_name=_src_kb.get("name", ""),
                is_ref=True,
            ))

    # 排序逻辑：
    # - 有 sort_key：按指定字段全局排序（前端传入的字段名与 KBDocument 属性一致）
    # - 无 sort_key：默认按上传时间倒序（最新上传在前）
    _SORTABLE_FIELDS = {
        "source_file", "chunk_count", "slice_method", "enabled",
        "parse_status", "file_type", "file_size", "created_at", "updated_at",
        "doc_category",
    }

    if sort_key and sort_key in _SORTABLE_FIELDS:
        _NUMERIC_SORT = {"chunk_count", "file_size", "page_count"}
        def _field_sort_key(doc: KBDocument):
            val = getattr(doc, sort_key, None)
            if val is None or val == "":
                # None / 空值恒排末尾（升序末尾 / 降序也末尾）
                return (1, 0) if sort_key in _NUMERIC_SORT else (1, "")
            if sort_key in _NUMERIC_SORT:
                try:
                    return (0, int(val))
                except (TypeError, ValueError):
                    return (1, 0)
            return (0, str(val))

        docs.sort(key=_field_sort_key, reverse=not sort_asc)
    else:
        # 默认：按上传时间倒序
        upload_times = {
            e.get("standard_code"): e.get("uploaded_at", "")
            for e in registry if e.get("standard_code")
        }

        def _default_sort_key(doc: KBDocument) -> tuple:
            ua = upload_times.get(doc.code, "")
            return (1, ua) if ua else (0, "")

        docs.sort(key=_default_sort_key, reverse=True)

    total = len(docs)
    start = (page - 1) * page_size
    page_docs = docs[start:start + page_size]
    # 当前页中 index 缺计数者（cloud_only/旧索引）按需懒加载单分片补算，最多 page_size 次；
    # 后台 reconcile 回填完成后，后续请求直接从 index.json 读到计数，不再懒加载。
    if lazy_codes:
        try:
            from retrieval.retriever import get_scoped_doc_counts
            for d in page_docs:
                if d.code not in lazy_codes:
                    continue
                cnts = get_scoped_doc_counts(sfx, d.code)
                if not cnts:
                    continue
                c, t, fg = cnts
                d.clause_count, d.table_count, d.figure_count = c, t, fg
                if d.slice_method != "SimpleRAG":
                    new_chunk = c + t + fg
                    d.chunk_count = new_chunk
                    if d.parse_status == "failed" and new_chunk > 0:
                        d.parse_status = "partial"
        except Exception as e:
            logger.debug(f"[kb-list] 当前页分块数懒加载补算失败（忽略）: {e}")
    return page_docs


def _reg_basename(p: str) -> str:
    """取路径 basename（兼容 / 与 \\ 分隔）。"""
    return (p or "").replace("\\", "/").rsplit("/", 1)[-1].strip()


def _norm_file_key(s: str) -> str:
    """规范化文件标识：去 .pdf 后缀、去时间戳前缀、去空格/下划线、转小写。

    OSS 导入的登记记录与构建产物记录 file_path basename 一致（如
    1790077996493_DIN_315-2000_.pdf 与 DIN_315-2000.pdf 归一后相同），据此判同文件。
    """
    s = (s or "").lower().strip()
    s = re.sub(r"\.pdf$", "", s)
    s = re.sub(r"^\d{10,}_?", "", s)
    return s.replace(" ", "").replace("_", "")


def _reg_file_keys(entry: dict) -> set[str]:
    """一条 registry 记录的规范化文件标识集合（file_path / oss_key basename / title）。"""
    ks: set[str] = set()
    for v in (_reg_basename(entry.get("file_path")),
              _reg_basename(entry.get("oss_key")),
              (entry.get("title") or "").strip()):
        nk = _norm_file_key(v)
        if nk:
            ks.add(nk)
    return ks


def _wiki_published_codes(kb_id: str = "") -> set[str]:
    """已发布 Wiki 卡片的 code 集合（共享 build_manifest documents 键）。

    供 wiki_status 筛选使用；共享存储不可达时抛 503，避免静默返回错误筛选结果。
    提速：按 scope 短 TTL 缓存（_WIKI_PUB_CACHE_TTL），避免每次筛选/计数都
    create_services + 读共享 manifest；新发布卡片最多延迟一个 TTL 可见。
    """
    from app.kb_registry import get_active_id
    from retrieval.wiki_contracts import WikiError, resolve_scope
    from retrieval.wiki_router import create_services
    try:
        scope = resolve_scope(kb_id or get_active_id())
        now = time.monotonic()
        hit = _wiki_pub_cache.get(scope.id)
        if hit is not None and now - hit[0] < _WIKI_PUB_CACHE_TTL:
            return set(hit[1])
        service = create_services(scope)
        codes = frozenset(service.repository.manifest()["documents"])
        _wiki_pub_cache[scope.id] = (now, codes)
        return set(codes)
    except WikiError as exc:
        raise HTTPException(status_code=503, detail=f"Wiki 状态筛选暂不可用: {exc}") from exc


def _ref_doc_codes(kb_id: str = "", search: str = "", category: str = "",
                   wiki_status: str = "", wiki_published: set[str] | None = None) -> set[str]:
    """引用迁移虚拟条目的可见 code 集合（与 list_documents 注入口径一致）。

    源库存在、非墓碑、非停用，应用 search/category/wiki 筛选；供计数口径
    （_visible_doc_codes include_refs）与列表总数吻合。读取失败降级空集。
    """
    from app import kb_registry as _kbr
    try:
        refs = _kbr.get_search_refs(kb_id or None)
    except Exception:
        return set()
    s = (search or "").lower()
    cat = _parse_category_filter(category)
    wf = (wiki_status or "").strip()
    out: set[str] = set()
    for r in refs:
        src_id = (r.get("kb_id") or "").strip()
        if not _kbr.get_entry(src_id):
            continue
        codes = [c for c in (r.get("codes") or []) if c]
        if not codes:
            continue
        try:
            reg = {e.get("standard_code"): e for e in _load_registry_scoped(src_id)
                   if e.get("standard_code")}
            meta = _scoped_doc_meta(src_id)
            sfx = _scoped_suffix_safe(src_id)
            tomb = _load_tombstones(sfx or "") if sfx is not None else _load_tombstones("")
            dm = _load_doc_meta_scoped(src_id)
            default_cat = _kbr.get_category(src_id)
            pub = _wiki_published_codes(src_id) if wf else None
        except Exception:
            continue
        for code in codes:
            if code in tomb or code in out:
                continue
            if (dm.get(code) or {}).get("enabled") is False:
                continue
            e = reg.get(code) or {}
            m = meta.get(code) or {}
            if s and (s not in code.lower()
                      and s not in (m.get("title") or e.get("title") or "").lower()
                      and s not in (m.get("category") or e.get("category") or "").lower()
                      and s not in (m.get("source_file") or e.get("file_path") or "").lower()):
                continue
            doc_cat = e.get("doc_category") or m.get("doc_category") or default_cat
            if cat and doc_cat not in cat:
                continue
            if wf and ((pub is not None and code in pub) != (wf == "built")):
                continue
            out.add(code)
    return out


def _visible_doc_codes(search: str = "", kb_id: str = "", category: str = "",
                       wiki_status: str = "", wiki_published: set[str] | None = None,
                       include_refs: bool = False, origin: str = "") -> set[str]:
    """计数口径：真实「已入库（已构建）」文档数 = page_index 快照中的唯一 code
    （本地 index.json ∪ 云端 KV，排除已删除墓碑），与 list_documents 补齐循环同源。

    历史 bug（前端显示 990，真实入库 1111）：旧口径按 registry 唯一 doc_id 计数，
    两处反向误差叠加——
    ① 漏计：199 个 `UPLOAD/` 前缀的**已构建**真实文件，其 registry 记录无 doc_id，
       被旧逻辑 `if code.startswith("UPLOAD"): continue` 直接跳过；
    ② 多计：C 类「登记未构建」/B 类「解析失败」的空登记（有 doc_id 但无分片）被计入。
    使计数（990）既不等于列表口径、也不反映真实入库数。

    新口径直接以 page_index 快照（scoped_meta，即已构建分片的权威集合，实测 1111，
    与磁盘分片数完全一致）为准：
    - 每个 code 即一份已构建文档；page_index 内部 key 与 registry standard_code 同格式
      （含 `UPLOAD/` 前缀；注意仅分片**文件名**才把 `/`、`.` 转 `_`），天然涵盖上传文件；
    - 排除墓碑（用户已删除、仅陈旧副本残留的 code），与 list_documents 补齐循环一致；
    - 未构建的登记（C/B 类）不在 page_index 中，自动排除，无需额外过滤。
    search 匹配 code/title/category/source_file/file（取自 page_index 轻量元信息）。
    category 非空时按文档自身类型标签过滤（与 list_documents 同口径：
    registry/doc_meta 显式 doc_category 优先，存量无标签回落当前库类别）。

    返回已构建文档 code 集合（仅供 len() 计数）。
    """
    scoped_meta = _scoped_doc_meta(kb_id)
    sfx = _scoped_suffix_safe(kb_id)
    tomb = _load_tombstones(sfx or "") if sfx is not None else _load_tombstones("")
    s = (search or "").lower()
    cat = _parse_category_filter(category)
    wf = (wiki_status or "").strip()
    cat_map: dict[str, str] = {}
    kb_default_cat = "standard_files"
    if cat or wf:
        from app import kb_registry as _kbr
        kb_default_cat = _kbr.get_category(kb_id or None)
    if cat:
        try:
            cat_map = {e.get("standard_code"): (e.get("doc_category") or "")
                       for e in _load_registry_scoped(kb_id) if e.get("standard_code")}
        except Exception:
            cat_map = {}
    # 来源筛选（local/external）：物理文档按 registry source_kb_id 打标二分，
    # 引用虚拟条目恒为外部（local 时排除）；与 list_documents 同口径。
    og = (origin or "").strip()
    src_map: dict[str, str] = {}
    if og:
        try:
            src_map = {e.get("standard_code"): (e.get("source_kb_id") or "")
                       for e in _load_registry_scoped(kb_id) if e.get("standard_code")}
        except Exception:
            src_map = {}

    if wf:
        # Wiki 筛选口径与 /documents 列表完全一致：registry ∪ page_index 孤儿
        # （含「登记未构建」文件），再按已发布集合二分；保证 count 与列表分页总数吻合。
        pub = wiki_published if wiki_published is not None else set()
        codes: list[str] = []
        seen: set[str] = set()
        for entry in _load_registry_scoped(kb_id):
            code = entry.get("standard_code", "")
            if not code or code in seen:
                continue
            seen.add(code)
            if s and (s not in code.lower()
                      and s not in (entry.get("title", "") or "").lower()
                      and s not in (entry.get("category", "") or "").lower()
                      and s not in (entry.get("file_path", "") or "").lower()):
                continue
            m = scoped_meta.get(code)
            doc_cat = (entry.get("doc_category") or (m or {}).get("doc_category")
                       or kb_default_cat)
            if cat and doc_cat not in cat:
                continue
            if og and (bool((entry.get("source_kb_id") or "").strip())
                       != (og == "external")):
                continue
            codes.append(code)
        for code, m in scoped_meta.items():
            if not code or code in seen or code in tomb:
                continue
            seen.add(code)
            if s and (s not in code.lower()
                      and s not in ((m or {}).get("title", "") or "").lower()):
                continue
            doc_cat = (m or {}).get("doc_category") or kb_default_cat
            if cat and doc_cat not in cat:
                continue
            if og == "external":
                continue  # 孤儿条目无来源打标，视为本库原生
            codes.append(code)
        out = {c for c in codes if (c in pub) == (wf == "built")}
        if include_refs and og != "local":
            out |= _ref_doc_codes(kb_id, search, category, wf, wiki_published)
        return out

    identities: set[str] = set()
    for code, m in scoped_meta.items():
        if not code or code in tomb:
            continue
        if s:
            mm = m or {}
            if (s not in code.lower()
                    and s not in (mm.get("title") or "").lower()
                    and s not in (mm.get("category") or "").lower()
                    and s not in (mm.get("source_file") or "").lower()
                    and s not in (mm.get("file") or "").lower()):
                continue
        if cat:
            doc_cat = (cat_map.get(code)
                       or (m or {}).get("doc_category")
                       or kb_default_cat)
            if doc_cat not in cat:
                continue
        if og and (bool(src_map.get(code)) != (og == "external")):
            continue
        identities.add(code)
    if include_refs and og != "local":
        identities |= _ref_doc_codes(kb_id, search, category, wiki_status, wiki_published)
    return identities


@router.get("/documents/count", summary="文档总数")
def count_documents(search: str = "", kb_id: str = "", category: str = "", wiki_status: str = "",
                    origin: str = "", current_user=Depends(get_current_user)):
    # 与预览栏总数同口径（_visible_doc_codes）：以 page_index 快照为准，统计真实「已构建」
    # 文档数（排除墓碑、涵盖 UPLOAD/ 上传文件、自动排除未构建登记）。kb_id 不存在 → 404。
    # category 非空时按文档类型标签过滤，与 /documents 列表筛选口径一致。
    # wiki_status 非空时切换为列表同口径（registry ∪ 孤儿）再按已发布集合二分。
    kb_id = (kb_id or "").strip()
    if kb_id:
        from app import kb_registry
        if not kb_registry.get_entry(kb_id):
            raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    wf = (wiki_status or "").strip()
    if wf and wf not in ("built", "missing"):
        raise HTTPException(status_code=400, detail=f"非法 Wiki 状态筛选值: {wf}")
    og = (origin or "").strip()
    if og and og not in ("local", "external"):
        raise HTTPException(status_code=400, detail=f"非法来源筛选值: {og}")
    published = _wiki_published_codes(kb_id) if wf else None
    # include_refs=True：计数含引用迁移虚拟条目，与 /documents 列表总数同口径
    return {"total": len(_visible_doc_codes(search, kb_id, category, wf, published,
                                          include_refs=True, origin=og))}


@router.get("/documents/codes", summary="当前筛选下全量文档编号（跨页全选用）")
def list_document_codes(search: str = "", kb_id: str = "", category: str = "", wiki_status: str = "",
                        origin: str = "", current_user=Depends(get_current_user)):
    """返回当前筛选（搜索/类别/Wiki 状态）下全部已构建文档的 code，供前端跨页全量全选。

    与 /documents/count 同口径（_visible_doc_codes）：全选范围即预览栏总数对应的文件集合，
    选定某标签时仅含该标签下文件；排除墓碑与未构建登记。"""
    kb_id = (kb_id or "").strip()
    if kb_id:
        from app import kb_registry
        if not kb_registry.get_entry(kb_id):
            raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    cat = (category or "").strip()
    _parse_category_filter(cat)  # 多选校验（逗号分隔动态类别 id），非法值 → 400
    wf = (wiki_status or "").strip()
    if wf and wf not in ("built", "missing"):
        raise HTTPException(status_code=400, detail=f"非法 Wiki 状态筛选值: {wf}")
    og = (origin or "").strip()
    if og and og not in ("local", "external"):
        raise HTTPException(status_code=400, detail=f"非法来源筛选值: {og}")
    published = _wiki_published_codes(kb_id) if wf else None
    codes = sorted(_visible_doc_codes(search, kb_id, cat, wf, published, origin=og))
    return {"codes": codes, "total": len(codes)}


@router.get("/document/chunks", response_model=list[KBChunk], summary="文档分块列表")
def get_document_chunks(
    code: str,
    branch: str = "",
    kb_id: str = "",
    current_user=Depends(get_current_user),
):
    """根据 branch 返回不同切块规则的分块：
    - branch=main 或 HrRAG：返回多级索引（条款+表格）分块
    - branch=simple 或 SimpleRAG：返回 SimpleRAG 向量库分块
    - branch 为空时，自动根据 doc_meta 中的 slice_method 决定

    kb_id: 目标知识库 ID（会话库/指定库）。空 → 全局活跃库（向后兼容）。
        此前该端点全链路只读活跃库，导致切换到非活跃库后其文档分块无法查看；
        现按 kb_id 作用域读取 doc_meta / registry / page_index / 向量库。
    """
    sfx = _scoped_suffix_safe(kb_id)  # None → 活跃库默认路径
    # 如果未指定 branch，从 doc_meta 读取切片方法
    if not branch:
        meta = _load_doc_meta_scoped(kb_id)
        dm = meta.get(code, {})
        slice_method = dm.get("slice_method", "HrRAG")
        branch = "simple" if slice_method == "SimpleRAG" else "main"
    else:
        # 兼容前端传入 HrRAG/SimpleRAG 或 main/simple
        if branch in ("SimpleRAG", "simple"):
            branch = "simple"
        else:
            branch = "main"

    if branch == "simple":
        return _get_simple_rag_chunks(code, sfx)

    # ── main 分支：返回多级索引分块 ──
    try:
        kb = _scoped_kb(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

    std = kb.documents.get(code)

    # 如果 code 直接找不到，尝试按 source_file 名称匹配
    if not std:
        registry = _load_registry_scoped(kb_id)
        entry = next((e for e in registry if e.get("standard_code") == code), None)
        src_name = None
        if entry:
            src_name = Path(entry.get("file_path", "")).name
        if src_name:
            for kcode, kdoc in kb.documents.items():
                if kdoc.source_file and Path(kdoc.source_file).name == src_name:
                    std = kdoc
                    break

    if not std:
        # 内存 KB 缺失但向量库可能已有向量（page_index 未同步）：兜底从主向量库读取分块
        fallback_chunks = _get_main_rag_chunks(code, sfx)
        if fallback_chunks:
            return fallback_chunks
        raise HTTPException(status_code=404, detail=f"标准 {code} 不在知识库中")

    chunks: list[KBChunk] = []
    for cid, clause in sorted(std.clauses.items()):
        chunks.append(KBChunk(
            chunk_id=cid, chunk_type="clause",
            title=clause.title or cid,
            text=clause.to_text(),
            page_num=clause.page_num or 0,
            page_label=clause.page_label or "",
        ))
    for tid, table in sorted(std.tables.items()):
        chunks.append(KBChunk(
            chunk_id=tid, chunk_type="table",
            title=table.title or tid,
            text=table.to_text(),
            page_num=table.page_num or 0,
            page_label=table.page_label or "",
        ))
    # 图片切块（VLM 生成的题注 + 内容描述）——第三类分块，此前展示层遗漏
    for fid, figure in sorted(getattr(std, "figures", {}).items()):
        chunks.append(KBChunk(
            chunk_id=fid, chunk_type="figure",
            title=figure.caption or fid,
            text=figure.to_text(),
            page_num=figure.page_num or 0,
            page_label=figure.page_label or "",
        ))
    return chunks


def _get_main_rag_chunks(code: str, suffix: str | None = None) -> list[KBChunk]:
    """内存 KB（page_index）缺失标准时的兜底：从主向量库按 standard_code 读取分块。
    向量库 meta 含 type/clause_id/table_id/page_num/page_label/title，足以支撑展示。
    suffix: 知识库作用域后缀（None → 全局活跃库）。"""
    try:
        from vector_store import get_vector_store
        store = get_vector_store(None, collection_name="pvc_u_clauses", suffix=suffix)
        result = store.get(where={"standard_code": code}, include=["documents", "metadatas"])
    except Exception as e:
        logger.debug(f"读取主向量库分块失败 {code}: {e}")
        return []
    ids = result.get("ids", []) or []
    docs = result.get("documents", []) or []
    metas = result.get("metadatas") or []
    chunks: list[KBChunk] = []
    for i, cid in enumerate(ids):
        meta = (metas[i] if i < len(metas) else {}) or {}
        ctype = meta.get("type") or "clause"
        if ctype == "document":
            continue  # 标准摘要块不属于分块展示口径
        doc = docs[i] if i < len(docs) else ""
        chunks.append(KBChunk(
            chunk_id=cid,
            chunk_type=ctype if ctype in ("clause", "table", "figure") else "clause",
            title=meta.get("title") or cid,
            text=doc or "",
            page_num=int(meta.get("page_num") or 0),
            page_label=meta.get("page_label") or "",
        ))
    chunks.sort(key=lambda c: c.chunk_id)
    return chunks


def _get_simple_rag_chunks(code: str, suffix: str | None = None) -> list[KBChunk]:
    """从 SimpleRAG 向量库中获取指定标准的分块。
    suffix: 知识库作用域后缀（None → 全局活跃库）。"""
    try:
        from vector_store import get_vector_store
        from config import SIMPLE_RAG_COLLECTION
        store = get_vector_store(None, collection_name=SIMPLE_RAG_COLLECTION, suffix=suffix)
        result = store.get(
            where={"standard_code": code},
            include=["documents", "metadatas"],
        )
    except Exception as e:
        logger.warning(f"获取 SimpleRAG chunks 失败 {code}: {e}")
        return []

    chunks: list[KBChunk] = []
    ids = result.get("ids", [])
    documents = result.get("documents", [])
    metadatas = result.get("metadatas", [])
    for cid, text, meta in zip(ids, documents, metadatas):
        meta = meta or {}
        chunks.append(KBChunk(
            chunk_id=cid,
            chunk_type=meta.get("type", "simple_chunk"),
            title=meta.get("clause_id", "") or meta.get("table_id", "") or "SimpleRAG chunk",
            text=text or "",
            page_num=meta.get("page_num", 0),
            page_label=meta.get("page_label", ""),
        ))
    return chunks


@router.post("/document/toggle", summary="切换文档启用状态")
def toggle_document(code: str, kb_id: str = "", current_user=Depends(get_current_user)):
    """kb_id 非空时按该库作用域读写 doc_meta（会话级选库，不依赖全局活跃库）。"""
    if code in _ref_only_codes(kb_id):
        raise HTTPException(status_code=400,
                            detail="引用文档不支持在本库启用/停用，请在源库操作或移除引用")
    with _doc_meta_lock:
        meta = _load_doc_meta_scoped(kb_id)
        meta.setdefault(code, {})
        meta[code]["enabled"] = not meta[code].get("enabled", True)
        _save_doc_meta_scoped(meta, kb_id)
        enabled = meta[code]["enabled"]
    _invalidate_meta_cache(_scoped_suffix_safe(kb_id))
    return {"code": code, "enabled": enabled}


class BatchToggleRequest(BaseModel):
    codes: list[str] = Field(min_length=1)
    enabled: bool
    kb_id: str = ""


@router.post("/documents/batch-toggle", summary="批量启用/停用文档")
def batch_toggle_documents(body: BatchToggleRequest, current_user=Depends(get_current_user)):
    """批量设置所选文档的启用状态（仅改 doc_meta.enabled，不触发重建）。

    与单文件 toggle 同口径：kb_id 非空按该库作用域读写；停用后检索不再召回，
    数据（向量/分片/Wiki）均保留，重新启用即恢复。
    """
    owner = (body.kb_id or "").strip()
    codes = list(dict.fromkeys(c.strip() for c in (body.codes or []) if c and c.strip()))
    if not codes:
        raise HTTPException(status_code=400, detail="codes 不能为空")
    # 引用条目守卫：启用/停用读的是源库 doc_meta，本库写无效，跳过
    _ref_only = _ref_only_codes(owner)
    ref_skipped = [c for c in codes if c in _ref_only]
    codes = [c for c in codes if c not in _ref_only]
    if not codes:
        raise HTTPException(status_code=400, detail="所选文档均为引用条目，不支持启用/停用")
    with _doc_meta_lock:
        meta = _load_doc_meta_scoped(owner)
        for c in codes:
            meta.setdefault(c, {})["enabled"] = bool(body.enabled)
        _save_doc_meta_scoped(meta, owner)
    _invalidate_meta_cache(_scoped_suffix_safe(owner))
    logger.info(f"批量{'启用' if body.enabled else '停用'}文档 {len(codes)} 个（kb={owner or '活跃库'}）")
    return {"enabled": bool(body.enabled), "updated": codes, "count": len(codes),
            "ref_skipped": ref_skipped}


def _resolve_rebuild_source(code: str, kb_id: str = "") -> str | None:
    """解析重建源文件：本地优先，OSS 模式本地缺失时从 OSS 重新下载暂存。

    失败时写入 doc_meta（failed + error_msg）并返回 None（供单个/批量重建共用）。
    kb_id 非空时按该库作用域读 registry / 写 doc_meta（不依赖也不切换全局活跃库）。
    """
    registry = _load_registry_scoped(kb_id)
    entry = next((e for e in registry if e.get("standard_code") == code), None)
    if not entry:
        meta = _load_doc_meta_scoped(kb_id)
        meta.setdefault(code, {})["parse_status"] = "failed"
        meta[code]["error_msg"] = f"标准 {code} 未在注册表中找到"
        _save_doc_meta_scoped(meta, kb_id)
        return None

    source_file_raw = entry.get("file_path", "")
    # 使用智能路径解析，兼容 Windows 绝对路径 / Linux 容器路径
    resolved = _resolve_source_file(source_file_raw)
    if not resolved:
        # OSS 模式：本地源文件构建后已清理，从 OSS 重新下载暂存。
        # 优先 oss_key 直读（永久有效）；失败再回退 oss_url 签名直链（可能过期）。
        content = _download_oss_source_bytes(entry)
        via = "oss_key 直读"
        if not content:
            oss_url = entry.get("oss_url", "")
            if oss_url:
                try:
                    content = _download_file_from_url(oss_url)
                    via = "oss_url 签名直链"
                except Exception as e:
                    logger.debug(f"[rebuild] oss_url 下载失败 {code}: {e}")
        if content:
            try:
                fname = Path(source_file_raw).name or _filename_from_url(entry.get("oss_url", "")) or f"{code}.pdf"
                # OSS 源可能是透明加密文件（魔数非 %PDF）：先经解密服务（若已配置）尝试解密再暂存
                content = _decrypt_bytes_via_service(content, fname)
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                save_path = UPLOAD_DIR / fname
                with open(save_path, "wb") as f:
                    f.write(content)
                resolved = save_path
                logger.info(f"[rebuild] OSS 模式：已从 OSS 重新下载源文件（{via}） {fname}")
            except Exception as e:
                meta = _load_doc_meta_scoped(kb_id)
                meta.setdefault(code, {})["parse_status"] = "failed"
                meta[code]["error_msg"] = f"从 OSS 下载源文件失败：{e}"
                _save_doc_meta_scoped(meta, kb_id)
                return None
        else:
            meta = _load_doc_meta_scoped(kb_id)
            meta.setdefault(code, {})["parse_status"] = "failed"
            meta[code]["error_msg"] = "从 OSS 下载源文件失败：oss_key 直读与 oss_url 签名直链均不可用"
            _save_doc_meta_scoped(meta, kb_id)
            return None
    if resolved:
        return str(resolved)
    # 标记 failed 而不是抛错，让前端看到反馈
    meta = _load_doc_meta_scoped(kb_id)
    meta.setdefault(code, {})["parse_status"] = "failed"
    meta[code]["error_msg"] = f"源文件不存在：{source_file_raw}"
    _save_doc_meta_scoped(meta, kb_id)
    return None


@router.post("/document/rebuild", summary="重新解析文档（仅管理员）")
def rebuild_document(code: str, force: bool = False, kb_id: str = "", current_user=Depends(require_admin)):
    """重新解析文档（仅管理员可执行，普通用户返回 403）。

    force=True：若该文档正在解析中，先中断当前解析（kill 子进程）再重新开始。
    kb_id 非空时按该库作用域解析源文件与构建（会话级选库，不切换全局活跃库）。
    """
    interrupted = False
    if force:
        interrupted = _cancel_rebuild(code)
        if interrupted:
            logger.info(f"[rebuild] {code} 已中断当前解析，重新开始")

    if code in _rebuild_locks:
        return {"code": code, "status": "building", "message": "正在解析中，请稍后刷新"}

    source_file = _resolve_rebuild_source(code, kb_id)
    if not source_file:
        meta = _load_doc_meta_scoped(kb_id)
        msg = meta.get(code, {}).get("error_msg") or "源文件解析失败"
        return {"code": code, "status": "failed", "message": msg}

    _start_rebuild_thread(code, source_file, kb_id)
    msg = ("已中断当前解析并重新开始，完成后刷新查看结果" if interrupted
           else "已开始重新解析，完成后刷新查看结果")
    return {"code": code, "status": "building", "message": msg}


def _save_doc_meta_scoped(meta: dict[str, dict], kb_id: str = "") -> None:
    """按 kb_id 作用域写 doc_meta（文件 + KV，同一 sfx）；kb_id 空 → 活跃库。"""
    try:
        sfx = _scope_suffix(kb_id)
    except ValueError:
        logger.warning(f"[delete] doc_meta 作用域未知 kb_id，跳过写入: {kb_id}")
        return
    if sfx is None:
        return _save_doc_meta(meta)
    with _doc_meta_lock:
        with open(DATA_DIR / f"doc_meta{sfx}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        _kv_save(f"doc_meta{sfx}", meta)


def _write_manifest_records_scoped(records: dict, kb_id: str = "") -> None:
    """按 kb_id 作用域写 manifest（文件 + KV，同一 sfx）；kb_id 空 → 活跃库。"""
    try:
        sfx = _scope_suffix(kb_id)
    except ValueError:
        logger.warning(f"[delete] manifest 作用域未知 kb_id，跳过写入: {kb_id}")
        return
    if sfx is None:
        return _write_manifest_records(records)
    with open(DATA_DIR / f"build_manifest{sfx}.json", "w", encoding="utf-8") as f_m:
        json.dump({"records": records}, f_m, ensure_ascii=False, indent=2)
    _kv_save(f"build_manifest{sfx}", {"records": records})


def _physical_file_shared(owner: str, code: str, entry: dict | None,
                          source_file_path: str) -> bool:
    """判断待删文档的物理文件/OSS 对象是否仍被其他知识库引用。

    迁移/复制件的 file_path/oss_key 与源库完全相同：删除目标库副本时
    若直接删物理文件会连带毁掉源库仍在用的源文件。优先按来源库打标
    快判（源库 registry 仍含该 code），再兜底扫其他库 registry 的
    相同 file_path / 非空 oss_key 引用（库数量少，registry 读有缓存）。
    """
    from app import kb_registry
    if not entry:
        return False
    src_id = (entry.get("source_kb_id") or "").strip()
    if src_id and src_id != owner:
        try:
            src_entries = _load_registry_data(src_id).get("entries", [])
            if any(e.get("standard_code") == code for e in src_entries):
                return True
        except Exception:
            pass
    fp = os.path.normcase(os.path.normpath(source_file_path)) if source_file_path else ""
    oss_key = (entry.get("oss_key") or "").strip()
    if not fp and not oss_key:
        return False
    try:
        kbs = kb_registry.list_kbs()
    except Exception:
        return False
    for kb in kbs:
        kid = (kb.get("id") or "").strip()
        if not kid or kid == owner:
            continue
        try:
            other_entries = _load_registry_data(kid).get("entries", [])
        except Exception:
            continue
        for e in other_entries:
            if fp:
                efp = e.get("file_path") or ""
                if efp and os.path.normcase(os.path.normpath(efp)) == fp:
                    return True
            if oss_key and (e.get("oss_key") or "").strip() == oss_key:
                return True
    return False


def _delete_one(code: str, kb_id: str = "", skip_vector: bool = False,
                keep_physical: bool = False) -> list[str]:
    """删除单个文档的所有数据（按显式 kb_id 作用域，不依赖也不切换全局活跃库）：
    registry(+墓碑) / page_index KB / 云端 KV 分片 / 向量表 / 物理文件 / doc_meta / manifest。

    kb_id 空 → 当前活跃库（兼容旧调用）；显式 kb_id → 全程按该库 sfx 作用域，
    杜绝删除时误伤其他库或依赖全局活跃库导致的竞争。
    skip_vector=True 时跳过向量表清理（由调用方批量处理，避免 N*2 次网络往返）。
    keep_physical=True 时跳过物理源文件与云端 blob 删除（迁移覆盖冲突场景：
    目标旧文档与源文档可能共享同一物理文件/OSS 对象，误删会连带毁掉源文件）。

    稳定性保障：
    - 与构建互斥：正在解析的文档拒绝删除（409），防构建回写复活；
    - registry 读-改-写全程持 _registry_lock，防并发陈旧写回丢失删除；
    - 墓碑先行且持久化失败即中止（防无墓碑删除必然复活）；
    - page_index 删除失败重试一次后抛错（不再静默"成功"）；
    - 无论成败均失效作用域缓存（防 30s TTL 内列表仍显示已删文档）。

    返回 warnings 列表（非致命残留，如云端分片/向量清理失败），供端点透出。
    """
    import config as _cfg2
    from retrieval.retriever import get_kb, _scoped_kb_path, invalidate_scoped_kb
    owner = (kb_id or "").strip()
    # 解析真实后缀（用于 KV key / 向量表 / 墓碑）与 get_kb 参数（活跃库归一化为 None）
    try:
        real_sfx = _scope_suffix(owner) if owner else _cfg2.get_embed_version_suffix()
    except ValueError:
        raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    real_sfx = real_sfx or ""
    active_sfx = _cfg2.get_embed_version_suffix() or ""
    kb_arg = None if real_sfx == active_sfx else real_sfx

    # 与构建互斥：正在解析的文档若被删除，构建子进程/收尾线程随后会回写
    # page_index/向量/registry/manifest，已删文档必然复活（与迁移端点同口径）。
    if code in _rebuild_locks:
        raise HTTPException(
            status_code=409,
            detail=f"文档 {code} 正在解析中，请先停止解析或等待完成后再删除")

    warnings: list[str] = []
    try:
        # 1+2. registry 删除该 code 的所有条目 + 落删除墓碑（防陈旧一侧并集复活）。
        # 读-改-写全程持锁：并发自愈/回同步/刷新签名不得用旧快照写回已删条目。
        with _registry_lock:
            reg_data = _load_registry_data(owner or None)
            entries = reg_data.get("entries", [])
            entry = next((e for e in entries if e.get("standard_code") == code), None)
            source_file_path = entry.get("file_path", "") if entry else ""
            before = len(entries)
            reg_data["entries"] = [e for e in entries if e.get("standard_code") != code]
            # 先落墓碑（持久化失败抛错中止，此时 registry 尚未写回，删除未生效）
            _tombstone_add(real_sfx, [code])
            _write_registry(reg_data, owner or None)
            if len(reg_data["entries"]) == before:
                logger.warning(f"[delete] registry 中未找到 {code}，仍继续清理 KB/向量")

        # 3. 从 page_index 删除（优先分片存储，回退单文件模式）；失败重试一次，
        # 仍失败则抛错——此前仅告警吞掉，端点返回"已删除"但分片仍在（删不掉）。
        _pi_err: Exception | None = None
        for _attempt in (1, 2):
            try:
                from knowledge_base.page_index_store import open_store, store_exists
                kb_path = _scoped_kb_path(kb_arg)
                if store_exists(kb_path):
                    store = open_store(kb_path)
                    store.remove_document(code)
                    logger.info(f"[delete] 分片存储已删除 {code}")
                else:
                    # 回退：单文件模式（小库）
                    kb = get_kb(kb_arg)
                    if code in kb.documents:
                        del kb.documents[code]
                        kb.clause_index = {k: v for k, v in kb.clause_index.items() if k[0] != code}
                        kb.table_index = {k: v for k, v in kb.table_index.items() if k[0] != code}
                        from knowledge_base.page_index import save_kb
                        save_kb(kb, kb_path)
                        logger.info(f"已从 {kb_path.name} 删除标准 {code}")
                _pi_err = None
                break
            except Exception as e:
                _pi_err = e
                logger.warning(f"从 page_index 删除标准失败（第 {_attempt}/2 次）: {e}")
        if _pi_err is not None:
            raise RuntimeError(f"page_index 删除失败（{code}）: {_pi_err}")

        # 3.5 删除云端 KV 分片（按作用域前缀，防止其他端/重启后从云端分片复活）；
        # 失败重试一次，仍失败记入 warnings（墓碑已压制可见性，重试删除可补齐）。
        try:
            from app.kb_meta_kv import kv_delete, get_kv_key_page_index_doc_prefix
            _shard_key = get_kv_key_page_index_doc_prefix(kb_arg) + code
            if not kv_delete(_shard_key) and not kv_delete(_shard_key):
                warnings.append(f"云端分片删除失败（{code}），文档已隐藏，建议稍后重试删除以彻底清理")
        except Exception as e:
            logger.warning(f"删除云端 page_index 分片失败: {e}")
            warnings.append(f"云端分片删除异常（{code}）: {e}")

        # 3.6 清理 PolarDB 向量表（按 real_sfx 显式定位，不依赖全局活跃库）。
        #     skip_vector=True 时跳过（由 batch_delete_documents 批量处理）。
        if not skip_vector:
            warnings.extend(_delete_vectors_for_code(code, real_sfx))

        # 4. 删除物理源文件（含历史遗留上传 OSS 对象）；keep_physical=True 时跳过
        #    （迁移覆盖：物理文件/blob 可能与源文档共享，删除会毁掉仍在用的源文件）
        if not keep_physical:
            # 共享保护：迁移/复制件与源库共享同一物理文件/OSS 对象，
            # 其他库仍引用时仅删本库数据，不动物理文件与云端 blob。
            if _physical_file_shared(owner, code, entry, source_file_path):
                logger.info(f"[delete] {code} 物理文件仍被其他知识库引用，仅删除本库数据（保留物理文件/blob）")
            else:
                _delete_physical_file(source_file_path, entry.get("oss_key", "") if entry else "")

                # 4.5 删除云端 KV 字节持久化（本地上传 blob，防止云端残留无效下载源）
                try:
                    if source_file_path:
                        _file_blob_delete(Path(source_file_path).name)
                except Exception as e:
                    logger.warning(f"删除云端文件字节持久化失败（忽略）: {e}")

        # 5. 删除 doc_meta（按作用域；读-改-写全程持锁，防并发构建状态写入互相覆盖）
        with _doc_meta_lock:
            meta = _load_doc_meta_scoped(owner)
            if code in meta:
                meta.pop(code, None)
                _save_doc_meta_scoped(meta, owner)

        # 6. 从 manifest 中移除（按作用域，KV 优先读 + 双写）
        try:
            manifest_data = _load_manifest_scoped(owner)
            if code in manifest_data:
                del manifest_data[code]
                _write_manifest_records_scoped(manifest_data, owner)
                logger.info(f"已从 manifest 删除 {code}")
        except Exception as e:
            logger.warning(f"删除 manifest 记录失败：{e}")
            warnings.append(f"manifest 记录删除失败（{code}）: {e}")
    finally:
        # 无论成败/失败路径均失效作用域缓存：此前仅成功路径失效，异常时
        # 30s TTL 内列表/计数仍显示已删文档（前端看起来"删不掉"）。
        try:
            invalidate_scoped_kb(kb_arg)
        except Exception:
            pass
        _FILE_URL_IDX_CACHE.pop(owner, None)
    return warnings



def _delete_vectors_for_code(code: str, real_sfx: str) -> list[str]:
    """删除单个 code 在两个向量表中的所有向量（含重试）；返回残留/失败 warnings。"""
    warnings: list[str] = []
    try:
        from config import SIMPLE_RAG_COLLECTION
        from vector_store import get_vector_store
        for is_simple, name in ((False, "pvc_u_clauses"), (True, SIMPLE_RAG_COLLECTION)):
            store = get_vector_store(collection_name=name, suffix=real_sfx)
            leftover = -1
            for attempt in (1, 2):
                store.delete(where={"standard_code": code})
                leftover = store.count(where={"standard_code": code})
                if leftover == 0:
                    break
                logger.warning(
                    f"PolarDB 向量表 {store.collection_name} 删除 {code} 后"
                    f"仍残留 {leftover} 条向量（第 {attempt}/2 次）"
                )
            if leftover != 0:
                msg = (f"向量表 {store.collection_name} 标准 {code} 清理不完整"
                       f"（残留 {leftover}），问答仍可能召回该文档，请重试删除")
                logger.error(f"[delete] {msg}")
                warnings.append(msg)
            else:
                logger.info(f"已从 PolarDB 向量表 {store.collection_name} 删除标准 {code}")
    except Exception as e:
        msg = f"删除 PolarDB 向量失败，向量库可能残留（{code}）: {e}"
        logger.error(f"[delete] {msg}")
        warnings.append(msg)
    return warnings


def _batch_delete_vectors(codes: list[str], kb_id: str = "") -> list[str]:
    """批量删除多个 code 的向量（单条 SQL WHERE standard_code = ANY(...)）。

    相比逐条删除，将 N*2 次网络往返压缩为 2 次，大幅减少批删耗时。
    含残留校验 + 重试一次；返回残留/失败 warnings（供端点透出，不再静默"成功"）。
    """
    if not codes:
        return []
    import config as _cfg2
    owner = (kb_id or "").strip()
    try:
        real_sfx = _scope_suffix(owner) if owner else _cfg2.get_embed_version_suffix()
    except ValueError:
        real_sfx = _cfg2.get_embed_version_suffix()
    real_sfx = real_sfx or ""
    warnings: list[str] = []
    try:
        from config import SIMPLE_RAG_COLLECTION
        from vector_store import get_vector_store
        for is_simple, name in ((False, "pvc_u_clauses"), (True, SIMPLE_RAG_COLLECTION)):
            store = get_vector_store(collection_name=name, suffix=real_sfx)
            leftover = -1
            for attempt in (1, 2):
                store.delete(where={"standard_code": codes})
                leftover = store.count(where={"standard_code": codes})
                if leftover == 0:
                    break
                logger.warning(
                    f"[batch-delete] 向量表 {store.collection_name} 批量删除后"
                    f"仍残留 {leftover} 条向量（第 {attempt}/2 次）"
                )
            if leftover != 0:
                msg = (f"向量表 {store.collection_name} 批量删除后仍残留 {leftover} 条向量，"
                       f"问答仍可能召回已删文档，请重试删除")
                logger.error(f"[batch-delete] {msg}")
                warnings.append(msg)
            else:
                logger.info(
                    f"[batch-delete] 已从向量表 {store.collection_name} "
                    f"批量删除 {len(codes)} 个标准的向量"
                )
    except Exception as e:
        msg = f"批量删除向量失败，向量库可能残留: {e}"
        logger.error(f"[batch-delete] {msg}")
        warnings.append(msg)
    return warnings


def _rename_obj_keys(obj, old: str, new: str):
    """递归改名：dict 键与 str 值全等于 old 者替换为 new（仅全等匹配）。"""
    if isinstance(obj, dict):
        return {(new if k == old else k): _rename_obj_keys(v, old, new)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_obj_keys(x, old, new) for x in obj]
    if isinstance(obj, str):
        return new if obj == old else obj
    return obj


def _rename_code(old: str, new: str, kb_id: str = "") -> dict:
    """跨所有数据源原地改名 standard_code：old → new（不重嵌入、不重建）。

    覆盖层（按作用域 sfx）：
      1. registry entries[].standard_code（本地文件 + KV）
      2. doc_meta 键（本地 + KV）
      3. build_manifest 键（本地 + KV）
      4. page_index 分片：索引键 + 分片内容递归改名 + 作用域 KV 分片（删旧写新）；
         单文件模式则改 documents 键 + clause/table 索引键。
      5. PolarDB 向量表：UPDATE standard_code 列 + metadata 标签。
    返回各层影响计数（供调用方日志/展示）。
    """
    import config as _cfg2
    from datetime import datetime, timezone
    now_iso = datetime.now(timezone.utc).isoformat()
    owner = (kb_id or "").strip()
    try:
        real_sfx = _scope_suffix(owner) if owner else _cfg2.get_embed_version_suffix()
    except ValueError:
        raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    real_sfx = real_sfx or ""
    active_sfx = _cfg2.get_embed_version_suffix() or ""
    kb_arg = None if real_sfx == active_sfx else real_sfx

    result = {"registry": 0, "doc_meta": 0, "manifest": 0, "page_index": 0, "vectors": 0}

    # 1. registry entries[].standard_code 改名（本地文件 + KV 同作用域；读-改-写持锁）
    with _registry_lock:
        reg_data = _load_registry_data(owner or None)
        entries = reg_data.get("entries", [])
        # 冲突检查：new 不能已被其他文档占用（防止两个不同文档被合并）
        existing = {(e.get("standard_code") or "").strip()
                    for e in entries if isinstance(e, dict)}
        if new in existing:
            raise HTTPException(status_code=409, detail=f"编号 {new} 已被其他文档占用")
        from app.kb_registry import get_active_id
        from retrieval.wiki_contracts import WikiError, resolve_scope
        from retrieval.wiki_router import create_services
        try:
            wiki_service = create_services(resolve_scope(owner or get_active_id()))
            wiki_service.repository.prepare_transfer(old, new, wiki_service.repository, wiki_service.sources)
        except WikiError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc
        renamed = 0
        for e in entries:
            if isinstance(e, dict) and (e.get("standard_code") or "").strip() == old:
                e["standard_code"] = new
                e["updated_at"] = now_iso
                renamed += 1
        if renamed:
            reg_data["entries"] = entries
            _write_registry(reg_data, owner or None)
        result["registry"] = renamed

    # 2. doc_meta 键改名（按作用域，KV 优先读 + 双写）
    meta = _load_doc_meta_scoped(owner)
    if old in meta:
        val = meta.pop(old)
        if isinstance(val, dict):
            val = _rename_obj_keys(val, old, new)
        meta[new] = val
        _save_doc_meta_scoped(meta, owner)
        result["doc_meta"] = 1

    # 3. build_manifest 键改名（按作用域）
    try:
        manifest = _load_manifest_scoped(owner)
        if old in manifest:
            rec = manifest.pop(old)
            if isinstance(rec, dict):
                rec = _rename_obj_keys(rec, old, new)
            manifest[new] = rec
            _write_manifest_records_scoped(manifest, owner)
            result["manifest"] = 1
    except Exception as e:
        logger.warning(f"[rename] manifest 改名失败（忽略）: {e}")

    # 4. page_index 分片/单文件改名
    try:
        from knowledge_base.page_index_store import open_store, store_exists
        from retrieval.retriever import _scoped_kb_path, invalidate_scoped_kb
        from app.kb_meta_kv import (
            kv_save, kv_delete, get_kv_key_page_index_doc_prefix,
        )
        kb_path = _scoped_kb_path(kb_arg)
        prefix = get_kv_key_page_index_doc_prefix(kb_arg)
        if store_exists(kb_path):
            store = open_store(kb_path)
            idx = store._index.setdefault("documents", {})
            meta_entry = idx.pop(old, None)
            shard_doc = None
            if meta_entry is not None:
                # 先放回新键再取分片路径（_shard_path 依赖 idx[new] 的 file 名）
                idx[new] = meta_entry
                shard = store._shard_path(new)
                if shard and shard.exists():
                    try:
                        shard_doc = json.loads(shard.read_text(encoding="utf-8"))
                    except Exception:
                        shard_doc = None
                if isinstance(shard_doc, dict):
                    shard_doc = _rename_obj_keys(shard_doc, old, new)
                    shard.write_text(
                        json.dumps(shard_doc, ensure_ascii=False,
                                   separators=(",", ":")),
                        encoding="utf-8")
                store._doc_lru.pop(old, None)
                store._doc_lru.pop(new, None)
                store._atomic_write_index()
                result["page_index"] = 1
            # 作用域 KV 分片：删旧写新（不用 store 内部镜像，避免污染活跃库前缀）
            kv_delete(prefix + old)
            if isinstance(shard_doc, dict):
                kv_save(prefix + new, {"built_at": now_iso, "doc": shard_doc})
            invalidate_scoped_kb(kb_arg)
        else:
            # 单文件模式（小库）
            from retrieval.retriever import get_kb
            from knowledge_base.page_index import save_kb
            kb = get_kb(kb_arg)
            if old in kb.documents:
                doc = kb.documents.pop(old)
                try:
                    doc.standard_code = new
                except Exception:
                    pass
                kb.documents[new] = doc
                kb.clause_index = {
                    ((new,) + tuple(k[1:]) if isinstance(k, tuple) and k and k[0] == old else k): v
                    for k, v in kb.clause_index.items()}
                kb.table_index = {
                    ((new,) + tuple(k[1:]) if isinstance(k, tuple) and k and k[0] == old else k): v
                    for k, v in kb.table_index.items()}
                save_kb(kb, kb_path)
                invalidate_scoped_kb(kb_arg)
                result["page_index"] = 1
    except Exception as e:
        logger.warning(f"[rename] page_index 改名失败（忽略）: {e}")

    # 5. PolarDB 向量表：UPDATE standard_code 列 + metadata（原地改名，不重嵌入）
    try:
        from config import SIMPLE_RAG_COLLECTION
        from vector_store import get_vector_store
        for _is_simple, name in ((False, "pvc_u_clauses"), (True, SIMPLE_RAG_COLLECTION)):
            vstore = get_vector_store(collection_name=name, suffix=real_sfx)
            result["vectors"] += vstore.update_standard_code(old, new)
    except Exception as e:
        logger.warning(f"[rename] 向量表改名失败（忽略）: {e}")

    try:
        from retrieval.wiki_jobs import WikiJobs
        wiki_service.repository.identity_source(new, wiki_service.sources.document(new))
        WikiJobs(wiki_service.repository, wiki_service.sources, wiki_service.gateway).enqueue([new], "document-rename")
        result["wiki_status"] = "pending"
    except WikiError as exc:
        result["wiki_status"] = "retry_required"
        result["wiki_error"] = exc.reason
    logger.info(f"[rename] {old!r} → {new!r} (kb={owner or 'active'}) 完成: {result}")
    return result


def _delete_physical_file(source_file_path: str, oss_key: str = "") -> None:
    """删除物理文件：本地副本 + 历史遗留的上传 OSS 对象。

    本地上传已不再做 OSS 持久化（云端持久化走 PolarDB）；仅对历史
    条目中 hrrag-upload/ 前缀的旧对象做兼容清理。
    共享源 bucket（PROD/STANDARD_FILE/）为只读标准资源，平台无删除权限，
    删除文档时只清理 registry/向量/PolarDB 记录，不动共享 OSS 对象。
    """
    # 1. 仅历史上传专用 bucket（hrrag-upload/）的对象可删；共享 bucket 跳过
    if oss_key and oss_key.startswith(_UPLOAD_OSS_PREFIX):
        try:
            _bucket = _get_oss_bucket(upload=True)
            _bucket.delete_object(oss_key)
            logger.info(f"已删除上传 OSS 对象：{oss_key}")
        except Exception as e:
            logger.warning(f"删除上传 OSS 对象失败（忽略）：{oss_key} {e}")
    # 2. 本地副本
    if not source_file_path:
        return
    resolved = _resolve_source_file(source_file_path)
    if resolved and resolved.exists():
        try:
            resolved.unlink()
            logger.info(f"已删除源文件：{resolved}")
        except Exception as e:
            logger.warning(f"删除源文件失败：{resolved}，{e}")
    else:
        logger.warning(f"源文件不存在，无法删除：{source_file_path}")


def _ref_only_codes(kb_id: str = "") -> set[str]:
    """本库「仅引用」的 code（在 search_refs 白名单但无本库物理条目）。

    供物理操作（删除/重建/启用停用/物理迁移）兜底守卫：引用文档数据在
    源库，本库物理操作应跳过；读取失败降级空集（不阻断主流程）。
    """
    from app import kb_registry as _kbr
    try:
        refs = _kbr.get_search_refs(kb_id or None)
        ref_codes = {c for r in refs for c in (r.get("codes") or []) if c}
        if not ref_codes:
            return set()
        physical = {e.get("standard_code") for e in _load_registry_scoped(kb_id)
                    if e.get("standard_code")}
        return ref_codes - physical
    except Exception as e:
        logger.warning(f"[ref-guard] 引用白名单读取失败，跳过守卫: {e}")
        return set()


@router.delete("/document", summary="删除文档")
def delete_document(code: str, kb_id: str = "", current_user=Depends(get_current_user)):
    """删除单个文档（按显式 kb_id 作用域，空 → 当前活跃库）。

    正在解析的文档 → 409；kb_id 不存在 → 404；清理残留以 warnings 透出。
    仅引用条目（无本库物理数据）→ 转「移除引用」，绝不触碰源库数据。
    """
    if code in _ref_only_codes(kb_id):
        from app import kb_registry
        _owner = (kb_id or "").strip() or (kb_registry.get_active_id() or "").strip()
        removed = kb_registry.remove_search_refs(_owner, [code])
        return {"message": f"已移除引用 {code}（源库数据不受影响）", "ref_removed": removed}
    warnings = _delete_one(code, kb_id)
    _invalidate_meta_cache(_scoped_suffix_safe(kb_id))
    resp = {"message": f"已删除文档 {code}"}
    if warnings:
        resp["warnings"] = warnings
        resp["message"] = f"已删除文档 {code}（存在 {len(warnings)} 项清理警告，建议重试删除以彻底清理）"
    return resp


class BatchDeleteRequest(BaseModel):
    codes: list[str]
    kb_id: str = ""  # 显式作用域库（空 → 当前活跃库）；批删按此库 sfx 删除，不切换全局活跃库


@router.post("/documents/batch-delete", summary="批量删除文档")
def batch_delete_documents(
    body: BatchDeleteRequest,
    current_user=Depends(get_current_user),
):
    """批量删除多个文档（按显式 kb_id 作用域），返回成功和失败数量。

    性能优化：
    - page_index 删除改用分片存储 remove_document（避免全量读写大 JSON）
    - 向量表删除合并为单条 SQL WHERE standard_code = ANY(...)（避免 N*2 次网络往返）

    稳定性：逐 code 捕获失败原因（含解析中 409）；向量残留/清理警告随响应透出；
    无论部分成败均失效元信息缓存，前端刷新即见最新状态。
    """
    deleted, failed = 0, []
    failed_reasons: dict[str, str] = {}
    warnings: list[str] = []
    deleted_codes: list[str] = []
    # 去重（保持顺序）：重复 code 多次删除无意义且虚增计数
    codes = list(dict.fromkeys(c for c in (body.codes or []) if c))
    # 引用条目守卫：仅引用 code 无本库物理数据，跳过（前端本就不允许选中，兜底）
    _ref_only = _ref_only_codes(body.kb_id)
    ref_skipped = [c for c in codes if c in _ref_only]
    codes = [c for c in codes if c not in _ref_only]
    for code in codes:
        try:
            ws = _delete_one(code, body.kb_id, skip_vector=True)
            deleted += 1
            deleted_codes.append(code)
            warnings.extend(ws)
        except HTTPException as e:
            logger.warning(f"批量删除 {code} 被拒绝: {e.detail}")
            failed.append(code)
            failed_reasons[code] = e.detail
        except Exception as e:
            logger.error(f"批量删除 {code} 失败: {e}")
            failed.append(code)
            failed_reasons[code] = str(e)
    # 一次性批量删除向量（所有成功 code 合并为单条 WHERE IN 查询）
    if deleted_codes:
        warnings.extend(_batch_delete_vectors(deleted_codes, body.kb_id))
    _invalidate_meta_cache(_scoped_suffix_safe(body.kb_id))
    suffix = f"，{len(failed)} 个失败" if failed else ""
    resp = {
        "message": f"已删除 {deleted} 个文档{suffix}",
        "deleted": deleted,
        "failed": failed,
    }
    if failed_reasons:
        resp["failed_reasons"] = failed_reasons
    if ref_skipped:
        resp["ref_skipped"] = ref_skipped
    if warnings:
        resp["warnings"] = warnings
    return resp


class RenameCodeRequest(BaseModel):
    new_code: str
    kb_id: str = ""  # 显式作用域库（空 → 当前活跃库）


@router.patch("/document/code", summary="修改文档编号")
def rename_document_code(code: str, body: RenameCodeRequest,
                         current_user=Depends(get_current_user)):
    """行内编辑：修改文档的 standard_code（跨所有数据源原地改名，不重嵌入）。

    覆盖 registry / doc_meta / manifest / page_index 分片(+云端 KV) / 向量表，
    改名后失效元信息缓存，前端刷新即生效。
    """
    new_code = (body.new_code or "").strip()
    if not new_code:
        raise HTTPException(status_code=400, detail="编号不能为空")
    if new_code == code:
        return {"ok": True, "code": code}
    result = _rename_code(code, new_code, body.kb_id)
    _invalidate_meta_cache(_scoped_suffix_safe(body.kb_id))
    return {"ok": True, "old_code": code, "new_code": new_code, "detail": result}


class SetDocCategoryRequest(BaseModel):
    doc_category: str  # 动态类别注册表 id（standard_files / brand_manual / 自定义）
    kb_id: str = ""  # 显式作用域库（空 → 当前活跃库）


@router.patch("/document/category", summary="手动更改文件类别标签")
def set_document_category(code: str, body: SetDocCategoryRequest,
                          current_user=Depends(get_current_user)):
    """手动更改文件的类型标签（动态类别注册表内任意 id）。

    仅修改 registry + doc_meta 中的 doc_category 字段（按 kb_id 作用域），
    不触碰 page_index / 向量 / manifest，不触发任何重新解析或重建。
    改后失效元信息缓存，前端刷新即生效。
    """
    new_cat = (body.doc_category or "").strip()
    from app import doc_categories
    if new_cat not in doc_categories.category_ids():
        raise HTTPException(status_code=400,
                            detail=f"非法类别值: {new_cat}（类别不存在或已被删除）")
    owner = (body.kb_id or "").strip()
    with _registry_lock:
        reg_data = _load_registry_data(owner or None)
        entry = next((e for e in reg_data.get("entries", [])
                      if e.get("standard_code") == code), None)
        if not entry:
            raise HTTPException(status_code=404, detail=f"文档 {code} 不在该知识库注册表中")
        old_cat = entry.get("doc_category") or ""
        if old_cat == new_cat:
            return {"ok": True, "code": code, "doc_category": new_cat, "changed": False}
        entry["doc_category"] = new_cat
        _write_registry(reg_data, owner or None)
    with _doc_meta_lock:
        meta = _load_doc_meta_scoped(owner)
        if code in meta:
            meta[code]["doc_category"] = new_cat
            _save_doc_meta_scoped(meta, owner)
    _invalidate_meta_cache(_scoped_suffix_safe(owner))
    logger.info(f"[category] {code} 类别标签 {old_cat or '(无)'} → {new_cat}（kb={owner or '活跃库'}，仅改标签不重建）")
    return {"ok": True, "code": code, "doc_category": new_cat, "changed": True}


class MoveDocumentRequest(BaseModel):
    code: str
    from_kb_id: str
    to_kb_id: str
    mode: str = "move"  # move=整体迁移（源库移除）/ copy=复制（源库保留）
    on_conflict: str = "fail"  # 目标库同编号且同类别重复：fail=拒绝 / skip=跳过 / overwrite=覆盖


class BatchMoveRequest(BaseModel):
    """批量跨库迁移请求：所选文档 code 列表统一迁移到同一目标库。"""
    codes: list[str] = Field(min_length=1)
    from_kb_id: str = ""
    to_kb_id: str
    mode: str = "move"  # move=整体迁移 / copy=复制
    on_conflict: str = "fail"  # fail / skip / overwrite


# 跨库迁移串行锁：同一时刻仅允许一个迁移操作，避免并发迁移/删除相互踩踏
_doc_move_lock = threading.Lock()


# ── 批量迁移聚合上下文：元数据读-改-写聚合 + 并发 worker 共享快照 ─────────
_MOVE_BATCH_WORKERS = 6        # 并发度：向量/分片搬运为网络 IO 密集，无模型调用
_MOVE_BATCH_FLUSH_EVERY = 8    # 每 N 个文档聚合落盘一次元数据（边界必 flush）


class _MoveBatchContext:
    """批量迁移/复制的元数据聚合上下文（仅批量路径使用，单文档端点不传）。

    整批预加载 src/dst 的 registry/doc_meta/manifest/墓碑与 wiki services，
    worker 持 lock 对内存快照读-改-写，flush() 才真正落盘（每 N 文档 +
    暂停/终止/异常/结束边界），把每文档 20+ 次 PG/KV 事务压缩为周期性批量写。
    崩溃窗口（至多 N 文档元数据未落盘）由批量状态机 interrupted + 重跑修复兜底。
    """

    def __init__(self, from_kb_id: str, to_kb_id: str, src_sfx: str, dst_sfx: str):
        self.from_kb_id = from_kb_id
        self.to_kb_id = to_kb_id
        self.src_sfx = src_sfx
        self.dst_sfx = dst_sfx
        self.lock = threading.RLock()
        self.src_reg: dict = {"entries": []}
        self.dst_reg: dict = {"entries": []}
        self.src_meta: dict = {}
        self.dst_meta: dict = {}
        self.src_man: dict = {}
        self.dst_man: dict = {}
        self.src_ts: dict = {}
        self.dst_ts: dict = {}
        self.dirty: set[str] = set()
        # 墓碑增量（flush 时叠加到最新加载值，避免覆盖 _delete_one 等并发写入）
        self.ts_add: dict[str, set] = {src_sfx: set(), dst_sfx: set()}
        self.ts_clear: dict[str, set] = {src_sfx: set(), dst_sfx: set()}
        self._done_since_flush = 0
        self._wiki_services: dict = {}

    def preload(self) -> None:
        """整批一次性预加载两库元数据快照（替代逐文档全量 KV 读）。"""
        self.src_reg = _load_registry_data(self.from_kb_id)
        self.dst_reg = _load_registry_data(self.to_kb_id)
        self.src_meta = _load_doc_meta_scoped(self.from_kb_id)
        self.dst_meta = _load_doc_meta_scoped(self.to_kb_id)
        self.src_man = _load_manifest_scoped(self.from_kb_id)
        self.dst_man = _load_manifest_scoped(self.to_kb_id)
        self.src_ts = _load_tombstones(self.src_sfx)
        self.dst_ts = _load_tombstones(self.dst_sfx)

    def reload_dst(self) -> None:
        """覆盖/异类替换调用 _delete_one 后重载目标库快照（删除已自行落盘）。"""
        self.dst_reg = _load_registry_data(self.to_kb_id)
        self.dst_meta = _load_doc_meta_scoped(self.to_kb_id)
        self.dst_man = _load_manifest_scoped(self.to_kb_id)
        self.dst_ts = _load_tombstones(self.dst_sfx)
        self.dirty.discard("dst_reg")
        self.dirty.discard("dst_meta")
        self.dirty.discard("dst_man")
        self.ts_add[self.dst_sfx].clear()
        self.ts_clear[self.dst_sfx].clear()

    def wiki_services(self, kb_id: str):
        """wiki services 按库缓存（整批每库仅 create_services 一次，持锁防重复创建）。"""
        with self.lock:
            svc = self._wiki_services.get(kb_id)
            if svc is None:
                from retrieval.wiki_contracts import resolve_scope
                from retrieval.wiki_router import create_services
                svc = create_services(resolve_scope(kb_id))
                self._wiki_services[kb_id] = svc
            return svc

    def note_done(self) -> bool:
        """记一个文档处理完毕；返回是否达到周期 flush 阈值（调用方随后 flush）。"""
        with self.lock:
            self._done_since_flush += 1
            if self._done_since_flush >= _MOVE_BATCH_FLUSH_EVERY:
                self._done_since_flush = 0
                return True
            return False

    def flush(self) -> None:
        """把 dirty 快照落盘（复用既有双写器）；墓碑按增量叠加最新值。

        持 ctx 锁执行：flush 期间 worker 的快照读-改-写被短暂阻塞，
        保证落盘快照与后续内存修改不互相踩踏。
        """
        with self.lock:
            if not self.dirty and not any(self.ts_add.values()) and not any(self.ts_clear.values()):
                return
            if "src_reg" in self.dirty:
                _write_registry(self.src_reg, self.from_kb_id)
            if "dst_reg" in self.dirty:
                _write_registry(self.dst_reg, self.to_kb_id)
            if "src_meta" in self.dirty:
                _save_doc_meta_scoped(self.src_meta, self.from_kb_id)
            if "dst_meta" in self.dirty:
                _save_doc_meta_scoped(self.dst_meta, self.to_kb_id)
            if "src_man" in self.dirty:
                _write_manifest_records_scoped(self.src_man, self.from_kb_id)
            if "dst_man" in self.dirty:
                _write_manifest_records_scoped(self.dst_man, self.to_kb_id)
            self.dirty.clear()
            for sfx in (self.src_sfx, self.dst_sfx):
                adds, clears = self.ts_add[sfx], self.ts_clear[sfx]
                if not adds and not clears:
                    continue
                ts = _load_tombstones(sfx)
                now = datetime.now(timezone.utc).isoformat()
                for c in adds:
                    ts[c] = now
                for c in clears:
                    ts.pop(c, None)
                _save_tombstones(sfx, ts)
                adds.clear()
                clears.clear()
            self._done_since_flush = 0


def _norm_embedding(e) -> list[float]:
    """将向量库读回的 embedding 归一化为 list[float]。

    psycopg2 未注册 pgvector 适配器时，VECTOR 列以文本 '[0.1,0.2,...]' 形式返回；
    若原样回插 upsert（%s 传字符串）会因类型不匹配而失败，导致「源库向量已删、
    目标库未写入」的内容丢失。此处显式解析为 float 列表，与正常构建路径同格式。
    """
    if e is None:
        return []
    if isinstance(e, (list, tuple)):
        return [float(x) for x in e]
    s = str(e).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    elif s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    if not s:
        return []
    out: list[float] = []
    for part in s.split(","):
        part = part.strip()
        if part:
            out.append(float(part))
    return out


def _move_one_document(code: str, from_kb_id: str, to_kb_id: str,
                       mode: str = "move", on_conflict: str = "fail",
                       batch_ctx: "_MoveBatchContext | None" = None) -> dict:
    """迁移/复制单个文档的核心逻辑（不持锁、不失效缓存，由调用方统一处理）。

    batch_ctx 非空（批量并发路径）：registry/doc_meta/manifest/墓碑改为对
    上下文内存快照持锁读-改-写，由调用方周期 flush 落盘；分片索引延迟到
    整批结束统一重建。batch_ctx=None（单文档端点）行为不变。

    mode="move"：整体迁移（默认，源库移除归属）；
    mode="copy"：复制（源库 registry/doc_meta/manifest/分片/向量全部保留，
    目标库新建同 code 副本；不走 Wiki transfer 血缘，直接 enqueue 目标库构建）。
    on_conflict：目标库已存在「编号一致且文件类别一致」的重复文档时的策略——
    fail=409 拒绝（默认）；skip=跳过（返回 skipped=True）；
    overwrite=先删目标旧文档（keep_physical 保护共享物理文件）再写入。
    同编号但类别不一致不判定为重复：不询问，静默清理目标旧条目后写入。

    返回结果 dict，含 rebuild_triggered / warnings / need_active_reload 等，
    供单文档端点直接透出、批量端点聚合。校验失败以 HTTPException 抛出
    （批量端点按 code 捕获计入失败，不中断整批）。
    """
    import config as _cfg2
    from app import kb_registry

    code = (code or "").strip()
    if not code:
        raise HTTPException(status_code=400, detail="code 不能为空")
    if mode not in ("move", "copy"):
        raise HTTPException(status_code=400, detail=f"非法迁移模式: {mode}（仅支持 move / copy）")
    if on_conflict not in ("fail", "skip", "overwrite"):
        raise HTTPException(status_code=400,
                            detail=f"非法冲突策略: {on_conflict}（仅支持 fail / skip / overwrite）")
    src_kb = kb_registry.get_entry(from_kb_id)
    dst_kb = kb_registry.get_entry(to_kb_id)
    if not src_kb:
        raise HTTPException(status_code=404, detail=f"源知识库不存在: {from_kb_id}")
    if not dst_kb:
        raise HTTPException(status_code=404, detail=f"目标知识库不存在: {to_kb_id}")
    if code in _rebuild_locks:
        raise HTTPException(status_code=409, detail=f"文档 {code} 正在解析中，请稍后再迁移")

    src_sfx = _scope_suffix(from_kb_id) or ""
    dst_sfx = _scope_suffix(to_kb_id) or ""
    active_sfx = _cfg2.get_embed_version_suffix() or ""
    same_embed = ((src_kb.get("embed_display", "") or "")
                  == (dst_kb.get("embed_display", "") or ""))
    # 库类别（standard_files / brand_manual）仅用于信息透出：迁移一律为「平移」——
    # 直接搬运现有 page_index 切块与向量、只改归属，切块内容与标准号保持不变，
    # 不再按目标库规则重新解析（品牌手册 → 全品类等跨类别迁移同样平移）。
    src_cat = (src_kb.get("category") or "standard_files")
    dst_cat = (dst_kb.get("category") or "standard_files")
    same_category = src_cat == dst_cat
    # 向量能否原样复用取决于 Embedding 是否兼容：兼容 → 直接搬向量；
    # 不兼容 → 用搬运后的切块文本在目标库重嵌入（仍不重新解析 PDF）。
    direct_move = same_embed

    warnings: list[str] = []

    # 1. 校验源库 registry 存在该条目（批量路径读 ctx 快照，免逐文档全量 KV 读）。
    #    并发 worker 共享 ctx 快照：探针/冲突判定/覆盖清理与后续元数据修改
    #    均持 ctx 锁（单文档路径 nullcontext 零开销）；wiki/向量等网络 IO 不持锁。
    from contextlib import nullcontext
    _ctx_lock = batch_ctx.lock if batch_ctx is not None else nullcontext()
    with _ctx_lock:
        if batch_ctx is not None:
            src_reg = batch_ctx.src_reg
            dst_reg = batch_ctx.dst_reg
            _dst_ts = batch_ctx.dst_ts
            _dst_meta_probe = batch_ctx.dst_meta
            _src_meta_probe = batch_ctx.src_meta
        else:
            src_reg = _load_registry_data(from_kb_id)
            dst_reg = _load_registry_data(to_kb_id)
            _dst_ts = _load_tombstones(dst_sfx)
            _dst_meta_probe = _load_doc_meta_scoped(to_kb_id)
            _src_meta_probe = _load_doc_meta_scoped(from_kb_id)
        entry = next((e for e in src_reg.get("entries", [])
                      if e.get("standard_code") == code), None)
        if not entry:
            raise HTTPException(status_code=404, detail=f"文档 {code} 不在源知识库注册表中")
        # 重复判定：仅「编号一致且文件类别一致」才视为重复文件，此时才询问覆盖/跳过。
        # 类别口径与列表展示一致：registry/doc_meta 显式 doc_category 优先，
        # 无标签条目回落各自库类别；与预检查端点 _move_conflict_codes 同口径。
        _dst_entry = next((item for item in dst_reg.get("entries", [])
                           if item.get("standard_code") == code), None)
        _dst_present = (_dst_entry is not None
                        or (code in _dst_meta_probe and code not in _dst_ts))
        src_doc_cat = (entry.get("doc_category")
                       or (_src_meta_probe.get(code) or {}).get("doc_category")
                       or src_cat)
        conflict = False
        replaced_other_cat = False
        if _dst_present:
            dst_doc_cat = ((_dst_entry or {}).get("doc_category")
                           or (_dst_meta_probe.get(code) or {}).get("doc_category")
                           or dst_cat)
            if dst_doc_cat == src_doc_cat:
                conflict = True
            else:
                # 同编号不同类别：不是重复文件，无需询问；code 为唯一键，直接替换归属
                replaced_other_cat = True
                warnings.append(f"目标库存在同编号但不同类别的文档（{dst_doc_cat}），不判定为重复，直接替换")
        if conflict:
            if on_conflict == "skip":
                return {
                    "skipped": True,
                    "message": f"目标知识库已存在同编号且同类别的文档 {code}，按策略跳过",
                    "code": code,
                    "from_kb_id": from_kb_id,
                    "to_kb_id": to_kb_id,
                    "mode": mode,
                    "same_embed": same_embed,
                    "same_category": same_category,
                    "rebuild_triggered": False,
                    "need_rebuild": False,
                    "moved_any_vec": False,
                    "wiki_status": "skipped",
                    "warnings": [],
                    "need_active_reload": False,
                }
            if on_conflict == "overwrite":
                # 覆盖：先删目标库旧文档。物理文件/云端 blob 可能与源文档共享
                # （复制链路/迁移均不动物理文件），keep_physical=True 防误删源文件。
                if batch_ctx is not None:
                    batch_ctx.flush()  # 先落盘 pending 修改，_delete_one 独立读改写不丢数据
                ow_warnings = _delete_one(code, to_kb_id, keep_physical=True)
                warnings.extend(f"覆盖清理: {w}" for w in ow_warnings)
                if batch_ctx is not None:
                    batch_ctx.reload_dst()
                    dst_reg = batch_ctx.dst_reg  # 重载后重新绑定，后续修改写入新快照
                else:
                    dst_reg = _load_registry_data(to_kb_id)
            else:
                raise HTTPException(status_code=409, detail=f"目标知识库已存在同编号且同类别的文档 {code}")
        elif replaced_other_cat:
            # 同编号不同类别的静默替换：先清理目标旧条目，避免旧切块/向量残留；
            # keep_physical=True 保护可能与源文档共享的物理文件/云端 blob。
            if batch_ctx is not None:
                batch_ctx.flush()
            ow_warnings = _delete_one(code, to_kb_id, keep_physical=True)
            warnings.extend(f"替换清理: {w}" for w in ow_warnings)
            if batch_ctx is not None:
                batch_ctx.reload_dst()
                dst_reg = batch_ctx.dst_reg  # 重载后重新绑定，后续修改写入新快照
            else:
                dst_reg = _load_registry_data(to_kb_id)
    from retrieval.wiki_contracts import WikiError, resolve_scope
    from retrieval.wiki_router import create_services
    wiki_lineage_ok = True
    try:
        if batch_ctx is not None:
            wiki_source = batch_ctx.wiki_services(from_kb_id)
            wiki_target = batch_ctx.wiki_services(to_kb_id)
        else:
            wiki_source = create_services(resolve_scope(from_kb_id))
            wiki_target = create_services(resolve_scope(to_kb_id))
        if mode == "move":
            # 提速：源库 manifest 无该 code 的已发布卡片 → 无血缘可交接，跳过
            # prepare_transfer（免每文档全前缀 scan_fields 扫描）；后续
            # identity_source 无 lineage 返回 None 不抛错，enqueue 正常。
            _src_has_card = bool(wiki_source.repository.manifest()["documents"].get(code))
            if _src_has_card:
                try:
                    wiki_source.repository.prepare_transfer(code, code, wiki_target.repository, wiki_source.sources)
                except WikiError as exc:
                    if (on_conflict == "overwrite" or replaced_other_cat) and exc.reason == "wiki_identity_target_conflict":
                        # 目标 Wiki manifest 残留旧血缘（_delete_one 不清 wiki，覆盖/同编号异类替换均属此）：
                        # 降级为跳过血缘交接，后续直接 enqueue 目标库 Wiki 重建。
                        wiki_lineage_ok = False
                        warnings.append("目标库 Wiki 血缘冲突，已跳过血缘交接（Wiki 将在目标库重建）")
                    else:
                        raise
        # copy 模式：源库仍保留该 code，prepare_transfer/identity_source 的
        # 「源库必须移除」校验必然失败，故不走血缘交接，后续直接 enqueue 目标构建。
    except WikiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc
    now_iso = datetime.now(timezone.utc).isoformat()

    # 2. registry 迁移：move=源库移除 + 落墓碑（防陈旧一侧复活）；copy=源库原样保留。
    #    目标库追加 + 清墓碑（归属改章）。批量路径对 ctx 快照持锁修改，周期 flush。
    with _ctx_lock:
        entry = dict(entry)
        entry["kb_id"] = to_kb_id
        entry["updated_at"] = now_iso
        # 来源库打标：迁移/复制件标明来源库（前端列表展示；删除保护据此识别共享物理文件）
        entry["source_kb_id"] = from_kb_id
        entry["source_kb_name"] = (src_kb.get("name") or from_kb_id)
        # 文件类型标签随文档平移：保留原标签（品牌手册迁入标准文件库后仍显示
        # 「品牌手册」）；存量无标签条目以源库类别固化，避免迁入后回落目标库类别误标。
        entry["doc_category"] = entry.get("doc_category") or src_cat
        if mode == "move":
            src_reg["entries"] = [e for e in src_reg.get("entries", [])
                                  if e.get("standard_code") != code]
            if batch_ctx is not None:
                batch_ctx.dirty.add("src_reg")
                batch_ctx.ts_add[src_sfx].add(code)
            else:
                _tombstone_add(src_sfx, [code])
                _write_registry(src_reg, from_kb_id)

        if batch_ctx is None:
            dst_reg = _load_registry_data(to_kb_id)
        dst_reg["entries"] = [e for e in dst_reg.get("entries", [])
                              if e.get("standard_code") != code]
        dst_reg["entries"].append(entry)
        if batch_ctx is not None:
            batch_ctx.dirty.add("dst_reg")
            batch_ctx.ts_clear[dst_sfx].add(code)
        else:
            _write_registry(dst_reg, to_kb_id)
            _tombstone_clear(dst_sfx, [code])

        # 3. doc_meta 迁移（slice_method 等原样搬运，检索分支语义不变）；copy 模式源库保留
        try:
            src_meta = batch_ctx.src_meta if batch_ctx is not None else _load_doc_meta_scoped(from_kb_id)
            if mode == "move":
                m = src_meta.pop(code, None)
                if m is not None:
                    if batch_ctx is not None:
                        batch_ctx.dirty.add("src_meta")
                    else:
                        _save_doc_meta_scoped(src_meta, from_kb_id)
            else:
                m = src_meta.get(code)
            if m is not None:
                m = dict(m)  # 副本写入目标，避免 copy 模式原地污染源库内存快照
                # 类型标签与 registry 同口径随文档保留（无标签时以源库类别固化）
                m["doc_category"] = m.get("doc_category") or entry["doc_category"]
                dst_meta = batch_ctx.dst_meta if batch_ctx is not None else _load_doc_meta_scoped(to_kb_id)
                dst_meta[code] = m
                if batch_ctx is not None:
                    batch_ctx.dirty.add("dst_meta")
                else:
                    _save_doc_meta_scoped(dst_meta, to_kb_id)
        except Exception as e:
            warnings.append(f"doc_meta 迁移失败: {e}")

        # 4. manifest 迁移；copy 模式源库保留
        try:
            src_man = batch_ctx.src_man if batch_ctx is not None else _load_manifest_scoped(from_kb_id)
            if mode == "move":
                rec = src_man.pop(code, None)
                if rec is not None:
                    if batch_ctx is not None:
                        batch_ctx.dirty.add("src_man")
                    else:
                        _write_manifest_records_scoped(src_man, from_kb_id)
            else:
                rec = src_man.get(code)
            if rec is not None:
                dst_man = batch_ctx.dst_man if batch_ctx is not None else _load_manifest_scoped(to_kb_id)
                dst_man[code] = rec
                if batch_ctx is not None:
                    batch_ctx.dirty.add("dst_man")
                else:
                    _write_manifest_records_scoped(dst_man, to_kb_id)
        except Exception as e:
            warnings.append(f"manifest 迁移失败: {e}")

    # 5. page_index 分片 + 向量表：一律「平移」——搬运现有切块与向量、只改归属，
    #    切块内容与标准号保持不变，绝不重新解析 PDF（跨类别如品牌手册 → 全品类同样平移）。
    from knowledge_base.page_index_store import open_store
    from retrieval.retriever import _scoped_kb_path
    from app.kb_meta_kv import (
        get_kv_key_page_index_doc_prefix, kv_delete,
    )
    from config import SIMPLE_RAG_COLLECTION
    from vector_store import get_vector_store

    src_store = open_store(_scoped_kb_path(src_sfx))
    dst_store = open_store(_scoped_kb_path(dst_sfx))
    src_kv = get_kv_key_page_index_doc_prefix(src_sfx)

    # 5a. page_index 分片搬运：store 内部已按各自 suffix 双写本地分片与云端 KV
    #     （KbStore.suffix 由库目录名推导，src/dst 归属天然正确，无需显式补写）。
    #     批量并发路径 update_index=False：open_store 每次新建实例，逐文档写
    #     index.json 会互相覆盖，整批结束后由调用方 rewrite_index 统一重建。
    _upd_index = batch_ctx is None
    raw = None
    pageindex_ok = True
    try:
        # 纯平移读原始分片 dict（零对象转换）：旧路径 get_doc→_dict_to_std 逐切块
        # 构造对象、put_document→_std_to_dict 再序列化回 dict，大手册数千切块双倍
        # CPU 开销且 GIL 下并发 worker 互相排队；dict 直通原样保留全部字段。
        raw = src_store.get_doc_raw(code)
        if raw is not None:
            dst_store.put_document(code, raw, update_index=_upd_index)
            if mode == "move":
                src_store.remove_document(code, update_index=_upd_index)
        else:
            # 源库无 page_index 分片：无法搬运切块内容，仅迁移元数据（+ 向量）
            pageindex_ok = False
            if mode == "move":
                kv_delete(src_kv + code)
            warnings.append("源库无 page_index 分片，仅迁移元数据与向量，请核对目标库分块")
    except Exception as e:
        pageindex_ok = False
        warnings.append(f"page_index 分片迁移失败: {e}")

    # 5b. 向量迁移：Embedding 兼容则原样搬运向量；不兼容则用搬运后的切块文本
    #     在目标库重嵌入（仍不重新解析 PDF，切块内容与标准号不变）。
    moved_any_vec = False
    if direct_move:
        # 直接搬运（含 embedding）：源/目标表同处一个 PolarDB → 首选服务端
        # INSERT...SELECT 库内复制（一次 SQL 往返、零客户端传输）；失败降级
        # 客户端读-写。仅在写入成功后再删源（避免源删目标未建 = 内容丢失）。
        for _is_simple, name in ((False, "pvc_u_clauses"), (True, SIMPLE_RAG_COLLECTION)):
            try:
                s_store = get_vector_store(collection_name=name, suffix=src_sfx)
                d_store = get_vector_store(collection_name=name, suffix=dst_sfx)
                copied = 0
                try:
                    s_store.ensure_tables()
                    copied = d_store.copy_from(s_store.table_name, {"standard_code": code})
                except Exception as ce:
                    logger.warning(f"[move] 向量服务端复制失败({name})，降级客户端搬运: {ce}")
                    res = s_store.get(where={"standard_code": code},
                                      include=["embeddings", "documents", "metadatas"])
                    ids = res.get("ids") or []
                    if ids:
                        embs = [_norm_embedding(x) for x in (res.get("embeddings") or [])]
                        d_store.upsert(ids, embs,
                                       res.get("documents") or [], res.get("metadatas") or [])
                        copied = len(ids)
                if copied:
                    if mode == "move":
                        s_store.delete(where={"standard_code": code})
                    moved_any_vec = True
            except Exception as e:
                warnings.append(f"向量迁移失败({name}): {e}")
    else:
        # Embedding 不兼容：不重新解析，改用已搬运的切块文本在目标库重嵌入
        if raw is not None:
            try:
                from knowledge_base.page_index import _dict_to_std
                std = _dict_to_std(raw)  # 仅重嵌入路径需要对象形态（懒转换）
                from kb_framework.incremental import upsert_standard_vectors
                from build_kb import _upsert_simple_rag_for_standard
                from api.llm_client import get_client
                llm = get_client()
                upsert_standard_vectors(
                    get_vector_store(collection_name="pvc_u_clauses", suffix=dst_sfx),
                    llm, std)
                moved_any_vec = True
                try:
                    from app.build_config import resolve_build_simple_rag
                    if resolve_build_simple_rag():
                        _upsert_simple_rag_for_standard(
                            get_vector_store(
                                collection_name=SIMPLE_RAG_COLLECTION, suffix=dst_sfx),
                            llm, std)
                except Exception as se:
                    warnings.append(f"SimpleRAG 重嵌入失败（已忽略）: {se}")
            except Exception as e:
                warnings.append(f"目标库重嵌入失败: {e}")
        else:
            warnings.append("Embedding 不兼容且无切块内容可重嵌入，目标库向量缺失")
        # 删除源库旧向量（Embedding 不兼容，不可复用）；copy 模式源库向量保留
        if mode == "move":
            for _is_simple, name in ((False, "pvc_u_clauses"), (True, SIMPLE_RAG_COLLECTION)):
                try:
                    get_vector_store(collection_name=name, suffix=src_sfx).delete(
                        where={"standard_code": code})
                except Exception as e:
                    warnings.append(f"源向量删除失败({name}): {e}")

    # 6. 平移完成：不再触发任何重新解析 / 重建（rebuild_triggered 恒 False，
    #    保留字段以兼容单文档端点透出与批量状态机 / 前端展示）。
    rebuild_triggered = False
    need_rebuild = False

    wiki_status = "retry_required"
    if pageindex_ok and moved_any_vec:
        try:
            from retrieval.wiki_jobs import WikiJobs
            # 复用内存分片 dict：免 enqueue/identity_source 从云端 KV 重复下载整份分片
            _raw_docs = {code: raw} if raw is not None else None
            if mode == "move" and wiki_lineage_ok:
                wiki_target.repository.identity_source(
                    code, raw if raw is not None else wiki_target.sources.document(code))
                WikiJobs(wiki_target.repository, wiki_target.sources, wiki_target.gateway).enqueue(
                    [code], "document-move", documents=_raw_docs)
            else:
                # copy 模式 / 覆盖降级：源库仍含该 code（或血缘未交接），
                # 不能走 transfer 血缘校验，直接 enqueue 目标库 Wiki 构建。
                WikiJobs(wiki_target.repository, wiki_target.sources, wiki_target.gateway).enqueue(
                    [code], "document-copy" if mode == "copy" else "document-move",
                    documents=_raw_docs)
            wiki_status = "pending"
        except WikiError as exc:
            warnings.append(f"Wiki 待重试: {exc.reason}")
    verb = "复制" if mode == "copy" else "平移"
    msg = f"文档 {code} 已从 {from_kb_id} {verb}到 {to_kb_id}（切块内容与标准号保持不变）"
    if mode == "copy":
        msg += "；源库文档已保留"
    if not direct_move:
        msg += "；Embedding 不兼容，已用原切块文本在目标库重嵌入（未重新解析）"
    if not pageindex_ok:
        msg += "；注意：源库缺 page_index 分片，请核对目标库分块"
    return {
        "message": msg,
        "skipped": False,
        "code": code,
        "from_kb_id": from_kb_id,
        "to_kb_id": to_kb_id,
        "mode": mode,
        "same_embed": same_embed,
        "same_category": same_category,
        "rebuild_triggered": rebuild_triggered,
        "need_rebuild": need_rebuild,
        "moved_any_vec": moved_any_vec,
        "wiki_status": wiki_status,
        "warnings": warnings,
        # 调用方据此在整批结束后统一失效缓存 + 重载活跃库（避免逐文档重载）
        "need_active_reload": (src_sfx == active_sfx or dst_sfx == active_sfx),
    }


def _finalize_move_cache(need_active_reload: bool, warnings: list[str]) -> None:
    """迁移结束后统一失效两库缓存（含活跃库默认单例），必要时重载活跃库。"""
    _invalidate_meta_cache(None)
    if need_active_reload:
        try:
            from retrieval.retriever import reload_kb_blocking
            reload_kb_blocking()
        except Exception as e:
            warnings.append(f"活跃库缓存重载失败: {e}")


def _resolve_move_kbs(body_from: str, body_to: str) -> tuple[str, str]:
    """解析并校验迁移的源/目标库 ID（两端点共用）。

    from_kb_id 遵循全代码库「空 → 全局活跃库」惯例（会话级选库 '' 表示跟随默认库）；
    to_kb_id 为目标库必须显式指定。
    """
    from app import kb_registry
    from_kb_id = ((body_from or "").strip()
                  or (kb_registry.get_active_id() or "").strip())
    to_kb_id = (body_to or "").strip()
    if not from_kb_id or not to_kb_id:
        raise HTTPException(status_code=400, detail="from_kb_id / to_kb_id 不能为空")
    if from_kb_id == to_kb_id:
        raise HTTPException(status_code=400, detail="源库与目标库相同，无需迁移")
    return from_kb_id, to_kb_id


@router.post("/document/move", summary="跨知识库迁移文档")
def move_document(body: MoveDocumentRequest, current_user=Depends(get_current_user)):
    """将单个文档从源知识库「平移」到目标知识库（不切换全局活跃库）。

    平移语义：搬运现有 page_index 切块与向量、只修改知识库归属（registry / doc_meta /
    manifest / 分片本地 + 云端 KV / 向量表 / 删除墓碑），切块内容与标准号保持不变，
    绝不重新解析 PDF（品牌手册 → 全品类等跨类别迁移同样平移）。向量处理按 Embedding
    是否兼容分流：兼容则原样搬运向量（含 embedding）；不兼容则用搬运后的切块文本在
    目标库重嵌入（仍不解析 PDF）。源文件 oss_key/file_path 随 registry 条目迁移，
    OSS 对象按文件名全局键无需搬动。

    mode=copy 时为复制：源库全部数据保留，目标库新建同 code 副本；
    on_conflict=skip/overwrite 处理目标库「编号一致且类别一致」的重复冲突
    （默认 fail 拒绝）；同编号不同类别不算重复，直接替换。
    """
    from_kb_id, to_kb_id = _resolve_move_kbs(body.from_kb_id, body.to_kb_id)
    if (body.code or "").strip() in _ref_only_codes(from_kb_id):
        raise HTTPException(status_code=400,
                            detail="该文档在源库为引用条目（数据在被引用源库），不支持物理迁移，请用引用迁移")
    if not _doc_move_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="已有迁移操作进行中，请稍后重试")
    try:
        result = _move_one_document((body.code or "").strip(), from_kb_id, to_kb_id,
                                    mode=body.mode, on_conflict=body.on_conflict)
        warnings = result.get("warnings") or []
        _finalize_move_cache(bool(result.get("need_active_reload")), warnings)
        result["warnings"] = warnings
        result.pop("need_active_reload", None)
        return result
    finally:
        _doc_move_lock.release()


def _move_conflict_codes(codes: list[str], from_kb_id: str, to_kb_id: str) -> set[str]:
    """预检查：仅「编号一致且文件类别一致」才判定为重复文件。

    与 _move_one_document 的冲突判定同口径，保证前端预检结果与实际执行一致。
    类别口径与列表展示一致：registry/doc_meta 显式 doc_category 优先，
    无标签条目回落各自库类别；目标存在性 = registry ∪ doc_meta（排除墓碑）。
    """
    from app import kb_registry
    src_default = (kb_registry.get_entry(from_kb_id) or {}).get("category") or "standard_files"
    dst_default = (kb_registry.get_entry(to_kb_id) or {}).get("category") or "standard_files"
    src_meta = _load_doc_meta_scoped(from_kb_id)
    src_cat_map: dict[str, str] = {}
    for e in _load_registry_data(from_kb_id).get("entries", []):
        c = e.get("standard_code")
        if c:
            src_cat_map[c] = (e.get("doc_category")
                              or (src_meta.get(c) or {}).get("doc_category")
                              or src_default)
    dst_meta = _load_doc_meta_scoped(to_kb_id)
    ts = _load_tombstones(_scope_suffix(to_kb_id) or "")
    dst_cat_map: dict[str, str] = {}
    for e in _load_registry_data(to_kb_id).get("entries", []):
        c = e.get("standard_code")
        if c:
            dst_cat_map[c] = (e.get("doc_category")
                              or (dst_meta.get(c) or {}).get("doc_category")
                              or dst_default)
    for c in dst_meta:
        if c not in ts and c not in dst_cat_map:
            dst_cat_map[c] = (dst_meta.get(c) or {}).get("doc_category") or dst_default
    return {c for c in codes
            if c in dst_cat_map and src_cat_map.get(c, src_default) == dst_cat_map[c]}


@router.post("/documents/move-precheck", summary="迁移/复制前冲突预检查")
def move_precheck(body: BatchMoveRequest, current_user=Depends(get_current_user)):
    """检查所选文档在目标库是否存在「编号一致且文件类别一致」的重复文件，
    供前端在发起迁移/复制前询问用户选择覆盖或跳过；同编号不同类别不算重复。
    missing 为不在源库注册表的 code。
    """
    from_kb_id, to_kb_id = _resolve_move_kbs(body.from_kb_id, body.to_kb_id)
    codes = list(dict.fromkeys(c.strip() for c in (body.codes or []) if c and c.strip()))
    if not codes:
        raise HTTPException(status_code=400, detail="codes 不能为空")
    src_reg = _load_registry_data(from_kb_id)
    src_codes = {e.get("standard_code") for e in src_reg.get("entries", [])}
    conflicts = sorted(_move_conflict_codes(codes, from_kb_id, to_kb_id))
    missing = [c for c in codes if c not in src_codes]
    return {"conflicts": conflicts, "missing": missing,
            "from_kb_id": from_kb_id, "to_kb_id": to_kb_id}


# ── 批量迁移进度状态机（对齐 OSS 批量导入：后台异步 + 暂停/终止 + 多副本心跳）──
# 迁移逐个文档串行执行（持 _doc_move_lock），进度持久化到应用库 KV，
# 前端轮询 /documents/batch-move/status 查看"进行到哪个文档"并可暂停/终止。
_batch_move_state: dict = {
    "running": False, "total": 0, "done": 0, "failed": 0, "skipped": 0,
    "current": "", "logs": [], "started_at": "", "finished_at": "",
    # 控制位：paused=True 在文档边界暂停；cancelled=True 在下一个文档边界终止
    "paused": False, "cancelled": False,
    "from_kb_id": "", "to_kb_id": "",
    "mode": "move", "on_conflict": "fail",
    "moved": [], "skipped_codes": [], "rebuild_triggered": False, "warnings": [],
}
_KV_KEY_BATCH_MOVE_STATE = "batch_move_state"
_batch_move_restored = False
# 心跳：单文档迁移若触发同步搬运向量可能达数十秒，周期刷新 KV 心跳，
# 供多副本 status 透传判断（复用 OSS 导入的 _is_heartbeat_fresh）。
_BATCH_MOVE_HEARTBEAT_INTERVAL = 15
# 进度持久化节流：并发 worker 高频更新进度，全量 KV 写至多 2s 一次；
# 暂停/继续/终止/结束等控制边界 force=True 立即落盘，心跳线程保活性。
_BATCH_MOVE_PERSIST_INTERVAL = 2.0
_batch_move_persist_lock = threading.Lock()
_batch_move_last_persist = 0.0


def _batch_move_persist(force: bool = False) -> None:
    """将批量迁移进度写入应用库 KV（多端可见，附带 persisted_at 心跳）。

    默认节流（至多 _BATCH_MOVE_PERSIST_INTERVAL 一次）；控制边界传 force=True。
    """
    global _batch_move_last_persist
    with _batch_move_persist_lock:
        now = time.monotonic()
        if not force and now - _batch_move_last_persist < _BATCH_MOVE_PERSIST_INTERVAL:
            return
        _batch_move_last_persist = now
    try:
        snapshot = dict(_batch_move_state)
        snapshot["persisted_at"] = _beijing_now_str()
        _kv_save(_KV_KEY_BATCH_MOVE_STATE, snapshot)
    except Exception as e:
        logger.warning(f"[batch-move] 进度持久化到 KV 失败（忽略）: {e}")


def _batch_move_heartbeat_loop() -> None:
    """迁移期间心跳守护线程：周期刷新 KV persisted_at，供其他副本判定活跃。"""
    while _batch_move_state.get("running"):
        time.sleep(_BATCH_MOVE_HEARTBEAT_INTERVAL)
        if not _batch_move_state.get("running"):
            break
        try:
            snapshot = dict(_batch_move_state)
            snapshot["persisted_at"] = _beijing_now_str()
            _kv_save(_KV_KEY_BATCH_MOVE_STATE, snapshot)
        except Exception as e:
            logger.warning(f"[batch-move] 心跳刷新失败（忽略）: {e}")


def _batch_move_restore_if_interrupted() -> None:
    """进程重启后恢复上次批量迁移进度（每进程仅执行一次，多副本感知）。"""
    global _batch_move_state, _batch_move_restored
    if _batch_move_restored:
        return
    if _batch_move_state.get("running"):
        return
    try:
        saved = _kv_load(_KV_KEY_BATCH_MOVE_STATE)
    except Exception:
        saved = None
    if not saved:
        _batch_move_restored = True
        return
    was_running = bool(saved.get("running"))
    if was_running and _is_heartbeat_fresh(saved.get("persisted_at", "")):
        return  # 心跳新鲜 → 另一副本正在迁移，本 Pod 不介入
    _batch_move_restored = True
    saved["running"] = False
    if was_running:
        saved["interrupted"] = True
        saved["paused"] = False
        saved["cancelled"] = False
        saved.setdefault("logs", []).append("上次批量迁移被中断，已恢复进度（已迁移文档保留，可重新迁移剩余文档）")
        if len(saved["logs"]) > 200:
            del saved["logs"][:-200]
    _batch_move_state = saved
    if was_running:
        _batch_move_persist()


def _batch_move_log(msg: str) -> None:
    _batch_move_state["logs"].append(msg)
    if len(_batch_move_state["logs"]) > 200:  # 日志上限，防无限增长
        del _batch_move_state["logs"][:-200]
    logger.info(f"[batch-move] {msg}")


def _batch_move_wait_if_paused() -> bool:
    """迁移循环在文档边界的暂停/终止检查点。被终止时返回 False。"""
    while _batch_move_state.get("paused") and not _batch_move_state.get("cancelled"):
        _batch_move_state["current"] = "（已暂停，等待继续或终止）"
        _batch_move_persist(force=True)
        time.sleep(0.5)
    if _batch_move_state.get("cancelled"):
        _batch_move_state["paused"] = False
        return False
    return True


def _rewrite_move_indexes(from_kb_id: str, to_kb_id: str) -> None:
    """批量迁移结束后统一重建两库分片索引（并发写分片后 index.json 的权威固化）。"""
    from knowledge_base.page_index_store import open_store, store_exists
    from retrieval.retriever import _scoped_kb_path
    for kb_id in (from_kb_id, to_kb_id):
        try:
            sfx = _scope_suffix(kb_id) or ""
            kb_path = _scoped_kb_path(sfx)
            if store_exists(kb_path):
                open_store(kb_path).rewrite_index()
        except Exception as e:
            logger.warning(f"[batch-move] 重建分片索引失败（{kb_id}）: {e}")


def _do_batch_move(codes: list[str], from_kb_id: str, to_kb_id: str,
                   mode: str = "move", on_conflict: str = "fail") -> None:
    """批量迁移/复制后台执行线程：并发 worker 逐文档执行，更新进度状态机，支持暂停/终止。

    持有 _doc_move_lock 整批（与单文档迁移互斥）；纯平移链路零模型调用，
    向量/分片搬运为网络 IO 密集 → ThreadPoolExecutor 并发提速；元数据经
    _MoveBatchContext 聚合周期落盘。单文档失败计入 failed 不中断；冲突跳过
    计入 skipped（不算失败）。结束时 flush + 重建索引 + 统一失效缓存/重载活跃库。
    """
    import concurrent.futures
    total = len(codes)
    moved: list[str] = []
    skipped_codes: list[str] = []
    need_active_reload = False
    attempted = False
    acquired = _doc_move_lock.acquire(blocking=False)
    ctx: _MoveBatchContext | None = None
    try:
        if not acquired:
            _batch_move_log("已有其他迁移操作占用锁，本次批量迁移未能启动")
            _batch_move_state["current"] = "（迁移锁被占用，已中止）"
            return
        threading.Thread(target=_batch_move_heartbeat_loop, daemon=True).start()
        _verb = "复制" if mode == "copy" else "迁移"
        _batch_move_log(f"开始批量{_verb} {total} 个文档：{from_kb_id} → {to_kb_id}（并发 {_MOVE_BATCH_WORKERS}）")
        ctx = _MoveBatchContext(from_kb_id, to_kb_id,
                                _scope_suffix(from_kb_id) or "",
                                _scope_suffix(to_kb_id) or "")
        ctx.preload()

        def _worker(idx: int, c: str) -> None:
            nonlocal need_active_reload, attempted
            attempted = True
            try:
                r = _move_one_document(c, from_kb_id, to_kb_id,
                                       mode=mode, on_conflict=on_conflict,
                                       batch_ctx=ctx)
            except HTTPException as he:
                with ctx.lock:
                    _batch_move_state["failed"] += 1
                    _batch_move_log(f"({idx}/{total}) ✗ {c} 失败：{he.detail}")
                if ctx.note_done():
                    ctx.flush()
                _batch_move_persist()
                return
            except Exception as e:
                logger.error(f"[batch-move] {_verb} {c} 失败: {e}")
                with ctx.lock:
                    _batch_move_state["failed"] += 1
                    _batch_move_log(f"({idx}/{total}) ✗ {c} 失败：{e}")
                if ctx.note_done():
                    ctx.flush()
                _batch_move_persist()
                return
            with ctx.lock:
                if r.get("skipped"):
                    _batch_move_state["skipped"] = _batch_move_state.get("skipped", 0) + 1
                    skipped_codes.append(c)
                    _batch_move_state["skipped_codes"] = list(skipped_codes)
                    _batch_move_log(f"({idx}/{total}) ⏭ {c} 目标库已存在，已跳过")
                else:
                    moved.append(c)
                    _batch_move_state["done"] += 1
                    w = r.get("warnings") or []
                    if w:
                        _batch_move_state["warnings"].extend(w)
                    if r.get("rebuild_triggered"):
                        _batch_move_state["rebuild_triggered"] = True
                    if r.get("need_active_reload"):
                        need_active_reload = True
                    _batch_move_log(
                        f"({idx}/{total}) ✓ {c} {_verb}成功"
                        + ("（已触发目标库重建）" if r.get("rebuild_triggered") else "")
                    )
                _batch_move_state["moved"] = list(moved)
            if ctx.note_done():
                ctx.flush()
            _batch_move_persist()

        with concurrent.futures.ThreadPoolExecutor(max_workers=_MOVE_BATCH_WORKERS) as pool:
            # 连续流水线：任一文档完成即刻补位（旧波次式 wait 整波被最慢大文档
            # 拖住，大小混排时吞吐严重受损）；保持 ≤_MOVE_BATCH_WORKERS 在途，
            # 暂停/终止在每次提交前检查，在途文档跑完（与旧语义一致）。
            pending: set = set()
            next_i = 0
            terminated = False
            while (next_i < total or pending) and not terminated:
                while next_i < total and len(pending) < _MOVE_BATCH_WORKERS:
                    if _batch_move_state.get("paused") or _batch_move_state.get("cancelled"):
                        ctx.flush()  # 暂停/终止前先落盘 pending 元数据
                    if not _batch_move_wait_if_paused():
                        terminated = True
                        break
                    _batch_move_state["current"] = f"({next_i + 1}/{total}) 并发{_verb}中…"
                    pending.add(pool.submit(_worker, next_i + 1, codes[next_i]))
                    next_i += 1
                if terminated or not pending:
                    break
                _done, pending = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED)
            if pending:
                concurrent.futures.wait(pending)  # 终止：等在途文档处理完
            if terminated:
                _batch_move_log(f"已终止：完成 {len(moved)}/{total}，剩余文档未处理")
        # 收尾：剩余元数据落盘 + 两库分片索引统一重建 + 缓存失效/活跃库重载
        ctx.flush()
        if attempted:
            _rewrite_move_indexes(from_kb_id, to_kb_id)
        if moved:
            _finalize_move_cache(need_active_reload, _batch_move_state["warnings"])
    except Exception as e:
        logger.error(f"[batch-move] 批量迁移线程异常: {e}")
        _batch_move_log(f"批量迁移异常中止：{e}")
        if ctx is not None:
            try:
                ctx.flush()
            except Exception as fe:
                logger.warning(f"[batch-move] 异常收尾 flush 失败: {fe}")
    finally:
        if acquired:
            _doc_move_lock.release()
        _batch_move_state["moved"] = list(moved)
        _batch_move_state["skipped_codes"] = list(skipped_codes)
        _batch_move_state["current"] = ""
        _batch_move_state["running"] = False
        _batch_move_state["finished_at"] = _beijing_now_str()
        _batch_move_persist(force=True)


class RefMoveRequest(BaseModel):
    """引用迁移：把 codes 登记进目标库 search_refs 白名单（零向量/分片搬运）。"""
    codes: list[str] = Field(min_length=1)
    from_kb_id: str = ""
    to_kb_id: str


class RefRemoveRequest(BaseModel):
    """移除引用：从本库 search_refs 移除 codes（不触碰源库任何数据）。"""
    codes: list[str] = Field(min_length=1)
    kb_id: str = ""
    src_kb_id: str = ""  # 非空 → 仅从该源库白名单移除；空 → 从所有源库移除


@router.post("/documents/ref-move", summary="引用迁移（零搬运跨库引用登记）")
def ref_move_documents(body: RefMoveRequest, current_user=Depends(get_current_user)):
    """把源库文档登记进目标库检索路由白名单，毫秒级完成，无需进度轮询。

    问答时 ref_recall 按源库自身 Embedding 模型并行补充召回（跨模型支持），
    向量/分片/物理文件全部留在源库；源库删除/停用自动不召回。
    跳过规则：不在源库 / 源库已删除 / 目标库已有同编号物理文档 / 已被引用。
    """
    from_kb_id, to_kb_id = _resolve_move_kbs(body.from_kb_id, body.to_kb_id)
    codes = list(dict.fromkeys(c.strip() for c in (body.codes or []) if c and c.strip()))
    if not codes:
        raise HTTPException(status_code=400, detail="codes 不能为空")
    if from_kb_id == to_kb_id:
        raise HTTPException(status_code=400, detail="源库与目标库不能相同（不允许自引用）")
    from app import kb_registry
    src_reg = {e.get("standard_code") for e in _load_registry_scoped(from_kb_id)
               if e.get("standard_code")}
    src_sfx = _scoped_suffix_safe(from_kb_id)
    src_tomb = _load_tombstones(src_sfx or "") if src_sfx is not None else _load_tombstones("")
    dst_reg = {e.get("standard_code") for e in _load_registry_scoped(to_kb_id)
               if e.get("standard_code")}
    existing = {c for r in kb_registry.get_search_refs(to_kb_id)
                for c in (r.get("codes") or [])}
    added: list[str] = []
    skipped: list[str] = []
    reasons: dict[str, str] = {}
    for c in codes:
        if c not in src_reg:
            skipped.append(c); reasons[c] = "不在源库中"
        elif c in src_tomb:
            skipped.append(c); reasons[c] = "源库已删除该文档"
        elif c in dst_reg:
            skipped.append(c); reasons[c] = "目标库已有同编号物理文档"
        elif c in existing:
            skipped.append(c); reasons[c] = "已被引用"
        else:
            added.append(c)
    if added:
        try:
            kb_registry.add_search_refs(to_kb_id, [{"kb_id": from_kb_id, "codes": added}])
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    logger.info(f"[ref-move] {from_kb_id} → {to_kb_id}：引用 {len(added)} 个，跳过 {len(skipped)} 个")
    return {"added": len(added), "added_codes": added,
            "skipped": len(skipped), "skipped_codes": skipped, "skipped_reasons": reasons}


@router.post("/documents/ref-remove", summary="移除引用（不触碰源库数据）")
def ref_remove_documents(body: RefRemoveRequest, current_user=Depends(get_current_user)):
    """从本库检索路由白名单移除指定文档；源库向量/分片/物理文件不受任何影响。"""
    from app import kb_registry
    kb_id = (body.kb_id or "").strip() or (kb_registry.get_active_id() or "").strip()
    if not kb_registry.get_entry(kb_id):
        raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    codes = list(dict.fromkeys(c.strip() for c in (body.codes or []) if c and c.strip()))
    if not codes:
        raise HTTPException(status_code=400, detail="codes 不能为空")
    try:
        removed = kb_registry.remove_search_refs(kb_id, codes, (body.src_kb_id or "").strip())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"removed": removed, "codes": codes}


@router.post("/documents/batch-move", summary="批量跨知识库迁移文档（后台异步）")
def batch_move_documents(body: BatchMoveRequest, current_user=Depends(get_current_user)):
    """后台异步批量迁移：立即返回 started，前端轮询 status 查看进度并可暂停/终止。

    与单文档迁移共用核心逻辑（_move_one_document），整批持锁一次、结束统一失效
    缓存/重载活跃库。单个文档失败计入 failed，不中断整批。
    """
    from_kb_id, to_kb_id = _resolve_move_kbs(body.from_kb_id, body.to_kb_id)
    codes = [c.strip() for c in (body.codes or []) if c and c.strip()]
    if not codes:
        raise HTTPException(status_code=400, detail="codes 不能为空")
    # 引用条目守卫：源库中仅引用的 code 无本地物理数据，不可物理迁移
    _ref_only = _ref_only_codes(from_kb_id)
    ref_skipped = [c for c in codes if c in _ref_only]
    codes = [c for c in codes if c not in _ref_only]
    if not codes:
        raise HTTPException(status_code=400, detail="所选文档均为引用条目，不支持物理迁移，请用引用迁移")
    if body.mode not in ("move", "copy"):
        raise HTTPException(status_code=400, detail=f"非法迁移模式: {body.mode}（仅支持 move / copy）")
    if body.on_conflict not in ("fail", "skip", "overwrite"):
        raise HTTPException(status_code=400,
                            detail=f"非法冲突策略: {body.on_conflict}（仅支持 fail / skip / overwrite）")
    if _batch_move_state.get("running"):
        raise HTTPException(status_code=409, detail="已有批量迁移进行中，请稍后重试")
    # 探测迁移锁是否被单文档迁移占用（真正持锁在后台线程内）
    if _doc_move_lock.acquire(blocking=False):
        _doc_move_lock.release()
    else:
        raise HTTPException(status_code=409, detail="已有迁移操作进行中，请稍后重试")
    _batch_move_state.update({
        "running": True, "total": len(codes), "done": 0, "failed": 0, "skipped": 0,
        "current": "（准备中…）", "logs": [],
        "started_at": _beijing_now_str(), "finished_at": "",
        "paused": False, "cancelled": False, "interrupted": False,
        "from_kb_id": from_kb_id, "to_kb_id": to_kb_id,
        "mode": body.mode, "on_conflict": body.on_conflict,
        "moved": [], "skipped_codes": [], "rebuild_triggered": False, "warnings": [],
    })
    _batch_move_persist(force=True)
    threading.Thread(target=_do_batch_move,
                     args=(codes, from_kb_id, to_kb_id, body.mode, body.on_conflict),
                     daemon=True).start()
    return {
        "status": "started", "total": len(codes),
        "from_kb_id": from_kb_id, "to_kb_id": to_kb_id,
        "mode": body.mode, "on_conflict": body.on_conflict,
        "ref_skipped": ref_skipped,
    }


@router.get("/documents/batch-move/status", summary="批量迁移进度")
def batch_move_status(current_user=Depends(get_current_user)):
    """返回批量迁移进度（多副本感知，与 OSS 导入 status 对称）。"""
    if _batch_move_state.get("running"):
        return _batch_move_state
    try:
        saved = _kv_load(_KV_KEY_BATCH_MOVE_STATE)
    except Exception:
        saved = None
    if saved and saved.get("running") and _is_heartbeat_fresh(saved.get("persisted_at", "")):
        return saved  # 心跳新鲜 → 另一副本正在迁移，透传 KV 实时视图
    _batch_move_restore_if_interrupted()
    return _batch_move_state


@router.post("/documents/batch-move/pause", summary="暂停批量迁移")
def batch_move_pause(current_user=Depends(get_current_user)):
    """暂停后台迁移：循环在下一个文档边界等待，不中断当前文档迁移。"""
    if not _batch_move_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量迁移")
    if _batch_move_state.get("paused"):
        return _batch_move_state
    _batch_move_state["paused"] = True
    _batch_move_log("已暂停：当前文档迁移完成后将在边界暂停（可随时继续或终止）")
    _batch_move_persist(force=True)
    return _batch_move_state


@router.post("/documents/batch-move/resume", summary="继续批量迁移")
def batch_move_resume(current_user=Depends(get_current_user)):
    """继续被暂停的批量迁移。"""
    if not _batch_move_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量迁移")
    if not _batch_move_state.get("paused"):
        return _batch_move_state
    _batch_move_state["paused"] = False
    _batch_move_log("已继续")
    _batch_move_persist(force=True)
    return _batch_move_state


@router.post("/documents/batch-move/terminate", summary="终止批量迁移")
def batch_move_terminate(current_user=Depends(get_current_user)):
    """终止后台迁移：处理完当前文档后停止，已迁移文档保留不丢失。"""
    if not _batch_move_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量迁移")
    _batch_move_state["cancelled"] = True
    _batch_move_state["paused"] = False
    _batch_move_state["current"] = "（正在终止…）"
    _batch_move_log("收到终止请求：当前文档迁移完成后停止，已迁移文档保留")
    _batch_move_persist(force=True)
    return _batch_move_state


class BatchRebuildRequest(BaseModel):
    # 勾选的文档 code（可为空，仅解析未解析文件时）
    codes: list[str] = []
    # 是否一并重新解析所有未解析/解析失败的文档（跨页生效，服务端从 doc_meta 全量筛选）
    include_unparsed: bool = True
    # 兼容保留字段：批量重新解析现固定"只解析分块数为 0 的文档"，此字段不再生效
    zero_chunks_only: bool = True
    # 目标知识库 ID（会话级选库）；为空 → 当前活跃库
    kb_id: str = ""


@router.post("/documents/batch-rebuild", summary="批量重新解析文档（仅管理员）")
def batch_rebuild_documents(
    body: BatchRebuildRequest,
    current_user=Depends(require_admin),
):
    """批量重新解析（仅管理员可执行，普通用户返回 403）：勾选的文档 ∪ 所有未解析（待解析/解析失败）的文档。

    后台并行构建（并发度 K=sync_max_workers，每个 build_kb 子进程按 K 均分
    VLM/Embedding 速率预算，聚合并发≈全局预算，避免压垮 VLM/Embedding API）；
    进度通过 GET /documents/batch-rebuild/status 轮询实时可见。
    正在解析中的文档跳过（不中断，避免与单文件 force 语义混淆）。

    【只解析分块数为 0 的文档】无论是否勾选，均固定排除分块数 > 0 的文档
    （即"基本完成/partial"或已成功的文档不会被重复解析）；仅解析状态为
    失败（chunk_count==0）或未解析（pending）的文档会被纳入构建。
    "基本完成"的文档如需置为"完成"，请改用 POST /documents/mark-completed 手动标注。
    """
    global _batch_gen
    # 残留状态自愈：内存 running 但无存活工作线程 / KV 心跳过期 / 终止超期挂死
    # → 先复位，避免历史残留把新任务永久挡在 409 之外
    _batch_rebuild_clear_stuck_mem()
    _batch_rebuild_kv_stuck_reset()
    if _batch_rebuild_state.get("running"):
        raise HTTPException(status_code=409, detail="已有批量重新解析进行中")
    # 多 worker 部署：任务可能在其他 worker 进程执行（本进程内存无记录），
    # 回退 KV 心跳判断，避免重复发起两个并发批量任务
    _kv_running, _ = _batch_rebuild_kv_running()
    if _kv_running:
        raise HTTPException(status_code=409, detail="已有批量重新解析进行中（其他服务进程执行）")

    # 目标库作用域（会话级选库，空 → 活跃库）：全程按该库读 registry/doc_meta、
    # 构建子进程经 HRRAG_KB_SCOPE 定向，杜绝批量重建误伤/误建其他库。
    kb_id = (body.kb_id or "").strip()
    _kb_sfx = _scoped_suffix_safe(kb_id)

    # 1. 目标集合：codes ∪ pending/failed（去重、保序）
    targets: list[str] = []
    seen: set[str] = set()
    for c in body.codes:
        if c and c not in seen:
            seen.add(c)
            targets.append(c)
    unparsed_count = 0
    if body.include_unparsed:
        meta_all = _load_doc_meta_scoped(kb_id)
        for c, e in meta_all.items():
            if e.get("parse_status") in ("pending", "failed") and c not in seen:
                seen.add(c)
                targets.append(c)
                unparsed_count += 1

    # 引用条目守卫：仅引用 code 无本地分片，若不排除会被误判「分块数 0」触发重建
    _ref_only = _ref_only_codes(kb_id)
    if _ref_only:
        targets = [c for c in targets if c not in _ref_only]

    # 2. 只解析分块数为 0 的文档：无条件排除分块数 > 0 的文档
    #    分块数口径与文档列表保持一致：HrRAG=条款+表格，SimpleRAG=向量库切块数
    #    （原实现误用未导入的 KB_JSON_PATH 触发 NameError 被静默吞掉，导致过滤从未生效，此处修复）
    if targets:
        try:
            _kb_obj = _scoped_kb(kb_id)
            kb_docs = _kb_obj.documents if _kb_obj else {}
            slice_meta = _load_doc_meta_scoped(kb_id)

            def _chunk_count_of(c: str) -> int:
                if slice_meta.get(c, {}).get("slice_method", "HrRAG") == "SimpleRAG":
                    return _count_simple_rag_chunks(c, _kb_sfx)
                std = kb_docs.get(c)
                return (len(std.clauses) + len(std.tables)) if std else 0

            before_count = len(targets)
            targets = [c for c in targets if _chunk_count_of(c) == 0]
            excluded = before_count - len(targets)
            if excluded > 0:
                logger.info(
                    f"[batch-rebuild] 已排除 {excluded} 个分块数 > 0 的文档"
                    f"（只解析分块数为 0 的失败/未解析文档）"
                )
        except Exception as e:
            # 过滤失败时不可贸然重建（可能覆盖已有分块），清空目标以保证安全
            logger.warning(f"[batch-rebuild] 分块数过滤失败，本次不重建任何文档: {e}")
            targets = []

    # 3. 过滤：registry 不存在的标记失败；正在解析的跳过
    registry = _load_registry_scoped(kb_id)
    reg_codes = {e.get("standard_code") for e in registry if e.get("standard_code")}
    not_found = [c for c in targets if c not in reg_codes]
    skipped_building = [c for c in targets if c in _rebuild_locks]
    # 可构建 = 在注册表中（源文件可解析）且当前不在解析中
    to_build = [c for c in targets if c in reg_codes and c not in _rebuild_locks]

    # registry 不存在的直接标 failed（前端可见原因）
    if not_found:
        meta = _load_doc_meta_scoped(kb_id)
        for c in not_found:
            meta.setdefault(c, {})["parse_status"] = "failed"
            meta[c]["error_msg"] = "标准未在注册表中找到"
        _save_doc_meta_scoped(meta, kb_id)

    # 4. 立即置 building（前端马上看到状态流转）
    if to_build:
        meta = _load_doc_meta_scoped(kb_id)
        for c in to_build:
            meta.setdefault(c, {})["parse_status"] = "building"
            meta[c]["error_msg"] = ""
            meta[c]["building_since"] = _beijing_now_str()
        _save_doc_meta_scoped(meta, kb_id)
        _invalidate_meta_cache(_kb_sfx)


    # 5. 初始化进度状态（并清除上一轮任务残留的跨 worker 控制信号，
    #    避免旧的 pause/cancel 旗标把新任务立即暂停/终止）
    #    关键：仅在有文档要构建时才置 running=True——历史 bug：to_build 为空时
    #    也置 running 且不启动 worker 线程，状态永远无人复位 → 后续一直 409、
    #    进度窗常驻（「残存之前的进程，无法使用」）
    if to_build:
        try:
            _kv_save(_KV_KEY_BATCH_REBUILD_CTRL, {})
        except Exception:
            pass
        # 新代际：上一轮挂死残留线程恢复后发现代际已变 → 不再写状态
        _batch_gen += 1
        _worker_gen = _batch_gen
        _batch_rebuild_state.update({
            "running": True,
            "paused": False,
            "cancelled": False,
            "total": len(to_build),
            "done": 0,
            "failed": 0,
            "skipped": 0,
            "current": "",
            "logs": [],
            "started_at": _beijing_now_str(),
            "finished_at": "",
            "heartbeat": time.time(),
            "terminate_at": 0.0,
            "targets": list(to_build),
            "kb_id": kb_id,
        })
        _batch_rebuild_log(
            f"批量重新解析启动：{len(to_build)} 个文档待构建"
            f"（只解析分块数为 0 的失败/未解析文档）"
        )
        # 记录当前生效的构建参数，便于排查
        try:
            from app.build_config import get_build_config
            _bcfg = get_build_config()
            _batch_rebuild_log(f"构建参数（KV）: {_bcfg}")
        except Exception:
            pass
        _batch_rebuild_persist()

    # 6. 后台并行构建：并发度 K = sync_max_workers，每个 build_kb 子进程按 K 均分
    #    VLM/Embedding 速率预算，使聚合并发 ≈ 全局预算（避免叠加超出模型 RPM）。
    def _batch_worker():
        from concurrent.futures import ThreadPoolExecutor
        from app.build_config import get_build_config
        # 捕获启动时的代际：挂死被强制清理后恢复时代际已变 → 孤儿，不再写状态
        worker_gen = _worker_gen
        K = max(1, int(get_build_config().get("sync_max_workers", 3) or 3))
        # 文件级并行构建上限（网关安全 + 内存）：与 OSS 导入路径一致，限制同时
        # 构建的文件数并作为 parallel_slots → 每子进程 VLM = ceiling//build_parallel
        # （ceiling=VLM_MAX_WORKERS_CEILING 默认1024），聚合 ≤ceiling。避免 K=
        # sync_max_workers(可达20)时 20 子进程各跑满 ceiling 路聚合打爆网关；
        # 也避免封顶均分后每子进程仅 1 路而过慢。
        _MAX_PARALLEL_BUILDS = max(1, int(os.environ.get("MAX_PARALLEL_BUILDS", "6")))
        build_parallel = max(1, min(K, _MAX_PARALLEL_BUILDS))
        _n = len(to_build)
        try:
            _bcfg = get_build_config()
            _per = {
                "VLM_MAX_WORKERS": max(1, min(int(_bcfg.get("vlm_max_workers", 1)), 32)) // build_parallel,
                "VLM_PAGE_DELAY": float(_bcfg.get("vlm_page_delay", 0)) * build_parallel,
                "VLM_RPM_LIMIT": max(1, int(_bcfg.get("vlm_rpm_limit", 600)) // build_parallel),
                "EMBED_MAX_WORKERS": max(1, int(_bcfg.get("embed_max_workers", 1)) // build_parallel),
                "EMBED_RPM_LIMIT": max(1, int(_bcfg.get("embed_rpm_limit", 1)) // build_parallel),
            }
            _batch_rebuild_log(
                f"并行构建：并发度 build_parallel={build_parallel}（sync_max_workers={K}、"
                f"MAX_PARALLEL_BUILDS 限流），每子进程均分预算 {_per}"
            )
        except Exception:
            pass

        # 心跳线程：单文档构建可长达 30 分钟（文档边界才 persist 一次），
        # 独立线程定期刷新 KV heartbeat，供其他 worker 判断任务仍在执行
        _hb_stop = threading.Event()

        def _heartbeat_loop():
            while not _hb_stop.wait(_BATCH_HEARTBEAT_INTERVAL):
                if _batch_gen != worker_gen:
                    break  # 已被强制清理孤儿化，停止心跳避免覆盖新状态
                with _batch_rebuild_lock:
                    if not _batch_rebuild_state.get("running"):
                        break
                    _batch_rebuild_state["heartbeat"] = time.time()
                _batch_rebuild_persist()
                # 文档构建期间（无文档边界检查点）也感知跨 worker 暂停/终止信号
                try:
                    _batch_rebuild_apply_remote_ctrl()
                    # 终止超期且本 worker 挂死：自行强制释放（无需等 HTTP 请求触发）
                    _batch_rebuild_force_release_if_overdue()
                except Exception:
                    pass

        threading.Thread(target=_heartbeat_loop, daemon=True,
                         name="batch-rebuild-heartbeat").start()

        def _build_one(idx: int, c: str):
            # 关键：任务真正执行前再查暂停/终止，规避「submit 瞬时入队使文档边界
            # 检查点失效」——已入队但未开始的任务在此阻塞（暂停）或直接退出（终止）。
            if not _batch_rebuild_wait_if_paused():
                return  # 已终止：不构建，交收尾统一回滚 building→failed
            if _batch_gen != worker_gen:
                return  # 孤儿线程（状态已被强制清理）：不再参与构建与状态写入
            with _batch_rebuild_lock:
                _batch_active.add(c)
                _batch_rebuild_state["current"] = f"并行构建中（{len(_batch_active)} 个）"
            _batch_rebuild_log(f"({idx}/{_n}) 开始构建：{c}")
            src = _resolve_rebuild_source(c, kb_id)  # 失败时已写入 failed 状态
            if not src:
                with _batch_rebuild_lock:
                    _batch_rebuild_state["failed"] += 1
                    _batch_active.discard(c)
                _batch_rebuild_log(f"({idx}/{_n}) 源文件不可用，跳过：{c}")
                _batch_rebuild_persist()
                return
            _rebuild_locks.add(c)
            try:
                _do_rebuild(c, src, parallel_slots=build_parallel, kb_id=kb_id)
                # _do_rebuild 完成后检查 doc_meta 判断成功/失败。
                # 注意 code 对齐：KB 实际用码与原 code 不同时，_do_rebuild 会把
                # 状态条目移到 final_code 下（原 code 条目被 pop），只查原 code
                # 会拿不到 completed 而把成功构建误报为失败（历史 bug：日志
                # returncode=0 且 KB 重载成功仍显示「✗ 构建失败」）。
                # 用「按源文件名匹配 registry standard_code」复原 final_code，
                # 两个 code 任一 completed 即判成功。
                final_c = c
                try:
                    _src_name = Path(src).name
                    for _e in _load_registry_scoped(kb_id):
                        if _e.get("file_path") and Path(_e.get("file_path", "")).name == _src_name:
                            final_c = _e.get("standard_code") or c
                            break
                except Exception:
                    pass
                dm = _load_doc_meta_scoped(kb_id)
                status = (dm.get(c, {}).get("parse_status", "")
                          or dm.get(final_c, {}).get("parse_status", ""))
                if dm.get(c, {}).get("parse_status") == "completed" or \
                        dm.get(final_c, {}).get("parse_status") == "completed":
                    status = "completed"
                if status == "building" and _batch_rebuild_state.get("cancelled"):
                    # 终止时 kill 了子进程：_do_rebuild 异常路径未落状态，补写 failed
                    dm.setdefault(c, {})["parse_status"] = "failed"
                    dm[c]["error_msg"] = "批量重新解析被用户终止"
                    _save_doc_meta_scoped(dm, kb_id)
                    _invalidate_meta_cache(_kb_sfx)
                    status = "failed"

                if _batch_gen == worker_gen:
                    with _batch_rebuild_lock:
                        if status == "completed":
                            _batch_rebuild_state["done"] += 1
                        else:
                            _batch_rebuild_state["failed"] += 1
                if status == "completed":
                    _batch_rebuild_log(f"({idx}/{_n}) ✓ 构建成功：{c}")
                else:
                    err = (dm.get(c, {}).get("error_msg", "")
                           or dm.get(final_c, {}).get("error_msg", ""))
                    _batch_rebuild_log(
                        f"({idx}/{_n}) ✗ 构建失败：{c}"
                        + (f" — {err[:100]}" if err else "")
                    )
            except Exception as e:
                with _batch_rebuild_lock:
                    _batch_rebuild_state["failed"] += 1
                _batch_rebuild_log(f"({idx}/{_n}) ✗ 构建异常：{c} — {e}")
                logger.error(f"[batch-rebuild] {c} 构建异常: {e}")
            finally:
                _rebuild_locks.discard(c)
                if _batch_gen == worker_gen:
                    with _batch_rebuild_lock:
                        _batch_active.discard(c)
                        _batch_rebuild_state["current"] = (
                            f"并行构建中（{len(_batch_active)} 个）" if _batch_active else ""
                        )
                    _batch_rebuild_persist()

        try:
            # 提交全部任务后，with 块退出即 shutdown(wait=True)：等待全部完成/退出
            with ThreadPoolExecutor(max_workers=build_parallel,
                                    thread_name_prefix="batch-rebuild") as executor:
                for i, c in enumerate(to_build, 1):
                    executor.submit(_build_one, i, c)
            # 终止：回滚所有仍处于 building 的目标文档（未处理/被中断的）
            if _batch_rebuild_state.get("cancelled"):
                dm = _load_doc_meta_scoped(kb_id)
                rolled = 0
                for c in to_build:
                    if dm.get(c, {}).get("parse_status") == "building":
                        dm[c]["parse_status"] = "failed"
                        dm[c]["error_msg"] = "批量重新解析被用户终止"
                        rolled += 1
                if rolled:
                    _save_doc_meta_scoped(dm, kb_id)
                    _invalidate_meta_cache(_kb_sfx)
                    _batch_rebuild_log(f"已回滚 {rolled} 个未处理文档为失败状态")
        finally:
            _hb_stop.set()
            if _batch_gen != worker_gen:
                # 孤儿 worker（挂死期间状态已被强制清理/新任务已启动）：
                # 跳过状态复位与持久化，避免覆盖新任务进度
                logger.warning("[batch-rebuild] worker 恢复时发现代际已变（孤儿），跳过状态回写")
            else:
                with _batch_rebuild_lock:
                    _batch_active.clear()
                    _batch_rebuild_state["running"] = False
                    _batch_rebuild_state["paused"] = False
                    _batch_rebuild_state["cancelled"] = False
                    _batch_rebuild_state["current"] = ""
                    _batch_rebuild_state["finished_at"] = _beijing_now_str()
                _batch_rebuild_log(
                    f"批量重新解析结束：成功 {_batch_rebuild_state['done']}，"
                    f"失败 {_batch_rebuild_state['failed']}，"
                    f"跳过 {_batch_rebuild_state['skipped']}"
                )
                _batch_rebuild_persist()

    if to_build:
        try:
            threading.Thread(target=_batch_worker, daemon=True,
                             name=f"batch-rebuild-{len(to_build)}").start()
        except Exception as _t_err:
            # 线程启动失败必须复位 running，否则状态永久残留阻塞后续任务
            with _batch_rebuild_lock:
                _batch_rebuild_state["running"] = False
                _batch_rebuild_state["finished_at"] = _beijing_now_str()
                _batch_rebuild_state["heartbeat"] = 0.0
            _batch_rebuild_persist()
            logger.error(f"[batch-rebuild] 工作线程启动失败: {_t_err}")
            raise HTTPException(status_code=500, detail=f"批量重新解析启动失败：{_t_err}")

    parts = [f"已提交 {len(to_build)} 个文档重新解析"]
    if skipped_building:
        parts.append(f"{len(skipped_building)} 个正在解析中已跳过")
    if not_found:
        parts.append(f"{len(not_found)} 个未在注册表中（已标失败）")
    return {
        "message": "，".join(parts),
        "total": len(targets),
        "started": len(to_build),
        "unparsed_included": unparsed_count,
        "skipped_building": skipped_building,
        "not_found": not_found,
    }


@router.get("/documents/batch-rebuild/status", summary="批量重新解析进度")
def batch_rebuild_status(current_user=Depends(get_current_user)):
    """返回批量重新解析的实时进度（done/failed/total/current/logs/paused）。

    多 worker 部署：任务在其他 worker 进程执行时本进程内存无记录，
    回退 KV（执行 worker 随心跳定期持久化）；KV running=True 但心跳过期
    → 执行进程已崩溃/重启，标记 interrupted 返回（前端停止轮询并展示中断）。
    """
    # 残留自愈：running=True 但工作线程已消失 → 复位，避免进度窗永久常驻；
    # KV 冻结快照（执行进程已死、心跳过期但 running=True）一并清理，
    # 避免前端每次打开弹窗都拿到上一轮死任务的旧记录
    _batch_rebuild_clear_stuck_mem()
    _batch_rebuild_kv_stuck_reset()
    with _batch_rebuild_lock:
        mem_running = _batch_rebuild_state.get("running")
        if mem_running:
            return dict(_batch_rebuild_state)
        mem = dict(_batch_rebuild_state)
    kv_fresh, saved = _batch_rebuild_kv_running()
    if saved and (kv_fresh or saved.get("running")):
        out = dict(saved)
        out["logs"] = list(out.get("logs") or [])[-50:]
        # 合并跨 worker 控制信号：暂停/终止请求落到其他 worker 时，
        # 执行端要等下一次心跳才把旗标带回来，这里先按信号立即回显
        if kv_fresh:
            ctrl = _batch_rebuild_load_ctrl()
            if ctrl.get("cancel"):
                out["cancelled"] = True
                out["paused"] = False
            elif ctrl.get("pause") is True:
                out["paused"] = True
            elif ctrl.get("pause") is False:
                out["paused"] = False
        if not kv_fresh:
            # 心跳过期：执行进程已消失，视为中断（不写回 KV，避免与执行端竞态；
            # 下次发起新任务时 POST 的 409 检查同样按心跳判定，不会被阻塞）
            out["running"] = False
            out["interrupted"] = True
            out.setdefault("logs", []).append(
                "进度心跳中断（服务进程重启/崩溃），未完成文档可在列表中重新触发解析")
        return out
    return mem


@router.post("/documents/batch-rebuild/pause", summary="暂停批量重新解析（仅管理员）")
def batch_rebuild_pause(current_user=Depends(require_admin)):
    """在文档边界暂停：当前文档构建完成后不再开始下一个文档"""
    _batch_rebuild_clear_stuck_mem()
    if _batch_rebuild_state.get("running"):
        if _batch_rebuild_state.get("paused"):
            return {"message": "批量重新解析已处于暂停状态", "paused": True}
        _batch_rebuild_state["paused"] = True
        _batch_rebuild_log("用户暂停批量重新解析（当前文档完成后暂停）")
        _batch_rebuild_persist()
        return {"message": "批量重新解析已暂停（当前文档完成后生效）", "paused": True}
    # 多 worker：任务在其他 worker 执行 → 写控制信号 KV，由执行端轮询感知
    kv_fresh, _ = _batch_rebuild_kv_running()
    if kv_fresh:
        _batch_rebuild_save_ctrl(pause=True)
        return {"message": "批量重新解析已暂停（其他服务进程执行中，当前文档完成后生效）", "paused": True}
    raise HTTPException(status_code=409, detail="当前没有进行中的批量重新解析")


@router.post("/documents/batch-rebuild/resume", summary="恢复批量重新解析（仅管理员）")
def batch_rebuild_resume(current_user=Depends(require_admin)):
    """恢复已暂停的批量重新解析"""
    _batch_rebuild_clear_stuck_mem()
    if _batch_rebuild_state.get("running"):
        if not _batch_rebuild_state.get("paused"):
            return {"message": "批量重新解析未处于暂停状态", "paused": False}
        _batch_rebuild_state["paused"] = False
        _batch_rebuild_log("用户恢复批量重新解析")
        _batch_rebuild_persist()
        return {"message": "批量重新解析已恢复", "paused": False}
    kv_fresh, _ = _batch_rebuild_kv_running()
    if kv_fresh:
        _batch_rebuild_save_ctrl(pause=False)
        return {"message": "批量重新解析已恢复（其他服务进程执行中）", "paused": False}
    raise HTTPException(status_code=409, detail="当前没有进行中的批量重新解析")


@router.post("/documents/batch-rebuild/terminate", summary="终止批量重新解析（仅管理员）")
def batch_rebuild_terminate(current_user=Depends(require_admin)):
    """终止批量重新解析：立即 kill 当前构建子进程，剩余文档回滚为失败状态"""
    # 残留自愈：内存/KV 的 running 已无对应存活执行体时先复位，
    # 让下方分支返回「已清理残留状态」而非误报 409
    _batch_rebuild_clear_stuck_mem()
    _batch_rebuild_kv_stuck_reset()
    if not _batch_rebuild_state.get("running"):
        # 多 worker：任务在其他 worker 执行 → 写终止信号，由执行端 kill 子进程并回滚
        kv_fresh, _ = _batch_rebuild_kv_running()
        if kv_fresh:
            _batch_rebuild_save_ctrl(cancel=True, cancel_at=time.time())
            return {"message": "批量重新解析终止中（其他服务进程执行），剩余文档将回滚为失败状态",
                    "cancelled": True}
        return {"message": "当前没有进行中的批量重新解析（残留状态已自动清理）",
                "cancelled": False}
    _batch_rebuild_state["cancelled"] = True
    _batch_rebuild_state["paused"] = False  # 解除暂停阻塞，让 worker 检查点尽快感知终止
    # 记录终止发起时间：worker 超过宽限期仍未退出（挂死）时由强制释放机制清理
    _batch_rebuild_state["terminate_at"] = time.time()
    # 并行构建下有 K 个在飞子进程：遍历 _rebuild_procs kill 所有存活子进程
    # （各 worker 线程在 _do_rebuild 内同步等待，kill 后子进程返回非 0 → 落 failed）
    killed = 0
    for _c, _p in list(_rebuild_procs.items()):
        if _p is not None and _p.poll() is None:
            try:
                _p.kill()
                killed += 1
            except Exception as kill_err:
                logger.warning(f"[batch-rebuild] 终止构建子进程失败（{_c}）: {kill_err}")
    if killed:
        _batch_rebuild_log(f"用户终止批量重新解析，已终止 {killed} 个在飞构建子进程")
    else:
        _batch_rebuild_log("用户终止批量重新解析（等待 worker 在文档边界退出）")
    _batch_rebuild_persist()
    return {"message": "批量重新解析终止中，剩余文档将回滚为失败状态", "cancelled": True}


class MarkCompletedRequest(BaseModel):
    # 要标记为"完成"的文档 code 列表（支持批量、多选）
    codes: list[str] = []


@router.post("/documents/mark-completed", summary="手动标记文档为完成")
def mark_documents_completed(
    body: MarkCompletedRequest,
    current_user=Depends(get_current_user),
):
    """将"基本完成"（已有分块但解析状态为失败/未解析）的文档手动标注为"完成"。

    适用场景：文档已解析出分块（chunk_count > 0），用户核对内容无误后，
    无需重新解析即可直接置为 completed。支持批量、多选一次提交多个 code。

    安全约束：仅对分块数 > 0 的文档生效；分块数为 0 的文档会被跳过
    （无内容不可标记完成，避免把真正失败的文档误标为完成）。
    """
    codes = [c for c in body.codes if c]
    if not codes:
        raise HTTPException(status_code=400, detail="未指定要标记的文档")

    try:
        from retrieval.retriever import get_kb
        kb_docs = get_kb().documents
    except Exception:
        kb_docs = {}

    meta = _load_doc_meta()
    marked: list[str] = []
    skipped: list[str] = []
    for c in codes:
        slice_method = meta.get(c, {}).get("slice_method", "HrRAG")
        if slice_method == "SimpleRAG":
            chunk_count = _count_simple_rag_chunks(c)
        else:
            std = kb_docs.get(c)
            # 与文档列表展示口径一致：条款+表格+图片；
            # 内存 KB（page_index）缺失该标准但主向量库已有向量时（问答/预览可用），
            # 用主向量库兜底计数，避免误判“无分块”而跳过标记
            chunk_count = (
                (len(std.clauses) + len(std.tables) + len(getattr(std, "figures", {}) or {}))
                if std else 0
            )
            if chunk_count <= 0:
                chunk_count = _count_main_rag_chunks(c)
        if chunk_count <= 0:
            skipped.append(c)
            continue
        meta.setdefault(c, {})["parse_status"] = "completed"
        meta[c]["error_msg"] = ""
        marked.append(c)

    if marked:
        _save_doc_meta(meta)
        _invalidate_meta_cache()

    msg = f"已标记 {len(marked)} 个文档为完成"
    if skipped:
        msg += f"，{len(skipped)} 个因无分块被跳过"
    return {"message": msg, "marked": marked, "skipped": skipped}


def _filename_from_url(url: str) -> str:
    """从 URL 提取文件名：
    1. 优先取签名参数 response-content-disposition 中的 filename（OSS 签名链接的标准形式）
    2. 兕底取 URL path 末段（如 PROD/STANDARD_FILE/60398/GBT_9123-2010.pdf → GBT_9123-2010.pdf）
    """
    parsed = urlparse(url)
    rcd = parse_qs(parsed.query).get("response-content-disposition", [""])[0]
    if "filename=" in rcd:
        fname = rcd.split("filename=")[-1].strip().strip('"').strip("'")
        if fname:
            return unquote(fname)
    return unquote(Path(parsed.path).name)


def _pdf_magic_ok(path: Path) -> bool:
    """检查本地文件头是否为 %PDF-（有效 PDF 魔数）。

    OSS 上部分源文件为企业加密系统（DLP 透明加密）产物或损坏文件：
    扩展名是 .pdf 但内容非 PDF（fitz 报 FileDataError），且重试必然
    失败。下载后预检可快速失败并给出真实原因，避免白耗 VLM 解析。
    """
    try:
        with open(path, "rb") as f:
            return f.read(5).startswith(b"%PDF-")
    except Exception:
        return False


def _decrypt_auth_headers() -> dict:
    """可选解密服务鉴权头。

    开源版默认无鉴权集成：如自建解密服务需要 Bearer 鉴权，
    可通过环境变量 DECRYPT_API_TOKEN 配置固定 token；未配置时返回空 dict
    （若服务要求鉴权将 401，由 fail-open 回退原逻辑）。
    """
    import os
    tok = os.environ.get("DECRYPT_API_TOKEN", "").strip()
    if tok:
        return {"Authorization": f"Bearer {tok}"}
    return {}


def _decrypt_bytes_via_service(data: bytes, filename: str) -> bytes:
    """调用可选解密服务尝试解密透明加密的 PDF 文件，返回明文字节。

    - 仅对魔数不合格（疑似加密）的 PDF 调用，正常文件零开销；
    - 接口对非加密文件原样返回，对加密文件返回解密后明文；
    - 任何异常 fail-open：返回原始字节，由调用方沿用原有 skip/reject 逻辑；
    - URL 环境感知（config.get_decrypt_api_base）：集群内走容器链接，本地走公网域名。
    """
    if not data or not filename.lower().endswith(".pdf") or data[:5] == b"%PDF-":
        return data
    try:
        import requests
        from config import get_decrypt_api_base
        url = get_decrypt_api_base() + "/api/oss/ops/decrypt-file"
        resp = requests.post(
            url,
            files={"file": (Path(filename).name, data)},
            headers=_decrypt_auth_headers(),
            timeout=(10, 300),
        )
        if resp.status_code == 401:
            logger.warning(
                f"[decrypt] 解密服务鉴权失败（401，按原文件继续）：{filename} — "
                f"检查 DECRYPT_API_TOKEN 配置")
            return data
        resp.raise_for_status()
        out = resp.content or b""
        if out[:5] == b"%PDF-":
            logger.info(f"[decrypt] 解密服务解密成功：{filename}（{len(data)} → {len(out)} 字节）")
            return out
        logger.info(f"[decrypt] 解密服务返回内容仍非 %PDF（无法解密或已损坏）：{filename}")
    except Exception as e:
        logger.warning(f"[decrypt] 解密服务接口调用失败（按原文件继续）：{filename}: {e}")
    return data


def _decrypt_local_pdf(path: Path) -> bool:
    """本地 PDF 魔数不合格时尝试经解密服务解密并原地覆写。

    返回 True 表示解密成功（文件已替换为明文）；False 表示无法解密/无需解密。
    """
    try:
        raw = path.read_bytes()
    except Exception:
        return False
    out = _decrypt_bytes_via_service(raw, path.name)
    if out is not raw and out[:5] == b"%PDF-":
        path.write_bytes(out)
        return True
    return False


def _download_file_from_url(url: str, timeout: int = 120, max_bytes: int = 500 * 1024 * 1024) -> bytes:
    """从 URL（OSS 直链）下载文件内容，带超时与大小限制"""
    import requests
    with requests.get(url, timeout=timeout, stream=True) as resp:
        resp.raise_for_status()
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"文件超过大小限制（{max_bytes // 1024 // 1024}MB）",
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _download_file_to_path(url: str, path: Path, timeout: int = 300,
                           max_bytes: int = 500 * 1024 * 1024) -> int:
    """从 URL（OSS 直链）流式下载到本地文件，返回字节数。

    内存保护：分块（1MB）写入磁盘，不在内存中保留整份 PDF——
    OSS 批量导入 130+ 份文件并发下载时，避免主进程堆上同时驻留
    全部文档对象（OOM 根因之一：大对象瞬时分配）。
    """
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with requests.get(url, timeout=timeout, stream=True) as resp:
        resp.raise_for_status()
        with open(path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过大小限制（{max_bytes // 1024 // 1024}MB）",
                    )
                f.write(chunk)
    return total


def _register_pdf(pdf_path: Path, pdf_content: bytes, oss_url: str = "", standard_code: str = "", oss_key: str = "", kb_id: str = "", _bulk: dict | None = None) -> str:
    """将一个 PDF 文件注册到 standards_registry.json 和 doc_meta.json，返回 standard_code

    命名规则（按目标库类别）：
    - 品牌手册库（brand_manual）：无标准号可言，不做任何推断，直接用文件名
      （剥除开头 OSS 时间戳前缀 + 去扩展名）作 standard_code；
    - 其他库：standard_code 非空时用调用方给定的标准号（如 OSS 导入推断出的
      GB/T 10002.1-2023）；为空时先尝试 infer_standard_code 推断真实标准号，
      推断失败则直接用清洗后的文件名作 code（不再生成 UPLOAD/ 前缀）。

    kb_id 非空时按该库作用域注册（不依赖也不切换全局活跃库）；为空 → 活跃库。
    """
    import re as _re
    stem = pdf_path.stem

    # 作用域原子化：进入即固定目标库 kb_id，读-改-写共用同一 sfx，杜绝切库错位。
    # 显式 kb_id（会话库上传）优先；为空回落全局活跃库（兼容旧调用）。
    from app import kb_registry as _kbr
    kb_id = (kb_id or "").strip()
    _scope_kb = kb_id or (_kbr.get_active_id() or None)
    # 文件类型标签：注册时按目标库类别打标，后续跨库迁移随文档保留（不改标）
    _doc_category = _kbr.get_category(_scope_kb)

    # 品牌手册类别（brand_manual）：无国标/国际标准号，无需做标准号识别推断，
    # 直接用文件名作 standard_code——剥除开头 OSS 时间戳前缀（≥10 位数字+分隔符）
    # 与扩展名，保留文件名其余原始字符。实测：1793007769346_NSK-_-_-CH1103f_2026.3.pdf
    # → NSK-_-_-CH1103f_2026.3。既避免品牌手册文件名被 infer_standard_code 通用分支
    # 误产伪标准号（NSK- - -CH1103f 2026.3），也覆盖 OSS 导入调用方传入的推断值。
    if _kbr.get_category(_scope_kb) == "brand_manual":
        standard_code = _re.sub(r"^\d{10,}[\s_\-]+", "", stem).strip() or stem
        # 品牌手册标题与 code 一致（已剥 OSS 时间戳前缀），避免文件列表展示
        # 带 1793007769346_ 这类无意义前缀（title=stem 会保留完整文件名）。
        _disp_title = standard_code
    elif not standard_code:
        # 不再使用 UPLOAD/ 前缀：优先从文件名推断真实标准号（如 ISO 9906-2012），
        # 推断失败（品牌手册类无标准号文件）则直接用清洗后的文件名作 code。
        from kb_framework.registry import infer_standard_code
        try:
            inferred = infer_standard_code(stem).strip()
        except Exception:
            inferred = ""
        if (inferred and re.search(r"\d", inferred)
                and not inferred.lower().endswith(".pdf")
                and inferred != stem
                and _looks_like_standard_code(inferred)):
            standard_code = inferred
        else:
            # 兜底：清洗后的文件名（保留中文/空格可读性，不加 UPLOAD/ 前缀）
            standard_code = _re.sub(r'[^\w\-./ ]', '_', stem).strip('_')[:60]
        _disp_title = stem
    else:
        _disp_title = stem

    _file, _kv, _sfx, owner = _registry_scope(_scope_kb)

    # KV 优先读（多端同步：在其他实例上传的条目基础上追加，避免旧文件覆盖）
    # _bulk 非空（ZIP 批量上传）：复用调用方一次性加载的 reg/meta 在内存累积，循环
    # 结束由 _bulk_registry_commit 统一写回一次——避免每文件都对整个 registry/doc_meta
    # 全量读写 KV 造成的 O(N²) 网络往返（184 个文件 ≈ 900+ 次往返，请求阻塞数分钟）。
    if _bulk is not None:
        if _bulk.get("reg") is None:
            _bulk["reg"] = _load_registry_data(_scope_kb) or {"version": "1.0", "entries": []}
            _bulk["_scope_kb"] = _scope_kb
            _bulk["_kb_id"] = kb_id
        reg_data = _bulk["reg"]
    else:
        reg_data = _load_registry_data(_scope_kb) or {"version": "1.0", "entries": []}

    existing_codes = {e.get("standard_code") for e in reg_data.get("entries", [])}
    if standard_code not in existing_codes:
        # 图片溯源：从 oss_key / oss_url 提取 docId（PROD/STANDARD_FILE/{docId}/...）
        _oss_key_val = oss_key or _extract_oss_key_from_url(oss_url)
        _doc_id_m = _re.search(r"STANDARD_FILE/(\d+)/", _oss_key_val or "")
        reg_data["entries"].append({
            "file_path": str(pdf_path.relative_to(STANDARDS_DIR)).replace("\\", "/") if STANDARDS_DIR in pdf_path.parents else str(pdf_path).replace("\\", "/"),
            "standard_code": standard_code,
            "oss_url": oss_url,
            "oss_key": _oss_key_val,
            "doc_id": _doc_id_m.group(1) if _doc_id_m else "",
            "title": _disp_title,
            "uploaded_at": _beijing_now_str(),
            "level1": "上传文档",
            "level2": "",
            "level3": "",
            "level4": "",
            "category": "上传文档",
            "doc_category": _doc_category,
            "file_hash": "",
            "file_size": len(pdf_content) if pdf_content is not None
                         else (pdf_path.stat().st_size if pdf_path.exists() else 0),
            "status": "pending",
            "last_built": "",
            "error_msg": "",
            "aliases": [],
            "kb_id": owner or "",  # 落归属库章（跨库污染防护）
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        if _bulk is None:
            _write_registry(reg_data, _scope_kb)
            # 新增条目后失效图片溯源的 standard_code→docId 索引，下次查询重建
            try:
                from knowledge_base.page_snapshot_service import invalidate_registry_index
                invalidate_registry_index()
            except Exception:
                pass
            meta = _load_doc_meta_scoped(kb_id)
        else:
            if _bulk.get("meta") is None:
                _bulk["meta"] = _load_doc_meta_scoped(kb_id)
            meta = _bulk["meta"]
        meta.setdefault(standard_code, {})["parse_status"] = "pending"
        # 默认 HrRAG：解析完成后默认展示多级索引（条款+表格）切块结果；
        # 可在文档列表切换为 SimpleRAG（切换后分块数按对应规则统计）
        meta[standard_code]["slice_method"] = "HrRAG"
        meta[standard_code]["doc_category"] = _doc_category
        if _bulk is None:
            _save_doc_meta_scoped(meta, kb_id)
            _invalidate_meta_cache(_scoped_suffix_safe(kb_id))
    elif oss_key:
        # 已存在条目：同步最新 oss_key/oss_url——本地文件上传改为云端持久
        # 保存后，重新上传同名文件会覆盖 OSS 同 key 对象，条目应指向最新链接；
        # 本地副本被清理、OSS 仍有时，此更新保证重建能重新从 OSS 下载。
        for _e in reg_data.get("entries", []):
            if _e.get("standard_code") == standard_code:
                if _e.get("oss_key") != oss_key or _e.get("oss_url") != oss_url:
                    _e["oss_key"] = oss_key
                    _e["oss_url"] = oss_url
                    _e["updated_at"] = datetime.now(timezone.utc).isoformat()
                    if _bulk is None:
                        _write_registry(reg_data, _scope_kb)
                break

    return standard_code


def _bulk_registry_commit(_bulk: dict | None) -> None:
    """ZIP 批量上传结束后，把 _register_pdf 在内存累积的 registry/doc_meta 一次性写回。
    与逐文件写回等价，但把 N 次全量 KV 往返压缩为 1 次（消除 O(N²) 阻塞）。"""
    if not _bulk:
        return
    try:
        if _bulk.get("reg") is not None:
            _write_registry(_bulk["reg"], _bulk.get("_scope_kb"))
            try:
                from knowledge_base.page_snapshot_service import invalidate_registry_index
                invalidate_registry_index()
            except Exception:
                pass
        if _bulk.get("meta") is not None:
            _kb = _bulk.get("_kb_id", "")
            _save_doc_meta_scoped(_bulk["meta"], _kb)
            _invalidate_meta_cache(_scoped_suffix_safe(_kb))
    except Exception as e:
        logger.error(f"[upload] 批量注册统一写回失败: {e}")


# ─── 上传文档构建进度（本地上传 / OSS 链接上传，对齐 OSS 批量导入的进度展示）──
# 上传接口触发 auto_build 后，把本次上传涉及的文档 code 登记进状态机；
# _do_rebuild 结束时通过 _upload_build_note 回报结果，前端轮询
# GET /documents/upload-build/status 展示进度（与 OSS 批量导入一致的交互）。
# 进度持久化到应用库 KV，多实例/进程重启后仍可查询。
_upload_build_state: dict = {
    "running": False, "total": 0, "done": 0, "failed": 0,
    "current": "", "logs": [], "started_at": "", "finished_at": "",
    "source": "", "interrupted": False,
    # 等待回报结果的 code 队列（仅内存使用，对外响应中剔除）
    "pending": [],
}
_KV_KEY_UPLOAD_BUILD_STATE = "upload_build_state"
_upload_build_lock = threading.Lock()


def _upload_build_persist() -> None:
    """将上传构建进度写入应用库 KV（云端，多端可见；剔除内部 pending 队列）。"""
    try:
        data = {k: v for k, v in _upload_build_state.items() if k != "pending"}
        _kv_save(_KV_KEY_UPLOAD_BUILD_STATE, data)
    except Exception as e:
        logger.warning(f"[upload-build] 进度持久化到 KV 失败（忽略）: {e}")


def _upload_build_log(msg: str) -> None:
    _upload_build_state["logs"].append(msg)
    if len(_upload_build_state["logs"]) > 200:  # 日志上限，防无限增长
        del _upload_build_state["logs"][:-200]
    logger.info(f"[upload-build] {msg}")


def _upload_build_start(codes: list, source: str) -> None:
    """上传触发构建后登记进度跟踪（仅跟踪本次真正进入 building 的 code）。

    codes 为空时不动已有状态（如全部跳过/失败，避免覆盖上一轮进度展示）。
    """
    codes = [c for c in codes if c]
    if not codes:
        return
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _upload_build_lock:
        _upload_build_state.update({
            "running": True, "total": len(codes), "done": 0, "failed": 0,
            "current": codes[0], "logs": [], "started_at": now, "finished_at": "",
            "source": source, "interrupted": False, "pending": list(codes),
        })
        _upload_build_log(f"{source}：{len(codes)} 个文件开始构建")
        _upload_build_persist()


def _upload_build_start_pool(pairs: list, source: str, kb_id: str = "") -> None:
    """登记上传构建进度并用「有界线程池」执行批量构建（ZIP 多文件上传专用）。

    pairs: [(standard_code, source_file_path), ...]。

    为何不用 _trigger_build 逐个起线程：_start_rebuild_thread 会为每个文件立即
    起一个线程并 spawn 一个 build_kb 子进程，无全局上限。ZIP 含百余个文件时
    会瞬间起同等数量子进程打爆机器。此处复用批量重建的限流口径：
    build_parallel = min(sync_max_workers, MAX_PARALLEL_BUILDS)，每子进程按槽均分
    VLM/Embedding 预算（parallel_slots=build_parallel），聚合≈全局预算。

    进度推进仍由 _do_rebuild finally 中的 _upload_build_note(code) 回报（与单文件
    上传一致）；本函数只负责登记总数与有界调度。
    """
    pairs = [(c, s) for (c, s) in pairs if c and s]
    if not pairs:
        return
    codes = [c for (c, _s) in pairs]
    _upload_build_start(codes, source)

    def _run():
        from concurrent.futures import ThreadPoolExecutor
        try:
            from app.build_config import get_build_config
            K = max(1, int(get_build_config().get("sync_max_workers", 3) or 3))
        except Exception:
            K = 3
        _MAX = max(1, int(os.environ.get("MAX_PARALLEL_BUILDS", "6")))
        build_parallel = max(1, min(K, _MAX))
        logger.info(f"[upload-build] {source}：有界并行构建 {len(pairs)} 个文件（并发度={build_parallel}）")

        def _one(code: str, src: str):
            _rebuild_locks.add(code)
            try:
                _do_rebuild(code, src, parallel_slots=build_parallel, kb_id=kb_id)
            except Exception as e:
                logger.error(f"[upload-build] {code} 构建异常: {e}")
            # _do_rebuild 的 finally 已 discard _rebuild_locks 并回报进度

        try:
            with ThreadPoolExecutor(max_workers=build_parallel,
                                    thread_name_prefix="upload-build") as ex:
                for code, src in pairs:
                    ex.submit(_one, code, src)
        except Exception as e:
            logger.error(f"[upload-build] 构建线程池执行失败: {e}")

    threading.Thread(target=_run, daemon=True, name="upload-build-pool").start()


def _upload_build_note(code: str, ok: bool, err: str = "") -> None:
    """_do_rebuild 结束钩子：回报一个文档的构建结果，推进进度。

    仅当 code 在本轮 pending 队列中才生效（手动重建/批量重建不影响上传进度）。
    """
    with _upload_build_lock:
        st = _upload_build_state
        if code not in st.get("pending", []):
            return
        st["pending"].remove(code)
        if ok:
            st["done"] += 1
            _upload_build_log(f"{code} 构建成功")
        else:
            st["failed"] += 1
            _upload_build_log(f"{code} 构建失败：{(err or '未知错误')[:120]}")
        st["current"] = st["pending"][0] if st["pending"] else ""
        if not st["pending"]:
            st["running"] = False
            st["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _upload_build_log(f"全部完成：成功 {st['done']}，失败 {st['failed']}")
        _upload_build_persist()


@router.post("/upload", summary="上传 PDF 或 ZIP 文档")
def upload_document(
    # 刻意用同步 def 而非 async def：本端点主体是 ZIP 解压(CPU)、批量落盘、
    # registry/doc_meta 与 KV/OSS 网络往返等「同步阻塞 IO」。若声明为 async def，
    # 这些阻塞调用会卡住整个 asyncio 事件循环（同 worker 上所有并发请求被挂起，
    # 表现为“进程卡住”）。FastAPI 对同步端点会自动用线程池(run_in_threadpool)执行，
    # 从而不阻塞事件循环——与同文件 /upload-url 的处理方式一致。
    file: UploadFile = File(...),
    auto_build: bool = Form(False, description="为 true 时上传后自动触发知识库构建（multipart form 字段）"),
    build_wiki: bool = Form(True, description="入库时构建 Wiki（默认勾选）；false 时解析成功后不自动入队 Wiki"),
    kb_id: str = Form("", description="目标知识库 ID（会话级选库）；为空 → 当前活跃库"),
    current_user=Depends(get_current_user),
):
    """支持单个 PDF 文件，或包含多个 PDF 的 ZIP 压缩包（仅解析 ZIP 内的 .pdf 文件）

    auto_build=true 时，上传完成后自动触发知识库构建（异步）。
    构建状态可通过 GET /api/kb/documents?search=<standard_code> 查询 parse_status。

    kb_id 非空时，注册/构建/持久化全程按该库作用域（不依赖也不切换全局活跃库），
    解决「会话选库为非活跃库时上传文件落入活跃库、目标库列表为空」的问题。
    """
    kb_id = (kb_id or "").strip()
    # OSS 持久化命名空间：目标库 id（空 → 活跃库 id）
    from app import kb_registry as _kbr_up
    _kb_scope = kb_id or (_kbr_up.get_active_id() or "")
    fname = _fix_cjk_encoding((file.filename or "upload").strip())
    fname_lower = fname.lower()
    # 同步端点：用底层 SpooledTemporaryFile 同步读取（等价于 await file.read()，
    # 但整段已在线程池中运行，不阻塞事件循环）
    content = file.file.read()

    # ── ZIP 压缩包 ──────────────────────────────────────────────────────────────
    if fname_lower.endswith(".zip"):
        import io
        import zipfile
        try:
            if sys.version_info >= (3, 11):
                # Python 3.11+：直接指定 GBK 解码非 UTF-8 条目，UTF-8 flagged 条目仍用 UTF-8
                zf = zipfile.ZipFile(io.BytesIO(content), metadata_encoding='gbk')
            else:
                zf = zipfile.ZipFile(io.BytesIO(content))
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="ZIP 文件格式损坏，无法解压")

        def _decode_zip_name(info: zipfile.ZipInfo) -> str:
            """Python < 3.11 的手动 GBK 解码；3.11+ 已由 ZipFile 处理。
            flag_bits bit-11=1 表示 UTF-8，否则 Windows 打包的中文 ZIP 通常用 GBK。
            """
            if sys.version_info >= (3, 11):
                # metadata_encoding='gbk' 已处理，再兜底检测一次
                return _fix_cjk_encoding(info.filename)
            if info.flag_bits & 0x800:
                return info.filename  # 已是 UTF-8
            try:
                return info.filename.encode('cp437').decode('gbk')
            except (UnicodeDecodeError, UnicodeEncodeError):
                return _fix_cjk_encoding(info.filename)  # 终极兜底

        # 收集 PDF 条目（含正确解码后的文件名），排除系统目录
        pdf_entries = []
        for info in zf.infolist():
            decoded = _decode_zip_name(info)
            if (decoded.lower().endswith(".pdf")
                    and not Path(decoded).name.startswith(".")
                    and "__MACOSX" not in decoded):
                pdf_entries.append((info, decoded))

        if not pdf_entries:
            raise HTTPException(status_code=400, detail="ZIP 中未找到任何 PDF 文件")

        uploaded = []
        skipped = []          # 已存在且构建成功 / ZIP 内重名 → 不处理
        rebuilt = []          # 已存在但此前未成功 → 覆盖内容并重建
        encrypted = []        # 文件头非 %PDF（DLP 加密/损坏）→ 跳过，构建必然失败
        # 判重依据：目标库 registry 现有「文件名 → standard_code」映射（而非全局临时
        # 目录本地文件残留）。已存在文件仅在「此前未构建成功」时才覆盖重建，避免
        # 无谓重复构建已成功文档（与单 PDF 路径 auto_build 重建行为对齐）。
        _name_to_code: dict = {}
        for _e in _load_registry_scoped(kb_id):
            _bn = Path(_e.get("file_path", "")).name
            if _bn:
                _name_to_code[_bn] = _e.get("standard_code", "")
        _doc_meta = _load_doc_meta_scoped(kb_id)
        _seen_in_zip: set = set()
        _build_pairs: list = []
        # 批量累积上下文：registry/doc_meta 一次性加载、循环内内存累积、循环后统一写回
        _bulk: dict = {"reg": None, "meta": None}
        # 待后台镜像到云端 KV 的文件名（不在同步请求路径逐个写，避免阻塞数分钟）
        _blob_pending: list = []
        for info, decoded_name in pdf_entries:
            pdf_basename = Path(decoded_name).name
            if not pdf_basename:
                continue
            # ZIP 内同名条目只处理一次
            if pdf_basename in _seen_in_zip:
                skipped.append(pdf_basename)
                continue
            existing_code = _name_to_code.get(pdf_basename, "")
            if existing_code:
                _status = (_doc_meta.get(existing_code, {}) or {}).get("parse_status", "")
                if _status == "completed":
                    # 已存在且构建成功：跳过（如需强制重建请用「批量重新解析」）
                    skipped.append(pdf_basename)
                    continue
            pdf_content = zf.read(info)  # 用 ZipInfo 对象读取，避免路径不匹配
            # PDF 魔数预检：疑似加密文件先经解密服务（若已配置）尝试解密；仍无法解密才跳过
            if pdf_content[:5] != b"%PDF-":
                pdf_content = _decrypt_bytes_via_service(pdf_content, pdf_basename)
            if pdf_content[:5] != b"%PDF-":
                encrypted.append(pdf_basename)
                _seen_in_zip.add(pdf_basename)
                continue
            save_path = UPLOAD_DIR / pdf_basename
            with open(save_path, "wb") as f:
                f.write(pdf_content)
            _seen_in_zip.add(pdf_basename)
            # 云端持久化（架构约定）：本地上传字节镜像到应用库 KV（可写，容器内下载
            # 兜底源）；OSS 仅在配置了专用可写上传桶时额外镜像，否则自动跳过。
            # KV blob 写入是远程大 value 网络往返（184 个文件需数分钟），移到后台线程
            # 从磁盘重读后逐个写，不阻塞上传响应；构建用本地文件，不依赖 KV blob。
            _blob_pending.append(pdf_basename)
            _oss_key, _oss_url = _upload_bytes_to_oss(pdf_basename, pdf_content, _kb_scope)
            # 已存在文件传入 existing_code 复用原标准号（避免 OSS 导入条目被重新
            # 推断为 UPLOAD/ 码而产生重复注册）；新文件为空→由 _register_pdf 推断。
            # _bulk：内存累积模式，registry/doc_meta 由循环后 _bulk_registry_commit 统一写回。
            standard_code = _register_pdf(save_path, pdf_content, oss_url=_oss_url, oss_key=_oss_key, standard_code=existing_code, kb_id=kb_id, _bulk=_bulk)
            entry = {
                "name": pdf_basename,
                "standard_code": standard_code,
                "build_triggered": False,
                "build_status": "pending",
                "overwritten": bool(existing_code),
            }
            if auto_build:
                entry["build_triggered"] = True
                entry["build_status"] = "building"
                _build_pairs.append((standard_code, str(save_path)))
            if existing_code:
                rebuilt.append(pdf_basename)
            uploaded.append(entry)
        zf.close()
        # 批量注册统一写回：把循环内内存累积的 registry/doc_meta 一次性持久化（1 次 KV
        # 往返替代原 N 次全量读写，消除上传请求 O(N²) 阻塞）。
        _bulk_registry_commit(_bulk)
        # 入库 Wiki 开关：未勾选时落 wiki_auto=False（解析钩子与周期同步均跳过）
        _set_wiki_auto([e["standard_code"] for e in uploaded], build_wiki, kb_id)
        # 云端 KV 字节镜像移到后台线程：不阻塞上传响应（184 个文件逐个写 KV 需数分钟）
        if _blob_pending:
            threading.Thread(
                target=_persist_upload_blobs_bg, args=(_blob_pending,),
                daemon=True, name="upload-blob-persist").start()
        # 有界线程池批量构建（避免一次触发大量子进程）；进度由 _do_rebuild 回报
        if _build_pairs:
            _upload_build_start_pool(_build_pairs, "本地上传（ZIP）", kb_id)

        if not uploaded:
            _notes = []
            if skipped:
                _notes.append(f"{len(skipped)} 个已存在且构建成功")
            if encrypted:
                _notes.append(f"{len(encrypted)} 个加密/损坏（文件头非 %PDF，已跳过）")
            return {
                "message": ("ZIP 中无可上传文件：" + "，".join(_notes)) if _notes else "ZIP 中无可上传文件",
                "count": 0,
                "files": [],
                "skipped": skipped,
                "encrypted": encrypted,
            }
        _parts = [f"ZIP 解压完成，共上传 {len(uploaded)} 个 PDF 文件"]
        if rebuilt:
            _parts.append(f"其中覆盖重建 {len(rebuilt)} 个此前未成功的文件")
        if skipped:
            _parts.append(f"跳过 {len(skipped)} 个（已存在且构建成功/ZIP 内重名）")
        if encrypted:
            _parts.append(f"跳过 {len(encrypted)} 个加密/损坏文件")
        return {
            "message": "，".join(_parts),
            "count": len(uploaded),
            "files": uploaded,
            "skipped": skipped,
            "rebuilt": rebuilt,
            "encrypted": encrypted,
        }

    # ── 单个 PDF ────────────────────────────────────────────────────────────────
    if not fname_lower.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 .pdf 文件或 .zip 压缩包")

    save_path = UPLOAD_DIR / fname
    # 判重依据：目标库 registry（而非全局临时目录本地文件是否存在）。
    # UPLOAD_DIR 为跨库共享的临时目录，历史构建/失败残留/其他库的同名文件都会
    # 命中 save_path.exists()，导致「文件实际不属于本库却误报已存在」。仅当目标库
    # registry 中确有同名文件时才判为重复；否则覆盖写临时文件并按新上传处理。
    existing_entry = next(
        (e for e in _load_registry_scoped(kb_id) if Path(e.get("file_path", "")).name == fname),
        None,
    )
    if existing_entry:
        # 目标库确实已存在同名文件，返回已有的 standard_code
        existing_code = existing_entry.get("standard_code", "")
        result = {
            "message": f"文件「{fname}」已存在，跳过上传",
            "already_exists": True,
            "standard_code": existing_code,
        }
        if auto_build and existing_code:
            result["build_triggered"] = True
            result["build_status"] = _trigger_build(existing_code, str(save_path), kb_id)
            if result["build_status"] == "building":
                _upload_build_start([existing_code], "本地上传")
        _set_wiki_auto([existing_code], build_wiki, kb_id)
        return result

    # PDF 魔数预检：疑似加密文件先经解密服务（若已配置）尝试解密；解密失败才拒收
    if not content[:5].startswith(b"%PDF-"):
        content = _decrypt_bytes_via_service(content, fname)
    if not content[:5].startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="文件不是有效 PDF（文件头非 %PDF，疑似被加密系统加密或已损坏，解密服务未能解密）：请解密/修复后重新上传")
    with open(save_path, "wb") as f:
        f.write(content)
    # 云端持久化（架构约定）：本地上传字节镜像到应用库 KV（可写，容器内下载兜底源）；
    # OSS 仅在配置了专用可写上传桶时额外镜像，否则自动跳过（不向只读主桶写入）。
    _file_blob_save(fname, content)
    _oss_key, _oss_url = _upload_bytes_to_oss(fname, content, _kb_scope)
    standard_code = _register_pdf(save_path, content, oss_url=_oss_url, oss_key=_oss_key, kb_id=kb_id)

    result = {
        "message": f"文件已上传：{fname}",
        "path": str(save_path),
        "size": len(content),
        "standard_code": standard_code,
        "oss_key": _oss_key or None,
    }
    if auto_build:
        result["build_triggered"] = True
        result["build_status"] = _trigger_build(standard_code, str(save_path), kb_id)
        if result["build_status"] == "building":
            _upload_build_start([standard_code], "本地上传")
    _set_wiki_auto([standard_code], build_wiki, kb_id)
    return result


class UploadUrlRequest(BaseModel):
    """URL 上传请求（如 OSS 直链）"""
    url: str
    auto_build: bool = True
    build_wiki: bool = True
    kb_id: str = ""


@router.post("/upload-url", summary="通过 URL（如 OSS 直链）上传 PDF")
def upload_document_from_url(
    body: UploadUrlRequest,
    current_user=Depends(get_current_user),
):
    """传入文件直链（如阿里云 OSS 签名 URL），服务端下载后注册并触发构建。

    OSS 模式架构：
    - 服务端下载文件到本地临时目录，构建完成后自动删除本地副本（源文件以 OSS 为准，无需本地保存）
    - registry 记录 oss_url，文档列表接口返回该链接，点击下载直接使用
    - 重新构建时若本地源文件已清理，自动从 oss_url 重新拉取
    """
    url = body.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL 不能为空")
    if not url.lower().startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL 必须以 http:// 或 https:// 开头")
    kb_id = (body.kb_id or "").strip()

    fname = _filename_from_url(url)
    if not fname.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail=f"仅支持 PDF 直链（从 URL 解析到：{fname or '未识别文件名'}）")

    save_path = UPLOAD_DIR / fname
    # 判重依据：目标库 registry（而非全局临时目录本地文件残留），避免误报「已存在」。
    existing_entry = next(
        (e for e in _load_registry_scoped(kb_id) if Path(e.get("file_path", "")).name == fname),
        None,
    )
    if existing_entry:
        # 目标库已有同名文件：直接复用已有 standard_code，并同步 oss_url
        existing_code = existing_entry.get("standard_code", "")
        if existing_code and existing_entry.get("oss_url") != url:
            from app import kb_registry as _kbr
            _scope_kb = kb_id or (_kbr.get_active_id() or None)
            reg_data = _load_registry_data(_scope_kb)
            if reg_data.get("entries"):
                for e in reg_data.get("entries", []):
                    if e.get("standard_code") == existing_code:
                        e["oss_url"] = url
                        e["updated_at"] = datetime.now(timezone.utc).isoformat()
                        break
                _write_registry(reg_data, _scope_kb)
        result = {
            "message": f"文件「{fname}」已存在，复用已有记录",
            "already_exists": True,
            "standard_code": existing_code,
            "oss_url": url,
        }
        if body.auto_build and existing_code:
            result["build_triggered"] = True
            result["build_status"] = _trigger_build(existing_code, str(save_path), kb_id)
            if result["build_status"] == "building":
                _upload_build_start([existing_code], "OSS 链接上传")
        _set_wiki_auto([existing_code], body.build_wiki, kb_id)
        return result

    try:
        content = _download_file_from_url(url)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"文件下载失败：{e}")

    # PDF 魔数预检：疑似加密文件先经解密服务（若已配置）尝试解密；解密失败才拒收
    if not content[:5].startswith(b"%PDF-"):
        content = _decrypt_bytes_via_service(content, fname)
    if not content[:5].startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="文件不是有效 PDF（文件头非 %PDF，疑似被加密系统加密或已损坏，解密服务未能解密）：请解密/修复后重新上传")
    with open(save_path, "wb") as f:
        f.write(content)
    standard_code = _register_pdf(save_path, content, oss_url=url, kb_id=kb_id)

    result = {
        "message": f"文件已从 URL 下载：{fname}",
        "path": str(save_path),
        "size": len(content),
        "standard_code": standard_code,
        "oss_url": url,
    }
    if body.auto_build:
        result["build_triggered"] = True
        result["build_status"] = _trigger_build(standard_code, str(save_path), kb_id)
        if result["build_status"] == "building":
            _upload_build_start([standard_code], "OSS 链接上传")
    _set_wiki_auto([standard_code], body.build_wiki, kb_id)
    return result


@router.get("/documents/upload-build/status", summary="上传文档构建进度（本地上传 / OSS 链接上传）")
def get_upload_build_status(current_user=Depends(get_current_user)):
    """查询上传触发的构建进度（对齐 OSS 批量导入 /oss/import/status 的交互）。

    - 本进程有进行中/已结束的跟踪记录时直接返回内存状态（最实时）；
    - 否则回退 KV：多实例部署时其他实例的进度也可见；KV 残留 running=True
      而内存无记录 → 构建发生在其他实例（视为进行中）或已随进程重启中断
      （由启动期 cleanup_stale_builds 标记 interrupted）。
    """
    with _upload_build_lock:
        mem = {k: v for k, v in _upload_build_state.items() if k != "pending"}
        mem_active = _upload_build_state["running"] or _upload_build_state["total"] > 0
    if mem_active:
        mem["logs"] = list(mem.get("logs") or [])[-50:]
        return mem
    try:
        saved = _kv_load(_KV_KEY_UPLOAD_BUILD_STATE)
    except Exception:
        saved = None
    if not saved or not isinstance(saved, dict) or not saved.get("total"):
        return {**mem, "logs": list(mem.get("logs") or [])[-50:]}
    if saved.get("running") and not saved.get("interrupted"):
        # KV 残留 running 且启动清理未标记中断 → 其他实例正在构建，保持 running
        pass
    saved["logs"] = list(saved.get("logs") or [])[-50:]
    return saved


@router.post("/documents/upload-build/reset", summary="重置上传构建进度（用户确认后不再展示）")
def reset_upload_build_status(current_user=Depends(get_current_user)):
    """用户确认构建结果（点「继续上传新文件」或关闭弹窗）后清空内存与 KV 进度。

    避免已完成的进度页在每次打开导入弹窗时重复出现（含跨实例/重新部署后
    从云端 KV 恢复出历史完成记录的场景）。
    """
    with _upload_build_lock:
        _upload_build_state.update({
            "running": False, "total": 0, "done": 0, "failed": 0,
            "current": "", "logs": [], "started_at": "", "finished_at": "",
            "source": "", "interrupted": False, "pending": [],
        })
    try:
        _kv_save(_KV_KEY_UPLOAD_BUILD_STATE, {})
    except Exception as e:
        logger.warning(f"重置上传构建进度 KV 失败: {e}")
    return {"message": "已重置上传构建进度"}


# ─── 本地上传文件字节持久化（PolarDB KV 云端存储）───────────────────
# 本地上传源文件仅保存在本地磁盘，容器部署不含本地副本会导致下载 404。
# 按架构约定云端持久化走 PolarDB：上传时把文件字节（base64）镜像到应用库
# KV，下载时本地文件缺失则回退云端 KV 读取。OSS 仅用于 URL 链接上传 /
# OSS 批量导入的源，不用于本地上传持久化。
_KV_PREFIX_UPLOAD_BLOB = "upload_blob:"
# 持久化大小上限：base64 膨胀约 1.34 倍，超大文件不写 KV
# （本地下载不受影响；跨端缺失时提示源文件不存在）
_UPLOAD_BLOB_MAX_BYTES = 40 * 1024 * 1024


def _file_blob_key(fname: str) -> str:
    return f"{_KV_PREFIX_UPLOAD_BLOB}{fname}"


def _file_blob_save(fname: str, content: bytes) -> bool:
    """把本地上传文件字节镜像到 PolarDB KV（云端下载源），尽力而为。"""
    if not fname or not content:
        return False
    if len(content) > _UPLOAD_BLOB_MAX_BYTES:
        logger.warning(
            f"[upload-blob] 文件超过持久化上限，跳过云端持久化（本地下载不受影响）: "
            f"{fname}（{len(content)} bytes）"
        )
        return False
    try:
        import base64
        _kv_save(_file_blob_key(fname), {
            "b64": base64.b64encode(content).decode("ascii"),
            "size": len(content),
            "saved_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        })
        logger.info(f"[upload-blob] 已持久化到云端 KV: {fname}（{len(content)} bytes）")
        return True
    except Exception as e:
        logger.warning(f"[upload-blob] 云端 KV 持久化失败（本地文件仍可用）: {fname} {e}")
        return False


def _persist_upload_blobs_bg(basenames: list) -> None:
    """后台线程逐个把 UPLOAD_DIR 里刚落盘的上传文件镜像到云端 KV（下载兜底源）。

    从磁盘重读而非持有内存副本：ZIP 含百余个 PDF（可达数百 MB）时避免长时间占用
    大量内存。尽力而为，单个失败仅告警——本地副本已落盘、构建不依赖 KV blob。"""
    for bn in basenames:
        try:
            p = UPLOAD_DIR / bn
            if not p.exists():
                continue
            with open(p, "rb") as f:
                _file_blob_save(bn, f.read())
        except Exception as e:
            logger.warning(f"[upload-blob] 后台持久化失败（本地文件仍可用）: {bn} {e}")


def _file_blob_load(fname: str) -> bytes | None:
    """从云端 KV 读取文件字节；不存在/失败返回 None。"""
    try:
        import base64
        rec = _kv_load(_file_blob_key(fname))
        if not isinstance(rec, dict) or not rec.get("b64"):
            return None
        return base64.b64decode(rec["b64"])
    except Exception as e:
        logger.warning(f"[upload-blob] 云端 KV 读取失败: {fname} {e}")
        return None


def _file_blob_delete(fname: str) -> None:
    """删除文档时同步清理云端 KV 字节持久化。"""
    if not fname:
        return
    try:
        from app.kb_meta_kv import kv_delete
        if kv_delete(_file_blob_key(fname)):
            logger.info(f"[upload-blob] 已删除云端 KV 字节持久化: {fname}")
    except Exception as e:
        logger.warning(f"[upload-blob] 删除云端 KV 字节持久化失败（忽略）: {fname} {e}")


# ─── OSS 批量导入（融合自独立的 search.py 拉取脚本）───────────────────────
# 流程：拉取 bucket 文件列表生成签名直链（/oss/list，清单以 JSON 存应用库 KV
# 云端多端可见，替代原 CSV 本地保存）→ 前端选择文件与已存在处理策略 →
# /oss/import 后台并行「下载暂存 → 注册/复用 → 同步构建 → 清理暂存」。
# OSS 拉取的源文件仅在构建期间暂存于 UPLOAD_DIR，构建结束（无论成败）即删除，
# 源文件始终以 OSS 为准；用 OSS 链接重建后本地不留副本。

_oss_import_state: dict = {
    "running": False, "total": 0, "done": 0, "skipped": 0, "failed": 0,
    "current": "", "logs": [], "started_at": "", "finished_at": "",
    # 构建控制位：paused=True 时循环在文件边界暂停（等继续/终止）；
    # cancelled=True 时循环在下一个文件边界终止（当前文件构建完即停，已构建文件不丢）
    "paused": False, "cancelled": False,
}
# 导入进度持久化到应用库 KV：构建中途进程重启/中断时，已完成的文件不丢，
# 前端仍能看到真实进度；重跑时已完成文件（已构建）跳过、未完成的继续构建。
_KV_KEY_OSS_IMPORT_STATE = "oss_import_state"
# 进程级恢复哨兵：本进程是否已从 KV 尝试恢复过上次导入状态。
# 恢复只应在进程启动后发生一次；否则每次 /status 轮询都会重新加载并重复
# 追加“被中断”日志（历史 bug：interrupted 标记自我触发导致无限循环打印）。
_oss_import_restored = False

# ── 多副本心跳机制（修复 pro 环境 replicas=2 下进度来回跳）──
# 历史 bug：导入只在 Pod A 的后台线程执行，进度持久化到共享 KV（running=True）。
# 前端轮询 /oss/import/status 被 Service 负载均衡到 Pod A / Pod B：
#   - Pod A 返回内存中的实时进度；
#   - Pod B 内存 running=False，旧 _oss_import_restore_if_interrupted 读 KV 见
#     running=True 便误判“进程中途死亡”→ 冻结旧快照到自身内存、打 interrupted、
#     回写 KV running=False（Pod A 下次 persist 又翻回 True）。
# 结果：前端在 Pod A（实时）/ Pod B（冻结旧值，如 skipped=4）间交替命中，
# 进度值来回跳、反复出现“跳过 4 个文件”。
# 修复：persist 写入 persisted_at 心跳；导入期间由心跳守护线程周期刷新；
# /status 在“本 Pod 未导入”时读 KV——心跳新鲜即判定其他副本正在导入，
# 直接透传 KV 实时视图（不冻结、不打 interrupted、不回写 running=False），
# 仅当心跳过期（真正中断）才走中断恢复。
_OSS_IMPORT_HEARTBEAT_INTERVAL = 30   # 心跳线程刷新周期（秒）
_OSS_IMPORT_HEARTBEAT_TIMEOUT = 120   # 心跳过期阈值（秒，> 单文件最长构建间隔即可）


def _oss_import_persist() -> None:
    """将当前导入进度写入应用库 KV（云端，多端可见）。

    附带 persisted_at 心跳时间戳：多副本下其他 Pod 据此判断本 Pod 是否仍在
    活跃导入（心跳新鲜）还是已真正中断（心跳过期），避免误判冻结旧快照。
    """
    try:
        snapshot = dict(_oss_import_state)
        snapshot["persisted_at"] = _beijing_now_str()
        _kv_save(_KV_KEY_OSS_IMPORT_STATE, snapshot)
    except Exception as e:
        logger.warning(f"[oss-import] 进度持久化到 KV 失败（忽略）: {e}")


def _is_heartbeat_fresh(persisted_at: str) -> bool:
    """判断 KV 快照心跳是否在有效期内（其他副本仍在活跃导入）。

    心跳过期通常意味着导入进程已死亡（容器重启/OOM），可安全判定为被中断。
    解析失败或时间戳缺失一律视为过期（保守回退到中断恢复逻辑）。
    """
    if not persisted_at:
        return False
    try:
        hb = datetime.fromisoformat(str(persisted_at))
        if hb.tzinfo is None:
            hb = hb.replace(tzinfo=timezone(timedelta(hours=8)))
        age = (datetime.now(timezone(timedelta(hours=8))) - hb).total_seconds()
        return age < _OSS_IMPORT_HEARTBEAT_TIMEOUT
    except Exception:
        return False


def _oss_import_heartbeat_loop() -> None:
    """导入期间的心跳守护线程：周期刷新 KV persisted_at。

    单个文件构建可能长达数百秒（期间无 _update_state_on_complete 触发的
    persist），若无独立心跳，其他副本会误判心跳过期为“中断”。此线程保证
    只要本 Pod 仍在导入，KV 心跳就持续新鲜；导入结束（running=False）即退出。
    """
    while _oss_import_state.get("running"):
        time.sleep(_OSS_IMPORT_HEARTBEAT_INTERVAL)
        if not _oss_import_state.get("running"):
            break
        try:
            snapshot = dict(_oss_import_state)
            snapshot["persisted_at"] = _beijing_now_str()
            _kv_save(_KV_KEY_OSS_IMPORT_STATE, snapshot)
        except Exception as e:
            logger.warning(f"[oss-import] 心跳刷新失败（忽略）: {e}")


def _oss_import_restore_if_interrupted() -> None:
    """进程重启后恢复上次导入进度（每进程仅执行一次）。

    多副本感知：仅当 KV 残留 running=True 且【心跳已过期】（导入进程真正
    死亡）时才判定为“被中断”，清除 running 并回写 KV；若心跳新鲜说明另一
    副本正在活跃导入，本 Pod 不得冻结快照/回写 running=False（否则会与活跃
    副本争抢 KV 并导致前端进度来回跳）——此时直接跳过，由 /status 透传 KV。
    正常完成的导入（running=False）只载入计数、不打中断标记、不回写。
    通过进程级哨兵 _oss_import_restored 保证只尝试一次。
    """
    global _oss_import_state, _oss_import_restored
    if _oss_import_restored:
        return  # 本进程已恢复过，后续轮询直接返回
    if _oss_import_state.get("running"):
        return  # 当前有活动导入，无需恢复
    try:
        saved = _kv_load(_KV_KEY_OSS_IMPORT_STATE)
    except Exception:
        saved = None
    if not saved:
        _oss_import_restored = True
        return
    was_running = bool(saved.get("running"))
    # 心跳新鲜 → 另一副本正在导入，本 Pod 不介入（不设哨兵，下次轮询重新判断，
    # 待其结束后再载入最终计数）；由 /status 直接透传 KV 实时视图。
    if was_running and _is_heartbeat_fresh(saved.get("persisted_at", "")):
        return
    _oss_import_restored = True  # 无论命中与否，本进程仅尝试一次
    saved["running"] = False
    if was_running:
        # 心跳过期 + KV running=True → 导入进程已死亡，判定被中断
        saved["interrupted"] = True
        saved["paused"] = False
        saved["cancelled"] = False
        saved.setdefault("logs", []).append("上次导入被中断，已恢复进度（已完成文件已保留，可重新导入继续）")
        if len(saved["logs"]) > 200:
            del saved["logs"][:-200]
    _oss_import_state = saved
    if was_running:
        _oss_import_persist()  # 仅真正中断时回写，清除 KV 中的 running=True
        logger.info(
            "[oss-import] 检测到上次导入被中断，恢复进度："
            f"成功 {saved.get('done')}，跳过 {saved.get('skipped')}，失败 {saved.get('failed')}"
        )


def _oss_import_log(msg: str) -> None:
    _oss_import_state["logs"].append(msg)
    if len(_oss_import_state["logs"]) > 200:  # 日志上限，防无限增长
        del _oss_import_state["logs"][:-200]
    logger.info(f"[oss-import] {msg}")


def _oss_import_wait_if_paused() -> bool:
    """构建循环在文件边界的暂停/终止检查点。

    暂停时阻塞等待（期间定期持久化进度，进程中断仍可恢复）；
    被终止时返回 False，调用方应结束循环。
    """
    while _oss_import_state.get("paused") and not _oss_import_state.get("cancelled"):
        _oss_import_state["current"] = "（已暂停，等待继续或终止）"
        _oss_import_persist()
        time.sleep(0.5)
    if _oss_import_state.get("cancelled"):
        _oss_import_state["paused"] = False
        return False
    return True


# 本地文件上传的 OSS 存储目录前缀（bucket 为上传专用可写桶 OSS_UPLOAD_BUCKET，
# 与 OSS 批量导入源 bucket 隔离；见 _get_oss_bucket(upload=True)）
_UPLOAD_OSS_PREFIX = "hrrag-upload/"


def _get_oss_bucket(upload: bool = False):
    """建立 OSS 连接（oss2 可选依赖，未安装/未配置时抛 503）

    OSS 配置每次调用动态读取 Nacos（oss.access_key / oss.access_secret /
    oss.endpoint / oss.bucket，键名 snake/kebab 均可）——控制台改配置后
    长轮询热更新即时生效，无需重启 Pod；未配置 Nacos 时自动回退环境变量
    OSS_ACCESS_KEY / OSS_ACCESS_SECRET / OSS_ENDPOINT / OSS_BUCKET。

    upload=True：使用「本地文件上传持久化」专用 bucket——Nacos
    oss.upload.bucket / oss.upload.endpoint（环境变量 OSS_UPLOAD_BUCKET /
    OSS_UPLOAD_ENDPOINT），未配置时回落主 OSS 配置；AK 沿用主配置
    （同一账号可访问多个 bucket）。
    """
    try:
        import oss2
    except ImportError:
        raise HTTPException(status_code=503, detail="服务端未安装 oss2 依赖（pip install oss2>=2.18.0）")
    try:
        # 并发导入/签名刷新时默认 10 连接池频繁 pool full 丢弃连接，扩容
        if getattr(oss2.defaults, "connection_pool_size", 0) < 64:
            oss2.defaults.connection_pool_size = 64
    except Exception:
        pass
    import os as _os
    from nacos_config import get_config as _nget
    access_key = _nget("oss.access_key", _os.environ.get("OSS_ACCESS_KEY", ""))
    access_secret = _nget("oss.access_secret", _os.environ.get("OSS_ACCESS_SECRET", ""))
    if upload:
        endpoint = _nget(
            "oss.upload.endpoint",
            _os.environ.get("OSS_UPLOAD_ENDPOINT",
                            _nget("oss.endpoint", _os.environ.get("OSS_ENDPOINT", "https://oss-cn-hangzhou.aliyuncs.com"))),
        )
        bucket_name = _nget(
            "oss.upload.bucket",
            _os.environ.get("OSS_UPLOAD_BUCKET",
                            _nget("oss.bucket", _os.environ.get("OSS_BUCKET", ""))),
        )
    else:
        endpoint = _nget("oss.endpoint", _os.environ.get("OSS_ENDPOINT", "https://oss-cn-hangzhou.aliyuncs.com"))
        bucket_name = _nget("oss.bucket", _os.environ.get("OSS_BUCKET", ""))
    if not access_key or not access_secret or not bucket_name:
        raise HTTPException(
            status_code=503,
            detail="OSS 未配置：请在 Nacos（oss.access_key/oss.access_secret/oss.bucket）或环境变量 OSS_ACCESS_KEY/OSS_ACCESS_SECRET/OSS_BUCKET 注入",
        )
    try:
        auth = oss2.Auth(access_key, access_secret)
        return oss2.Bucket(auth, endpoint, bucket_name, connect_timeout=30)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"OSS 连接失败：{e}")


def _upload_oss_bucket_configured() -> bool:
    """是否显式配置了「上传专用可写 OSS bucket」（Nacos oss.upload.bucket / 环境变量
    OSS_UPLOAD_BUCKET）。未配置时 _get_oss_bucket(upload=True) 会回落到只读主源桶
    ——put_object 必然 403 AccessDenied（bucket acl）或被网关重置连接
    （status:-2），产生大量无意义告警。故未显式配置专用可写桶时跳过 OSS 写入，
    本地上传字节改由应用库 KV（_file_blob_save，可写）持久化。
    """
    import os as _os
    try:
        from nacos_config import get_config as _nget
        b = _nget("oss.upload.bucket", _os.environ.get("OSS_UPLOAD_BUCKET", ""))
    except Exception:
        b = _os.environ.get("OSS_UPLOAD_BUCKET", "")
    return bool((b or "").strip())


def _upload_bytes_to_oss(fname: str, content: bytes, kb_scope: str) -> tuple[str, str]:
    """把本地上传文件字节额外镜像到「上传专用可写 OSS bucket」，返回 (oss_key, oss_url)。

    对象键：hrrag-upload/{kb_scope}/{fname}——按知识库作用域命名空间隔离，
    同名文件重复上传覆盖同 key（registry 条目 oss_url 随刷新）。签名 URL 有效期
    取 OSS_SIGNED_URL_EXPIRES（默认 1 年），下载端 _fresh_oss_url 会按前缀重签。

    架构约定：本地上传的主持久化通道是应用库 KV（_file_blob_save），OSS 仅在
    显式配置了专用可写上传桶时作为额外镜像；未配置专用桶时直接跳过（不向只读
    主桶写入，避免 403/连接重置）。尽力而为：任何失败返回 ("", "")，上传仍以
    本地副本 + KV 镜像 + registry 登记成功，不因 OSS 故障整体 500。
    """
    if not fname or not content:
        return "", ""
    if not _upload_oss_bucket_configured():
        # 无专用可写上传桶：回落只读主桶写入必然失败，直接跳过（持久化走 KV blob）
        return "", ""
    scope = (kb_scope or "").strip().strip("/") or "default"
    oss_key = f"{_UPLOAD_OSS_PREFIX}{scope}/{fname}"
    import time as _time
    last_err = None
    # 瞬时网络错误（连接重置/中止，oss2 表现为 status:-2 的 RequestError）重试；
    # 403 等权限类错误不重试（重试无意义，且会放大告警）。
    for attempt in range(3):
        try:
            bucket = _get_oss_bucket(upload=True)
            bucket.put_object(oss_key, content)
            oss_url = bucket.sign_url("GET", oss_key, _OSS_URL_EXPIRES(), slash_safe=True) or ""
            logger.info(f"[upload-oss] 已持久化到上传 bucket: {oss_key}（{len(content)} bytes）")
            return oss_key, oss_url
        except HTTPException as e:
            logger.warning(f"[upload-oss] OSS 未配置/不可用，跳过云端持久化（本地副本+KV 仍可用）: {fname} {e.detail}")
            return "", ""
        except Exception as e:
            last_err = e
            _es = str(e)
            # 权限类错误（403/AccessDenied）不可重试
            if "AccessDenied" in _es or "'status': 403" in _es or "status_code=403" in _es:
                logger.warning(f"[upload-oss] 上传桶拒绝写入（403/AccessDenied，请检查 OSS_UPLOAD_BUCKET 是否可写）: {fname} {e}")
                return "", ""
            if attempt < 2:
                _time.sleep(0.5 * (attempt + 1))
                continue
    logger.warning(f"[upload-oss] 上传 OSS 失败（已重试，本地副本+KV 仍可用）: {fname} {last_err}")
    return "", ""



class OssListRequest(BaseModel):
    """OSS 文件列表拉取请求"""
    limit: int = Field(default=10, ge=1, le=1000, description="拉取新文件数量上限（1-1000，仅统计新文件，已存在文件不占额度）")
    prefix: str = Field(default="", description="OSS key 前缀过滤（可选，如 PROD/STANDARD_FILE/）")
    kb_id: str = Field(default="", description="目标知识库 ID：exists/existing_code 按该库 registry 判断（空 → 当前活跃库）。不同库的文件存在记录相互隔离。")


def _oss_basename(fname: str) -> str:
    """取 OSS 对象文件名（basename）。

    OSS key 以 / 分隔路径，这里去掉路径部分取最后一段；不使用
    Path().name，避免 Windows 下把文件名中合法的 '/' 误当作路径分隔符截断。
    """
    return (fname or "").replace("\\", "/").rsplit("/", 1)[-1].strip()


def _norm_std_code(code: str) -> str:
    """归一化标准号用于比对：去首尾空白、合并内部连续空白、统一大写。

    兼容 GB/T 10002.1-2023 / gb/t 10002.1-2023 等写法差异。
    """
    return re.sub(r"\s+", " ", (code or "").strip()).upper()


def _looks_like_standard_code(code: str) -> bool:
    """校验推断结果是否像真实标准号（伪标准号过滤）。

    infer_standard_code 的「通用标准号」分支对任意字母+数字开头的文件名都
    会产出候选，品牌手册文件名会被误当标准号。实测案例：
    1793007769346_NSK-_-_-CH1103f_2026.3.pdf → "NSK- - -CH1103f 2026.3"，
    下划线转空格后残留「- - -」分隔符噪声段。这类伪标准号若被注册，会与
    UPLOAD/ 前缀命名体系冲突、且无法与历史条目匹配（反复新导入产生重复
    条目）。真实标准号（GB/T 10002.1-2023、ASME B18.21.1-1999、DIN 929-2000）
    的「-」只出现在编号-年份处，不会出现「- -」「- - -」这类连续分隔噪声。
    """
    if not code:
        return False
    # 连续分隔符噪声（- 与空白交错出现 ≥2 个分隔符）→ 非标准号
    if re.search(r"-\s+-|[+_/]\s*[+_/]|-\s*-", code):
        return False
    return True


def _infer_oss_standard_code(fname: str) -> str:
    """从 OSS 文件名推断规范标准号，供 OSS 导入使用。

    例如：GB_T_10002.1-2023.pdf -> GB/T 10002.1-2023、
    GB_T_47021-2026.pdf -> GB/T 47021-2026。

    仅当能稳定推断出标准号时返回规范写法；非标准类文件（推断失败/回退
    原样返回文件名）返回空串，由调用方回退到 UPLOAD/ 前缀命名。
    """
    by_name = _oss_basename(fname)
    if not by_name:
        return ""
    try:
        from kb_framework.registry import infer_standard_code
        inferred = infer_standard_code(by_name).strip()
    except Exception:
        return ""
    stem = by_name[:-len(Path(by_name).suffix)] if Path(by_name).suffix else by_name
    if not inferred or inferred.lower().endswith(".pdf"):
        return ""
    if inferred == by_name or inferred == stem:
        return ""  # infer_standard_code 兜底原样返回了文件名，非标准类
    if not re.search(r"\d", inferred):
        return ""
    if not _looks_like_standard_code(inferred):
        # 伪标准号（品牌手册文件名被通用分支误收，如 "NSK- - -CH1103f 2026.3"）
        # → 返回空串，回退 UPLOAD/ 前缀命名，与其他品牌手册保持一致
        return ""
    return inferred


def _match_registry_by_oss_name(registry: list[dict], fname: str) -> dict | None:
    """按 OSS 文件名在注册表中匹配已存在条目。

    优先按文件名（basename）精确匹配；失败时回退到按“标准号”匹配：用
    kb_framework.registry.infer_standard_code 从 OSS 文件名推断标准号
    （兼容 GB_T_ / GBT / GB-T / 带标题等写法），与注册表条目 standard_code
    比对。避免同一标准因文件名写法差异（下划线 vs 斜杠/空格、是否带标题）
    被误判为新文件，导致重复构建 / 重复条目。

    多个命中时优先返回规范条目（非 UPLOAD/ 前缀）：例如历史 OSS 导入已
    产生 UPLOAD/ 重复条目、目录扫描有规范条目时，指向规范条目使重建
    收敛到权威标准号，而非继续维护重复条目。
    """
    by_name = _oss_basename(fname)
    if not by_name:
        return None

    def _is_upload(e: dict) -> bool:
        return str(e.get("standard_code", "")).startswith("UPLOAD/")

    exact = [e for e in registry if Path(e.get("file_path", "")).name == by_name]
    exact_canon = [e for e in exact if not _is_upload(e)]
    if exact_canon:
        return exact_canon[0]

    # 归一化文件名匹配：剥离 OSS 时间戳前缀（≥10 位数字+分隔符）后比对。
    # 同一文档在 OSS 重新上传会换时间戳前缀（1793007769346_NSK-….pdf vs
    # 旧注册的 NSK-….pdf），精确 basename 匹配失败会被误判为新文件、反复
    # 注册重复条目。归一化后按去前缀文件名收敛到既有条目。
    def _strip_ts(n: str) -> str:
        return re.sub(r"^\d{10,}[\s_\-]+", "", n or "")

    base_no_ts = _strip_ts(by_name)
    if base_no_ts and base_no_ts != by_name:
        ts_hits = [e for e in registry if _strip_ts(Path(e.get("file_path", "")).name) == base_no_ts]
        ts_canon = [e for e in ts_hits if not _is_upload(e)]
        if ts_canon:
            return ts_canon[0]
        if ts_hits:
            return ts_hits[0]

    inferred = _infer_oss_standard_code(by_name)
    if inferred:
        hits = [e for e in registry if _norm_std_code(e.get("standard_code", "")) == _norm_std_code(inferred)]
        hits_canon = [e for e in hits if not _is_upload(e)]
        if hits_canon:
            return hits_canon[0]

    if exact:
        return exact[0]
    if inferred:
        hits = [e for e in registry if _norm_std_code(e.get("standard_code", "")) == _norm_std_code(inferred)]
        if hits:
            return hits[0]
    return None


def _split_oss_prefixes(raw: str) -> list[str]:
    """把用户输入的前缀字符串拆分为多个路径（换行/逗号/分号分隔），去空去重。

    单个路径（无分隔符）时返回单元素列表；空输入返回空列表。
    不按空格拆分，避免误伤含空格的路径（目录前缀通常无空格）。
    """
    if not raw:
        return []
    parts = re.split(r"[\n\r,;\uff0c\uff1b]+", raw)
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        p = p.strip()
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _is_leaf_doc_dir(prefix: str) -> bool:
    """判断 prefix 是否为叶子文档目录（末段为纯数字 docId，如 PROD/STANDARD_FILE/32271/）。

    OSS 结构为 PROD/STANDARD_FILE/{数字docId}/{文件}.pdf：
      - 叶子目录（末段数字）下直接存放 PDF，应直接列举，无需再追加数字子目录；
      - 基目录（如 PROD/STANDARD_FILE/，末段非数字）才需按数字子目录递增枚举。
    """
    segs = [s for s in (prefix or "").strip().strip("/").split("/") if s]
    return bool(segs) and segs[-1].isdigit()


def _oss_mark_encrypted(items: list[dict], bucket) -> None:
    """并发 range GET 每个对象前 8 字节，就地标记 item["encrypted"]（文件头非 %PDF-）。

    企业 DLP 透明加密的源文件扩展名为 .pdf 但内容非 PDF（头部为固定密文魔数），
    fitz 无法打开、构建必然失败。服务端无 DLP 客户端，range GET 读到即真实密文，
    据此在拉取清单阶段就识别并标记，前端可分组展示、导入时自动跳过。
    range GET 异常/空返回时保守置 False（不误跳合法文件）。
    """
    if not items:
        return
    for it in items:
        it.setdefault("encrypted", False)

    def _check(it: dict) -> None:
        key = (it.get("file_key") or "").strip()
        if not key or not key.lower().endswith(".pdf"):
            return
        try:
            head = bucket.get_object(key, byte_range=(0, 7)).read(8)
        except Exception:
            return  # 保守：探测失败不标记为加密，避免误跳合法文件
        if head and head[:5] != b"%PDF-":
            it["encrypted"] = True

    from concurrent.futures import ThreadPoolExecutor
    try:
        with ThreadPoolExecutor(
            max_workers=max(4, min(32, len(items))),
            thread_name_prefix="oss-enc",
        ) as ex:
            list(ex.map(_check, items))
    except Exception as e:
        logger.warning(f"[oss-list] 加密检测并发执行失败（忽略，按未加密处理）: {e}")


# ── OSS 暂存乱码文件名 → 上游真实文件名解析（可选，需配置 DECRYPT_API_BASE）──
# 上游业务系统写入 OSS 时可能把文件名中文替换为下划线并加毫秒时间戳前缀
# （如 1794381933313__F3_.pdf），真实文件名仅存于上游业务库 fileName 字段；
# OSS 对象本身无 Content-Disposition / x-oss-meta 元数据。
# 此处按 key 中的数字 docId 反查上游详情接口拿真实文件名，供清单展示与
# 导入注册可读命名；任何失败 fail-open 沿用 key 文件名，不阻断主流程。
_upstream_fname_cache: dict[str, tuple[float, str]] = {}
_upstream_fname_lock = threading.Lock()
_UPSTREAM_FNAME_TTL = 3600       # 成功结果缓存 1 小时
_UPSTREAM_FNAME_NEG_TTL = 300    # 失败结果缓存 5 分钟（避免每次拉清单都打接口）


def _upstream_real_filename(file_key: str) -> str:
    """按 OSS key 反查上游真实文件名（BRAND_MANUAL/STANDARD_FILE 数字目录 = 上游 docId）。

    GET {decrypt_api_base}/api/brand-manual/detail/{id} 或 /api/standard-file/detail/{id}，
    取 data.fileName；鉴权复用 _decrypt_auth_headers（可选 DECRYPT_API_TOKEN，与解密
    接口同链路）。解析不到返回空串（调用方回退 key 文件名），绝不抛异常。
    """
    m = re.search(r"(?:^|/)(BRAND_MANUAL|STANDARD_FILE)/(\d+)/", file_key or "")
    if not m:
        return ""
    kind, doc_id = m.group(1), m.group(2)
    ck = f"{kind}/{doc_id}"
    now = time.time()
    with _upstream_fname_lock:
        hit = _upstream_fname_cache.get(ck)
        if hit and hit[0] > now:
            return hit[1]
    fname = ""
    try:
        import requests
        from config import get_decrypt_api_base
        path = "/api/brand-manual/detail/" if kind == "BRAND_MANUAL" else "/api/standard-file/detail/"
        resp = requests.get(
            get_decrypt_api_base() + path + doc_id,
            headers=_decrypt_auth_headers(), timeout=(5, 15),
        )
        if resp.status_code == 200:
            data = (resp.json() or {}).get("data") or {}
            fname = str(data.get("fileName") or "").strip()
            # 路径分隔符防御：文件名不得携带目录成分
            fname = fname.replace("/", "_").replace("\\", "_")
            if fname and not fname.lower().endswith(".pdf"):
                fname += ".pdf"
        else:
            logger.debug(f"[oss-name] 上游详情接口 {resp.status_code}（沿用 key 文件名）: {ck}")
    except Exception as e:
        logger.debug(f"[oss-name] 真实文件名解析失败（沿用 key 文件名）: {ck}: {e}")
    with _upstream_fname_lock:
        _upstream_fname_cache[ck] = (
            now + (_UPSTREAM_FNAME_TTL if fname else _UPSTREAM_FNAME_NEG_TTL), fname)
    return fname


def _oss_resolve_display_names(items: list[dict], bucket, registry: list[dict] | None = None) -> int:
    """并发把清单中「时间戳前缀+下划线乱码」的暂存文件名替换为上游真实文件名。

    仅对 basename 匹配 ^\\d{10,}[\\s_\\-]+ 的条目触发（上游 OSS 暂存命名特征），
    正常可读文件名零开销。替换后同步重签下载 URL（disposition 用真实名）、
    按真实名重判 exists（registry 给定时），原 key 文件名保留在 oss_filename。
    返回成功替换的条目数。
    """
    targets = [
        it for it in items
        if re.match(r"^\d{10,}[\s_\-]+", it.get("filename") or "")
        and re.search(r"(?:BRAND_MANUAL|STANDARD_FILE)/\d+/", it.get("file_key") or "")
    ]
    if not targets:
        return 0

    def _resolve(it: dict) -> bool:
        real = _upstream_real_filename(it.get("file_key") or "")
        if not real or real == it.get("filename"):
            return False
        it["oss_filename"] = it["filename"]
        it["filename"] = real
        try:
            disposition = f"attachment;filename={quote(real)}"
            it["signed_url"] = bucket.sign_url(
                "GET", it["file_key"], _OSS_URL_EXPIRES(),
                params={"response-content-disposition": disposition},
                slash_safe=True,
            )
        except Exception:
            pass  # 重签失败保留旧链接（仍可下载，仅下载文件名为 key 名）
        if registry is not None:
            existing = _match_registry_by_oss_name(registry, real)
            it["exists"] = bool(existing)
            it["existing_code"] = existing.get("standard_code", "") if existing else ""
        return True

    from concurrent.futures import ThreadPoolExecutor
    resolved = 0
    try:
        with ThreadPoolExecutor(
            max_workers=max(2, min(16, len(targets))),
            thread_name_prefix="oss-name",
        ) as ex:
            resolved = sum(1 for ok in ex.map(_resolve, targets) if ok)
    except Exception as e:
        logger.warning(f"[oss-name] 真实文件名并发解析失败（忽略，按 key 文件名）: {e}")
    if resolved:
        logger.info(f"[oss-name] 已把 {resolved}/{len(targets)} 个暂存文件名替换为上游真实文件名")
    return resolved


@router.post("/oss/list", summary="拉取 OSS 文件列表（生成签名直链，云端保存 JSON 清单）")
def oss_list_files(body: OssListRequest, current_user=Depends(get_current_user)):
    """遍历 OSS bucket 拉取 PDF 文件并生成带签名的可直接访问链接。

    - 跳过模拟目录（key 以 / 结尾）与非 PDF 文件（构建仅支持 PDF）
    - 与当前 registry 按文件名比对，标记 exists / existing_code（供前端提示
      已存在文件选择「重新构建 or 跳过」，避免重复构建）
    - 拉取清单以 JSON 格式保存到应用库 KV（云端，多端可见），替代原 CSV 本地保存
    """
    bucket = _get_oss_bucket()  # 先验证 oss2 可用与配置（未安装/未配置时抛 503）
    import oss2  # 此时模块已缓存，必然成功

    # exists 判断按【目标库】隔离：kb_id 空 → 当前活跃库（与导入端 _do_oss_import 同口径）。
    # 修复：原用 _load_registry()（仅活跃库）判断，导致目标库已存在的文件被误判为
    # “新文件”，且不同知识库之间的“文件是否已存在”记录相互串扰（无法隔离）。
    from app import kb_registry as _kbr
    _list_kb_id = (body.kb_id or "").strip() or (_kbr.get_active_id() or "").strip()
    registry = _load_registry_scoped(_list_kb_id)

    # 支持一次输入多个路径（换行/逗号/分号分隔）；单个路径亦兼容。
    # 未填前缀时退回基目录 PROD/STANDARD_FILE/ 的数字递增枚举。
    prefixes = _split_oss_prefixes(body.prefix)

    items: list[dict] = []
    seen_keys: set[str] = set()
    new_count = 0  # 已存在文件不占拉取额度：limit 仅统计“新文件”

    def _append_obj(obj) -> None:
        """将单个 OSS 对象生成签名直链并加入清单（去重）。"""
        nonlocal new_count
        if obj.key in seen_keys:
            return
        seen_keys.add(obj.key)
        fname = obj.key.rsplit("/", 1)[-1]
        # 构造 response-content-disposition 参数，强制下载并指定文件名
        disposition = f"attachment;filename={quote(fname)}"
        signed_url = bucket.sign_url(
            "GET", obj.key, _OSS_URL_EXPIRES(),
            params={"response-content-disposition": disposition},
            slash_safe=True,
        )
        existing = _match_registry_by_oss_name(registry, fname)
        items.append({
            "file_key": obj.key,
            "filename": fname,
            "size": obj.size,
            "signed_url": signed_url,
            "exists": bool(existing),
            "existing_code": existing.get("standard_code", "") if existing else "",
        })
        if not existing:
            new_count += 1

    try:
        for raw_pfx in prefixes:
            if new_count >= body.limit:
                break
            base_prefix = (raw_pfx or "").rstrip("/") + "/"

            if _is_leaf_doc_dir(base_prefix):
                # 叶子文档目录（末段为数字 docId，如 PROD/STANDARD_FILE/32271/）：
                # PDF 直接存放其下，直接列举，不再追加数字子目录。
                for obj in oss2.ObjectIterator(bucket, prefix=base_prefix, max_keys=1000):
                    if obj.key.endswith("/") or not obj.key.lower().endswith(".pdf"):
                        continue
                    fname = obj.key.rsplit("/", 1)[-1]
                    if not fname or fname.startswith("."):
                        continue
                    _append_obj(obj)
                    if new_count >= body.limit:
                        break
                continue

            # 基目录（如 PROD/STANDARD_FILE/）：按数字目录从小编号递增试探（1→2→3…），
            # 避免全量遍历 8 万对象；断点续拉：上次拉到的目录号存 KV，下次从该处继续。
            resume_key = f"oss_import_last_dir::{base_prefix}"
            try:
                start_dir = int(_kv_load(resume_key) or 1)
            except Exception:
                start_dir = 1
            d = start_dir
            empty_streak = 0       # 连续空目录计数，超过阈值认为已到末尾
            MAX_EMPTY = 50         # 连续 50 个空目录即停止（目录号间允许跳号）
            while new_count < body.limit and empty_streak < MAX_EMPTY:
                dir_prefix = f"{base_prefix}{d}/"
                dir_hits: list = []
                for obj in oss2.ObjectIterator(bucket, prefix=dir_prefix, max_keys=100):
                    if obj.key.endswith("/") or not obj.key.lower().endswith(".pdf"):
                        continue
                    fname = obj.key.rsplit("/", 1)[-1]
                    if fname and not fname.startswith("."):
                        dir_hits.append(obj)
                if not dir_hits:
                    empty_streak += 1
                    d += 1
                    continue
                empty_streak = 0
                for obj in dir_hits:
                    _append_obj(obj)
                    if new_count >= body.limit:
                        break
                d += 1
            # 记录断点：下次从当前目录继续（已存在文件下次自动跳过）
            _kv_save(resume_key, max(1, d - 1))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"OSS 遍历失败：{e}")

    # 暂存乱码文件名（时间戳前缀+下划线）→ 上游真实文件名（可读性修复）；
    # 替换后 exists 按真实名重判，new_count 同步重算
    _oss_resolve_display_names(items, bucket, registry)
    new_count = sum(1 for i in items if not i.get("exists"))

    # 拉取完成后并发检测加密文件（头部非 %PDF-），标记 item["encrypted"]
    _oss_mark_encrypted(items, bucket)
    manifest = {
        "fetched_at": _beijing_now_str(),
        "limit": body.limit,
        "prefix": body.prefix,
        "prefix_count": len(prefixes),
        "count": len(items),
        "new_count": new_count,
        "encrypted_count": sum(1 for i in items if i.get("encrypted")),
        "items": items,
    }
    # 云端保存拉取清单（应用库 KV 镜像，JSON 格式，多端可见）
    _kv_save(get_kv_key_oss_manifest(), manifest)
    return manifest


def _OSS_URL_EXPIRES() -> int:
    from config import OSS_SIGNED_URL_EXPIRES
    return OSS_SIGNED_URL_EXPIRES


def _column_letter_to_index(col: str) -> int:
    """Excel 列字母 → 1-based 列索引（A→1、G→7、AA→27）。

    非法/空输入回退到 G 列（7），与需求默认一致。
    """
    s = (col or "").strip().upper()
    if not s or not s.isalpha():
        return 7
    idx = 0
    for ch in s:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx or 7


def _extract_oss_dir_prefix(raw: str) -> str:
    """从 OSS 路径/签名 URL 中提取目录前缀（含结尾 '/'）。

    支持以下输入，统一返回如 PROD/STANDARD_FILE/52551/ 的目录前缀：
    - 完整 key：PROD/STANDARD_FILE/52551/TB_T 3475.5-2019.pdf
    - 签名 URL：https://your-bucket.oss-cn-hangzhou.aliyuncs.com/PROD%2FSTANDARD_FILE%2F52551%2Fxxx.pdf?OSS...
    - 已是目录：PROD/STANDARD_FILE/52551（自动补结尾 '/'）
    无法解析（空串/无路径）时返回空串，由调用方跳过。
    """
    s = (raw or "").strip()
    if not s:
        return ""
    # 去掉协议 + 域名（签名 URL 场景）
    if "://" in s:
        s = s.split("://", 1)[1]
        s = s.split("/", 1)[1] if "/" in s else ""
    # 去掉查询串 / 锚点，并 URL 解码（%2F→/、%20→空格）
    s = s.split("?", 1)[0].split("#", 1)[0]
    s = unquote(s).replace("\\", "/").strip()
    if not s:
        return ""
    # 必须含路径分隔符，否则视为表头/非法值（如 'filekey'）跳过
    if "/" not in s:
        return ""
    # 末段带扩展名（如 .pdf）视为文件，取其目录；否则整体视为目录
    last = s.rsplit("/", 1)[-1]
    if "." in last:
        s = s.rsplit("/", 1)[0]
    s = s.strip().rstrip("/")
    return (s + "/") if s else ""


def _extract_oss_object_key(raw: str) -> str:
    """从 OSS 路径/签名 URL 中提取完整对象 key（含文件名，不以 '/' 结尾）。

    仅当末段带扩展名（视为文件）时返回 key，否则（空串/目录/表头）返回空串。
    与 _extract_oss_dir_prefix 同源解析，用于「一行一文件」精确定位：xlsx 的
    filekey 列本身即完整对象路径，可直接命中，无需遍历目录下全部 PDF。
    """
    s = (raw or "").strip()
    if not s:
        return ""
    if "://" in s:
        s = s.split("://", 1)[1]
        s = s.split("/", 1)[1] if "/" in s else ""
    s = s.split("?", 1)[0].split("#", 1)[0]
    s = unquote(s).replace("\\", "/").strip().lstrip("/")
    if not s or "/" not in s:
        return ""
    last = s.rsplit("/", 1)[-1]
    if "." not in last:
        return ""  # 末段无扩展名 → 目录而非文件
    return s


@router.post("/oss/list-from-xlsx", summary="上传 xlsx/csv 提取 OSS 路径并拉取文件清单（并发探测）")
async def oss_list_files_from_xlsx(
    file: UploadFile = File(...),
    column: str = Form("G", description="存放 OSS 路径的列字母（默认 G 列）"),
    kb_id: str = Form("", description="目标知识库 ID：exists 按该库 registry 判断（空 → 当前活跃库），不同库文件记录相互隔离"),
    current_user=Depends(get_current_user),
):
    """上传 xlsx/csv，提取指定列（默认 G 列）中的 OSS 路径，按「一行一文件」精确拉取。

    - G 列形如 PROD/STANDARD_FILE/52551/TB_T 3475.5-2019.pdf（或对应签名 URL），
      本身即完整对象 key；每行对应一个标准文档，清单条目数应与表格数据行数对齐；
    - 优先用该行 filekey 精确命中 OSS 对象（单次 head_object，404 即不存在），
      filekey 失效时才回退到目录前缀 PROD/STANDARD_FILE/52551/ 遍历，按 basename 模糊
      匹配期望文件名，仍无则取该目录下首个 PDF——每行最多产出 1 条，避免同目录多 PDF 全部计入；
    - 性能：大清单（数千行）的耗时大头是逐行 OSS 网络探测，已改为 32 路并发；
      CSV 解析用标准库流式读取（毫秒级），比 openpyxl 解压+XML 解析快得多，大清单推荐 CSV；
    - 目录前缀去重后处理，返回与 /oss/list 相同结构的清单，前端可直接复用选择 + 导入流程。
    """
    bucket = _get_oss_bucket()  # 先验证 oss2 可用与配置（未安装/未配置时抛 503）
    import oss2

    import io
    fname = _fix_cjk_encoding((file.filename or "upload.xlsx").strip())
    lower_fname = fname.lower()
    if not lower_fname.endswith((".xlsx", ".xlsm", ".csv")):
        raise HTTPException(status_code=400, detail="仅支持 .xlsx / .csv 文件")
    content = await file.read()

    col_idx = _column_letter_to_index(column)

    # ── 表格解析：提取指定列的原始字符串（CSV 分支无需 openpyxl 依赖）──
    raw_values: list[str] = []
    if lower_fname.endswith(".csv"):
        # CSV：标准库流式解析，无解压/XML 开销；兼容 Excel 导出的 BOM 与 GBK 编码
        text: str | None = None
        for enc in ("utf-8-sig", "gb18030"):
            try:
                text = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise HTTPException(
                status_code=400,
                detail="CSV 解码失败（已尝试 UTF-8 / GB18030），请另存为 UTF-8 CSV 后重试",
            )
        import csv as _csv
        try:
            for row in _csv.reader(io.StringIO(text, newline="")):
                if len(row) >= col_idx:
                    v = (row[col_idx - 1] or "").strip()
                    if v:
                        raw_values.append(v)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"CSV 解析失败：{e}")
    else:
        try:
            import openpyxl
        except ImportError:
            raise HTTPException(
                status_code=503,
                detail="服务端未安装 openpyxl 依赖（pip install openpyxl>=3.1.0）",
            )
        try:
            wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"xlsx 解析失败：{e}")
        try:
            ws = wb.active
            for row in ws.iter_rows(min_col=col_idx, max_col=col_idx, values_only=True):
                cell = row[0] if row else None
                if cell is not None:
                    raw_values.append(str(cell))
        finally:
            wb.close()

    # 逐行提取 (精确对象 key, 目录前缀)，按目录前缀去重（同一标准只处理一次）
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in raw_values:
        pfx = _extract_oss_dir_prefix(raw)
        if not pfx or pfx in seen:
            continue
        seen.add(pfx)
        entries.append((_extract_oss_object_key(raw), pfx))

    if not entries:
        raise HTTPException(
            status_code=400,
            detail=f"未从第 {(column or 'G').upper()} 列提取到任何 OSS 目录前缀",
        )

    prefixes = [pfx for _, pfx in entries]
    # exists 判断按【目标库】隔离（与 /oss/list、导入端同口径），修复跨库误判为新文件。
    from app import kb_registry as _kbr
    _list_kb_id = (kb_id or "").strip() or (_kbr.get_active_id() or "").strip()
    registry = _load_registry_scoped(_list_kb_id)
    items: list[dict] = []
    new_count = 0
    missing_count = 0

    def _norm_name(s: str) -> str:
        """归一化文件名用于模糊匹配：去空格/下划线/连字符、转小写、去 .pdf 扩展名。"""
        n = re.sub(r"[\s_\-]+", "", (s or "")).lower()
        return n[:-4] if n.endswith(".pdf") else n

    def _append_key(obj_key: str, size: int, pfx: str) -> None:
        nonlocal new_count
        fname_o = obj_key.rsplit("/", 1)[-1]
        disposition = f"attachment;filename={quote(fname_o)}"
        signed_url = bucket.sign_url(
            "GET", obj_key, _OSS_URL_EXPIRES(),
            params={"response-content-disposition": disposition},
            slash_safe=True,
        )
        existing = _match_registry_by_oss_name(registry, fname_o)
        items.append({
            "file_key": obj_key,
            "filename": fname_o,
            "size": size,
            "signed_url": signed_url,
            "exists": bool(existing),
            "existing_code": existing.get("standard_code", "") if existing else "",
            "dir_prefix": pfx,
        })
        if not existing:
            new_count += 1

    # ── 并发解析 OSS 对象（提速核心）──
    # 旧版逐行串行 object_exists + head_object = 每行 2 次网络往返，几千行清单
    # 耗时以分钟计；现在每行合并为单次 head_object（404 即不存在），并用
    # 线程池 32 路并发（oss2.Bucket 线程安全，与 OSS 导入并发下载同源用法）。
    from concurrent.futures import ThreadPoolExecutor

    def _resolve_entry(exact_key: str, pfx: str) -> tuple[str, int]:
        """解析单行 → (chosen_key, size)；未命中返回 (\"\", 0)。内部吞异常，保证并发安全。"""
        # 1) 表格给出的精确对象 key：单次 head_object 判存在 + 取大小（替代原 2 次请求）
        if exact_key:
            try:
                meta = bucket.head_object(exact_key)
                return exact_key, int(getattr(meta, "content_length", 0) or 0)
            except Exception:
                pass
        # 2) 回退：遍历目录前缀，按 basename 模糊匹配期望文件名，否则取首个 PDF
        try:
            pdfs: list[tuple[str, int]] = []
            for obj in oss2.ObjectIterator(bucket, prefix=pfx, max_keys=1000):
                if obj.key.endswith("/") or not obj.key.lower().endswith(".pdf"):
                    continue
                fn = obj.key.rsplit("/", 1)[-1]
                if not fn or fn.startswith("."):
                    continue
                pdfs.append((obj.key, int(obj.size or 0)))
        except Exception:
            return "", 0
        if not pdfs:
            return "", 0
        want = _norm_name(exact_key.rsplit("/", 1)[-1]) if exact_key else ""
        pick: tuple[str, int] | None = None
        if want:
            for k, sz in pdfs:
                if _norm_name(k.rsplit("/", 1)[-1]) == want:
                    pick = (k, sz)
                    break
        if pick is None:
            pick = pdfs[0]
        return pick

    try:
        with ThreadPoolExecutor(
            max_workers=max(4, min(32, len(entries))),
            thread_name_prefix="oss-list",
        ) as ex:
            resolved = list(ex.map(lambda ep: _resolve_entry(*ep), entries))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"OSS 遍历失败：{e}")

    # 串行汇总（sign_url 为本地计算；registry 匹配为纯 CPU，无并发安全问题）
    for (_exact, pfx), (chosen_key, chosen_size) in zip(entries, resolved):
        if chosen_key:
            _append_key(chosen_key, chosen_size, pfx)
        else:
            missing_count += 1

    # 暂存乱码文件名（时间戳前缀+下划线）→ 上游真实文件名（与 /oss/list 同口径）
    _oss_resolve_display_names(items, bucket, registry)
    new_count = sum(1 for i in items if not i.get("exists"))

    # 拉取完成后并发检测加密文件（头部非 %PDF-），标记 item["encrypted"]
    _oss_mark_encrypted(items, bucket)
    manifest = {
        "fetched_at": _beijing_now_str(),
        "limit": len(items),
        "prefix": ", ".join(prefixes[:5]) + ("…" if len(prefixes) > 5 else ""),
        "count": len(items),
        "new_count": new_count,
        "encrypted_count": sum(1 for i in items if i.get("encrypted")),
        "prefix_count": len(prefixes),
        "missing_count": missing_count,
        "prefixes": prefixes,
        "items": items,
    }
    _kv_save(get_kv_key_oss_manifest(), manifest)
    return manifest


@router.get("/oss/encrypted-manifest", summary="导出当前拉取清单中的加密文件为 CSV")
def oss_encrypted_manifest(current_user=Depends(get_current_user)):
    """从最近一次拉取存入 KV 的 OSS 清单中筛出 encrypted 条目，生成 CSV 下载。

    列：标准号,文件名,file_key,size,signed_url。标准号由 _infer_oss_standard_code 从
    OSS 文件名推断；signed_url 为可直接下载的签名链接（有效期内）。用户下载
    CSV 后可自行逐个访问链接拿到密文，到未加密环境解密后重新上传。
    """
    import io
    import csv as _csv
    manifest = _kv_load(get_kv_key_oss_manifest()) or {}
    items = manifest.get("items") or []
    enc_items = [i for i in items if i.get("encrypted")]

    buf = io.StringIO()
    w = _csv.writer(buf)
    w.writerow(["标准号", "文件名", "file_key", "size", "signed_url"])
    for it in enc_items:
        fname_o = it.get("filename", "") or ""
        w.writerow([
            _infer_oss_standard_code(fname_o),
            fname_o,
            it.get("file_key", "") or "",
            it.get("size", "") or "",
            it.get("signed_url", "") or "",
        ])
    # utf-8-sig BOM：Excel 直开不乱码
    csv_bytes = buf.getvalue().encode("utf-8-sig")
    disp_name = quote("加密文件清单.csv")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{disp_name}"},
    )


class OssImportItem(BaseModel):
    """待导入的 OSS 文件"""
    file_key: str
    filename: str
    signed_url: str


class OssImportRequest(BaseModel):
    """OSS 批量导入请求"""
    items: list[OssImportItem] = Field(min_length=1)
    exists_mode: str = Field(
        default="skip",
        pattern="^(skip|rebuild)$",
        description="已存在文件处理：skip=跳过（避免重复构建）/ rebuild=用 OSS 链接重新构建",
    )
    slice_method: str = Field(
        default="HrRAG",
        pattern="^(HrRAG|SimpleRAG)$",
        description="导入文件的切片方式：HrRAG=多级索引（默认）/ SimpleRAG=简单切块；构建时写入 doc_meta.slice_method",
    )
    kb_id: str = Field(
        default="",
        description="目标知识库 ID（导入并构建到该库）；空 → 当前全局活跃库。",
    )


def _do_oss_import(items: list[dict], exists_mode: str, slice_method: str = "HrRAG", kb_id: str = "") -> None:
    """后台线程：并行「下载暂存 → 注册/复用 → 同步构建 → 清理暂存」。

    跨文件并行执行（并发数 = sync_max_workers，复用标准级同步并发数配置），
    每个文件的 build_kb 子进程按并发数均分 VLM/Embedding 速率预算
    （聚合并发 ≈ 全局预算，避免 K 个并行子进程叠加超出模型 RPM）；
    OSS 源文件只在构建期间暂存（UPLOAD_DIR），每个文件处理完
    （无论成败）立即删除本地副本——源文件以 OSS 为准。

    中断恢复：每处理完一个文件就把进度持久化到 KV；若进程中途重启，
    已完成文件（page_index.json 逐文件 checkpoint）不会丢失，重新导入时
    已构建文件跳过、未完成的继续构建。
    """
    from concurrent.futures import ThreadPoolExecutor
    from app.build_config import get_build_config
    import threading

    # 兜底：前端可能拿旧清单（KV 缓存）提交，文件名仍是乱码 key 名——
    # 导入前再解析一次上游真实文件名（fail-open，解析失败不阻断导入）
    try:
        _oss_resolve_display_names(items, _get_oss_bucket(), _load_registry_scoped(kb_id))
    except Exception as _rn_e:
        logger.warning(f"[oss-import] 真实文件名解析失败（按原文件名导入）: {_rn_e}")

    # 读取并发配置：复用标准级同步并发数
    parallel_workers = get_build_config().get("sync_max_workers", 3)
    parallel_workers = max(1, min(int(parallel_workers), 16))

    # ── 文件级并行构建上限（网关安全）──
    # 单个大文档 VLM 并发 ≈32 已被网关验证可承受（161MB 文档单独构建成功），
    # 但多个大文件同时构建会把聚合并发叠到 32×K 打爆网关（SKF/NTN/INA 三文件
    # 并行=96 路即此）。故限制「同时构建的文件数」= build_parallel，并把它作为
    # parallel_slots 传给 _do_rebuild → 每子进程分到 ceiling//build_parallel 路 VLM
    # （ceiling=VLM_MAX_WORKERS_CEILING 默认1024），聚合收敛在 ≤ceiling 的安全区间
    # （build_parallel 个文件仍并行，兼顾吞吐）。
    # 注：parallel_workers（线程池）仍可较大，用于并行下载/注册，仅构建被此闸门限流。
    _MAX_PARALLEL_BUILDS = max(1, int(os.environ.get("MAX_PARALLEL_BUILDS", "6")))
    build_parallel = max(1, min(parallel_workers, _MAX_PARALLEL_BUILDS))

    # ── 内存水位感知并发闸门（应急保障核心，不改容器参数）──
    # 文件级实际并发窗口 = min(配置上限, 内存水位允许值)：
    #   临界水位（>=85%）并发收敛到 1，高水位（>=70%）并发减半；
    #   窗口满/内存高水位时新文件「延后」（等待内存回落再放行），
    #   已运行文件的构建子进程不中断（保持逐文件 checkpoint 完整性）。
    _mem_cond = threading.Condition()
    _active_builds = 0

    def _acquire_build_slot() -> None:
        nonlocal _active_builds
        while True:
            # 实际并发上限 = min(内存水位允许值, 网关安全的文件级构建上限)
            cap = min(memory_guard.allowed_workers(parallel_workers), build_parallel)
            with _mem_cond:
                if _active_builds < cap:
                    _active_builds += 1
                    return
                pressure = memory_guard.memory_pressure()
                # 窗口满或内存高水位：延后放行，等待资源（保障容器安全）
                _oss_import_state["current"] = (
                    f"并行构建中（{_active_builds} 个，内存水位 {pressure:.0%}，等待资源…）"
                )
            time.sleep(0.5)

    def _release_build_slot() -> None:
        nonlocal _active_builds
        with _mem_cond:
            _active_builds = max(0, _active_builds - 1)
        # 通知提交循环/等待中的 worker 重试

    # 线程安全的状态更新锁（保护计数器、日志追加、KV 持久化）
    _state_lock = threading.Lock()
    # 活跃文件列表（主线程写入，worker 线程读取/删除）
    _active_files_lock = threading.Lock()
    _active_files: list[str] = []

    def _update_state_on_complete(
        idx: int, total: int, fname: str,
        result: str,  # "done" | "skipped" | "failed"
        error: str | None = None,
    ) -> None:
        """线程安全地更新导入状态（worker 线程调用）"""
        with _state_lock:
            if result == "done":
                _oss_import_state["done"] += 1
            elif result == "skipped":
                _oss_import_state["skipped"] += 1
            elif result == "failed":
                _oss_import_state["failed"] += 1
            # 从活跃列表移除
            with _active_files_lock:
                if fname in _active_files:
                    _active_files.remove(fname)
                remaining = len(_active_files)
            # 更新 current 显示
            if remaining > 0:
                _oss_import_state["current"] = f"并行构建中（{remaining} 个文件）"
            else:
                _oss_import_state["current"] = ""
            if error:
                _oss_import_log(f"({idx}/{total}) 失败：{fname} — {error}")
            _oss_import_persist()

    def _process_one_file(idx: int, total: int, item: dict) -> None:
        """处理单个 OSS 文件（在 worker 线程中执行）：
        下载暂存 → 注册/复用 → 构建 → 清理暂存
        """
        fname = item["filename"]
        save_path = UPLOAD_DIR / fname
        file_t0 = time.monotonic()
        try:
            # ── worker 任务级暂停/终止检查点（关键修复）──
            # 线程池 submit() 是瞬时的（立即返回 future），提交循环里的检查点
            # 来不及拦截已入队的任务：实际下载/构建都在 worker 线程里做，提交
            # 循环会在极短时间内把全部文件塞进队列后结束，此后 shutdown(wait=True)
            # 会把队列里剩余文件逐个构建完 —— 表现为「暂停/终止后后台仍在继续构建」。
            # 因此必须在每个 worker 取出任务、真正下载/构建之前再检查一次：
            #   暂停 → 在此阻塞等待继续/终止；终止 → 返回 False，跳过该文件不构建。
            # 已开始构建的单个文件不中断（保持逐文件 checkpoint 完整性）。
            if not _oss_import_wait_if_paused():
                _oss_import_log(f"({idx}/{total}) 已终止，跳过未构建：{fname}")
                _update_state_on_complete(idx, total, fname, "skipped")
                return

            # 权威判断是否已存在（以当前 registry 为准，不信前端标记）：
            # 先按文件名精确匹配，失败后回退到按推断的标准号匹配（兼容
            # GB_T_ vs GB/T、是否带标题等写法差异，避免同一标准被误判为新文件）
            _reg_now = _load_registry_scoped(kb_id)
            existing_entry = _match_registry_by_oss_name(_reg_now, fname)
            # 历史乱码条目兼容：真实名未命中时按原始 OSS key 文件名再匹配，
            # 避免同一文件因修复前后命名不同被重复注册
            if not existing_entry:
                _key_base = (item.get("file_key") or "").rsplit("/", 1)[-1]
                if _key_base and _key_base != fname:
                    existing_entry = _match_registry_by_oss_name(_reg_now, _key_base)
            # skip 模式：已存在条目直接跳过（避免重复构建），保留原语义
            if existing_entry and exists_mode == "skip":
                _oss_import_log(f"({idx}/{total}) 跳过已存在：{fname}")
                _update_state_on_complete(idx, total, fname, "skipped")
                return

            # 内存高水位时延后下载（避免 130 份并发瞬时大对象分配触发 OOM）
            if not memory_guard.wait_for_headroom(
                    reason=f"({idx}/{total}) {fname} 下载前等待内存回落"):
                # 等待超时：以最低并发兜底放行（不会新增内存峰值），避免任务卡死
                logger.info(f"[oss-import] ({idx}/{total}) 内存等待超时，按当前水位继续：{fname}")

            # 下载暂存（仅构建期间存在）：流式写盘，不整份驻留主进程内存
            _oss_import_log(f"({idx}/{total}) 下载暂存：{fname}")
            _download_file_to_path(item["signed_url"], save_path)

            # PDF 魔数预检：透明加密/损坏的源文件 fitz 无法打开。
            # 若配置了解密服务（DECRYPT_API_BASE）先尝试自动解密，解密
            # 成功则覆写暂存文件继续正常构建；仍无法解密/损坏才自动跳过
            # （计入 skipped 而非 failed，本地副本由 finally 统一清理）。
            if fname.lower().endswith(".pdf") and not _pdf_magic_ok(save_path):
                if _decrypt_local_pdf(save_path):
                    _oss_import_log(f"({idx}/{total}) 加密源文件已自动解密，继续构建：{fname}")
                else:
                    _oss_import_log(
                        f"({idx}/{total}) 加密/损坏源文件（文件头非 %PDF，自动解密未成功），已自动跳过（不计入失败）："
                        f"{fname} — 请解密/修复后重新上传")
                    _update_state_on_complete(idx, total, fname, "skipped")
                    return

            if existing_entry:
                # 已存在且选择重建：复用 code，同步最新 oss_url + oss_key
                code = existing_entry.get("standard_code", "")
                if code and existing_entry.get("oss_url") != item["signed_url"]:
                    reg_data = _load_registry_data(kb_id)
                    if reg_data:
                        for e in reg_data.get("entries", []):
                            if e.get("standard_code") == code:
                                e["oss_url"] = item["signed_url"]
                                e["oss_key"] = item.get("file_key", "") or _extract_oss_key_from_url(item["signed_url"])
                                break
                        _write_registry(reg_data, kb_id)
                _oss_import_log(f"({idx}/{total}) 重新构建已存在文件：{fname}（{code}）")
            else:
                # 新文件：优先用推断出的规范标准号（如 GB_T_10002.1-2023.pdf
                # → GB/T 10002.1-2023），推断失败时 _register_pdf 回退 UPLOAD/
                # 前缀命名（非标准类文件）
                # pdf_content 传 None：源文件已流式下载到本地盘，不整份读入
                # 内存（_register_pdf 会用 pdf_path.stat().st_size 取文件大小）
                code = _register_pdf(
                    save_path, None, oss_url=item["signed_url"],
                    standard_code=_infer_oss_standard_code(fname),
                    oss_key=item.get("file_key", ""),
                    kb_id=kb_id,
                )
                _oss_import_log(f"({idx}/{total}) 新导入：{fname}（{code}）")

            # 应用本次导入选定的切片方式（HrRAG 多级索引 / SimpleRAG 简单切块）：
            # 写入 doc_meta.slice_method，build_kb 子进程据此决定检索/展示所用切片；
            # 新文件与重建的已存在文件均按所选方式重新切片。
            if code and slice_method:
                try:
                    with _doc_meta_lock:
                        _sm_meta = _load_doc_meta_scoped(kb_id)
                        _sm_meta.setdefault(code, {})["slice_method"] = slice_method
                        _save_doc_meta_scoped(_sm_meta, kb_id)
                except Exception as _sm_e:
                    logger.warning(f"[oss-import] ({idx}/{total}) 设置切片方式失败 {code}: {_sm_e}")

            # 构建（加锁防止与手动重建并发同一 code；构建子进程是内存大头，
            # 用内存水位闸门控制同时运行的 build_kb 子进程数，高水位自动降并发）
            if code:
                if code in _rebuild_locks:
                    # stale 锁接管：持锁构建超过阈值（> 子进程 wait 上限 1800s）
                    # 视为卡死残留（旧代码 worker 永久占锁会导致该文件在后续每次
                    # 批量导入都被「正在构建中，跳过」，永远排不上队）。
                    # _cancel_rebuild 会 kill 旧子进程并等待线程收尾后释放锁。
                    _started = _rebuild_started_at.get(code, 0)
                    if _started and (time.monotonic() - _started) > _STALE_BUILD_TIMEOUT:
                        _oss_import_log(
                            f"({idx}/{total}) 检测到卡死的旧构建（已运行 "
                            f"{int(time.monotonic() - _started)}s），终止并接管：{fname}")
                        _cancel_rebuild(code)
                    else:
                        _oss_import_log(f"({idx}/{total}) 正在构建中，跳过：{fname}")
                        _update_state_on_complete(idx, total, fname, "skipped")
                        return
                _rebuild_locks.add(code)
                _acquire_build_slot()
                # 页级进度回调：构建子进程 stdout 被流式读取后逐行回调，提取 VLM
                # 页进度与关键阶段回写导入进度日志（节流），让前端看到「活着」的进度
                _page_last = {"p": 0}

                def _build_progress_hook(line: str) -> None:
                    # 段级进度：分段构建时回写「第 i/N 段」开始/完成/超时跳过，
                    # 让前端看到拆分后的构建进展（而非只有页级进度）
                    if "[段超时]" in line or re.search(r"\[段 \d+/\d+\]", line):
                        if ("[段超时]" in line or "已切分" in line
                                or "解析完成" in line or "跳过该段" in line):
                            _oss_import_log(f"({idx}/{total}) {fname}：{line.strip()}")
                        return
                    m = re.search(r"✓ 第 (\d+)/(\d+) 页识别完成", line)
                    if m:
                        p, n = int(m.group(1)), int(m.group(2))
                        if p == 1 or p == n or p - _page_last["p"] >= 10:
                            _page_last["p"] = p
                            _oss_import_log(f"({idx}/{total}) {fname}：VLM 解析 第 {p}/{n} 页")
                        return
                    for key in ("解析开始", "主向量库 + Simple RAG 已写入", "同步完成"):
                        if key in line:
                            _oss_import_log(f"({idx}/{total}) {fname}：{line.strip()}")
                            return

                try:
                    _final_status = _do_rebuild(
                        code, str(save_path), parallel_slots=build_parallel, kb_id=kb_id,
                        progress_hook=_build_progress_hook)
                finally:
                    _release_build_slot()
                    _rebuild_locks.discard(code)
                # 按实际解析结果计数：子进程超时被 kill / returncode≠0 时 _do_rebuild
                # 会把 doc_meta.parse_status 写成 failed 并原样返回（不抛异常），旧逻辑
                # 无条件计 done 导致「done=3 实际全 failed」的状态失真。据返回值区分：
                if _final_status == "completed":
                    _update_state_on_complete(idx, total, fname, "done")
                elif _final_status == "cancelled":
                    _update_state_on_complete(idx, total, fname, "skipped")
                else:
                    try:
                        _emsg = (_load_doc_meta_scoped(kb_id).get(code, {}) or {}).get("error_msg", "") or ""
                    except Exception:
                        _emsg = ""
                    _oss_import_log(
                        f"({idx}/{total}) 构建未成功（{_final_status or '未知状态'}）：{fname}")
                    _update_state_on_complete(
                        idx, total, fname, "failed",
                        error=(_emsg[:200] or "构建未成功，详见文档状态"))
            else:
                _oss_import_log(f"({idx}/{total}) 注册失败（无 standard_code）：{fname}")
                _update_state_on_complete(idx, total, fname, "failed")
        except Exception as e:
            _update_state_on_complete(idx, total, fname, "failed", error=str(e))
        finally:
            file_elapsed = time.monotonic() - file_t0
            logger.info(f"[OSS批量导入] ({idx}/{total}) {fname} 完成, 耗时 {file_elapsed:.1f}s")
            # OSS 源文件只在构建期间暂存：处理完即清空本地副本（幂等）
            try:
                if save_path.exists():
                    save_path.unlink()
            except Exception:
                pass

    # ── 主流程：提交任务到线程池，在文件边界检查暂停/取消 ──
    try:
        oss_t0 = time.monotonic()
        total = len(items)
        logger.info(
            f"[OSS批量导入] 开始，共 {total} 个文件，"
            f"parallel_workers={parallel_workers}（sync_max_workers），exists_mode={exists_mode}"
        )

        with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
            futures: dict = {}  # future → (idx, fname)
            logger.info(
                f"[oss-import] 内存保护已启用：并发上限 {parallel_workers}，"
                f"当前水位 {memory_guard.memory_pressure():.0%}，"
                f"高水位 {memory_guard.PRESSURE_HIGH:.0%} / 临界 {memory_guard.PRESSURE_CRITICAL:.0%}"
            )
            for idx, item in enumerate(items, 1):
                # 暂停/终止检查点：暂停时阻塞等待，终止时停止提交新文件
                # （已提交到线程池的文件会继续构建完成）
                if not _oss_import_wait_if_paused():
                    _oss_import_state["current"] = ""
                    submitted_count = len(futures)
                    _oss_import_elapsed = time.monotonic() - oss_t0
                    _oss_import_log(
                        f"批量导入已终止（已提交 {submitted_count}/{total} 个，"
                        f"后续 {total - submitted_count} 个未提交；已构建文件保留）："
                        f"成功 {_oss_import_state['done']}，"
                        f"跳过 {_oss_import_state['skipped']}，"
                        f"失败 {_oss_import_state['failed']}，"
                        f"耗时 {_oss_import_elapsed:.1f}s"
                    )
                    break  # 停止提交，executor.shutdown(wait=True) 等待已提交任务完成

                fname = item["filename"]
                # 加入活跃列表并更新 current 显示
                with _active_files_lock:
                    _active_files.append(fname)
                    active_count = len(_active_files)
                _oss_import_state["current"] = f"并行构建中（{active_count} 个文件）"
                future = executor.submit(_process_one_file, idx, total, item)
                futures[future] = (idx, fname)
                logger.info(f"[OSS批量导入] 已提交 ({idx}/{total}): {fname}")

            # 等待所有已提交的任务完成
            logger.info(f"[OSS批量导入] 等待 {len(futures)} 个已提交任务完成...")
            executor.shutdown(wait=True)
            # 检查 worker 异常（不中断，仅记录）
            for future, (idx, fname) in futures.items():
                try:
                    future.result()
                except Exception as e:
                    logger.error(f"[OSS批量导入] ({idx}/{total}) {fname} 线程异常: {e}")
    finally:
        _oss_import_state["running"] = False
        _oss_import_state["current"] = ""
        _oss_import_state["finished_at"] = _beijing_now_str()
        was_cancelled = bool(_oss_import_state.get("cancelled"))
        # 保留 cancelled 标记（true=已终止）供前端区分"已完成/已终止"，下次导入启动时复位
        _oss_import_state["paused"] = False
        oss_elapsed = time.monotonic() - oss_t0
        if not was_cancelled:
            _oss_import_log(
                f"批量导入结束：成功 {_oss_import_state['done']}，"
                f"跳过 {_oss_import_state['skipped']}，失败 {_oss_import_state['failed']}，"
                f"总耗时 {oss_elapsed:.1f}s"
            )
        else:
            logger.info(f"[OSS批量导入] 已终止，耗时 {oss_elapsed:.1f}s")
        _oss_import_persist()


@router.post("/oss/import", summary="批量导入 OSS 文件并构建")
def oss_import_files(body: OssImportRequest, current_user=Depends(get_current_user)):
    """对选中的 OSS 文件并行「下载暂存→注册→构建→清理」。

    - 已存在文件按 exists_mode 处理：skip 跳过（默认，避免重复构建）/
      rebuild 用 OSS 链接重新构建（重建后本地副本即删除，源以 OSS 为准）
    - 后台并行执行（并发数 = sync_max_workers），进度通过 GET /api/kb/oss/import/status 轮询
    """
    if _oss_import_state["running"]:
        raise HTTPException(status_code=409, detail="已有批量导入进行中，请稍后再试")
    # 多副本守卫：本 Pod 空闲但其他副本正在活跃导入（KV 心跳新鲜）时同样拒绝，
    # 避免 POST 命中空闲 Pod 时误启动第二个并发导入（共享 KV/registry 写冲突）。
    try:
        _saved = _kv_load(_KV_KEY_OSS_IMPORT_STATE)
    except Exception:
        _saved = None
    if _saved and _saved.get("running") and _is_heartbeat_fresh(_saved.get("persisted_at", "")):
        raise HTTPException(status_code=409, detail="已有批量导入进行中（其他实例），请稍后再试")
    for it in body.items:
        if not it.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"仅支持 PDF 文件：{it.filename}")

    # 目标知识库：空 → 当前全局活跃库；显式指定则校验存在（导入并构建到该库）
    from app import kb_registry
    target_kb_id = (body.kb_id or "").strip() or (kb_registry.get_active_id() or "").strip()
    if not target_kb_id:
        raise HTTPException(status_code=400, detail="kb_id 不能为空（未指定目标知识库且无活跃库）")
    if not kb_registry.get_entry(target_kb_id):
        raise HTTPException(status_code=404, detail=f"目标知识库不存在: {target_kb_id}")

    _oss_import_state.update({
        "running": True, "total": len(body.items), "done": 0, "skipped": 0, "failed": 0,
        "current": "", "logs": [], "started_at": _beijing_now_str(), "finished_at": "",
        "paused": False, "cancelled": False, "interrupted": False,
        "kb_id": target_kb_id,
    })
    _oss_import_persist()
    t = threading.Thread(
        target=_do_oss_import,
        args=([it.model_dump() for it in body.items], body.exists_mode, body.slice_method, target_kb_id),
        daemon=True,
    )
    t.start()
    # 心跳守护线程：导入期间周期刷新 KV persisted_at，供其他副本判断本 Pod 仍活跃
    threading.Thread(target=_oss_import_heartbeat_loop, daemon=True).start()
    return {"status": "started", "total": len(body.items), "exists_mode": body.exists_mode, "slice_method": body.slice_method, "kb_id": target_kb_id}


@router.get("/oss/import/status", summary="OSS 批量导入进度")
def oss_import_status(current_user=Depends(get_current_user)):
    """返回导入进度（多副本感知）。

    - 本 Pod 正在导入（内存 running=True）→ 直接返回内存实时状态；
    - 本 Pod 未导入 → 读 KV：心跳新鲜则另一副本正在活跃导入，直接透传
      KV 实时视图（不冻结、不打 interrupted、不回写）；心跳过期/无 running
      则走中断恢复逻辑（载入计数、必要时标记被中断）。
    修复：pro replicas=2 下前端轮询在两个 Pod 间交替命中时，不再回退到
    冻结旧快照，消除进度来回跳与“总是跳过 4 个文件”的假象。
    """
    # 本 Pod 正在执行导入 → 内存状态最实时，直接返回
    if _oss_import_state.get("running"):
        return _oss_import_state

    # 本 Pod 未导入 → 优先读 KV，判断是否其他副本正在活跃导入
    try:
        saved = _kv_load(_KV_KEY_OSS_IMPORT_STATE)
    except Exception:
        saved = None

    if saved and saved.get("running") and _is_heartbeat_fresh(saved.get("persisted_at", "")):
        # 心跳新鲜 → 另一副本正在导入，透传 KV 实时视图（不介入、不回写）
        return saved

    # 无活跃导入（心跳过期或 running=False）→ 走一次性中断/计数恢复
    _oss_import_restore_if_interrupted()
    return _oss_import_state


@router.post("/oss/import/pause", summary="暂停 OSS 批量导入")
def oss_import_pause(current_user=Depends(get_current_user)):
    """暂停后台导入：循环在下一个文件边界等待，不中断当前文件构建。"""
    if not _oss_import_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量导入")
    if _oss_import_state.get("paused"):
        return _oss_import_state
    _oss_import_state["paused"] = True
    _oss_import_log("已暂停：当前文件构建完成后将暂停（可随时继续或终止）")
    _oss_import_persist()
    return _oss_import_state


@router.post("/oss/import/resume", summary="继续 OSS 批量导入")
def oss_import_resume(current_user=Depends(get_current_user)):
    """继续被暂停的批量导入。"""
    if not _oss_import_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量导入")
    if not _oss_import_state.get("paused"):
        return _oss_import_state
    _oss_import_state["paused"] = False
    _oss_import_log("已继续")
    _oss_import_persist()
    return _oss_import_state


@router.post("/oss/import/terminate", summary="终止 OSS 批量导入")
def oss_import_terminate(current_user=Depends(get_current_user)):
    """终止后台导入：立即中断正在进行的构建，已构建的文件保留不丢失。

    - 向在飞构建子进程下发 terminate（VLM 分段边界优雅退出，清理临时分段文件），
      并 kill 子进程作为快速兜底，解决大文件构建中「点击终止长时间无反应」
    - 被中断的文件标记为 cancelled（不写 failed），计 skipped；已构建文件已入库
    - 终止后 running=False，未处理文件不再提交
    - 若正在暂停中，立即解除暂停并终止
    """
    if not _oss_import_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量导入")
    _oss_import_state["cancelled"] = True
    _oss_import_state["paused"] = False
    _oss_import_state["current"] = "（正在终止…）"
    # 立即中断在飞构建子进程：先写控制文件 terminate（子进程分段边界优雅退出并清理
    # 临时文件），再 kill 兜底（SIGKILL 快速响应）；标记 _rebuild_cancelled 使
    # _do_rebuild 走 cancelled 路径（不写 failed，OSS 侧计 skipped）
    _inflight = [c for c, p in list(_rebuild_procs.items()) if p is not None and p.poll() is None]
    if _inflight:
        for _c in _inflight:
            _rebuild_cancelled.add(_c)
        _signal_rebuild_control(action="terminate")
        for _c, _p in list(_rebuild_procs.items()):
            if _p is not None and _p.poll() is None:
                try:
                    _p.kill()
                except Exception:
                    pass
        _oss_import_log(f"收到终止请求：正在中断 {len(_inflight)} 个在飞构建子进程，已构建文件保留")
    else:
        _oss_import_log("收到终止请求：当前无在飞构建，未处理文件不再提交，已构建文件保留")
    _oss_import_persist()
    return _oss_import_state


@router.post("/oss/refresh-urls", summary="刷新所有源文件的 OSS 签名 URL")
def oss_refresh_urls(
    full: bool | None = Query(
        default=None,
        description="true=全量刷新（v4 知识库）；缺省按 embedding 版本自动判定：v4 全量、v3 跳过本地构建文件",
    ),
    current_user=Depends(get_current_user),
):
    """重新签名 registry 中所有源文件的 OSS URL（不重建知识库）。

    适用于签名 URL 过期后需要刷新的场景。对于有 oss_key 的条目直接重新签名；
    对于只有 oss_url 的旧条目，自动从 URL 中解析出 key 并存储。
    full=true（或 v4 自动）时全量刷新：有链接但解析不出 key 的条目记 failed，
    不静默跳过（v3 缺省行为：无 oss_key 的本地构建条目跳过）。
    返回统计信息 {refreshed, failed, skipped}。
    """
    result = refresh_oss_urls(full=full)
    if result.get("error"):
        raise HTTPException(status_code=502, detail=f"OSS 签名刷新失败：{result['error']}")
    return result


@router.get("/document/download", summary="下载原始 PDF")
def download_document(code: str, kb_id: str = "", current_user=Depends(get_current_user)):
    # kb_id 可选：指定时按对应知识库命名空间查 registry（配合 GET /files 的 download_api 链接）；
    # 为空保持既有行为（当前活跃库）
    registry = _load_registry_scoped(kb_id)
    entry = next((e for e in registry if e.get("standard_code") == code), None)
    if not entry:
        raise HTTPException(status_code=404, detail="文档未找到")

    # OSS 模式：用当前凭证现场重签后重定向下载（registry 存量 oss_url 可能已过期 403）；
    # 重签不可用（无 key / OSS 未配置）时回退存量 oss_url。前端文档列表亦可直接用该接口。
    oss_url = entry.get("oss_url", "")
    if oss_url or entry.get("oss_key"):
        return RedirectResponse(_fresh_oss_url(entry) or oss_url)

    file_path_raw = entry.get("file_path", "")
    resolved = _resolve_source_file(file_path_raw)
    if not resolved:
        # 本地文件不存在（如容器部署不含本地副本）→ 回退云端 KV 字节持久化
        fname_fb = Path(file_path_raw).name if file_path_raw else f"{code}.pdf"
        blob = _file_blob_load(fname_fb)
        if blob is None:
            raise HTTPException(status_code=404, detail=f"源文件不存在：{fname_fb}")
        # 回写本地磁盘加速后续下载（尽力而为；失败则直接返回字节流）
        try:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            cache_path = UPLOAD_DIR / fname_fb
            if not cache_path.exists():
                cache_path.write_bytes(blob)
            logger.info(f"[download] 本地缺失，已从云端 KV 回源: {fname_fb}")
            return FileResponse(path=str(cache_path), filename=fname_fb, media_type="application/pdf")
        except Exception as e:
            logger.warning(f"[download] 云端回源写本地缓存失败，直接返回字节流: {e}")
            from urllib.parse import quote
            return Response(
                content=blob,
                media_type="application/pdf",
                headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(fname_fb)}"},
            )
    return FileResponse(path=str(resolved), filename=resolved.name, media_type="application/pdf")


def _edit_simple_chunk(chunk_id: str, text: str, sfx: str | None) -> dict:
    """SimpleRAG 分支：对向量库单个细粒度 chunk 原地重嵌入更新。

    SimpleRAG 的 chunk（id 形如 simple:{code}:{idx}）是由 page_index 派生的细粒度切块，
    没有独立的结构化 page_index 实体，因此仅更新向量库检索文本 + 重嵌入。
    若后续对该标准整体重建 SimpleRAG，此处微调会被覆盖（属预期行为）。
    """
    from vector_store import get_vector_store
    from config import SIMPLE_RAG_COLLECTION
    from api.llm_client import get_client
    try:
        store = get_vector_store(
            None, collection_name=SIMPLE_RAG_COLLECTION, suffix=sfx)
        res = store.get(ids=[chunk_id], include=["metadatas"])
        if not (res.get("ids") or []):
            raise HTTPException(
                status_code=404, detail=f"SimpleRAG 分块 {chunk_id} 不存在")
        metas = res.get("metadatas") or []
        meta = metas[0] if metas else {}
        llm = get_client()
        emb = llm.embed_single(text)
        store.update(
            ids=[chunk_id], embeddings=[emb], documents=[text], metadatas=[meta])
        return {"message": "分块已更新并重新嵌入", "chunk_id": chunk_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[edit_chunk] SimpleRAG 更新失败 {chunk_id}: {e}")
        raise HTTPException(status_code=500, detail=f"更新分块失败：{e}")


@router.put("/document/chunk", summary="编辑分块文本")
def edit_chunk(
    code: str,
    chunk_id: str,
    body: EditChunkRequest,
    branch: str = "",
    kb_id: str = "",
    current_user=Depends(get_current_user),
):
    """编辑单个分块文本，落盘 page_index 并重新嵌入同步至向量库。

    - branch=main（多级索引）：修改 page_index 内 clause.text / figure.description，
      持久化分片后重嵌入主向量库（pvc_u_clauses）并同步 SimpleRAG；
      表格为结构化数据（行/列），不支持整段文本编辑。
    - branch=simple（SimpleRAG）：直接对向量库该 chunk 原地重嵌入。
    branch 为空时按 doc_meta.slice_method 自动判定（与 /document/chunks 同口径）。
    """
    sfx = _scoped_suffix_safe(kb_id)

    # branch 归一化（空 → 读 doc_meta slice_method，与 get_document_chunks 同口径）
    if not branch:
        _dm = _load_doc_meta_scoped(kb_id).get(code, {})
        branch = "simple" if _dm.get("slice_method") == "SimpleRAG" else "main"
    elif branch in ("SimpleRAG", "simple"):
        branch = "simple"
    else:
        branch = "main"

    if branch == "simple":
        return _edit_simple_chunk(chunk_id, body.text, sfx)

    # ── main 分支 ──
    try:
        kb = _scoped_kb(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

    std = kb.documents.get(code)
    if not std:
        # code 找不到时按 registry file_path 名称回退匹配（与 /document/chunks 一致）
        entry = next(
            (e for e in _load_registry_scoped(kb_id)
             if e.get("standard_code") == code), None)
        src_name = Path(entry.get("file_path", "")).name if entry else ""
        if src_name:
            for _kc, _kd in kb.documents.items():
                _ksf = getattr(_kd, "source_file", "") or ""
                if _ksf and Path(_ksf).name == src_name:
                    std, code = _kd, _kc
                    break
    if not std:
        raise HTTPException(status_code=404, detail=f"标准 {code} 不在知识库中")

    if chunk_id in std.clauses:
        std.clauses[chunk_id].text = body.text
    elif chunk_id in (getattr(std, "figures", {}) or {}):
        # 图片分块：编辑 VLM 生成的内容描述
        std.figures[chunk_id].description = body.text
    elif chunk_id in std.tables:
        raise HTTPException(
            status_code=400,
            detail="表格分块为结构化数据（行/列），暂不支持整段文本编辑；"
                   "请编辑条款或图片描述分块")
    else:
        raise HTTPException(status_code=404, detail=f"分块 {chunk_id} 不存在")

    # 1. 持久化 page_index（分片存储优先，回退单文件）
    try:
        from knowledge_base.page_index_store import open_store, store_exists
        from retrieval.retriever import _scoped_kb_path
        kb_path = _scoped_kb_path(sfx)
        if store_exists(kb_path):
            open_store(kb_path).put_document(code, std, update_index=True)
        else:
            from knowledge_base.page_index import save_kb
            save_kb(kb, kb_path)
    except Exception as e:
        logger.error(f"[edit_chunk] 持久化 page_index 失败 {code}: {e}")
        raise HTTPException(status_code=500, detail=f"保存分块失败：{e}")

    # 2. 重新嵌入并同步至向量库（主库 pvc_u_clauses + SimpleRAG）
    #    注意 upsert_standard_vectors 正确签名为 (store, llm, std, batch=20)，
    #    store 必须为 PolarDB VectorStore 实例（get_vector_store 获取），非遗留 VECTOR_DIR。
    try:
        from kb_framework.incremental import upsert_standard_vectors
        from build_kb import _upsert_simple_rag_for_standard
        from vector_store import get_vector_store
        from api.llm_client import get_client
        from config import SIMPLE_RAG_COLLECTION
        llm = get_client()
        main_store = get_vector_store(
            collection_name="pvc_u_clauses", suffix=sfx)
        upsert_standard_vectors(main_store, llm, std)
        try:
            from app.build_config import resolve_build_simple_rag
            if resolve_build_simple_rag():
                simple_store = get_vector_store(
                    collection_name=SIMPLE_RAG_COLLECTION, suffix=sfx)
                _upsert_simple_rag_for_standard(simple_store, llm, std)
        except Exception as se:
            logger.warning(f"[edit_chunk] SimpleRAG 同步失败（已忽略）{code}: {se}")
    except Exception as e:
        logger.error(f"[edit_chunk] 重新向量化失败 {code}: {e}")
        raise HTTPException(
            status_code=500, detail=f"分块已保存，但同步向量库失败：{e}")

    # 3. 失效作用域缓存，杜绝下次列表/检索读到陈旧内存副本
    try:
        from retrieval.retriever import invalidate_scoped_kb
        invalidate_scoped_kb(sfx)
    except Exception:
        pass
    _invalidate_meta_cache(sfx)

    wiki_status = "pending"
    try:
        from app.kb_registry import resolve_api_scope
        from retrieval.wiki_jobs import record_source_completion
        record_source_completion(resolve_api_scope(kb_id).id, std)
    except Exception as exc:
        wiki_status = "retry_required"
        logger.warning("正文已保存，Wiki 更新待重试 %s: %s", code, getattr(exc, "reason", type(exc).__name__))
    return {"message": "分块已更新并同步向量库", "code": code, "chunk_id": chunk_id, "wiki_status": wiki_status}


@router.post("/document/set-slice", summary="设置文档切片方法")
def set_slice_method(code: str, body: SetSliceRequest, current_user=Depends(get_current_user)):
    meta = _load_doc_meta()
    meta.setdefault(code, {})["slice_method"] = body.slice_method
    _save_doc_meta(meta)
    return {"code": code, "slice_method": body.slice_method}


@router.get("/routes", summary="属性路由规则列表")
def list_routes(
    page: int = 1,
    page_size: int = 50,
    current_user=Depends(get_current_user),
):
    if not ROUTES_FILE.exists():
        return {"total": 0, "items": []}
    with open(ROUTES_FILE, encoding="utf-8") as f:
        data = json.load(f)
    items = data if isinstance(data, list) else []
    total = len(items)
    start = (page - 1) * page_size
    return {
        "total": total,
        "items": [
            {
                "id": i + 1,
                "category": r.get("category", ""),
                "attr_aliases": r.get("attr_aliases", []),
                "standard_code": r.get("standard_code", ""),
                "table_id": r.get("table_id", ""),
                "target_column": r.get("target_column", ""),
                "priority": r.get("priority", 1),
            }
            for i, r in enumerate(items[start:start + page_size], start=start)
        ],
    }


# ─── 全量重构 ─────────────────────────────────────────────────────────────────
_full_rebuild_lock = threading.Lock()
_full_rebuild_running = False
# 进度缓冲：存储日志行和状态
_full_rebuild_logs: list[str] = []
_full_rebuild_status: str = "idle"  # idle / running / paused / completed / failed / cancelled
_full_rebuild_max_logs = 500
# 暂停/终止控制：子进程（build_kb.py）通过控制文件在文档边界感知指令
_full_rebuild_paused = False
_full_rebuild_cancelled = False
_full_rebuild_proc = None  # subprocess.Popen | None
_full_rebuild_control_file: "Path | None" = None


def _append_log(line: str) -> None:
    """向进度缓冲追加一行日志（超出上限时丢弃最早的）"""
    _full_rebuild_logs.append(line)
    if len(_full_rebuild_logs) > _full_rebuild_max_logs:
        del _full_rebuild_logs[:len(_full_rebuild_logs) - _full_rebuild_max_logs]


def _write_full_rebuild_control(action: str) -> bool:
    """向控制文件写入指令（run / pause / terminate），供子进程在文档边界感知。

    返回是否写入成功；控制文件不存在（未启用）时返回 False。
    """
    path = _full_rebuild_control_file
    if path is None:
        return False
    try:
        path.write_text(action, encoding="utf-8")
        return True
    except Exception as e:
        logger.warning(f"[full-rebuild] 写入控制指令失败（{action}）: {e}")
        return False


class FullRebuildRequest(BaseModel):
    username: str
    password: str


@router.post("/full-rebuild", summary="全量重构知识库（需管理员账号密码确认）")
def full_rebuild(
    body: FullRebuildRequest,
    current_user=Depends(get_current_user),
):
    global _full_rebuild_running, _full_rebuild_status
    global _full_rebuild_paused, _full_rebuild_cancelled

    # 验证管理员账号密码
    from app.auth import verify_password
    from app.database import SessionLocal
    from app.models import User
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == body.username).first()
        if not user or not verify_password(body.password, user.password_hash):
            raise HTTPException(status_code=403, detail="账号或密码错误")
        if user.role != "admin":
            raise HTTPException(status_code=403, detail="该账号不是管理员，无权执行全量重构")
    finally:
        db.close()

    if not _full_rebuild_lock.acquire(blocking=False):
        return {"status": "running", "message": "全量重构正在进行中，请等待完成"}

    try:
        if _full_rebuild_running:
            return {"status": "running", "message": "全量重构正在进行中，请等待完成"}
        _full_rebuild_running = True
        _full_rebuild_status = "running"
        _full_rebuild_paused = False
        _full_rebuild_cancelled = False
        _full_rebuild_logs.clear()
        _append_log("🚀 全量重构已启动...")
    finally:
        _full_rebuild_lock.release()

    # 启动后台全量重构线程
    t = threading.Thread(target=_do_full_rebuild, daemon=True)
    t.start()
    return {"status": "started", "message": "全量重构已启动"}


def _do_full_rebuild() -> None:
    """后台线程：执行 build_kb.py --full-rebuild，逐行读取输出。

    通过控制文件向子进程下发 pause/run/terminate 指令（子进程在文档边界感知）；
    终止时额外 kill 子进程以立即中断当前文档处理。
    """
    global _full_rebuild_running, _full_rebuild_status
    global _full_rebuild_proc, _full_rebuild_control_file
    control_path = None
    try:
        build_script = Path(__file__).parent.parent.parent / "build_kb.py"
        # 控制文件：与子进程约定 pause/run/terminate（放在 backend/data 下）
        control_path = Path(__file__).parent.parent.parent / "data" / ".full_rebuild_control"
        try:
            control_path.parent.mkdir(parents=True, exist_ok=True)
            control_path.write_text("run", encoding="utf-8")
            _full_rebuild_control_file = control_path
        except Exception as e:
            logger.warning(f"[full-rebuild] 控制文件创建失败（暂停/终止将不可用）: {e}")
            control_path = None
            _full_rebuild_control_file = None

        # 构建子进程环境：强制 UTF-8 + 注入 KV 构建参数
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"
        if control_path is not None:
            child_env["FULL_REBUILD_CONTROL"] = str(control_path)
        from app.build_config import get_build_env_vars, get_build_config
        build_params = get_build_config(refresh=True)
        child_env.update(get_build_env_vars())
        child_env["HRRAG_WIKI_MANAGED"] = "1"
        logger.info(f"[full-rebuild] 构建参数（KV）: {build_params}")
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", str(build_script), "--full-rebuild"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
            env=child_env,
        )
        _full_rebuild_proc = proc
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                _append_log(line)
                logger.info(f"[full-rebuild] {line}")
        proc.wait(timeout=3600)

        # 用户主动终止：优先标记为 cancelled（kill 会导致非零退出码，不视为失败）
        if _full_rebuild_cancelled:
            _full_rebuild_status = "cancelled"
            _append_log("⏹️ 全量重构已终止")
            logger.info("[full-rebuild] 已被用户终止")
        elif proc.returncode != 0:
            _full_rebuild_status = "failed"
            _append_log(f"❌ 全量重构失败（退出码 {proc.returncode}）")
            logger.warning(f"[full-rebuild] 失败，退出码 {proc.returncode}")
        else:
            _full_rebuild_status = "completed"
            _append_log("✅ 全量重构完成！")
            _append_log("正在重新加载知识库...")
            logger.info("[full-rebuild] 全量重构完成")
            # 重置内存单例（不置空 _kb，避免并发请求线程同步首载被阻塞）
            try:
                import retrieval.retriever as _retriever
                from knowledge_base.page_index import reset_page_images_cache
                reset_page_images_cache()
                _retriever.reload_kb_blocking()
                _append_log("✅ 知识库已重新加载")
            except Exception as e:
                _append_log(f"⚠️ 知识库重载失败: {e}")
                logger.warning(f"[full-rebuild] 重载 KB 失败: {e}")
    except subprocess.TimeoutExpired:
        _full_rebuild_status = "failed"
        _append_log("❌ 全量重构超时（超过 3600 秒）")
        logger.exception("[full-rebuild] 超时")
    except Exception as e:
        if _full_rebuild_cancelled:
            _full_rebuild_status = "cancelled"
            _append_log("⏹️ 全量重构已终止")
        else:
            _full_rebuild_status = "failed"
            _append_log(f"❌ 全量重构异常: {e}")
            logger.exception(f"[full-rebuild] 执行失败: {e}")
    finally:
        _full_rebuild_running = False
        _full_rebuild_paused = False
        _full_rebuild_proc = None
        # 清理控制文件
        if control_path is not None:
            try:
                control_path.unlink(missing_ok=True)
            except Exception:
                pass
        _full_rebuild_control_file = None



@router.get("/full-rebuild/status", summary="查询全量重构状态")
def full_rebuild_status(current_user=Depends(get_current_user)):
    return {
        "running": _full_rebuild_running,
        "status": _full_rebuild_status,
        "paused": _full_rebuild_paused,
    }


@router.get("/full-rebuild/progress", summary="查询全量重构进度日志")
def full_rebuild_progress(current_user=Depends(get_current_user)):
    return {
        "status": _full_rebuild_status,
        "running": _full_rebuild_running,
        "paused": _full_rebuild_paused,
        "logs": list(_full_rebuild_logs),
        "total_lines": len(_full_rebuild_logs),
    }


@router.post("/full-rebuild/pause", summary="暂停全量重构")
def full_rebuild_pause(current_user=Depends(get_current_user)):
    """在文档边界暂停：当前文档处理完成后子进程不再开始下一个文档"""
    global _full_rebuild_paused, _full_rebuild_status
    if not _full_rebuild_running:
        raise HTTPException(status_code=409, detail="当前没有进行中的全量重构")
    if _full_rebuild_paused:
        return {"message": "全量重构已处于暂停状态", "paused": True}
    _full_rebuild_paused = True
    _full_rebuild_status = "paused"
    ok = _write_full_rebuild_control("pause")
    _append_log("⏸️ 用户暂停全量重构（当前文档完成后生效）" if ok else "⏸️ 用户暂停全量重构（控制文件不可用，可能无法生效）")
    return {"message": "全量重构已暂停（当前文档完成后生效）", "paused": True}


@router.post("/full-rebuild/resume", summary="恢复全量重构")
def full_rebuild_resume(current_user=Depends(get_current_user)):
    """恢复已暂停的全量重构"""
    global _full_rebuild_paused, _full_rebuild_status
    if not _full_rebuild_running:
        raise HTTPException(status_code=409, detail="当前没有进行中的全量重构")
    if not _full_rebuild_paused:
        return {"message": "全量重构未处于暂停状态", "paused": False}
    _full_rebuild_paused = False
    _full_rebuild_status = "running"
    _write_full_rebuild_control("run")
    _append_log("▶️ 用户恢复全量重构")
    return {"message": "全量重构已恢复", "paused": False}


@router.post("/full-rebuild/terminate", summary="终止全量重构")
def full_rebuild_terminate(current_user=Depends(get_current_user)):
    """终止全量重构：写控制文件让子进程在文档边界退出，并立即 kill 子进程"""
    global _full_rebuild_cancelled, _full_rebuild_paused
    if not _full_rebuild_running:
        raise HTTPException(status_code=409, detail="当前没有进行中的全量重构")
    _full_rebuild_cancelled = True
    _full_rebuild_paused = False  # 解除暂停阻塞，让子进程检查点尽快感知终止
    _write_full_rebuild_control("terminate")
    proc = _full_rebuild_proc
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
            _append_log(f"⏹️ 用户终止全量重构，已终止构建子进程（PID={proc.pid}）")
        except Exception as kill_err:
            logger.warning(f"[full-rebuild] 终止构建子进程失败: {kill_err}")
            _append_log("⏹️ 用户终止全量重构（等待子进程在文档边界退出）")
    else:
        _append_log("⏹️ 用户终止全量重构（等待子进程在文档边界退出）")
    return {"message": "全量重构终止中，部分标准可能未完成", "cancelled": True}



# ─── 召回问答 ─────────────────────────────────────────────────────────────────
from retrieval.wiki_contracts import WikiRequestFields, requested as wiki_requested


class RecallRequest(WikiRequestFields):
    query: str
    method: str = "HrRAG"  # HrRAG | SimpleRAG
    top_k: int = 10
    kb_id: str | None = None  # 指定检索的知识库 ID，为空时指向系统默认知识库


class ContextRequest(WikiRequestFields):
    """检索上下文请求：返回拼接好的 context 字符串"""
    query: str
    vector_store_backend: str | None = None
    top_k: int = 30
    skip_rerank: bool | None = None  # None=跟随全局(LLM_EARLY_START 早启动或系统设置「Rerank 重排」关闭时跳过)；True=强制跳过；False=强制执行(传参优先)
    kb_id: str | None = None  # 指定检索的知识库 ID，为空时指向系统默认知识库
    enable_simple_rag: bool | None = None  # None=与平台设置保持一致；True=开启 SimpleRAG 检索；False=关闭
    enable_keyword_search: bool | None = False  # 关键词(BM25)检索：None=跟随平台开关；True=开启；False=关闭（本接口默认关闭）
    enable_secondary_recall: bool | None = False  # 目录块二次召回：None=跟随平台配置 TOC_SECONDARY_SEARCH；True=开启；False=关闭（本接口默认关闭，避免二次检索触发关键词索引重建而变慢）
    enable_oss_url: bool | None = None  # 页面图片数据源覆盖：None=跟随管理端 OTS/OSS 设置；True=强制走 OSS 截图渲染路径（未命中页并行渲染上传）；False=不返回图片


@router.post("/context", summary="检索上下文（返回 context 字符串，不经过 LLM）")
def retrieve_context(
    body: ContextRequest,
    current_user=Depends(get_current_user),
):
    """输入 query，返回检索引擎拼接好的 context 字符串，可直接喂给 LLM。

    skip_rerank 说明：
    - None（默认）：跟随全局设置——LLM_EARLY_START=1（在线服务早启动）或系统设置
      「Rerank 重排」开关关闭时跳过 rerank，否则执行 rerank
    - True：强制跳过 rerank，返回粗排候选（更快）
    - False：强制执行统一 rerank（传参优先于全局设置）

    enable_simple_rag 说明：
    - None（默认/置空）：与平台设置保持一致（读功能开关 simple_rag，默认开启）
    - True：强制开启 SimpleRAG 检索通道（L1+L2 多级索引 + SimpleRAG 协作）
    - False：强制关闭 SimpleRAG 检索通道（仅用 L1+L2 多级索引）

    enable_keyword_search 说明（本接口默认 False 关闭，与在线问答默认开启相区分）：
    - None：与平台设置保持一致（读功能开关 keyword_search，默认开启）
    - True：强制开启关键词(BM25)检索，与向量召回做 RRF 融合（擅长标准号/表格代码/型号等精确标识符匹配）
    - False（默认）：关闭关键词检索，仅用向量语义召回

    enable_secondary_recall 说明（目录块二次召回，本接口默认 False 关闭）：
    - None：跟随全局配置 TOC_SECONDARY_SEARCH（默认开启，与在线问答一致）
    - True：强制开启目录块二次召回（命中目录块时用章节标题做二次检索替换）
    - False（默认）：关闭二次召回。二次召回会触发关键词检索，首次可能引发 keyword_index
      冷启动重建（百万级关键词耗时数秒），故本接口默认关闭以保障响应速度。

    enable_oss_url 说明（页面图片数据源覆盖，默认 None 跟随管理端）：
    - None（默认）：跟随管理端「页面图片溯源」总开关与 OTS/OSS 选项决定数据源；
      总开关关闭时不返回图片（candidates[].oss_url 全为空串）
    - True：强制走 OSS 截图渲染路径（未命中页并行渲染上传后返回签名直链，
      绕过总开关与管理端选项，传参优先）
    - False：本请求不返回页面图片（candidates[].oss_url 全为空串）
    出参 candidates[].oss_url：承载「生效数据源」的页面图片签名直链（OSS 渲染直链或 OTS 快照直链）；
    关闭/L1_hint 虚拟候选（page_num=0，无物理页码）时为空串。响应另回显 enable_oss_url（是否启用）与 page_image_source（生效数据源）。
    图片直链为并行批量附加（内部并行探测/并行渲染/并行 OTS 查询），不会逐候选串行网络往返拖慢响应。

    出参 candidates[] 另附三个溯源返参（与 /api/query 的 used_sources[] 同口径）：
    - fileUrl：切块所属源文件的签名下载直链（registry 按文件名优先、standard_code 兜底解析；
      无对应源文件时为空串）
    - sourceType：源知识库类型，standard_files→「标准文件」、brand_manual→「品牌手册」
      （单次请求同库检索，故所有候选一致）
    - paragraphNo：完整章节/表格名称，由 clause_id/table_id/figure_id + 标题组装，
      如 clause_id=3.1.1、标题=结构型式代号 → "3.1.1 结构型式代号"（标题缺失时仅回编号）

    出参 candidates[].text：该候选对应的切块正文，与 context 字段中对应
    [来源N] 段落内容一一对应（L1_hint 虚拟候选对应 context 首部的 hint 段落），
    调用方可按候选粒度直接消费，无需自行拆分 context 字符串。

    页码约定（page_num=0 ≡ page_num=1，见 effective_page_num）：真实候选的
    page_num=0（未显式标注页码的切块，如文档级/封面切块）在返参与页面图片
    解析中统一归一为 1（物理即源文件第一页），故该类候选同样可获得首页图片
    的 oss_url；仅 L1_hint 虚拟候选（结构化查表命中、无物理页码）保留
    page_num=0 且 oss_url 为空串。

    响应 timings_ms（服务端分阶段耗时，ms，用于延迟归因）：
    - build_context：检索链路（缓存命中时≈0）
    - oss_url_attach：候选图片直链附加
    - total：接口端到端

    与 /api/kb/recall 的区别：
    - recall 返回结构化候选列表（rank/score/text）
    - context 返回拼接好的 context 字符串 + 候选元数据

    适用于调用方自带 LLM、只需检索上下文的场景。
    """
    if wiki_requested(body):
        from app.wiki_api import context_response
        return context_response(body)

    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="查询内容不能为空")
    _t_req0 = time.time()

    from app.routers.query import build_context
    # 知识库作用域（对外接口口径：空 kb_id → 系统默认知识库）；保障检索上下文接口稳定
    from app.kb_registry import resolve_api_scope
    kb_scope = resolve_api_scope(body.kb_id)

    # skip_rerank 生效值：显式传参优先；None=跟随全局（LLM_EARLY_START 早启动
    # 或系统设置「Rerank 重排」开关关闭时跳过），与 build_context 内部解析口径一致
    from retrieval.feature_flags import resolve_skip_rerank
    skip_rerank = resolve_skip_rerank(body.skip_rerank)

    # SimpleRAG 检索通道生效值（None → 与平台功能开关 simple_rag 保持一致，默认开启），
    # 与 build_context 内部解析口径一致，仅用于响应回显
    from retrieval.feature_flags import get_flag as _get_flag
    simple_rag_enabled = (
        _get_flag("simple_rag", default=True)
        if body.enable_simple_rag is None else bool(body.enable_simple_rag)
    )
    # 关键词检索生效值：None → 跟随平台开关（默认开启）；True/False → 请求级显式覆盖。
    # 本接口 enable_keyword_search 默认 False（关闭），与在线问答（默认开启）区分。
    keyword_search_enabled = (
        _get_flag("keyword_search", default=True)
        if body.enable_keyword_search is None else bool(body.enable_keyword_search)
    )
    # 目录块二次召回生效值：None → 跟随全局配置 TOC_SECONDARY_SEARCH（默认开启）；True/False → 请求级显式覆盖。
    # 本接口 enable_secondary_recall 默认 False（关闭），与在线问答（默认开启）区分；与 build_context 内部解析口径一致。
    from config import TOC_SECONDARY_SEARCH as _TOC_SEC
    secondary_recall_enabled = (
        bool(_TOC_SEC) if body.enable_secondary_recall is None else bool(body.enable_secondary_recall)
    )

    # 页面图片数据源生效值：None → 跟随管理端 OTS/OSS 设置；True → 强制 OSS 渲染；False → 关闭（不返回图片）。
    # 解析结果用于候选 oss_url 附加与响应回显（图片不进 build_context 缓存，缓存命中/未命中都执行）。
    from knowledge_base.page_image_service import resolve_page_image_source as _resolve_img_source
    page_image_source = _resolve_img_source(body.enable_oss_url)
    oss_url_enabled = page_image_source != "off"

    # ── 检索结果缓存：命中则跳过整条 build_context 链路（约 11s）──
    from infra.cache import cache_get, cache_set
    cache_key = _kb_context_cache_key(
        query, kb_scope.id, skip_rerank, simple_rag_enabled,
        keyword_search_enabled, body.vector_store_backend,
        secondary_recall_enabled,
    ) if _KB_CONTEXT_CACHE_TTL > 0 else None

    context = None
    hint = None
    merged_candidates = []
    cache_hit = False
    if cache_key:
        ent = cache_get(_KB_CONTEXT_CACHE_NS, cache_key)
        if ent and (time.time() - ent.get("ts", 0.0)) < _KB_CONTEXT_CACHE_TTL:
            context, hint, merged_candidates = ent.get("data")
            cache_hit = True

    if not cache_hit:
        try:
            context, hint, merged_candidates = build_context(
                query,
                vector_store_backend=body.vector_store_backend,
                skip_rerank=skip_rerank,
                kb_scope=kb_scope,
                enable_simple_rag=body.enable_simple_rag,
                enable_keyword_search=keyword_search_enabled,
                enable_secondary_recall=secondary_recall_enabled,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=f"知识库未加载：{e}")
        except Exception as e:
            logger.error(f"检索上下文失败: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"检索失败：{e}")
        # 仅缓存有效结果；写双层缓存（Redis 侧带 TTL，本地侧靠读取时 ts 二次校验）
        if cache_key and context is not None:
            try:
                cache_set(
                    _KB_CONTEXT_CACHE_NS, cache_key,
                    {"ts": time.time(), "data": (context, hint, merged_candidates)},
                    ttl=_KB_CONTEXT_CACHE_TTL,
                )
            except Exception as ce:
                logger.debug(f"检索上下文缓存写入失败（忽略）: {ce}")
    _t_build_ms = round((time.time() - _t_req0) * 1000)

    # 限制候选数量
    candidates = merged_candidates[:body.top_k] if merged_candidates else []

    # 构建候选元数据（不含全文，避免响应过大）
    # sourceType：本次检索作用域知识库的类型（单次请求同库，故所有候选一致）
    _source_type = source_type_label(getattr(kb_scope, "category", ""))
    # ── 先添加 L1 精确命中的虚拟候选（与 context 中的 hint 部分对应）──
    candidate_meta = []
    rank_offset = 0
    if hint and getattr(hint, "has_exact_hit", False):
        hint_std = getattr(hint, "standard_code", "")
        _hint_file_url = resolve_file_url({}, hint_std, kb_scope.id)
        # 精确查表结果
        if getattr(hint, "exact_table_text", "") or getattr(hint, "exact_row_data", None):
            inferred_tables = getattr(hint, "inferred_tables", []) or []
            _tid = inferred_tables[0] if inferred_tables else ""
            # text 与 _format_hint_context 的查表分支逐字对应（供候选粒度消费）
            if getattr(hint, "exact_row_data", None):
                _row_text = "\n".join(
                    f"{k}: {v}" for k, v in hint.exact_row_data.items())
                _hdr = f"【精确查表结果·高置信】 {hint_std}"
                if getattr(hint, "dn", ""):
                    _hdr += f" dn={hint.dn}"
                if getattr(hint, "exact_target_column", ""):
                    _hdr += f" {hint.exact_target_column}={getattr(hint, 'exact_value', '')}"
                _hint_table_text = f"{_hdr}\n{_row_text}"
            else:
                _hint_table_text = ("【精确查表结果·高置信】\n"
                                    + getattr(hint, "exact_table_text", ""))
            candidate_meta.append({
                "rank": 0,
                "score": 1.0,
                "standard_code": hint_std,
                "clause_id": "",
                "table_id": _tid,
                "page_num": 0,
                "page_label": "",
                "kb_source": "多级索引",
                "source_type": "L1_hint",
                "paragraphNo": build_paragraph_no({
                    "table_id": _tid,
                    "title": lookup_block_title(kb_scope.id, hint_std, "", _tid),
                }),
                "sourceType": _source_type,
                "fileUrl": _hint_file_url,
                "text": _hint_table_text,
            })
            rank_offset += 1
        # 精确条款结果
        if getattr(hint, "exact_clause_text", ""):
            inferred_clauses = getattr(hint, "inferred_clauses", []) or []
            _cid = inferred_clauses[0] if inferred_clauses else ""
            candidate_meta.append({
                "rank": 0,
                "score": 0.95,
                "standard_code": hint_std,
                "clause_id": _cid,
                "table_id": "",
                "page_num": 0,
                "page_label": "",
                "kb_source": "多级索引",
                "source_type": "L1_hint",
                "paragraphNo": build_paragraph_no({
                    "clause_id": _cid,
                    "title": lookup_block_title(kb_scope.id, hint_std, _cid, ""),
                }),
                "sourceType": _source_type,
                "fileUrl": _hint_file_url,
                "text": ("【精确查表结果·高置信】\n"
                         + getattr(hint, "exact_clause_text", "")),
            })
            rank_offset += 1

    for i, c in enumerate(candidates):
        meta = c.get("meta", {})
        # 修复: source 在顶层而非 meta 内
        kb_source = c.get("source", "") or meta.get("kb_source", "")
        candidate_meta.append({
            "rank": i + 1 + rank_offset,
            "score": round(c.get("score", 0), 4),
            "standard_code": meta.get("standard_code", ""),
            "clause_id": meta.get("clause_id", ""),
            "table_id": meta.get("table_id", ""),
            "page_num": effective_page_num(meta.get("page_num", 0)),
            "page_label": meta.get("page_label", ""),
            "kb_source": kb_source,
            "paragraphNo": build_paragraph_no(meta),
            "sourceType": _source_type,
            "fileUrl": resolve_file_url(meta, meta.get("standard_code", ""), kb_scope.id),
            "text": c.get("text", "") or "",
        })

    # ── 为候选附加页面图片签名 URL（oss_url）：承载「生效数据源」的直链 ──
    # source=OSS → 批量并行渲染（命中即签名，未命中下载源 PDF→fitz 渲染→上传→签名，去重）；
    # source=OTS → 并行查快照签名直链；off → 全部空串。真实候选 page_num 已归一
    # （0≡1，见 effective_page_num），文档级/封面切块也能取到首页图片直链；
    # L1_hint 虚拟候选（page_num=0）一律空串。
    # 全程异常静默降级为空串，不影响主流程。
    _t_attach0 = time.time()
    for cm in candidate_meta:
        cm["oss_url"] = ""
    if oss_url_enabled:
        try:
            from knowledge_base.page_image_service import get_page_image_urls_batch
            real_items = [
                cm for cm in candidate_meta
                if cm.get("source_type") != "L1_hint"
                and cm.get("standard_code") and cm.get("page_num")
            ]
            pairs = [(cm["standard_code"], cm["page_num"]) for cm in real_items]
            # 并行批量取直链（内部并行 HEAD 探测/并行渲染/并行 OTS 查询），
            # 避免逐候选串行网络往返把接口响应拖慢数秒。
            # kb_suffix 透传：缺图渲染时按「请求指定库」registry 解析源 PDF，
            # 修复非轴承库（非全局活跃库）调用 oss_url 丢失问题。
            url_map = get_page_image_urls_batch(pairs, page_image_source, kb_suffix=kb_scope.suffix) if pairs else {}
            for cm in real_items:
                cm["oss_url"] = url_map.get((cm["standard_code"], cm["page_num"]), "") or ""
        except Exception as ie:
            logger.debug(f"附加候选 oss_url 失败（忽略）: {ie}")
    _t_attach_ms = round((time.time() - _t_attach0) * 1000)

    hint_info = None
    if hint:
        hint_info = {
            "has_exact_hit": getattr(hint, "has_exact_hit", False),
            "source": getattr(hint, "source", ""),
            "inferred_clauses": getattr(hint, "inferred_clauses", []),
            "inferred_tables": getattr(hint, "inferred_tables", []),
        }

    _t_total_ms = round((time.time() - _t_req0) * 1000)
    logger.info(
        f"[context] query={query[:32]!r} kb={kb_scope.id} cache_hit={cache_hit} "
        f"build={_t_build_ms}ms oss_attach={_t_attach_ms}ms total={_t_total_ms}ms"
    )

    return {
        "query": query,
        "kb_id": kb_scope.id,
        "kb_name": kb_scope.name,
        "context": context or "",
        "context_length": len(context) if context else 0,
        "candidate_count": len(candidate_meta),
        "hint": hint_info,
        "candidates": candidate_meta,
        "skip_rerank": skip_rerank,
        "enable_simple_rag": simple_rag_enabled,
        "enable_keyword_search": keyword_search_enabled,
        "enable_secondary_recall": secondary_recall_enabled,
        "enable_oss_url": oss_url_enabled,
        "page_image_source": page_image_source,
        "cache_hit": cache_hit,
        "timings_ms": {
            "build_context": _t_build_ms,
            "oss_url_attach": _t_attach_ms,
            "total": _t_total_ms,
        },
    }


@router.post("/recall", summary="召回问答（返回检索结果，不经过 LLM）")
def recall_search(
    body: RecallRequest,
    current_user=Depends(get_current_user),
):
    """根据切块规则选择不同知识库进行检索召回：
    - HrRAG：多级索引（L1→L2→合并），返回条款+表格候选
    - SimpleRAG：简单 RAG 向量检索，返回 SimpleRAG 分块候选
    """
    if wiki_requested(body):
        from app.wiki_api import context_response
        return context_response(body, recall=True)

    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="查询内容不能为空")

    from retrieval.retriever import (
        get_kb, _resolve_standard_code, _resolve_standard_filter, _expand_query,
        _merge_layer2_results, _build_semantic_query,
        _apply_overlap_boost, _apply_structural_penalty,
        _handle_toc_secondary_search,
    )
    from retrieval.query_parser import parse_query
    from retrieval.layer1 import search_layer1
    from retrieval.layer2 import search_layer2
    from knowledge_base.simple_rag import search_simple_rag
    from vector_store import get_vector_store
    from config import SIMPLE_RAG_COLLECTION
    # 知识库作用域（对外接口口径：空 kb_id → 系统默认知识库）
    from app.kb_registry import resolve_api_scope
    kb_scope = resolve_api_scope(body.kb_id)
    _kb_suffix = kb_scope.suffix
    _embed_model = kb_scope.embed_model

    kb = get_kb(_kb_suffix)
    entities = parse_query(query)
    filter_standard, filter_meta = _resolve_standard_filter(entities, kb)

    # 语义查询提取（剥离标准号与结构化标签，消除嵌入污染）
    semantic_query = _build_semantic_query(query, filter_standard)

    if body.method == "SimpleRAG":
        # 仅使用 SimpleRAG 检索（使用语义查询）
        simple_store = get_vector_store(None, collection_name=SIMPLE_RAG_COLLECTION, suffix=_kb_suffix)
        candidates = search_simple_rag(
            semantic_query, filter_standard_code=filter_standard, vector_store=simple_store,
            embed_model=_embed_model,
        )
        # 后处理：精确匹配加权 + 结构元素降权
        _apply_overlap_boost(candidates, semantic_query)
        _apply_structural_penalty(candidates)
        candidates.sort(key=lambda x: x["score"], reverse=True)
        # 目录块二次检索
        candidates = _handle_toc_secondary_search(
            semantic_query, candidates, filter_standard, simple_store,
            kb=kb, embed_model=_embed_model,
        )
        results = []
        for i, c in enumerate(candidates[:body.top_k]):
            meta = c.get("meta", {})
            results.append({
                "rank": i + 1,
                "score": round(c.get("score", 0), 4),
                "text": c.get("text", ""),
                "standard_code": meta.get("standard_code", ""),
                "clause_id": meta.get("clause_id", ""),
                "table_id": meta.get("table_id", ""),
                "page_num": meta.get("page_num", 0),
                "page_label": meta.get("page_label", ""),
                "file_name": meta.get("file_name", ""),
                "kb_source": "SimpleRAG",
                "overlap_score": round(c.get("overlap_score", 0), 3),
            })
        return {
            "query": query,
            "semantic_query": semantic_query,
            "method": "SimpleRAG",
            "kb_id": kb_scope.id,
            "total": len(results),
            "results": results,
        }

    # HrRAG 多级索引检索（使用语义查询）
    main_store = get_vector_store(None, collection_name="pvc_u_clauses", suffix=_kb_suffix)
    hint = search_layer1(kb, entities)
    query_variants = _expand_query(semantic_query)
    all_candidates: list[list[dict]] = []
    for qv in query_variants:
        _, candidates = search_layer2(
            qv, kb=kb, filter_meta=filter_meta, hint=hint, vector_store=main_store,
            embed_model=_embed_model,
        )
        if candidates:
            all_candidates.append(candidates)
    _, l2_candidates = _merge_layer2_results(query, all_candidates, hint)

    if filter_standard and l2_candidates:
        _allowed_std = (set(filter_standard)
                        if isinstance(filter_standard, (list, tuple, set))
                        else {filter_standard})
        l2_candidates = [
            c for c in l2_candidates
            if c.get("meta", {}).get("standard_code") in _allowed_std
        ]

    # 后处理：精确匹配加权 + 结构元素降权
    _apply_overlap_boost(l2_candidates, semantic_query)
    _apply_structural_penalty(l2_candidates)
    l2_candidates.sort(key=lambda x: x["score"], reverse=True)

    # 目录块二次检索
    l2_candidates = _handle_toc_secondary_search(
        semantic_query, l2_candidates, filter_standard, main_store,
        kb=kb, embed_model=_embed_model,
    )

    results = []
    for i, c in enumerate(l2_candidates[:body.top_k]):
        meta = c.get("meta", {})
        results.append({
            "rank": i + 1,
            "score": round(c.get("score", 0), 4),
            "text": c.get("text", ""),
            "standard_code": meta.get("standard_code", ""),
            "clause_id": meta.get("clause_id", ""),
            "table_id": meta.get("table_id", ""),
            "page_num": meta.get("page_num", 0),
            "page_label": meta.get("page_label", ""),
            "file_name": meta.get("file_name", ""),
            "kb_source": "HrRAG多级索引",
            "overlap_score": round(c.get("overlap_score", 0), 3),
        })
    return {
        "query": query,
        "semantic_query": semantic_query,
        "method": "HrRAG",
        "kb_id": kb_scope.id,
        "total": len(results),
        "results": results,
    }


# ─── 知识库注册管理（多知识库独立存储）─────────────────────────────
class KbCreateRequest(BaseModel):
    """新建知识库：名字（中英文）、调用 ID（仅英文+下划线）、Embedding 模型友好名、类别。"""
    name: str
    kb_id: str
    embed_display: str
    # 知识库类别（动态注册表 id）：决定解析切块规则；空 → 默认 standard_files
    category: str = "standard_files"


class KbRenameRequest(BaseModel):
    """改名：仅名字可改，ID 与 Embedding 模型不可变更。"""
    name: str


class KbActiveRequest(BaseModel):
    """切换活跃知识库（影响管理/构建/评测链路与网页问答默认库）。"""
    kb_id: str


@router.get("/registry", summary="知识库列表（含活跃库与可选 Embedding 模型）")
def list_kb_registry(current_user=Depends(get_current_user)):
    """返回全部知识库、当前活跃库 ID、以及新建时可选的 Embedding 模型列表。"""
    from app import kb_registry, doc_categories
    kbs = kb_registry.list_kbs()
    active_id = kb_registry.get_active_id()
    for e in kbs:
        e["active"] = (e.get("id") == active_id)
    return {
        "kbs": kbs,
        "active": active_id,
        "embed_models": kb_registry.available_embed_models(),
        # 动态类别注册表（含内置/自定义、展示名）：前端新建库下拉与类别管理共用
        "categories": doc_categories.list_categories(),
        # 降级快照标记：KV 读取失败时列表回退为仅含内置库的种子列表（可能缺失用户库）。
        # 前端据此跳过应用，避免把会话选库误重置回默认库。
        "degraded": kb_registry.last_load_degraded(),
    }


@router.post("/registry", summary="新建知识库（PolarDB 统一建表）")
def create_kb_registry(body: KbCreateRequest, current_user=Depends(get_current_user)):
    """校验 → PolarDB 统一建向量表（主表 + SimpleRAG 表）→ 注册表落库。

    图谱随后缀天然隔离（KV 惰性写入，无需预建）；图片溯源为全库共用 OTS 资源。
    """
    from app import kb_registry
    try:
        entry = kb_registry.create_kb(body.name, body.kb_id, body.embed_display, body.category)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[kb-registry] 新建知识库失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"新建知识库失败：{e}")
    return {"ok": True, "kb": entry}


@router.patch("/registry/{kb_id}", summary="知识库改名")
def rename_kb_registry(kb_id: str, body: KbRenameRequest, current_user=Depends(get_current_user)):
    """仅允许修改知识库名字；ID 与 Embedding 模型不可变更。"""
    from app import kb_registry
    try:
        entry = kb_registry.rename_kb(kb_id, body.name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "kb": entry}


# ─── 文件类别注册表（动态类别：管理员可新建/编辑/删除）─────────────────────
class DocCategoryRequest(BaseModel):
    """类别新建/改名：仅展示名（label），id 由系统生成且不可变。"""
    label: str


@router.get("/doc-categories", summary="文件类别列表（全体登录用户）")
def list_doc_categories(current_user=Depends(get_current_user)):
    """动态类别注册表：内置（标准文件/品牌手册）在前，自定义追加在后。"""
    from app import doc_categories
    return {"categories": doc_categories.list_categories()}


@router.post("/doc-categories", summary="新建文件类别（管理员）")
def create_doc_category(body: DocCategoryRequest, current_user=Depends(require_admin)):
    from app import doc_categories
    try:
        cat = doc_categories.create_category(body.label)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "category": cat}


@router.put("/doc-categories/{cat_id}", summary="文件类别改名（管理员）")
def update_doc_category(cat_id: str, body: DocCategoryRequest,
                        current_user=Depends(require_admin)):
    """内置类别亦可改名；id 不可变，改名即时生效于列表/筛选/对外 sourceType。"""
    from app import doc_categories
    try:
        cat = doc_categories.update_category(cat_id, body.label)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"类别不存在: {cat_id}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "category": cat}


@router.delete("/doc-categories/{cat_id}", summary="删除文件类别（管理员）")
def delete_doc_category(cat_id: str, current_user=Depends(require_admin)):
    """仅自定义类别可删；不迁移存量数据，引用处展示回退类别 id 原文。"""
    from app import doc_categories
    try:
        doc_categories.delete_category(cat_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"类别不存在: {cat_id}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "id": cat_id}


class KbSearchRefsRequest(BaseModel):
    """检索路由整体替换：refs 每项 {kb_id, codes}（文档级白名单引用，零数据搬运）。"""
    refs: list[dict] = []


@router.get("/registry/{kb_id}/search-refs", summary="知识库检索路由列表")
def get_kb_search_refs(kb_id: str, current_user=Depends(get_current_user)):
    """返回该库的检索路由（kb_name 联表透出）；源库已删除时 kb_name 为空串。"""
    from app import kb_registry
    if not kb_registry.get_entry(kb_id):
        raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    refs = []
    for r in kb_registry.get_search_refs(kb_id):
        src = kb_registry.get_entry(r["kb_id"]) or {}
        refs.append({"kb_id": r["kb_id"], "kb_name": src.get("name", ""), "codes": r["codes"]})
    return {"refs": refs}


@router.put("/registry/{kb_id}/search-refs", summary="整体替换知识库检索路由")
def set_kb_search_refs(kb_id: str, body: KbSearchRefsRequest, current_user=Depends(get_current_user)):
    """整体替换路由配置（同源库多条合并去重）；校验失败 → 400。"""
    from app import kb_registry
    try:
        entry = kb_registry.set_search_refs(kb_id, body.refs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "kb": entry}


@router.get("/registry/active", summary="获取当前活跃知识库")
def get_active_kb(current_user=Depends(get_current_user)):
    from app import kb_registry
    entry = kb_registry.get_active_entry() or {}
    return {"active": kb_registry.get_active_id(), "kb": entry}


@router.post("/registry/active", summary="切换活跃知识库")
def set_active_kb(body: KbActiveRequest, current_user=Depends(get_current_user)):
    """切换全局活跃库：同步 Embedding 模型并失效相关缓存（管理/构建/评测/网页问答）。"""
    from app import kb_registry
    try:
        entry = kb_registry.set_active(body.kb_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "active": body.kb_id, "kb": entry}


@router.get("/files", summary="知识库文件清单（文件名 + 下载链接）")
def list_kb_files(
    kb_id: str = Query("", description="知识库 ID；为空时指向系统默认知识库"),
    current_user=Depends(get_current_user),
):
    """输入知识库 ID，输出该库全部文档的文件名与下载链接。

    - 链接优先级：OSS 现场重签直链（url_type=oss_signed，免 Token 直接下载，
      有效期取 OSS_SIGNED_URL_EXPIRES 默认 1 年）→ 存量 oss_url → 后端下载
      接口相对路径（url_type=download_api，需拼服务地址前缀并携带 Bearer Token）；
    - 文档口径与 GET /documents 列表一致：按 standard_code 去重、排除 UPLOAD 伪条目；
    - kb_id 为空 → 系统默认知识库（当前活跃库，与 /context 接口契约一致）；kb_id 不存在 → 404。
    """
    from app import kb_registry
    from urllib.parse import quote

    kb_id = (kb_id or "").strip()
    if kb_id:
        kb_entry = kb_registry.get_entry(kb_id)
        if not kb_entry:
            raise HTTPException(status_code=404, detail=f"知识库不存在: {kb_id}")
    else:
        kb_entry = kb_registry.get_active_entry() or kb_registry.get_entry(kb_registry.DEFAULT_KB_ID) or {}
        kb_id = kb_entry.get("id", "")

    entries = _load_registry_scoped(kb_id)
    files: list[dict] = []
    seen: set[str] = set()
    for e in entries:
        code = e.get("standard_code", "")
        # 与文档列表同口径：跳过空 code / UPLOAD 伪条目，同 code 去重
        if not code or code.startswith("UPLOAD") or code in seen:
            continue
        seen.add(code)
        file_path_raw = e.get("file_path", "")
        file_name = Path(file_path_raw).name if file_path_raw else f"{code}.pdf"
        # 链接：OSS 现场重签直链优先（存量 oss_url 可能已过期），无 OSS 时回退后端下载接口
        url = ""
        url_type = ""
        if e.get("oss_url") or e.get("oss_key"):
            url = _fresh_oss_url(e) or e.get("oss_url", "")
            url_type = "oss_signed" if url else ""
        if not url:
            url = f"/api/kb/document/download?code={quote(code)}&kb_id={quote(kb_id)}"
            url_type = "download_api"
        files.append({
            "standard_code": code,
            "file_name": file_name,
            "title": e.get("title", ""),
            "url": url,
            "url_type": url_type,
        })
    return {
        "kb_id": kb_id,
        "kb_name": kb_entry.get("name", ""),
        "total": len(files),
        "files": files,
    }


# ─── 页面图片批量提取 ───────────────────────────────────────────────────

class ExtractPageImagesRequest(BaseModel):
    codes: list[str] = []  # 空=全部已构建文档
    dpi: int = 150


@router.post("/extract-page-images", summary="批量提取页面图片到 OSS")
def extract_page_images(
    body: ExtractPageImagesRequest,
    current_user=Depends(get_current_user),
):
    """批量将指定文档的页面渲染为 JPEG 并上传 OSS（后台线程池执行）。

    codes 为空时提取所有已构建文档的全部页面。
    进度通过 GET /extract-page-images/status 轮询。
    """
    from knowledge_base import page_image_service as _pis
    status = _pis.get_extract_status()
    if status.get("running"):
        raise HTTPException(status_code=409, detail="已有批量提取进行中")

    import threading
    t = threading.Thread(
        target=_pis.extract_all_pages,
        args=(body.codes,),
        kwargs={"dpi": body.dpi, "max_concurrent": PAGE_IMAGE_MAX_CONCURRENT},
        daemon=True,
    )
    t.start()
    return {"ok": True, "message": "批量提取已启动"}


@router.get("/extract-page-images/status", summary="页面图片提取进度")
def get_extract_page_images_status(current_user=Depends(get_current_user)):
    from knowledge_base import page_image_service as _pis
    return _pis.get_extract_status()


class PageHighlightRequest(BaseModel):
    standard_code: str = ""
    page_num: int = 0
    chunk_text: str = ""
    kb_id: str = ""  # 知识库作用域（与问答接口同口径：空 → 系统默认知识库）


@router.post("/page-image/highlight", summary="计算溯源图片高亮区域（chunk 文本 ↔ PDF 行坐标匹配）")
def page_image_highlight(body: PageHighlightRequest, current_user=Depends(get_current_user)):
    """零 VLM 高亮：解析源 PDF 文本层坐标，与检索上下文 chunk 文本归一化匹配，
    返回页面百分比坐标红框列表 [{x0,y0,x1,y1}]（0-100）。

    无命中/源 PDF 不可用时返回空列表，前端表现为不高亮。
    """
    from knowledge_base import page_image_service as _pis
    # 知识库作用域（对外接口口径：空 kb_id → 系统默认知识库），保证非活跃库文档也能解析源 PDF
    from app.kb_registry import resolve_api_scope
    kb_scope = resolve_api_scope(body.kb_id)
    boxes = _pis.compute_page_highlight(
        body.standard_code, body.page_num, body.chunk_text, kb_suffix=kb_scope.suffix,
    )
    return {"ok": True, "boxes": boxes}


@router.post("/extract-page-images/pause", summary="暂停页面图片提取")
def pause_extract_page_images(current_user=Depends(get_current_user)):
    from knowledge_base import page_image_service as _pis
    _pis.pause_extract()
    return {"ok": True, "message": "已暂停"}


@router.post("/extract-page-images/resume", summary="恢复页面图片提取")
def resume_extract_page_images(current_user=Depends(get_current_user)):
    from knowledge_base import page_image_service as _pis
    _pis.resume_extract()
    return {"ok": True, "message": "已恢复"}


@router.post("/extract-page-images/cancel", summary="终止页面图片提取")
def cancel_extract_page_images(current_user=Depends(get_current_user)):
    from knowledge_base import page_image_service as _pis
    _pis.cancel_extract()
    return {"ok": True, "message": "已终止"}


@router.get("/page-image/{standard_code}/{page_num}", summary="按需获取某分块的页面图片签名 URL")
def get_page_image(
    standard_code: str,
    page_num: int,
    current_user=Depends(get_current_user),
):
    """按需获取某标准某页的图片 OSS 签名 URL。

    仅返回已缓存的图片（allow_lazy=False），不触发下载/渲染/上传。
    前端点击某分块的“查看图片”按钮时调用。
    """
    import config as _cfg
    if not _cfg.PAGE_IMAGE_ENABLED:
        raise HTTPException(status_code=404, detail="页面图片功能未开启")

    try:
        from knowledge_base.page_image_service import get_page_image_url
        url = get_page_image_url(standard_code, page_num, allow_lazy=False)
        if not url:
            raise HTTPException(status_code=404, detail="该页图片尚未缓存，请先执行批量提取")
        return {
            "url": url,
            "page_num": page_num,
            "page_label": str(page_num),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"获取页面图片失败 {standard_code} p.{page_num}: {e}")
        raise HTTPException(status_code=404, detail=f"获取图片失败: {e}")


@router.get("/page-image/{safe_code}/{filename}", summary="本地存储页面图片（HMAC 签名公开端点）")
def get_local_page_image(safe_code: str, filename: str, exp: str = "", sig: str = ""):
    """本地存储模式（PAGE_IMAGE_STORAGE=local）图片分发：

    <img> 无法携带 Bearer 头 → 公开端点，校验 exp+sig（HMAC-SHA256(JWT_SECRET, path|exp)）
    后返回 JPEG；非法/过期签名 403，文件不存在 404。带浏览器缓存头减少重复请求。
    """
    from fastapi.responses import Response
    from knowledge_base.page_image_service import (
        verify_local_image_signature, read_local_page_image,
    )
    if ".." in safe_code or not filename.endswith(".jpg"):
        raise HTTPException(status_code=404, detail="图片不存在")
    try:
        page_num = int(filename[:-4])
    except ValueError:
        raise HTTPException(status_code=404, detail="图片不存在")
    if page_num < 1 or not verify_local_image_signature(safe_code, filename, exp, sig):
        raise HTTPException(status_code=403, detail="签名无效或已过期")
    data = read_local_page_image(safe_code, page_num)
    if not data:
        raise HTTPException(status_code=404, detail="图片不存在")
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=86400"})


class ReSignPageImageRequest(BaseModel):
    url: str


def _page_image_prefix() -> str:
    """页面图片对象的 OSS key 前缀（含结尾 '/'），与 page_image_service.OSS_PREFIX 联动。"""
    try:
        from knowledge_base.page_image_service import OSS_PREFIX
        return f"{OSS_PREFIX}/"
    except Exception:
        return "hrrag-pages/"


def _resign_stored_image_url(raw_url: str) -> str:
    """历史消息加载时主动重签图片直链（纯本地 sign_url，不做 object_exists 网络校验）。

    evidence_json 存的是问答时生成的临时签名 URL（页面图片/快照默认 7 天过期），
    查看历史时可能已过期导致图片裂开。此处在返回历史消息前用当前凭证刷新，
    使溯源图片「持久可见」，不再依赖前端 <img onError> 二次重签（该链路在
    知识库管理迭代后不稳定）。

    key 前缀路由与 re_sign_page_image / _delete_physical_file 一致：
      hrrag-upload/ → 上传专用 bucket；{OSS_PREFIX}/ → 页面图片 bucket；
      其余（PROD/STANDARD_FILE/ 快照等）→ 主 bucket。

    任何异常/无法解析时原样返回 raw_url（前端仍可回退 onError 重签），绝不抛出。
    """
    if not raw_url or not isinstance(raw_url, str):
        return raw_url
    try:
        # 本地存储图片 URL（/api/kb/page-image/…，相对路径无 scheme）→ 本地重签
        from knowledge_base.page_image_service import (
            resign_local_image_url, LOCAL_IMAGE_URL_PREFIX,
        )
        if LOCAL_IMAGE_URL_PREFIX in raw_url:
            return resign_local_image_url(raw_url) or raw_url
        from urllib.parse import urlparse, unquote
        parsed = urlparse(raw_url)
        # 仅处理 OSS 签名直链（http/https）；data URI 等原样返回
        if parsed.scheme not in ("http", "https"):
            return raw_url
        key = unquote(parsed.path).lstrip("/")
        if not key:
            return raw_url
        if key.startswith(_UPLOAD_OSS_PREFIX):
            bucket = _get_oss_bucket(upload=True)
        elif key.startswith(_page_image_prefix()):
            from knowledge_base.page_image_service import _get_page_image_bucket
            bucket = _get_page_image_bucket()
        else:
            bucket = _get_oss_bucket()
        if bucket is None:
            return raw_url
        new_url = bucket.sign_url("GET", key, _OSS_URL_EXPIRES(), slash_safe=True)
        return new_url or raw_url
    except Exception as e:
        logger.debug(f"[history-resign] 重签失败（保留原 URL）: {e}")
        return raw_url


def resign_evidence_image_urls(evidence: dict | None) -> dict | None:
    """就地刷新 evidence 中所有溯源图片的签名 URL（历史加载专用）。

    遍历 candidates_with_images[].page_images[].url 与顶层 page_images[].url，
    用当前凭证重签（纯本地计算，无网络往返），使过期直链恢复可用。
    异常静默降级，绝不影响历史消息主流程。传入的 evidence 为 json.loads 产物，
    就地修改不会污染数据库原始数据。
    """
    if not isinstance(evidence, dict):
        return evidence
    try:
        cwi = evidence.get("candidates_with_images")
        if isinstance(cwi, list):
            for cand in cwi:
                if not isinstance(cand, dict):
                    continue
                pis = cand.get("page_images")
                if isinstance(pis, list):
                    for img in pis:
                        if isinstance(img, dict) and img.get("url"):
                            img["url"] = _resign_stored_image_url(img["url"])
        top_pis = evidence.get("page_images")
        if isinstance(top_pis, list):
            for img in top_pis:
                if isinstance(img, dict) and img.get("url"):
                    img["url"] = _resign_stored_image_url(img["url"])
    except Exception as e:
        logger.debug(f"[history-resign] evidence 图片重签跳过: {e}")
    return evidence


@router.post("/page-image/re-sign", summary="重新签名历史溯源图片 URL（过期后自动刷新）")
def re_sign_page_image(
    body: ReSignPageImageRequest,
    current_user=Depends(get_current_user),
):
    """解析历史回答中已过期的 OSS 签名 URL，按对象前缀选择 bucket 重新签名。

    前端 <img onerror> 降级调用：历史记录中固化的签名 URL 过期（默认 7 天）
    导致图片无法展示时，解析 URL 中的 OSS key → 重新签名 → 返回新 URL，
    无需重新提问。key 前缀规则与 _delete_physical_file 一致：
      hrrag-upload/ → 上传专用 bucket；{OSS_PREFIX}/ → 页面图片 bucket；
      其余（PROD/STANDARD_FILE/ 快照等）→ 主 bucket。
    """
    try:
        # 本地存储图片 URL（/api/kb/page-image/…）→ 校验文件存在后本地重签
        from knowledge_base.page_image_service import (
            resign_local_image_url, LOCAL_IMAGE_URL_PREFIX,
        )
        if LOCAL_IMAGE_URL_PREFIX in (body.url or ""):
            new_url = resign_local_image_url(body.url)
            if not new_url:
                raise HTTPException(status_code=404, detail="本地图片不存在或已清理，请重新提问获取最新图片")
            return {"url": new_url, "key": new_url.split("?")[0]}
        from urllib.parse import urlparse, unquote
        parsed = urlparse(body.url)
        key = unquote(parsed.path).lstrip("/")
        if not key:
            raise HTTPException(status_code=404, detail="无法从 URL 解析对象 key")
        if key.startswith(_UPLOAD_OSS_PREFIX):
            bucket = _get_oss_bucket(upload=True)
        elif key.startswith(_page_image_prefix()):
            from knowledge_base.page_image_service import _get_page_image_bucket
            bucket = _get_page_image_bucket()
        else:
            bucket = _get_oss_bucket()
        if bucket is None:
            raise HTTPException(status_code=503, detail="OSS 未配置，无法重新签名")
        # 对象存在性校验：外部 OCR 更新可能导致旧 pageKey 指向的对象已被删除/更换，
        # 此时不再签名（避免前端拿到 404 URL 无限重试），等待后台刷新映射后走新 pageKey
        if not bucket.object_exists(key):
            logger.info(f"重签页面图片跳过：对象不存在 {key}")
            raise HTTPException(status_code=404, detail="对象不存在或已更新，请重新提问获取最新图片")
        new_url = bucket.sign_url("GET", key, _OSS_URL_EXPIRES(), slash_safe=True)
        if not new_url:
            raise HTTPException(status_code=500, detail="签名失败")
        return {"url": new_url, "key": key}
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"重签页面图片 URL 失败: {e}")
        raise HTTPException(status_code=500, detail=f"重签失败: {e}")


# ─── OTS 页面快照映射（图片溯源数据源）─────────────────────────────────────

@router.get("/page-snapshot/stats", summary="OTS 快照映射缓存统计")
def get_page_snapshot_stats(current_user=Depends(get_current_user)):
    """返回当前快照映射缓存统计（文档数 / 页数 / 数据源模式）。"""
    from knowledge_base.page_snapshot_service import get_snapshot_map_stats
    return get_snapshot_map_stats()


@router.post("/page-snapshot/refresh", summary="刷新 OTS 快照映射缓存")
def refresh_page_snapshot_map(current_user=Depends(get_current_user)):
    """全表扫描 t_document_page_snapshot 重建 {docId:{pageSeq:pageKey}} 并回写 KV。"""
    from knowledge_base.page_snapshot_service import refresh_snapshot_map
    return refresh_snapshot_map()


# ─── PolarDB 历史图片清理 ─────────────────────────────────────────────────

class CleanPageImagesRequest(BaseModel):
    dry_run: bool = True  # True=仅统计不写回；False=实际清空并回写


@router.post("/clean-page-images", summary="清理 PolarDB 中残留的 base64 页面图片")
def clean_page_images(
    body: CleanPageImagesRequest,
    current_user=Depends(get_current_user),
):
    """清理早期版本残留在应用库 KV（page_index_doc:*）中的 base64 页面图片数据。

    dry_run=True（默认）仅统计残留条数与体积；确认后传 dry_run=False 实际清理。
    """
    from knowledge_base.page_index import clean_polardb_page_images
    try:
        return clean_polardb_page_images(dry_run=body.dry_run)
    except Exception as e:
        logger.warning(f"清理 PolarDB 页面图片失败: {e}")
        raise HTTPException(status_code=500, detail=f"清理失败: {e}")
