# -*- coding: utf-8 -*-
"""文件类别注册表（动态类别，管理员可新建/编辑/删除）。

替代原先写死的 standard_files / brand_manual 二值类别体系：

- 内置类别：standard_files（标准文件）/ brand_manual（品牌手册）首次读取时播种；
  内置类别 id 不可删除（解析管线与 Wiki 品牌车道深度依赖 brand_manual id），
  但展示名（label）允许管理员修改；
- 自定义类别：id 自动生成（cat_xxxxxxxx，ASCII 安全），label 可编辑、id 不可变；
  自定义类别知识库的解析切块自动走标准条款链路（build_kb 分流仅识别 brand_manual）；
- 持久化：应用库 KV（feature_flags.set_str_setting，键 doc_categories_v1，
  按部署环境隔离），多副本一致、重启保留；KV 不可用时降级进程内存；
- 删除类别不迁移存量数据：引用该类别的文件/知识库展示时回退类别 id 原文，
  前端删除前需 confirm 警告；
- 兜底：任何读取异常 → 回退内置两类别，保证列表/筛选/打标链路永不中断。
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

_KV_KEY = "doc_categories_v1"
_CACHE_TTL = 5.0
MAX_CATEGORIES = 50
MAX_LABEL_LEN = 20
DEFAULT_CATEGORY_ID = "standard_files"

# 内置类别（id 不可删除；label 可改名）。顺序即展示顺序，自定义类别追加在后。
BUILTIN_CATEGORIES = (
    {"id": "standard_files", "label": "标准文件", "builtin": True},
    {"id": "brand_manual", "label": "品牌手册", "builtin": True},
)
_BUILTIN_IDS = tuple(c["id"] for c in BUILTIN_CATEGORIES)

_ID_RE = re.compile(r"^[A-Za-z0-9_]{1,40}$")

_lock = threading.RLock()   # 可重入：写操作持锁调用 _load（其内部亦加锁）
_cache: list[dict] | None = None
_cache_ts: float = 0.0
_mem: list[dict] | None = None   # KV 不可用时的进程内存降级副本


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_kv(key: str) -> str | None:
    try:
        from retrieval.feature_flags import get_str_setting
        return get_str_setting(key, "") or None
    except Exception as e:
        logger.debug(f"[doc-categories] KV 读取 {key} 失败: {e}")
        return None


def _write_kv(key: str, value: str) -> bool:
    try:
        from retrieval.feature_flags import set_str_setting
        return bool(set_str_setting(key, value))
    except Exception as e:
        logger.warning(f"[doc-categories] KV 写入 {key} 失败（降级内存）: {e}")
        return False


def _seed() -> list[dict]:
    now = _now_iso()
    out = []
    for c in BUILTIN_CATEGORIES:
        item = dict(c)
        item.setdefault("created_at", now)
        item.setdefault("updated_at", now)
        out.append(item)
    return out


def _norm_list(data) -> list[dict] | None:
    """校验并归一化存储结构：内置类别恒在列首（缺失补齐、label 以存储为准），
    自定义条目须 id 合法且 label 非空；损坏返回 None。"""
    if not isinstance(data, list):
        return None
    by_id: dict[str, dict] = {}
    for e in data:
        if not isinstance(e, dict):
            continue
        cid = (e.get("id") or "").strip()
        label = (e.get("label") or "").strip()
        if not cid or not _ID_RE.match(cid) or not label:
            continue
        if cid in by_id:
            continue
        by_id[cid] = {
            "id": cid,
            "label": label[:MAX_LABEL_LEN],
            "builtin": cid in _BUILTIN_IDS,
            "created_at": e.get("created_at") or _now_iso(),
            "updated_at": e.get("updated_at") or _now_iso(),
        }
    out: list[dict] = []
    for b in BUILTIN_CATEGORIES:
        out.append(by_id.pop(b["id"], None) or next(
            x for x in _seed() if x["id"] == b["id"]))
    out.extend(by_id.values())
    return out


def _load() -> list[dict]:
    """读类别列表：进程缓存（短 TTL）→ KV → 内存降级 → 内置种子。"""
    global _cache, _cache_ts, _mem
    now = time.monotonic()
    if _cache is not None and now - _cache_ts < _CACHE_TTL:
        return _cache
    with _lock:
        if _cache is not None and time.monotonic() - _cache_ts < _CACHE_TTL:
            return _cache
        raw = _read_kv(_KV_KEY)
        if raw:
            try:
                norm = _norm_list(json.loads(raw))
            except Exception:
                norm = None
            if norm:
                _cache, _cache_ts = norm, time.monotonic()
                return _cache
            logger.warning("[doc-categories] KV 数据损坏，回退内置类别")
        if _mem is not None:
            _cache, _cache_ts = _mem, time.monotonic()
            return _cache
        seeded = _seed()
        # 首次播种写 KV（失败则留内存降级，不阻断读取）
        if _write_kv(_KV_KEY, json.dumps(seeded, ensure_ascii=False)):
            _cache, _cache_ts = seeded, time.monotonic()
        else:
            _mem = seeded
            _cache, _cache_ts = seeded, time.monotonic()
        return _cache


def _save(cats: list[dict]) -> None:
    global _cache, _cache_ts, _mem
    if not _write_kv(_KV_KEY, json.dumps(cats, ensure_ascii=False)):
        _mem = cats
    _cache, _cache_ts = cats, time.monotonic()


def list_categories() -> list[dict]:
    """全部类别（内置在前）：[{id, label, builtin, created_at, updated_at}]。"""
    return [dict(c) for c in _load()]


def category_ids() -> set[str]:
    """合法类别 id 集合（供库注册/文档打标/筛选校验）。异常回退内置两类别。"""
    try:
        return {c["id"] for c in _load()}
    except Exception as e:
        logger.warning(f"[doc-categories] 读取类别失败，回退内置类别: {e}")
        return set(_BUILTIN_IDS)


def label_of(cat_id: str) -> str:
    """类别 id → 展示名；空 → 空串；未知（已删除）→ 原样返回 id。"""
    c = (cat_id or "").strip()
    if not c:
        return ""
    try:
        for item in _load():
            if item["id"] == c:
                return item["label"]
    except Exception:
        pass
    return c


def _check_label(label: str, cats: list[dict], exclude_id: str = "") -> str:
    label = (label or "").strip()
    if not label:
        raise ValueError("类别名称不能为空")
    if len(label) > MAX_LABEL_LEN:
        raise ValueError(f"类别名称最长 {MAX_LABEL_LEN} 个字符")
    for c in cats:
        if c["id"] != exclude_id and c["label"] == label:
            raise ValueError(f"类别名称已存在: {label}")
    return label


def create_category(label: str) -> dict:
    """新建自定义类别：id 自动生成（cat_xxxxxxxx），label 唯一。"""
    with _lock:
        cats = [dict(c) for c in _load()]
        label = _check_label(label, cats)
        if len(cats) >= MAX_CATEGORIES:
            raise ValueError(f"类别数量已达上限（{MAX_CATEGORIES}）")
        now = _now_iso()
        item = {
            "id": f"cat_{uuid.uuid4().hex[:8]}",
            "label": label,
            "builtin": False,
            "created_at": now,
            "updated_at": now,
        }
        cats.append(item)
        _save(cats)
        logger.info(f"[doc-categories] 新建类别 {item['id']}（{label}）")
        return dict(item)


def update_category(cat_id: str, label: str) -> dict:
    """改名（内置类别亦可改名）：id 不可变，label 唯一。"""
    cid = (cat_id or "").strip()
    with _lock:
        cats = [dict(c) for c in _load()]
        target = next((c for c in cats if c["id"] == cid), None)
        if target is None:
            raise KeyError(cid)
        target["label"] = _check_label(label, cats, exclude_id=cid)
        target["updated_at"] = _now_iso()
        _save(cats)
        logger.info(f"[doc-categories] 类别改名 {cid} → {target['label']}")
        return dict(target)


def delete_category(cat_id: str) -> None:
    """删除自定义类别；内置类别不可删除（解析管线/品牌车道依赖其 id）。

    不迁移存量数据：引用该类别的文件/知识库展示时回退类别 id 原文。
    """
    cid = (cat_id or "").strip()
    if cid in _BUILTIN_IDS:
        raise ValueError("内置类别不可删除（标准文件/品牌手册为系统解析链路依赖）")
    with _lock:
        cats = [dict(c) for c in _load()]
        target = next((c for c in cats if c["id"] == cid), None)
        if target is None:
            raise KeyError(cid)
        cats = [c for c in cats if c["id"] != cid]
        _save(cats)
        logger.info(f"[doc-categories] 删除类别 {cid}（{target['label']}）")