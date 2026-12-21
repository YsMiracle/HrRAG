# -*- coding: utf-8 -*-
"""知识库注册中心：多知识库独立存储的权威元数据源。

════════════════════════════════════════════════════════════════════
设计要点
- 每个知识库（KB）拥有独立存储命名空间：PolarDB 向量表（pvc_u_clauses{sfx} /
  pvc_u_simple{sfx}）、page_index 分片文件与云端 KV、图谱（knowledge_graph{sfx}.json
  及 KV 分片 graph_rag_meta{sfx}/graph_rag_data{sfx}:）、registry/doc_meta/manifest
  等元数据 KV，全部以 suffix 隔离（suffix 与既有 v3/v4 版本后缀机制同源）。
- 图片溯源为所有知识库共用的 OTS 资源，不按库隔离。
- 种子库：base_v4（综合知识库 v4，通用文本向量-v4，suffix="_v4"）与
  base_v3（综合知识库v3，通用文本向量-v3，suffix=""），与存量数据零迁移对齐。
- 新建库 suffix = "_{id}"，创建时同步在 PolarDB 统一建表（主表 + SimpleRAG 表）。
- 注册表与活跃库持久化于应用库 KV（kb_registry_v1），多副本共享；进程内 5s TTL
  缓存降低读放大；KV 不可用时降级为内存种子数据，保证检索链路永不中断。
- Embedding 模型以「友好名」登记（如 通用文本向量-v4），实际接口点 ID 按当前
  profile 的 MODEL_OPTIONS 映射解析（UAT/PRO 同友好名自动映射各自端点）。
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_KV_KEY = "kb_registry_v1"
_CACHE_TTL = 5.0
DEFAULT_KB_ID = "base_v4"

# 本地文件镜像：与 KV 双写，作为 KV 瞬时不可用时的恢复源。
# 旧版无镜像且降级时会把种子两库覆盖写回 KV，DB 抖动即可永久丢失
# 用户创建的库（线上「只剩两个知识库」事故根因）；现在：
#   读 = KV → 文件镜像 → 内存种子（绝不落库）；写 = KV + 文件双写。
_MIRROR_FILE = Path(__file__).resolve().parent.parent / "data" / "kb_registry_v1.json"

# 知识库类别：决定解析切块规则（标准文件走国标条款切块；品牌手册走专属 VLM
# 全量文字/表格/索引提取 + 强制 VLM；自定义类别走标准条款切块）。
# 类别注册表已动态化（app/doc_categories.py，管理员可增删改）；
# KB_CATEGORIES 仅作注册表不可用时的内置兜底值域。
KB_CATEGORIES = ("standard_files", "brand_manual")
DEFAULT_CATEGORY = "standard_files"
# id 与类别的强绑定约定：品牌手册专用库固定归为 brand_manual（迁移自动纠正）
_CATEGORY_BY_ID = {"brand_manual": "brand_manual"}


def _valid_category_ids() -> set:
    """动态类别 id 值域（doc_categories 注册表）；读取失败回退内置两类别。"""
    try:
        from app import doc_categories
        ids = doc_categories.category_ids()
        if ids:
            return ids
    except Exception:
        pass
    return set(KB_CATEGORIES)

# 种子知识库：与存量 v3/v4 物理数据（向量表/分片/KV）零迁移对齐
_SEED_KBS = [
    {
        "id": "base_v4", "name": "综合知识库 v4",
        "embed_display": "通用文本向量-v4", "suffix": "_v4", "builtin": True,
        "category": DEFAULT_CATEGORY,
    },
    {
        "id": "base_v3", "name": "综合知识库v3",
        "embed_display": "通用文本向量-v3", "suffix": "", "builtin": True,
        "category": DEFAULT_CATEGORY,
    },
]

# 新建库校验：名字支持中英文/数字/空格/_/-；id 仅英文字母与下划线
_NAME_RE = re.compile(r"^[\u4e00-\u9fa5A-Za-z0-9_\- ]{1,40}$")
_ID_RE = re.compile(r"^[A-Za-z_]+$")

_cache: dict | None = None
_cache_ts: float = 0.0
_degraded: bool = False   # 最近一次 _load 是否因 KV 读取失败降级为种子列表
_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seed_data() -> dict:
    now = _now_iso()
    kbs = []
    for e in _SEED_KBS:
        item = dict(e)
        item.setdefault("created_at", now)
        item.setdefault("updated_at", now)
        kbs.append(item)
    return {"kbs": kbs, "active": DEFAULT_KB_ID}


def _validate_shape(data) -> dict | None:
    if not isinstance(data, dict):
        return None
    kbs = data.get("kbs")
    if not isinstance(kbs, list) or not kbs:
        return None
    ids = {e.get("id") for e in kbs if isinstance(e, dict)}
    if DEFAULT_KB_ID not in ids:
        return None
    return data


def _norm_category(entry: dict) -> str:
    """归一化条目类别：id 强绑定优先；缺失 → 默认类别。

    动态类别体系下保留存量自定义类别 id（不在注册表降级时误重置为默认，
    避免 KV 抖动把自定义类别库洗回 standard_files）；已删除类别由展示层
    回退 id 原文，新建/改类别入口仍按注册表严格校验。
    """
    forced = _CATEGORY_BY_ID.get((entry.get("id") or "").strip())
    if forced:
        return forced
    cat = (entry.get("category") or "").strip()
    return cat or DEFAULT_CATEGORY


def _ensure_categories(data: dict) -> bool:
    """迁移补齐所有条目的 category 字段，返回是否发生了变更（用于决定是否落库）。"""
    changed = False
    for e in data.get("kbs", []):
        if not isinstance(e, dict):
            continue
        cat = _norm_category(e)
        if e.get("category") != cat:
            e["category"] = cat
            changed = True
    return changed


def _mirror_read() -> dict | None:
    """读本地文件镜像；不存在/损坏返回 None（绝不抛异常）。"""
    try:
        if not _MIRROR_FILE.exists():
            return None
        with open(_MIRROR_FILE, "r", encoding="utf-8") as f:
            return _validate_shape(json.load(f))
    except Exception as e:
        logger.warning(f"[kb-registry] 文件镜像读取失败: {e}")
        return None


def _mirror_write(data: dict) -> None:
    """原子写本地文件镜像（tmp + replace，防半截写损坏）；失败仅告警。"""
    try:
        _MIRROR_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _MIRROR_FILE.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, _MIRROR_FILE)
    except Exception as e:
        logger.warning(f"[kb-registry] 文件镜像写入失败（仅 KV 生效）: {e}")


def _reconcile(data: dict) -> bool:
    """种子补齐 + active 校正 + 类别迁移，返回是否发生变更（用于决定是否落库）。"""
    ids = {e.get("id") for e in data["kbs"]}
    changed = False
    for seed in _SEED_KBS:
        if seed["id"] not in ids:
            item = dict(seed)
            item.setdefault("created_at", _now_iso())
            item.setdefault("updated_at", _now_iso())
            data["kbs"].append(item)
            changed = True
    if not data.get("active") or data["active"] not in {e.get("id") for e in data["kbs"]}:
        data["active"] = DEFAULT_KB_ID
        changed = True
    return _ensure_categories(data) or changed


def _load(force: bool = False) -> dict:
    """注册表三级加载：内存 TTL 缓存 → 云端 KV → 本地文件镜像 → 种子兜底（绝不抛异常）。

    降级策略（按 KV 读取状态区分，这是修复核心）：
    - KV 读到有效数据 → 直接使用，并刷新文件镜像；_degraded=False。
    - KV 读取异常（error，DB 抖动/连接池耗尽）→ 文件镜像 → 内存种子；
      **绝不把种子写回 KV**，避免瞬时故障永久覆盖真实注册表。
      镜像命中时数据完整 _degraded=False；仅内存种子时 _degraded=True。
    - KV 查询成功但 key 不存在/数据非法（missing/invalid）→ 文件镜像恢复
      并回写 KV；无镜像才视为首次初始化，种子落库（KV+镜像）。
    前端据 _degraded 跳过应用降级快照，避免会话选库被误重置回默认库。
    """
    global _cache, _cache_ts, _degraded
    now = time.time()
    if not force and _cache is not None and (now - _cache_ts) < _CACHE_TTL:
        return _cache
    with _lock:
        now = time.time()
        if not force and _cache is not None and (now - _cache_ts) < _CACHE_TTL:
            return _cache
        data = None
        kv_status = "error"
        try:
            from app.kb_meta_kv import kv_load_ex
            kv_status, raw = kv_load_ex(_KV_KEY)
            data = _validate_shape(raw)
            if data is None and kv_status == "ok":
                kv_status = "invalid"   # 查询成功但数据形状非法
        except Exception as e:
            kv_status = "error"
            logger.warning(f"[kb-registry] KV 读取异常: {e}")

        if data is not None:
            # KV 有效：补齐/迁移后使用，同步刷新文件镜像
            _degraded = False
            if _reconcile(data):
                try:
                    from app.kb_meta_kv import kv_save
                    kv_save(_KV_KEY, data)
                except Exception as e:
                    logger.debug(f"[kb-registry] 补齐迁移落库失败（仅内存生效）: {e}")
            _mirror_write(data)
        elif kv_status == "error":
            # KV 瞬时不可用：镜像 → 内存种子；绝不回写 KV（防覆盖真实数据）
            data = _mirror_read()
            if data is not None:
                _degraded = False
                _reconcile(data)
                logger.info("[kb-registry] KV 读取异常，已从本地文件镜像加载注册表")
            else:
                data = _seed_data()
                _degraded = True
                logger.warning("[kb-registry] KV 与文件镜像均不可用，降级为内存种子列表（不落库，避免覆盖真实注册表）")
        else:
            # KV 可达但 key 缺失/数据非法：镜像恢复并回写；无镜像才种子初始化落库
            data = _mirror_read()
            if data is not None:
                _degraded = False
                _reconcile(data)
                logger.warning(f"[kb-registry] KV 数据缺失/非法（{kv_status}），已从文件镜像恢复并回写 KV")
                try:
                    from app.kb_meta_kv import kv_save
                    kv_save(_KV_KEY, data)
                except Exception as e:
                    logger.warning(f"[kb-registry] 镜像恢复回写 KV 失败: {e}")
            else:
                data = _seed_data()
                _degraded = True
                # 真正的首次初始化（KV 可达且确认无数据）：允许种子落库
                try:
                    from app.kb_meta_kv import kv_save
                    kv_save(_KV_KEY, data)
                except Exception as e:
                    logger.debug(f"[kb-registry] 种子落库失败（仅内存生效）: {e}")
                _mirror_write(data)
        _cache = data
        _cache_ts = now
        return _cache


def _save(data: dict) -> None:
    global _cache, _cache_ts
    try:
        from app.kb_meta_kv import kv_save
        kv_save(_KV_KEY, data)
    except Exception as e:
        logger.warning(f"[kb-registry] KV 写入失败（仅内存生效）: {e}")
    # 文件镜像双写：KV 瞬时不可用时的恢复源（多副本各自维护本地镜像）
    _mirror_write(data)
    with _lock:
        _cache = data
        _cache_ts = time.time()


def invalidate_cache() -> None:
    global _cache, _cache_ts, _degraded
    with _lock:
        _cache = None
        _cache_ts = 0.0
        _degraded = False


# ────────────────────────── 查询接口 ──────────────────────────

def last_load_degraded() -> bool:
    """最近一次注册表加载是否为「KV 不可用 → 种子兜底」的降级快照。

    降级快照仅含内置库，可能缺失用户创建库；前端据此跳过应用，避免把会话选库
    误重置回默认库。调用前应先触发一次 _load（如 list_kbs()）以保证状态最新。
    """
    return _degraded


def list_kbs() -> list[dict]:
    return [dict(e) for e in _load()["kbs"]]


def get_entry(kb_id: str | None) -> dict | None:
    if not kb_id:
        return None
    for e in _load()["kbs"]:
        if e.get("id") == kb_id:
            return dict(e)
    return None


def get_active_id() -> str:
    return _load().get("active") or DEFAULT_KB_ID


def get_active_entry() -> dict | None:
    return get_entry(get_active_id()) or get_entry(DEFAULT_KB_ID)


def active_suffix() -> str:
    """活跃库存储后缀（config.get_embed_version_suffix 的权威来源）。"""
    entry = get_active_entry()
    return (entry or {}).get("suffix", "_v4") if entry else "_v4"


def suffix_of(kb_id: str) -> str:
    entry = get_entry(kb_id)
    if not entry:
        raise ValueError(f"知识库不存在: {kb_id}")
    return entry.get("suffix", "")


def get_category(kb_id: str | None) -> str:
    """返回指定库的类别（standard_files | brand_manual）；库不存在/无类别 → 默认类别。

    kb_id 为空 → 当前活跃库类别。供构建链路（build_kb）判定解析切块规则。
    """
    kb_id = (kb_id or "").strip()
    entry = get_entry(kb_id) if kb_id else get_active_entry()
    if not entry:
        return DEFAULT_CATEGORY
    return _norm_category(entry)


def available_embed_models() -> list[dict]:
    """当前 profile 可选 Embedding 模型（按友好名去重，保序）。"""
    try:
        import config as _cfg
        profile = _cfg.get_active_profile()
        opts = _cfg.MODEL_OPTIONS.get("embed_model", {}).get(profile, []) or []
        seen: set[str] = set()
        out: list[dict] = []
        for o in opts:
            disp = o.get("display", "")
            if disp and disp not in seen:
                seen.add(disp)
                out.append({"display": disp, "id": o.get("id", "")})
        return out
    except Exception as e:
        logger.debug(f"[kb-registry] 可选 Embedding 模型读取失败: {e}")
        return []


def resolve_embed_model_id(embed_display: str) -> str | None:
    """友好名 → 当前 profile 的接口点 ID；无匹配返回 None（调用方回退默认）。"""
    if not embed_display:
        return None
    for o in available_embed_models():
        if o.get("display") == embed_display:
            return o.get("id") or None
    return None


@dataclass
class KbScope:
    """一次检索/问答的知识库作用域。"""
    id: str
    name: str
    suffix: str
    embed_display: str
    embed_model: str  # 实际接口点 ID（已按 profile 解析）
    category: str = DEFAULT_CATEGORY  # 知识库类别（standard_files / brand_manual），供对外 sourceType


def _scope_of_entry(entry: dict) -> KbScope:
    import config as _cfg
    embed_id = resolve_embed_model_id(entry.get("embed_display", "")) or _cfg.EMBED_MODEL
    return KbScope(
        id=entry.get("id", DEFAULT_KB_ID),
        name=entry.get("name", ""),
        suffix=entry.get("suffix", ""),
        embed_display=entry.get("embed_display", ""),
        embed_model=embed_id,
        category=_norm_category(entry),
    )


def resolve_scope(kb_id: str | None = None) -> KbScope:
    """解析作用域：显式 kb_id 优先；为空 → 当前活跃库。"""
    kb_id = (kb_id or "").strip()
    entry = get_entry(kb_id) if kb_id else get_active_entry()
    if not entry:
        entry = get_entry(DEFAULT_KB_ID) or _SEED_KBS[0]
    return _scope_of_entry(entry)


def resolve_api_scope(kb_id: str | None = None) -> KbScope:
    """对外接口口径：kb_id 为空 → 系统默认知识库（即当前活跃库，如全品类知识库）。

    系统默认库由管理端 set_active 设置（registry active 字段持久化，多副本共享）；
    仅当 active 条目缺失时才回落内置 base_v4，保证接口永远有可用作用域。
    """
    kb_id = (kb_id or "").strip()
    entry = get_entry(kb_id) if kb_id else get_active_entry()
    if not entry:
        entry = get_entry(DEFAULT_KB_ID) or _SEED_KBS[0]
    return _scope_of_entry(entry)


# ────────────────────────── 写操作 ──────────────────────────

def set_active(kb_id: str) -> dict:
    entry = get_entry(kb_id)
    if not entry:
        raise ValueError(f"知识库不存在: {kb_id}")
    data = _load()
    if data.get("active") == kb_id:
        return entry
    data["active"] = kb_id
    _save(data)
    logger.info(f"[kb-registry] 活跃知识库切换 → {kb_id}（{entry.get('name')}）")
    try:
        import config as _cfg
        _cfg.on_kb_scope_changed()
    except Exception as e:
        logger.warning(f"[kb-registry] 切换后缓存失效失败: {e}")
    return entry


def rename_kb(kb_id: str, name: str) -> dict:
    name = (name or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError("知识库名称仅支持中英文、数字、空格、_ 与 -，长度 1-40")
    data = _load()
    for e in data["kbs"]:
        if e.get("id") == kb_id:
            e["name"] = name
            e["updated_at"] = _now_iso()
            _save(data)
            return dict(e)
    raise ValueError(f"知识库不存在: {kb_id}")


def get_search_refs(kb_id: str | None) -> list[dict]:
    """指定库的检索路由：[{kb_id, codes}]（文档级白名单引用，零数据搬运）。

    kb_id 为空 → 当前活跃库；库不存在/无路由返回 []，旧数据无字段天然兼容。
    召回仅单跳（不递归跟随被引用库的路由），供 ref_recall 补充召回使用。
    """
    entry = get_entry(kb_id) if kb_id else get_active_entry()
    refs = (entry or {}).get("search_refs") or []
    out: list[dict] = []
    for r in refs:
        if isinstance(r, dict) and r.get("kb_id") and isinstance(r.get("codes"), list):
            out.append({"kb_id": r["kb_id"],
                        "codes": [str(c) for c in r["codes"] if c]})
    return out


def set_search_refs(kb_id: str, refs: list[dict]) -> dict:
    """整体替换指定库的检索路由（仿 rename_kb：_load 改 entry → _save）。

    校验：源库存在、禁止自引用、codes 非空；同源库多条合并去重（codes 取并集）。
    """
    kb_id = (kb_id or "").strip()
    data = _load()
    target = next((e for e in data["kbs"] if e.get("id") == kb_id), None)
    if target is None:
        raise ValueError(f"知识库不存在: {kb_id}")
    known = {e.get("id") for e in data["kbs"]}
    merged: dict[str, list[str]] = {}
    for r in refs or []:
        rid = (r.get("kb_id") or "").strip() if isinstance(r, dict) else ""
        codes = r.get("codes") if isinstance(r, dict) else None
        if not rid:
            raise ValueError("路由条目缺少 kb_id")
        if rid == kb_id:
            raise ValueError("不允许引用自身知识库")
        if rid not in known:
            raise ValueError(f"引用的知识库不存在: {rid}")
        if not isinstance(codes, list) or not any(str(c).strip() for c in codes):
            raise ValueError(f"引用文档编号不能为空: {rid}")
        bucket = merged.setdefault(rid, [])
        for c in codes:
            c = str(c).strip()
            if c and c not in bucket:
                bucket.append(c)
    target["search_refs"] = [{"kb_id": rid, "codes": cs} for rid, cs in merged.items()]
    target["updated_at"] = _now_iso()
    _save(data)
    logger.info(f"[kb-registry] 检索路由更新 → {kb_id}：{len(merged)} 条引用")
    return dict(target)


def add_search_refs(kb_id: str, refs: list[dict]) -> dict:
    """增量追加检索路由（并集合并去重，供「引用迁移」登记使用）。

    与 set_search_refs 同校验（源库存在、禁自引用、codes 非空），但不覆盖
    既有路由：新 codes 并入对应源库白名单，同源库多条合并。仿 rename_kb
    的 _load→改 entry→_save 模式。
    """
    kb_id = (kb_id or "").strip()
    data = _load()
    target = next((e for e in data["kbs"] if e.get("id") == kb_id), None)
    if target is None:
        raise ValueError(f"知识库不存在: {kb_id}")
    known = {e.get("id") for e in data["kbs"]}
    merged: dict[str, list[str]] = {}
    for r in target.get("search_refs") or []:
        if isinstance(r, dict) and r.get("kb_id") and isinstance(r.get("codes"), list):
            bucket = merged.setdefault(r["kb_id"], [])
            for c in r["codes"]:
                c = str(c).strip()
                if c and c not in bucket:
                    bucket.append(c)
    for r in refs or []:
        rid = (r.get("kb_id") or "").strip() if isinstance(r, dict) else ""
        codes = r.get("codes") if isinstance(r, dict) else None
        if not rid:
            raise ValueError("路由条目缺少 kb_id")
        if rid == kb_id:
            raise ValueError("不允许引用自身知识库")
        if rid not in known:
            raise ValueError(f"引用的知识库不存在: {rid}")
        if not isinstance(codes, list) or not any(str(c).strip() for c in codes):
            raise ValueError(f"引用文档编号不能为空: {rid}")
        bucket = merged.setdefault(rid, [])
        for c in codes:
            c = str(c).strip()
            if c and c not in bucket:
                bucket.append(c)
    target["search_refs"] = [{"kb_id": rid, "codes": cs}
                             for rid, cs in merged.items() if cs]
    target["updated_at"] = _now_iso()
    _save(data)
    logger.info(f"[kb-registry] 检索路由追加 → {kb_id}：{len(merged)} 个源库")
    return dict(target)


def remove_search_refs(kb_id: str, codes: list[str], src_kb_id: str = "") -> int:
    """从指定库路由中移除引用文档编号（「移除引用」，不触碰源库任何数据）。

    src_kb_id 非空 → 仅从该源库白名单移除；为空 → 从所有源库移除该 code。
    源库白名单清空后删除该路由条目；无实际移除时不写盘。返回移除条数。
    """
    kb_id = (kb_id or "").strip()
    data = _load()
    target = next((e for e in data["kbs"] if e.get("id") == kb_id), None)
    if target is None:
        raise ValueError(f"知识库不存在: {kb_id}")
    wanted = {str(c).strip() for c in codes or [] if str(c).strip()}
    if not wanted:
        return 0
    src_kb_id = (src_kb_id or "").strip()
    removed = 0
    new_refs: list[dict] = []
    for r in target.get("search_refs") or []:
        if not (isinstance(r, dict) and r.get("kb_id") and isinstance(r.get("codes"), list)):
            continue
        rid = r["kb_id"]
        if src_kb_id and rid != src_kb_id:
            new_refs.append({"kb_id": rid,
                             "codes": [str(c).strip() for c in r["codes"] if str(c).strip()]})
            continue
        kept: list[str] = []
        for c in r["codes"]:
            c = str(c).strip()
            if not c:
                continue
            if c in wanted:
                removed += 1
            else:
                kept.append(c)
        if kept:
            new_refs.append({"kb_id": rid, "codes": kept})
    if removed:
        target["search_refs"] = new_refs
        target["updated_at"] = _now_iso()
        _save(data)
        logger.info(f"[kb-registry] 检索路由移除 → {kb_id}：{removed} 个引用")
    return removed


def create_kb(name: str, kb_id: str, embed_display: str, category: str = DEFAULT_CATEGORY) -> dict:
    """新建知识库：校验 → 向量存储统一建表/建集合 → 注册表落库。

    建表失败直接抛异常且不写注册表，保证「注册即就绪」。

    category：知识库类别（动态注册表 id：standard_files / brand_manual / 自定义），
    决定解析切块规则；非法值抛 ValueError。id==brand_manual 时强制归为 brand_manual（约定优先）。
    """
    name = (name or "").strip()
    kb_id = (kb_id or "").strip()
    embed_display = (embed_display or "").strip()
    category = (category or "").strip() or DEFAULT_CATEGORY
    if not _NAME_RE.match(name):
        raise ValueError("知识库名称仅支持中英文、数字、空格、_ 与 -，长度 1-40")
    if not _ID_RE.match(kb_id):
        raise ValueError("知识库 ID 仅支持英文字母与下划线")
    if not embed_display:
        raise ValueError("请选择 Embedding 模型")
    valid_cats = _valid_category_ids()
    if category not in valid_cats:
        raise ValueError(f"知识库类别不可用: {category}（可选：{', '.join(sorted(valid_cats))}）")
    # id 强绑定约定优先（brand_manual 库固定归品牌手册类别）
    category = _CATEGORY_BY_ID.get(kb_id, category)
    displays = {o.get("display") for o in available_embed_models()}
    if displays and embed_display not in displays:
        raise ValueError(f"Embedding 模型不可用: {embed_display}")

    data = _load()
    suffix = f"_{kb_id}"
    for e in data["kbs"]:
        if e.get("id") == kb_id:
            raise ValueError(f"知识库 ID 已存在: {kb_id}")
        if e.get("name") == name:
            raise ValueError(f"知识库名称已存在: {name}")
        if e.get("suffix") == suffix:
            raise ValueError(f"存储命名空间冲突，请更换 ID: {kb_id}")

    # 向量存储统一建表/建集合：主表 + SimpleRAG 表（失败 → 不注册）
    # 图谱无需在此预建：图谱为「本地 knowledge_graph{sfx}.json + KV 分片镜像
    #   （graph_rag_meta{sfx} / graph_rag_data{sfx}:）」，随后缀天然按库隔离，
    #   首次构建时惰性写入 KV（共享 KbMetaKV 表，无需 DDL）。
    # 图片溯源为所有知识库共用的 OSS/OTS 资源（{OSS_PREFIX}/{code}/{page}.jpg），不按库隔离。
    from vector_store import _new_store
    for is_simple in (False, True):
        store = _new_store(None, is_simple=is_simple, suffix=suffix)
        store.ensure_tables()
        logger.info(f"[kb-registry] 建表完成: {store.table_name}")

    entry = {
        "id": kb_id, "name": name, "embed_display": embed_display,
        "suffix": suffix, "builtin": False, "category": category,
        "created_at": _now_iso(), "updated_at": _now_iso(),
    }
    data["kbs"].append(entry)
    _save(data)
    logger.info(
        f"[kb-registry] 新建知识库 {kb_id}（{name}，embed={embed_display}，"
        f"category={category}，suffix={suffix}）"
    )
    return entry
