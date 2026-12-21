# -*- coding: utf-8 -*-
"""
OTS 页面快照映射服务（图片溯源数据源，可选集成，默认关闭）
════════════════════════════════════════════════════════════════════
复用阿里云 OTS(Tablestore) 中外部 OCR 平台生成的页面快照做图片溯源，
不再本地渲染 PDF、不再上传新对象。需外部平台按以下数据模型写入 OTS。

数据模型约定：
- t_document_page_snapshot：主键 id(全局自增)；属性列 docId、pageSeq(页码,1-indexed)、
  pageKey = PROD/STANDARD_FILE/{docId}/PAGE_SNAPSHOT/{id}/step_gb_ocr_page_{pageSeq}.png
  （同一 docId 的记录 id 连续；pageSeq 即 PDF 物理页序）
- t_standard_file：主键 id(=docId)；属性列 stdNo(标准号)、fileName、fileKey
- pageKey 指向主 OSS bucket 的 PNG 对象，签名 GET 直链可直接访问。

映射链路：
  standard_code + page_num
    → docId（registry.doc_id / oss_key 正则提取；缺失则查 t_standard_file 按 stdNo 反查）
    → pageKey（快照映射缓存 docId + pageSeq）
    → sign_url(主 OSS bucket, pageKey)

容错设计：OTS/OSS 未配置、无快照、无权限、网络异常等一律返回 None，
调用方静默降级（无图），绝不抛异常影响问答主流程。
"""
from __future__ import annotations

import logging
import re
import threading
import time

import config as _cfg

logger = logging.getLogger(__name__)

# docId 提取正则：PROD/STANDARD_FILE/{docId}/...
_DOCID_RE = re.compile(r"STANDARD_FILE/(\d+)/")

# ── OTS 客户端单例 ──
_ots_client = None
_ots_lock = threading.Lock()
_ots_init_failed = False

# ── 快照映射缓存 {docId(str): {pageSeq(int): pageKey(str)}} ──
_snapshot_map: dict | None = None
_snapshot_map_ts: float = 0.0
_snapshot_map_lock = threading.Lock()

# ── registry 索引 standard_code -> docId ──
_registry_index: dict | None = None
_registry_lock = threading.Lock()

# ── stdNo -> docId 反查索引（OTS t_standard_file）──
_stdno_index: dict | None = None
_stdno_lock = threading.Lock()

# ── OSS 签名 bucket 单例（复用主 OSS 配置）──
_oss_bucket = None
_oss_lock = threading.Lock()

# ── 后台周期刷新（OTS 表增量更新自动同步，不依赖手动 refresh）──
_refresh_loop_started = False
_refresh_loop_lock = threading.Lock()


# ══════════════════════════ OTS 客户端 ══════════════════════════

def _get_ots_client():
    """懒初始化 OTS 客户端（线程安全单例）；未配置或失败返回 None"""
    global _ots_client, _ots_init_failed
    if _ots_client is not None:
        return _ots_client
    if _ots_init_failed:
        return None
    with _ots_lock:
        if _ots_client is not None:
            return _ots_client
        if _ots_init_failed:
            return None
        try:
            ak = _cfg.PAGE_SNAPSHOT_OTS_AK
            sk = _cfg.PAGE_SNAPSHOT_OTS_SK
            ep = _cfg.PAGE_SNAPSHOT_OTS_ENDPOINT
            inst = _cfg.PAGE_SNAPSHOT_OTS_INSTANCE
            if not all([ak, sk, ep, inst]):
                logger.warning("[page-snapshot] OTS 未配置（缺 AK/SK/endpoint/instance），图片溯源不可用")
                _ots_init_failed = True
                return None
            import tablestore
            _ots_client = tablestore.OTSClient(ep, ak, sk, inst)
            logger.info(f"[page-snapshot] OTS 客户端已初始化: {inst}")
            return _ots_client
        except Exception as e:
            logger.warning(f"[page-snapshot] OTS 客户端初始化失败: {e}")
            _ots_init_failed = True
            return None


# ══════════════════════════ docId 提取 ══════════════════════════

def extract_doc_id_from_key(oss_key: str) -> str | None:
    """从 OSS key / url 中提取 docId（PROD/STANDARD_FILE/{docId}/...）"""
    if not oss_key:
        return None
    m = _DOCID_RE.search(oss_key)
    return m.group(1) if m else None


# ══════════════════════════ 快照映射缓存 ══════════════════════════

def _kv_map_key() -> str:
    from config import get_embed_version_suffix
    return f"page_snapshot_map{get_embed_version_suffix()}"


def _kv_load_map() -> dict | None:
    """从 KV 读取快照映射缓存；无或损坏返回 None"""
    try:
        from app.kb_meta_kv import kv_load
        data = kv_load(_kv_map_key())
        if not isinstance(data, dict):
            return None
        raw = data.get("map")
        if not isinstance(raw, dict):
            return None
        out: dict = {}
        for did, pages in raw.items():
            if not isinstance(pages, dict):
                continue
            try:
                out[str(did)] = {int(k): v for k, v in pages.items()}
            except (ValueError, TypeError):
                continue
        return out
    except Exception as e:
        logger.debug(f"[page-snapshot] KV 读取映射失败: {e}")
        return None


def _kv_save_map(mapping: dict) -> None:
    """将快照映射缓存写入 KV（多副本共享，避免重启全表扫描）"""
    try:
        from app.kb_meta_kv import kv_save
        from datetime import datetime, timezone
        serializable = {
            did: {str(ps): pk for ps, pk in pages.items()}
            for did, pages in mapping.items()
        }
        kv_save(_kv_map_key(), {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "map": serializable,
        })
    except Exception as e:
        logger.debug(f"[page-snapshot] KV 写入映射失败: {e}")


def _scan_snapshot_map(client) -> dict:
    """全表扫描 t_document_page_snapshot，构建 {docId: {pageSeq: pageKey}}"""
    from tablestore import INF_MIN, INF_MAX, Direction
    table = _cfg.PAGE_SNAPSHOT_TABLE
    result: dict = {}
    start = [("id", INF_MIN)]
    scanned = 0
    while True:
        try:
            _, next_start, rows, _ = client.get_range(
                table, Direction.FORWARD, start, [("id", INF_MAX)],
                limit=500, max_version=1,
            )
        except Exception as e:
            logger.warning(f"[page-snapshot] 扫描 {table} 失败（已扫 {scanned} 行）: {e}")
            break
        if not rows:
            break
        for r in rows:
            scanned += 1
            d = {a[0]: a[1] for a in r.attribute_columns}
            did = d.get("docId")
            ps = d.get("pageSeq")
            pk = d.get("pageKey")
            if did is None or ps is None or not pk:
                continue
            try:
                result.setdefault(str(did), {})[int(ps)] = pk
            except (ValueError, TypeError):
                continue
        if next_start is None:
            break
        start = next_start
    logger.info(f"[page-snapshot] 快照映射构建完成: {scanned} 行 → {len(result)} 个文档")
    return result


def _load_snapshot_map(force: bool = False) -> dict:
    """加载快照映射：内存(TTL内) → KV(TTL内快速路径) → 全表扫描(回写KV)。

    OTS 表会持续更新（外部 OCR 平台增量生成新快照 / 更换 docId / pageKey），
    因此 **TTL 过期后必须全表重扫**，绝不能再从 KV 二次加载旧缓存——
    否则 KV 永久挡住全表，OTS 新增快照永远无法自动同步。
    KV 仅作为 TTL 内的快速加载路径（免启动期全表扫描）。
    """
    global _snapshot_map, _snapshot_map_ts
    ttl = _cfg.PAGE_SNAPSHOT_MAP_TTL
    if not force and _snapshot_map is not None and (time.time() - _snapshot_map_ts) < ttl:
        return _snapshot_map
    with _snapshot_map_lock:
        # 双重检查
        if not force and _snapshot_map is not None and (time.time() - _snapshot_map_ts) < ttl:
            return _snapshot_map
        # 1) KV 读取：仅限"从未加载过"的冷启动（内存为空时），缩短启动时间
        if not force and _snapshot_map is None:
            kv_map = _kv_load_map()
            if kv_map:
                _snapshot_map = kv_map
                _snapshot_map_ts = time.time()
                logger.info(f"[page-snapshot] 映射缓存从 KV 加载: {len(kv_map)} 个文档")
                return _snapshot_map
        # 2) TTL 过期 / 强制 / 无 KV：全表扫描（同步 OTS 增量更新）并回写 KV
        client = _get_ots_client()
        if client is None:
            if _snapshot_map is None:
                _snapshot_map = {}
                _snapshot_map_ts = time.time()
            return _snapshot_map
        scanned = _scan_snapshot_map(client)
        if scanned:
            _snapshot_map = scanned
            _snapshot_map_ts = time.time()
            _kv_save_map(scanned)
        elif _snapshot_map is None:
            # 扫描为空且无旧缓存：置空并记时间，避免每次请求都重扫
            _snapshot_map = {}
            _snapshot_map_ts = time.time()
        return _snapshot_map


# ══════════════════════════ standard_code → docId ══════════════════════════

def _load_registry_entries() -> list:
    """读取主 KB registry 条目（KV 优先，降级本地文件）"""
    try:
        import json
        from config import get_registry_file
        data = None
        try:
            from app.kb_meta_kv import kv_load, get_kv_key_registry
            data = kv_load(get_kv_key_registry())
        except Exception:
            data = None
        if not data:
            f = get_registry_file()
            if f.exists():
                data = json.loads(f.read_text(encoding="utf-8"))
        return data.get("entries", []) if isinstance(data, dict) else []
    except Exception as e:
        logger.debug(f"[page-snapshot] registry 读取失败: {e}")
        return []


def _build_registry_index() -> dict:
    """构建 standard_code -> 快照 docId 索引（兜底用）。

    **只**从 registry 的 oss_key / oss_url 中用正则提取 STANDARD_FILE/{docId}
    ——这才是 OTS 快照 / OSS 体系的 docId。KB 内部的 doc_id 字段（如 '1'）
    属于 HrRAG 自有 ID 空间，与快照 docId 无关，绝不能用作图片溯源 docId，
    否则会遮蔽 stdNo 反查的正确结果导致溯源失效。
    """
    idx: dict = {}
    for e in _load_registry_entries():
        code = e.get("standard_code")
        if not code:
            continue
        did = extract_doc_id_from_key(e.get("oss_key", "") or e.get("oss_url", ""))
        if did:
            idx[code] = str(did)
    return idx


def invalidate_registry_index() -> None:
    """registry 变更后（OSS 导入 / 刷新）调用，令 docId 索引失效重建"""
    global _registry_index
    with _registry_lock:
        _registry_index = None


def _doc_id_from_registry(standard_code: str) -> str | None:
    global _registry_index
    if _registry_index is None:
        with _registry_lock:
            if _registry_index is None:
                _registry_index = _build_registry_index()
    return _registry_index.get(standard_code)


def _load_stdno_index(client) -> dict:
    """构建 stdNo -> docId 索引（resolve_doc_id 的主力来源）。

    性能关键：t_standard_file 有数万行（实测 8w+），全表 get_range 扫描需
    分钟级，会让"每次进程重启后首次图片溯源问答"长时间阻塞。而**只有
    snapshot_map 中存在的 docId 才可能有快照图片**（当前仅十余个），故改为
    只对这些 docId 逐个 get_row 点查 stdNo，将构建成本从"扫全表"降为
    "N 次点查"（秒级）。语义上完全覆盖图片溯源所需：无快照的文档即使解析到
    docId 也拿不到图片。
    """
    table = _cfg.PAGE_SNAPSHOT_STD_TABLE
    idx: dict = {}
    doc_ids = list(_load_snapshot_map().keys())
    for did in doc_ids:
        try:
            pk_id = int(did)
        except (ValueError, TypeError):
            continue
        try:
            _, row, _ = client.get_row(
                table, [("id", pk_id)],
                columns_to_get=["stdNo"], max_version=1,
            )
        except Exception as e:
            logger.debug(f"[page-snapshot] 点查 stdNo id={did} 失败: {e}")
            continue
        if not row:
            continue
        d = {a[0]: a[1] for a in row.attribute_columns}
        sno = d.get("stdNo")
        if sno:
            idx[str(sno)] = str(did)
    logger.info(
        f"[page-snapshot] stdNo→docId 索引构建: {len(idx)} 条"
        f"（基于 {len(doc_ids)} 个快照文档点查，未全表扫描）"
    )
    return idx


def _doc_id_from_ots_stdno(standard_code: str) -> str | None:
    """OTS t_standard_file 按 stdNo 反查 docId（registry 缺失时兜底）"""
    global _stdno_index
    client = _get_ots_client()
    if client is None:
        return None
    if _stdno_index is None:
        with _stdno_lock:
            if _stdno_index is None:
                _stdno_index = _load_stdno_index(client)
                logger.info(f"[page-snapshot] stdNo→docId 索引构建: {len(_stdno_index)} 条")
    return _stdno_index.get(standard_code)


def resolve_doc_id(standard_code: str) -> str | None:
    """standard_code → 快照体系 docId。

    优先级（关键）：**OTS t_standard_file 的 stdNo 反查优先**，registry 兜底。
    原因：t_standard_file.stdNo→id 与 OTS 快照表 / OSS STANDARD_FILE 属于
    **同一套 docId 空间**（权威）；而 KB registry 的 doc_id 是 HrRAG 知识库
    **自有内部 ID**（如 '1'），与快照 docId（如 '6079'）毫无关系。若让 registry
    优先，会用错误的内部 ID 遮蔽正确的 stdNo 反查结果，导致 get_page_key 恒不命中、
    图片溯源对所有文档失效。
    """
    if not standard_code:
        return None
    did = _doc_id_from_ots_stdno(standard_code)
    if did:
        return did
    return _doc_id_from_registry(standard_code)


def resolve_snapshot_doc_id(standard_code: str) -> str | None:
    """图片溯源专用 docId 解析：**仅** OTS t_standard_file 反查，registry 兜底。

    与 resolve_doc_id 的区别：registry 的 doc_id 是 HrRAG 内部 ID（如 '1'、'102'），
    与 OTS 快照 docId 空间无关——用它查快照映射必然未命中，只会产生无效查询。
    快照链路只需"OTS 里真实存在且已生成快照"的 docId，反查失败直接返回 None
    （无快照即无图，静默降级），杜绝内部 ID 进入快照映射。
    """
    if not standard_code:
        return None
    return _doc_id_from_ots_stdno(standard_code)


# ══════════════════════════ OSS 签名 ══════════════════════════

def _get_oss_bucket():
    """快照图片签名 bucket（复用主 OSS 配置）"""
    global _oss_bucket
    if _oss_bucket is not None:
        return _oss_bucket
    with _oss_lock:
        if _oss_bucket is not None:
            return _oss_bucket
        try:
            import oss2
            ak = _cfg.OSS_ACCESS_KEY
            sk = _cfg.OSS_ACCESS_SECRET
            ep = _cfg.OSS_ENDPOINT
            bn = _cfg.OSS_BUCKET
            if not all([ak, sk, bn]):
                logger.warning("[page-snapshot] OSS 未配置，无法签名快照 URL")
                return None
            _oss_bucket = oss2.Bucket(oss2.Auth(ak, sk), ep, bn, connect_timeout=15)
            return _oss_bucket
        except Exception as e:
            logger.warning(f"[page-snapshot] OSS bucket 初始化失败: {e}")
            return None


def sign_snapshot_url(page_key: str, expires: int | None = None) -> str | None:
    """对 pageKey 生成主 OSS bucket 签名 GET 直链（纯本地计算，不联网）"""
    if not page_key:
        return None
    bucket = _get_oss_bucket()
    if not bucket:
        return None
    try:
        exp = expires or _cfg.PAGE_IMAGE_SIGNED_URL_EXPIRES
        return bucket.sign_url("GET", page_key, exp, slash_safe=True)
    except Exception as e:
        logger.debug(f"[page-snapshot] 签名失败 {page_key}: {e}")
        return None


# ══════════════════════════ 对外 API ══════════════════════════

def get_page_key(doc_id: str, page_num: int) -> str | None:
    """docId + 页码 → pageKey（查快照映射缓存）"""
    if not doc_id or page_num is None:
        return None
    pages = _load_snapshot_map().get(str(doc_id))
    if not pages:
        return None
    try:
        return pages.get(int(page_num))
    except (ValueError, TypeError):
        return None


def get_snapshot_image_url(standard_code: str, page_num: int, force: bool = False) -> str | None:
    """图片溯源主入口：standard_code + page_num → OTS 快照签名 URL。

    任何环节缺失（未配置 / 无 docId / 无快照 / 签名失败）均返回 None，
    由调用方静默降级。PAGE_IMAGE_SOURCE != ots_snapshot 且 force=False 时直接返回 None
    （走 page_image_service 的 legacy_render 回退）；force=True（管理端/请求级显式选 OTS）
    时绕过该 config 门禁，直接查快照。
    """
    try:
        if not force and _cfg.PAGE_IMAGE_SOURCE != "ots_snapshot":
            logger.info(f"[page-snapshot] ✗ 未启用 OTS 快照模式（PAGE_IMAGE_SOURCE={_cfg.PAGE_IMAGE_SOURCE}）：{standard_code} p.{page_num}")
            return None
        if page_num is None or int(page_num) < 1:
            logger.info(f"[page-snapshot] ✗ page_num 非法（{page_num}）：{standard_code}")
            return None
        doc_id = resolve_snapshot_doc_id(standard_code)
        if not doc_id:
            logger.info(f"[page-snapshot] ✗ 未解析到 docId：standard_code={standard_code}（OTS stdNo 反查无匹配，无快照）")
            return None
        page_key = get_page_key(doc_id, int(page_num))
        if not page_key:
            mapping = _load_snapshot_map()
            in_map = str(doc_id) in mapping
            avail = sorted(mapping.get(str(doc_id), {}).keys())
            logger.info(
                f"[page-snapshot] ✗ 未命中 pageKey：{standard_code} p.{page_num} → docId={doc_id}；"
                f"docId 是否在映射中={in_map}（映射共 {len(mapping)} 个文档）；"
                f"该文档可用 pageSeq={avail[:30]}{'...' if len(avail) > 30 else ''}"
            )
            return None
        url = sign_snapshot_url(page_key)
        if not url:
            logger.info(f"[page-snapshot] ✗ 签名失败：docId={doc_id} p.{page_num} pageKey={page_key}")
            return None
        logger.info(f"[page-snapshot] ✓ 命中溯源图片：{standard_code} p.{page_num} → docId={doc_id}")
        return url
    except Exception as e:
        logger.warning(f"[page-snapshot] 获取快照 URL 失败 {standard_code} p.{page_num}: {e}")
        return None


def refresh_snapshot_map() -> dict:
    """手动全量重建快照映射缓存（全表扫描 + 回写 KV），返回统计信息"""
    client = _get_ots_client()
    if client is None:
        return {"ok": False, "error": "OTS 未配置", "docs": 0, "pages": 0}
    global _snapshot_map, _snapshot_map_ts, _stdno_index
    mapping = _scan_snapshot_map(client)
    with _snapshot_map_lock:
        _snapshot_map = mapping
        _snapshot_map_ts = time.time()
    pages = sum(len(v) for v in mapping.values())
    if mapping:
        _kv_save_map(mapping)
    # 顺带失效 stdNo 索引，下次反查时重建
    with _stdno_lock:
        _stdno_index = None
    invalidate_registry_index()
    return {"ok": True, "docs": len(mapping), "pages": pages}


def _refresh_loop():
    """后台周期刷新线程：按 PAGE_SNAPSHOT_REFRESH_INTERVAL 全表重扫映射 + 回写 KV。

    OTS 表会持续更新（外部 OCR 平台增量生成新快照 / 更换 docId / pageKey），
    后台线程保证平台自动同步（最多滞后一个刷新周期），无需手动 refresh。
    单实例（_refresh_loop_started 防重）；异常仅记日志不退出循环。
    """
    interval = max(60, int(getattr(_cfg, "PAGE_SNAPSHOT_REFRESH_INTERVAL", 600)))
    time.sleep(30)  # 启动错峰：避免与冷启动首次加载同时全表扫描
    while True:
        try:
            time.sleep(interval)
            client = _get_ots_client()
            if client is None:
                continue
            mapping = _scan_snapshot_map(client)
            if not mapping:
                continue
            global _snapshot_map, _snapshot_map_ts, _stdno_index
            with _snapshot_map_lock:
                _snapshot_map = mapping
                _snapshot_map_ts = time.time()
            _kv_save_map(mapping)
            # 映射更新 → 失效 stdNo 索引，下次反查重建（registry 索引与 OTS 无关，保留）
            with _stdno_lock:
                _stdno_index = None
            logger.info(f"[page-snapshot] 后台周期刷新快照映射: {len(mapping)} 个文档")
        except Exception as e:
            logger.warning(f"[page-snapshot] 后台刷新快照映射失败: {e}")


def _start_refresh_loop():
    """启动后台刷新线程（幂等，模块首次调用时生效）"""
    global _refresh_loop_started
    with _refresh_loop_lock:
        if _refresh_loop_started:
            return
        _refresh_loop_started = True
    threading.Thread(target=_refresh_loop, name="page-snapshot-refresh", daemon=True).start()


def get_snapshot_map_stats() -> dict:
    """返回当前映射缓存统计（文档数 / 页数 / 构建时间）"""
    mapping = _load_snapshot_map()
    return {
        "docs": len(mapping),
        "pages": sum(len(v) for v in mapping.values()),
        "built_at": _snapshot_map_ts,
        "source": _cfg.PAGE_IMAGE_SOURCE,
    }


# 模块加载即启动后台周期刷新（daemon 线程，幂等）：
# OTS 表增量更新后平台自动同步快照映射，不依赖手动 refresh / TTL 过期。
_start_refresh_loop()
