"""
页面图片溯源服务

懒渲染模式：首次访问某页图片时，从源 PDF 渲染并持久化，后续命中缓存。
批量预提取模式：并发渲染指定文档的所有页面并持久化。

存储方案（PAGE_IMAGE_STORAGE）：
- local（默认）：写本地目录 PAGE_IMAGE_LOCAL_DIR，经后端签名端点 /api/kb/page-image/ 分发；
- oss（可选）：上传 OSS 并返回签名直链（bucket 不可用时自动回落 local）。
"""
from __future__ import annotations

import io
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

import config as _cfg

from .pdf_native_worker import run_pdf_op

logger = logging.getLogger(__name__)

# oss2 会将对象存在性探测（object_exists / head_object）未命中的 404 NoSuchKey
# 以 INFO 级记录。对本服务而言这是「缓存未命中→渲染上传」的正常信号，非错误，
# 抬高 oss2 日志级别至 WARNING 以避免大量 404 污染日志（保留 WARNING+ 的真实异常）。
for _oss_logger_name in ("oss2", "oss2.api", "oss2.auth"):
    logging.getLogger(_oss_logger_name).setLevel(logging.WARNING)

# ── 内部状态 ──
_oss_bucket = None
_oss_bucket_lock = threading.Lock()

# OSS 存储前缀（所有页面图片均存储在该目录下；可用环境变量覆盖）
OSS_PREFIX = os.environ.get("PAGE_IMAGE_OSS_PREFIX", "hrrag-pages")


def _raise_oss_pool_size() -> None:
    """抬高 oss2 默认连接池（默认 10）至 32。

    并行 HEAD 探测 / 并行渲染 / 并行源 PDF 直读会产生超过池大小的并发连接，
    urllib3 报 'Connection pool is full, discarding connection' 并频繁重建连接；
    抬高池大小消除该开销与告警噪声。
    """
    try:
        from oss2 import defaults as _oss2_defaults
        if int(getattr(_oss2_defaults, "connection_pool_size", 10) or 10) < 32:
            _oss2_defaults.connection_pool_size = 32
    except Exception:
        pass


def _get_page_image_bucket():
    """懒初始化 page image OSS Bucket（线程安全单例）

    AK/SK/endpoint 回退主 OSS 配置；bucket 优先 PAGE_IMAGE_OSS_BUCKET，
    未配置时回退主 OSS_BUCKET（复用现有凭证，无需额外开通——图片存于
    OSS_PREFIX 前缀下，与批量导入源 PROD/STANDARD_FILE/ 隔离）。
    """
    global _oss_bucket
    if _oss_bucket is not None:
        return _oss_bucket
    with _oss_bucket_lock:
        if _oss_bucket is not None:
            return _oss_bucket
        try:
            import oss2
            _raise_oss_pool_size()
            ak = _cfg.PAGE_IMAGE_OSS_AK or _cfg.OSS_ACCESS_KEY
            sk = _cfg.PAGE_IMAGE_OSS_SK or _cfg.OSS_ACCESS_SECRET
            endpoint = _cfg.PAGE_IMAGE_OSS_ENDPOINT or _cfg.OSS_ENDPOINT
            bucket_name = _cfg.PAGE_IMAGE_OSS_BUCKET or _cfg.OSS_BUCKET
            if not bucket_name:
                logger.warning("PAGE_IMAGE_OSS_BUCKET / OSS_BUCKET 均未配置，图片溯源不可用")
                return None
            auth = oss2.Auth(ak, sk)
            _oss_bucket = oss2.Bucket(auth, endpoint, bucket_name)
            return _oss_bucket
        except Exception as e:
            logger.error(f"初始化 page image OSS Bucket 失败: {e}")
            return None


# ── 批量导入源主 OSS Bucket（源 PDF 直读，免签名 URL 过期）──
_src_oss_bucket = None
_src_oss_bucket_lock = threading.Lock()


def _get_source_oss_bucket():
    """懒初始化批量导入源主 OSS Bucket（线程安全单例）。

    源 PDF 存于主 OSS（OSS_BUCKET）的 PROD/STANDARD_FILE/ 前缀下，
    与页面图片 bucket 可能不同桶；复用当前凭证签名直读对象，
    避免 registry 中 oss_url 签名直链过期后源 PDF 不可读。
    """
    global _src_oss_bucket
    if _src_oss_bucket is not None:
        return _src_oss_bucket
    with _src_oss_bucket_lock:
        if _src_oss_bucket is not None:
            return _src_oss_bucket
        try:
            import oss2
            _raise_oss_pool_size()
            ak = _cfg.OSS_ACCESS_KEY
            sk = _cfg.OSS_ACCESS_SECRET
            endpoint = _cfg.OSS_ENDPOINT
            bucket_name = _cfg.OSS_BUCKET
            if not (ak and sk and bucket_name):
                logger.warning("主 OSS 未配置（OSS_ACCESS_KEY/OSS_ACCESS_SECRET/OSS_BUCKET），源 PDF 直读不可用")
                return None
            _src_oss_bucket = oss2.Bucket(oss2.Auth(ak, sk), endpoint, bucket_name)
            return _src_oss_bucket
        except Exception as e:
            logger.error(f"初始化源 PDF 主 OSS Bucket 失败: {e}")
            return None


def _make_oss_key(standard_code: str, page_num: int) -> str:
    """生成 OSS Key：{OSS_PREFIX}/{standard_code}/{page_num}.jpg"""
    # 标准号中的 / 和空格替换为 _ 以避免目录层级过深
    safe_code = standard_code.replace("/", "_").replace(" ", "_")
    return f"{OSS_PREFIX}/{safe_code}/{page_num}.jpg"


# ── 存储模式分发：local（默认）/ oss（可选）──────────────────────────────
# 所有存储操作（存在性探测 / 上传 / 签名）经 _storage_mode() 内部分发，
# 懒渲染（_get_legacy_url）/ 批量预提取（extract_all_pages）/ 批量取链
# （get_page_image_urls_oss_batch）调用方零改动即支持本地存储。
_storage_mode_warned = False


def _storage_mode() -> str:
    """生效存储模式：oss 仅当显式配置且 bucket 可用，否则回落 local（告警一次）。"""
    global _storage_mode_warned
    mode = str(getattr(_cfg, "PAGE_IMAGE_STORAGE", "local") or "local").strip().lower()
    if mode == "oss":
        if _get_page_image_bucket() is not None:
            return "oss"
        if not _storage_mode_warned:
            _storage_mode_warned = True
            logger.warning("PAGE_IMAGE_STORAGE=oss 但 OSS bucket 不可用，页面图片回落本地存储")
    return "local"


def _local_path_for_key(key: str) -> Path:
    """存储 key → 本地文件路径（相对路径与 OSS 目录结构一致）"""
    root = Path(getattr(_cfg, "PAGE_IMAGE_LOCAL_DIR", None) or (_cfg.DATA_DIR / "page_images"))
    return root / key


# ── 存在性探测结果进程内缓存 ──────────────────────────────────────────
# object_exists 是一次网络 HEAD 请求：同一请求内为多候选附加 oss_url、
# 以及压测重复请求，都会产生大量重复探测（未命中还会产生 oss2 404 INFO 噪声）。
# 此处对探测结果做进程内 TTL 缓存：
#   命中(存在) 缓存 10min —— 页面图片只增不减，脏命中风险极低；
#   未命中     缓存 60s  —— 避免短窗口内高频重复探测/重复渲染，
#                           同时新上传的对象仍能较快可见。
_EXISTS_CACHE_TTL_POS = 600.0
_EXISTS_CACHE_TTL_NEG = 60.0
_EXISTS_CACHE_MAX = 8192
_oss_exists_cache: dict[str, tuple[float, bool]] = {}
_oss_exists_cache_lock = threading.Lock()


def _exists_cache_set(key: str, val: bool) -> None:
    with _oss_exists_cache_lock:
        if len(_oss_exists_cache) >= _EXISTS_CACHE_MAX:
            _oss_exists_cache.clear()
        _oss_exists_cache[key] = (time.time(), bool(val))


def _check_oss_exists(key: str) -> bool:
    """检查页面图片是否已存储（进程内 TTL 缓存；local 查本地文件，oss 走 HEAD 探测）"""
    now = time.time()
    with _oss_exists_cache_lock:
        ent = _oss_exists_cache.get(key)
        if ent:
            ts, val = ent
            if (now - ts) < (_EXISTS_CACHE_TTL_POS if val else _EXISTS_CACHE_TTL_NEG):
                return val
    if _storage_mode() == "local":
        val = _local_path_for_key(key).is_file()
        _exists_cache_set(key, val)
        return val
    bucket = _get_page_image_bucket()
    if not bucket:
        return False
    try:
        val = bool(bucket.object_exists(key))
    except Exception:
        return False
    _exists_cache_set(key, val)
    return val


# ── 签名直链进程内缓存（(source, code, page) → signed_url）─────────────────
# get_page_image_urls_batch 是 /api/kb/context（全候选附加）与 /api/query（used_sources）
# 共用入口。签名 URL 有效期默认 7 天、OTS 快照映射稳定，故短 TTL 缓存完全安全；
# 高并发/压测下重复 (code,page) 直接命中，免除 OTS 查询、OSS HEAD 探测、缺图渲染上传，
# 是承载 5000 次/分钟的关键摊平手段。仅缓存成功取到的非空 URL；超容量整体清空（页面图片只增不减，
# 脏命中风险极低，对齐 _oss_exists_cache 策略）。source 纳入 key：不同数据源返回的直链不同。
_URL_CACHE_TTL = float(getattr(_cfg, "PAGE_IMAGE_URL_CACHE_TTL", 300) or 300)
_URL_CACHE_MAX = int(getattr(_cfg, "PAGE_IMAGE_URL_CACHE_MAX", 20000) or 20000)
_url_cache: dict[tuple[str, str, int], tuple[float, str]] = {}
_url_cache_lock = threading.Lock()


def _url_cache_get(source: str, code: str, pn: int) -> str | None:
    """查签名直链缓存（命中且未过期返回 URL，否则 None）。"""
    now = time.time()
    with _url_cache_lock:
        ent = _url_cache.get((source, code, pn))
        if ent and (now - ent[0]) < _URL_CACHE_TTL:
            return ent[1]
    return None


def _url_cache_set(source: str, code: str, pn: int, url: str) -> None:
    """回填签名直链缓存（仅缓存非空 URL；超容量整体清空）。"""
    if not url:
        return
    with _url_cache_lock:
        if len(_url_cache) >= _URL_CACHE_MAX:
            _url_cache.clear()
        _url_cache[(source, code, pn)] = (time.time(), url)


# ── 本地存储签名 URL（/api/kb/page-image/{safe_code}/{page}.jpg?exp=…&sig=…）──
# <img> 无法携带 Bearer 头 → 公开端点 + HMAC-SHA256(JWT_SECRET, path|exp) 签名，
# 有效期沿用 PAGE_IMAGE_SIGNED_URL_EXPIRES（默认 7 天）；历史消息过期图片经重签链路恢复。
LOCAL_IMAGE_URL_PREFIX = "/api/kb/page-image/"


def _local_signature(path: str, exp: int) -> str:
    import hashlib
    import hmac
    msg = f"{path}|{int(exp)}".encode("utf-8")
    return hmac.new(str(_cfg.JWT_SECRET).encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _local_sign_url(key: str, expires: int | None = None) -> str | None:
    """本地存储签名 URL：key = {OSS_PREFIX}/{safe_code}/{page}.jpg"""
    parts = key.split("/")
    if len(parts) < 2:
        return None
    safe_code, fname = parts[-2], parts[-1]
    exp = int(time.time()) + int(expires or _cfg.PAGE_IMAGE_SIGNED_URL_EXPIRES)
    path = f"{LOCAL_IMAGE_URL_PREFIX}{safe_code}/{fname}"
    return f"{path}?exp={exp}&sig={_local_signature(path, exp)}"


def verify_local_image_signature(safe_code: str, filename: str, exp, sig: str) -> bool:
    """校验本地图片 URL 的有效期与签名（图片公开端点调用）。"""
    import hmac
    try:
        exp_i = int(exp)
    except (TypeError, ValueError):
        return False
    if exp_i < time.time():
        return False
    path = f"{LOCAL_IMAGE_URL_PREFIX}{safe_code}/{filename}"
    return hmac.compare_digest(_local_signature(path, exp_i), str(sig or ""))


def resign_local_image_url(url: str) -> str | None:
    """本地图片 URL 重签：识别 /api/kb/page-image/ 前缀，校验文件存在后重签。

    非本地 URL / 文件不存在 / 解析失败返回 None（调用方回落 OSS 重签逻辑）。
    """
    try:
        from urllib.parse import urlsplit
        p = urlsplit(str(url or "")).path
        idx = p.find(LOCAL_IMAGE_URL_PREFIX)
        if idx < 0:
            return None
        parts = p[idx + len(LOCAL_IMAGE_URL_PREFIX):].split("/")
        if len(parts) != 2:
            return None
        safe_code, fname = parts
        if not fname.endswith(".jpg"):
            return None
        page_num = int(fname[:-4])
        key = f"{OSS_PREFIX}/{safe_code}/{page_num}.jpg"
        if not _local_path_for_key(key).is_file():
            return None
        return _local_sign_url(key)
    except Exception:
        return None


def read_local_page_image(safe_code: str, page_num: int) -> bytes | None:
    """读本地页面图片 JPEG 字节（不存在/异常返回 None）。"""
    try:
        path = _local_path_for_key(f"{OSS_PREFIX}/{safe_code}/{int(page_num)}.jpg")
        return path.read_bytes() if path.is_file() else None
    except Exception:
        return None


def _sign_url(key: str, expires: int | None = None) -> str | None:
    """生成签名 URL（local：后端签名端点；oss：slash_safe=True，key 中的 / 不被转义为 %2F）"""
    if _storage_mode() == "local":
        return _local_sign_url(key, expires)
    bucket = _get_page_image_bucket()
    if not bucket:
        return None
    try:
        exp = expires or _cfg.PAGE_IMAGE_SIGNED_URL_EXPIRES
        return bucket.sign_url("GET", key, exp, slash_safe=True)
    except Exception as e:
        logger.warning(f"生成签名 URL 失败 {key}: {e}")
        return None


def _render_page_from_pdf(pdf_bytes: bytes, page_num: int, dpi: int = 150) -> bytes | None:
    """渲染 PDF 指定页为 JPEG 字节（隔离子进程执行，失败返回 None → URL 置空）。

    ⚠️ 稳定性关键：fitz/MuPDF 是原生 C 库，解析损坏 PDF 内部流（如
    「Failed to open stream」）可能直接触发 SIGSEGV 杀死整个 API 进程
    （容器退出码 139），try/except 无法捕获。故渲染委托给常驻子进程
    （pdf_native_worker）：原生崩溃只终止子进程，主进程感知后自动重建并
    返回 None（图片 URL 置空），绝不拖垮问答主流程；子进程串行执行也
    消除了线程池并发 fitz 的线程安全隐患。

    Args:
        pdf_bytes: PDF 文件字节
        page_num: 1-indexed 页码（与 chunk 中存储的 page_num 一致，即 page_idx + 1）
        dpi: 渲染分辨率
    Returns:
        JPEG 字节，失败（含子进程崩溃/超时/页面异常）返回 None
    """
    try:
        jpeg_bytes = run_pdf_op(
            "render_page", (pdf_bytes, int(page_num), int(dpi)),
            timeout=float(getattr(_cfg, "PAGE_IMAGE_RENDER_TIMEOUT", 60) or 60))
        if not jpeg_bytes:
            logger.warning(f"渲染 PDF 页面失败 page={page_num}（子进程渲染不可用或页面异常），图片 URL 置空")
            return None
        return jpeg_bytes
    except Exception as e:
        logger.warning(f"渲染 PDF 页面失败 page={page_num}: {e}")
        return None


def _extract_oss_key_from_url(url: str) -> str:
    """从签名 URL 解析 OSS 对象 key（path 部分 URL 解码）；失败返回空串。

    示例：https://your-bucket.oss-cn-hangzhou.aliyuncs.com/PROD/STANDARD_FILE/x.pdf?OSSAccessKeyId=...
    → PROD/STANDARD_FILE/x.pdf
    """
    if not url:
        return ""
    try:
        from urllib.parse import urlparse, unquote
        return unquote(urlparse(url).path or "").lstrip("/")
    except Exception:
        return ""


def _resolve_registry_entry(standard_code: str, kb_suffix: str | None = None) -> dict | None:
    """按 standard_code 查 registry 条目（本地文件 + KV 双读，KV 补缺失字段）。

    容器部署下本地 registry 文件可能缺条目 / 缺 oss 字段，而 KV（PolarDB 镜像）
    为多副本权威；两者合并避免 oss_key/oss_url 缺失导致下载失败。

    ⚠️ 知识库作用域（多库源文件解析关键）：
      - kb_suffix 显式传入（如 "_v4" / "_liujiaoluomu"）→ 只查该库作用域的
        registry 文件 standards_registry{sfx}.json 与 KV standards_registry{sfx}，
        不依赖也不受全局活跃库影响。这是修复「非轴承库调用 oss_url 丢失」的核心：
        此前无论请求哪个库，源 PDF 都只从全局活跃库 registry 解析，导致查询
        非活跃库时找不到该库标准号对应的源文件而无法渲染页面图片。
      - kb_suffix=None（旧调用/未知作用域）→ 回退全局活跃库口径（向后兼容）。
    """
    scoped = kb_suffix is not None
    entry: dict | None = None
    try:
        import json
        if scoped:
            from config import DATA_DIR
            rf = DATA_DIR / f"standards_registry{kb_suffix}.json"
        else:
            from config import get_registry_file
            rf = get_registry_file()
        if rf.exists():
            reg = json.loads(rf.read_text(encoding="utf-8"))
            entry = next(
                (e for e in reg.get("entries", []) if e.get("standard_code") == standard_code),
                None,
            )
    except Exception as e:
        logger.debug(f"读取本地 registry 失败 {standard_code}（sfx={kb_suffix!r}）: {e}")
    try:
        from app.kb_meta_kv import kv_load, get_kv_key_registry
        kv_key = f"standards_registry{kb_suffix}" if scoped else get_kv_key_registry()
        kv_reg = kv_load(kv_key) or {}
        kv_e = next(
            (e for e in kv_reg.get("entries", []) if e.get("standard_code") == standard_code),
            None,
        )
        if kv_e:
            if entry is None:
                entry = dict(kv_e)
            else:
                for f in ("oss_key", "oss_url", "file_path", "doc_id"):
                    if not entry.get(f) and kv_e.get(f):
                        entry[f] = kv_e[f]
    except Exception as e:
        logger.debug(f"读取 KV registry 失败 {standard_code}（sfx={kb_suffix!r}）: {e}")
    return entry


def _resolve_local_source_path(entry: dict) -> Path | None:
    """本地源文件回退路径（容忍上传目录常量位置变化）。

    上传目录口径与 knowledge_base 路由 UPLOAD_DIR 一致：
    config.STANDARDS_DIR / "上传文档"；标准源文件亦共居 STANDARDS_DIR 目录树。
    """
    fp = entry.get("file_path", "") or ""
    name = Path(fp).name if fp else ""
    if not name:
        return None
    candidates: list[Path] = []
    up = getattr(_cfg, "UPLOAD_DIR", None)
    if up:
        candidates.append(Path(up) / name)
    std = getattr(_cfg, "STANDARDS_DIR", None)
    if std:
        candidates.append(Path(std) / "上传文档" / name)
        candidates.append(Path(std) / name)
    for c in candidates:
        try:
            if c.exists():
                return c
        except Exception:
            continue
    return None


def _download_oss_object_bytes(key: str) -> bytes | None:
    """从主 OSS bucket 直读对象字节（当前凭证签名，无过期问题）"""
    bucket = _get_source_oss_bucket()
    if not bucket or not key:
        return None
    try:
        return bucket.get_object(key).read()
    except Exception as e:
        logger.debug(f"OSS 直读源 PDF 对象失败 {key}: {e}")
        return None


def _download_source_pdf(standard_code: str, kb_suffix: str | None = None) -> bytes | None:
    """下载源 PDF 字节（三级回退，按可靠性排序）：

    1. OSS 对象直读（永久有效）：registry oss_key（或从 oss_url 解析）→
       主 OSS bucket get_object，当前凭证签名，无 URL 过期问题；
    2. 签名直链 HTTP 下载：registry oss_url（可能已过期，失败进下一级）；
    3. 本地文件回退：上传目录（STANDARDS_DIR/"上传文档"，与路由 UPLOAD_DIR
       同口径）与标准文件共居目录，容忍常量缺失不再抛 ImportError。

    kb_suffix：知识库作用域后缀，透传给 _resolve_registry_entry 以在「请求指定库」
    的 registry 中解析源文件（修复非活跃库找不到源 PDF 导致 oss_url 丢失）；
    None 时回退全局活跃库口径。
    """
    try:
        entry = _resolve_registry_entry(standard_code, kb_suffix)
        if not entry:
            return None

        # 1) OSS 对象直读（首选，永久有效）
        oss_key = entry.get("oss_key", "") or _extract_oss_key_from_url(entry.get("oss_url", ""))
        if oss_key:
            data = _download_oss_object_bytes(oss_key)
            if data:
                return data

        # 2) 签名直链 HTTP 下载（可能过期）
        oss_url = entry.get("oss_url", "")
        if oss_url:
            try:
                import urllib.request
                req = urllib.request.Request(oss_url, headers={"User-Agent": "HrRAG/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.read()
            except Exception as ue:
                logger.debug(f"源 PDF 签名直链下载失败 {standard_code}: {ue}")

        # 3) 本地文件回退
        local_path = _resolve_local_source_path(entry)
        if local_path is not None:
            return local_path.read_bytes()

        return None
    except Exception as e:
        logger.warning(f"下载源 PDF 失败 {standard_code}: {e}")
        return None


def _upload_to_page_oss(key: str, jpeg_bytes: bytes) -> bool:
    """持久化页面图片 JPEG（local：原子写本地文件；oss：上传 page image bucket）"""
    if _storage_mode() == "local":
        try:
            path = _local_path_for_key(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
            tmp.write_bytes(jpeg_bytes)
            os.replace(tmp, path)  # 原子替换，避免并发读到半截文件
            _exists_cache_set(key, True)  # 写入成功即标记存在，后续探测免 IO
            return True
        except Exception as e:
            logger.warning(f"页面图片写本地失败 {key}: {e}")
            return False
    bucket = _get_page_image_bucket()
    if not bucket:
        return False
    try:
        bucket.put_object(key, jpeg_bytes, headers={"Content-Type": "image/jpeg"})
        _exists_cache_set(key, True)  # 上传成功即标记存在，后续探测免 HEAD
        return True
    except Exception as e:
        logger.warning(f"上传图片到 OSS 失败 {key}: {e}")
        return False


def _get_legacy_url(standard_code: str, page_num: int, allow_lazy: bool,
                    kb_suffix: str | None = None) -> str | None:
    """legacy_render 路径：缓存查询 + 可选懒渲染（fitz 渲染源 PDF → 上传 → 签名）。

    allow_lazy=False（问答场景）仅查缓存，不触发下载/渲染阻塞主流程。
    kb_suffix：知识库作用域后缀，缺图渲染时透传给源 PDF 解析（多库正确定位源文件）。
    """
    key = _make_oss_key(standard_code, page_num)

    # 缓存命中：直接返回签名 URL
    if _check_oss_exists(key):
        return _sign_url(key)

    # 缓存未命中 + 不允许懒渲染（问答场景，避免阻塞）
    if not allow_lazy:
        return None

    # 缓存未命中：渲染并上传
    pdf_bytes = _download_source_pdf(standard_code, kb_suffix)
    if not pdf_bytes:
        logger.warning(f"源 PDF 不可用，无法渲染图片: {standard_code}")
        return None

    dpi = _cfg.PAGE_IMAGE_DPI
    jpeg_bytes = _render_page_from_pdf(pdf_bytes, page_num, dpi=dpi)
    if not jpeg_bytes:
        return None

    if _upload_to_page_oss(key, jpeg_bytes):
        logger.info(f"页面图片已存储({_storage_mode()}): {key} ({len(jpeg_bytes)} bytes)")
        return _sign_url(key)

    return None


def resolve_page_image_source(override: bool | None = None) -> str:
    """解析生效的页面图片数据源（供管理端两选项与请求级入参共用）。

    override=True  → "oss_render"（强制 OSS 截图渲染路径，忽略管理端选项）
    override=False → "off"（本请求不返回图片）
    override=None  → 管理端 KV 设置 page_image_source，未设置时回退 config.PAGE_IMAGE_SOURCE

    归一化：旧值 "legacy_render"/"oss" → "oss_render"；"ots_snapshot"/"ots" → "ots_snapshot"。
    返回值域："oss_render" | "ots_snapshot" | "off"。
    """
    if override is True:
        return "oss_render"
    if override is False:
        return "off"
    val = ""
    try:
        from retrieval.feature_flags import get_str_setting
        val = get_str_setting("page_image_source", "")
    except Exception:
        val = ""
    if not val:
        val = getattr(_cfg, "PAGE_IMAGE_SOURCE", "ots_snapshot") or "ots_snapshot"
    val = str(val).strip().lower()
    if val in ("legacy_render", "oss_render", "oss"):
        return "oss_render"
    if val in ("ots_snapshot", "ots"):
        return "ots_snapshot"
    return "ots_snapshot"


def get_page_image_url(standard_code: str, page_num: int, allow_lazy: bool = True,
                       source: str | None = None, kb_suffix: str | None = None) -> str | None:
    """获取指定标准指定页的图片签名 URL（按生效数据源分发）。

    数据源（resolve_page_image_source）：
      - "oss_render"：OSS 截图渲染路径（_get_legacy_url）——查缓存
        {OSS_PREFIX}/{code}/{page}.jpg；未命中 + allow_lazy=True → 下载源 PDF→fitz
        渲染→上传→签名；allow_lazy=False 仅查缓存。
      - "ots_snapshot"：查 OTS 快照签名直链；未命中回退 OSS 缓存（保留历史兜底）。
      - "off"：直接返回 None。

    Args:
        standard_code: 标准号
        page_num: 1-indexed 页码
        allow_lazy: 允许懒渲染（False 时仅检查缓存，不触发下载/渲染/上传）
        source: 显式指定数据源（非 None 时为「强制路径」，绕过 PAGE_IMAGE_ENABLED
            总开关，仅要求对应 bucket 已配置）；None 时由 resolve_page_image_source 解析，
            并尊重 PAGE_IMAGE_ENABLED 总开关（保持既有行为）。
        kb_suffix: 知识库作用域后缀，缺图渲染时用于在「请求指定库」registry 解析源 PDF
            （修复非活跃库 oss_url 丢失）；None 时回退全局活跃库口径。
    """
    forced = source is not None
    src = source if forced else resolve_page_image_source(None)
    if src == "off":
        return None
    # 非强制（跟随默认/管理端）时尊重总开关；强制路径绕过（否则 PAGE_IMAGE_ENABLED=0 会永远无图）
    if not forced and not _cfg.PAGE_IMAGE_ENABLED:
        return None

    if src == "oss_render":
        return _get_legacy_url(standard_code, page_num, allow_lazy, kb_suffix)

    # ots_snapshot：直接查 OTS 快照并签名；未命中回退 legacy 缓存（保留历史兜底）
    try:
        from knowledge_base.page_snapshot_service import get_snapshot_image_url
        url = get_snapshot_image_url(standard_code, page_num, force=forced)
        if url:
            return url
        logger.debug(f"OTS 快照溯源未命中 {standard_code} p.{page_num}，回退 legacy 缓存")
    except Exception as e:
        logger.debug(f"OTS 快照溯源异常 {standard_code} p.{page_num}，回退 legacy：{e}")
    return _get_legacy_url(standard_code, page_num, allow_lazy, kb_suffix)


def get_page_image_urls(standard_code: str, page_nums: list[int]) -> list[dict]:
    """批量获取页面图片 URL，返回 [{url, page_num}]"""
    results = []
    for pn in page_nums:
        url = get_page_image_url(standard_code, pn)
        if url:
            results.append({"url": url, "page_num": pn})
    return results


def get_page_image_urls_oss_batch(
    items: list[tuple[str, int]],
    allow_lazy: bool = True,
    max_workers: int | None = None,
    kb_suffix: str | None = None,
) -> dict[tuple[str, int], str]:
    """批量获取 (标准号, 页码) 的 OSS 页面图片签名 URL（并行渲染缺失页，速度优化）。

    优化点：
    - 去重 (code, page)；
    - 命中 OSS 已存在对象（_check_oss_exists）直接签名，绝不重复截图；
    - 未命中项按 code 分组，同一 PDF 只下载一次（串行预热 _get_source_pdf_cached
      进程内缓存），多页用线程池并行 fitz 渲染 → 上传 → 签名；
    - 任一环节异常静默降级为「无该项 URL」，不影响主流程。

    Returns: {(code, page): signed_url}，仅包含成功取到 URL 的项。
    """
    result: dict[tuple[str, int], str] = {}
    if not items:
        return result

    # 规整 + 去重
    norm: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for code, page in items:
        try:
            pn = int(page)
        except (TypeError, ValueError):
            continue
        if not code or pn < 1:
            continue
        k = (code, pn)
        if k in seen:
            continue
        seen.add(k)
        norm.append(k)
    if not norm:
        return result

    # 存储可用性：local 恒可用；oss 模式 bucket 不可用时 _storage_mode 已自动回落 local
    if _storage_mode() == "oss" and _get_page_image_bucket() is None:
        logger.warning("page image OSS bucket 未配置，批量图片溯源不可用")
        return result

    dpi = _cfg.PAGE_IMAGE_DPI
    from concurrent.futures import ThreadPoolExecutor
    # 1. 先查缓存命中项（并行 HEAD 探测 + 签名，避免串行网络往返拖慢响应），收集缺失项
    missing: list[tuple[str, int]] = []
    probe_workers = max(4, min(16, len(norm)))
    with ThreadPoolExecutor(max_workers=probe_workers,
                            thread_name_prefix="oss-exists-probe") as probe_ex:
        exists_flags = list(probe_ex.map(
            lambda t: _check_oss_exists(_make_oss_key(t[0], t[1])), norm))
    for (code, pn), exists in zip(norm, exists_flags):
        if exists:
            url = _sign_url(_make_oss_key(code, pn))
            if url:
                result[(code, pn)] = url
        else:
            missing.append((code, pn))

    if not missing or not allow_lazy:
        return result

    # 2. 缺失项按 code 分组；PDF 字节在渲染线程内按 code 加锁获取（同一 code 只下载
    #    一次），避免主线程串行下载多份源 PDF（每份数 MB）导致响应线性变慢
    by_code: dict[str, list[int]] = {}
    for code, pn in missing:
        by_code.setdefault(code, []).append(pn)

    workers = max(1, int(max_workers or _cfg.PAGE_IMAGE_MAX_CONCURRENT or 4))

    def _render_one(code: str, pn: int) -> tuple[tuple[str, int], str | None]:
        try:
            pdf_bytes = _get_source_pdf_cached(code, kb_suffix)
            if not pdf_bytes:
                return (code, pn), None
            jpeg = _render_page_from_pdf(pdf_bytes, pn, dpi=dpi)
            if not jpeg:
                return (code, pn), None
            key = _make_oss_key(code, pn)
            if _upload_to_page_oss(key, jpeg):
                return (code, pn), _sign_url(key)
        except Exception as e:
            logger.debug(f"[oss-batch] 渲染上传失败 {code} p.{pn}: {e}")
        return (code, pn), None

    # 3. 线程池并行渲染上传
    tasks = [(code, pn) for code, pages in by_code.items() for pn in pages]
    try:
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="oss-page-render") as ex:
            for ck, url in ex.map(lambda t: _render_one(t[0], t[1]), tasks):
                if url:
                    result[ck] = url
    except Exception as e:
        logger.warning(f"[oss-batch] 并行渲染异常（降级为已缓存结果）: {e}")

    return result


def get_page_image_urls_batch(
    items: list[tuple[str, int]],
    source: str,
    allow_lazy: bool | None = None,
    max_workers: int | None = None,
    kb_suffix: str | None = None,
) -> dict[tuple[str, int], str]:
    """并行批量获取 (标准号, 页码) → 签名 URL（按数据源分发）。

    为 /api/kb/context 等「全候选附加图片直链」场景设计：避免逐候选串行网络往返
    （OTS 查快照 / OSS HEAD 探测）把接口响应拖慢数秒。
    - oss_render：委托 get_page_image_urls_oss_batch（并行探测 + 并行渲染上传）；
    - ots_snapshot：线程池并行 get_page_image_url(source="ots_snapshot", allow_lazy=False)。
    任一环节异常静默降级为「无该项 URL」，不影响主流程。

    Returns: {(code, page): signed_url}，仅包含成功取到 URL 的项。
    """
    if not items:
        return {}
    pairs: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for code, page in items:
        try:
            pn = int(page)
        except (TypeError, ValueError):
            continue
        if not code or pn < 1 or (code, pn) in seen:
            continue
        seen.add((code, pn))
        pairs.append((code, pn))
    if not pairs:
        return {}
    # 先查签名直链缓存：命中项直接返回，仅未命中项走实际取链（OTS/OSS）
    out: dict[tuple[str, int], str] = {}
    pending: list[tuple[str, int]] = []
    for code, pn in pairs:
        cached = _url_cache_get(source, code, pn)
        if cached:
            out[(code, pn)] = cached
        else:
            pending.append((code, pn))
    if not pending:
        return out
    if source == "oss_render":
        fetched = get_page_image_urls_oss_batch(
            pending,
            allow_lazy=True if allow_lazy is None else allow_lazy,
            max_workers=max_workers,
            kb_suffix=kb_suffix,
        )
    else:
        lazy = False if allow_lazy is None else allow_lazy
        workers = max(4, min(16, len(pending))) if max_workers is None else max(1, int(max_workers))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="page-img-batch") as ex:
            urls = list(ex.map(lambda t: get_page_image_url(t[0], t[1], lazy, source, kb_suffix), pending))
        fetched = {}
        for (code, pn), url in zip(pending, urls):
            if url:
                fetched[(code, pn)] = url
    # 回填缓存 + 合并结果
    for (code, pn), url in fetched.items():
        _url_cache_set(source, code, pn, url)
        out[(code, pn)] = url
    return out


# ── 溯源图片高亮（零 VLM：本地 OCR / PDF 文本层 行坐标 ↔ chunk 文本匹配）──
#
# 背景：国标 PDF 多为扫描版/坏字体编码（外部 OCR _meta.text_readable=false），
# PDF 文本层不可读；chunk 文本由 VLM 解析产生，全链路无现成坐标数据。
# 为零成本获取坐标，采用两级方案：
#   主路径：对 OTS 快照 PNG 做**本地 OCR**（rapidocr-onnxruntime，onnx 本地推理、
#           无 API 花费），得到图片像素空间的文本行 + bbox，并按 (docId,pageSeq) 缓存；
#   兜底：  若源 PDF 文本层健康（可读出中文行），直接用 fitz 行坐标；
#   匹配：  chunk 行与页面行做「NFKC + 去空白去标点」归一化后，用最长公共块/包含关系
#           命中行，垂直邻近行合并为区域，换算为页面百分比坐标供前端叠红框。

import re as _re
import struct as _struct
import unicodedata as _unicodedata

# 归一化后仅保留：字母数字、CJK 统一表意文字、百分号
_NORM_KEEP_RE = _re.compile(r"[^0-9A-Za-z\u4e00-\u9fff%]+")
_CJK_RE = _re.compile(r"[一-鿿]")

# 源 PDF 字节进程内缓存（避免重复下载）
_pdf_bytes_cache: dict[str, bytes] = {}
_pdf_bytes_lock = threading.Lock()
_PDF_CACHE_MAX = 8

# 按 code 的下载互斥锁：并发未命中同一 code 时只下载一次
_pdf_dl_locks: dict[str, threading.Lock] = {}
_pdf_dl_locks_guard = threading.Lock()

# 本地 OCR 引擎单例 + 快照 OCR 结果缓存（key=(docId,pageSeq)）
_ocr_engine = None
_ocr_engine_lock = threading.Lock()
_ocr_lines_cache: dict[tuple[str, int], dict] = {}
_ocr_cache_lock = threading.Lock()
_OCR_CACHE_MAX = 64


def _norm_text(s: str) -> str:
    """归一化文本：NFKC 统一全半角 → 去空白/标点 → 小写。"""
    return _NORM_KEEP_RE.sub("", _unicodedata.normalize("NFKC", s or "")).lower()


def _get_source_pdf_cached(standard_code: str, kb_suffix: str | None = None) -> bytes | None:
    """带进程内缓存的源 PDF 下载（按 code 加锁：并发未命中同一 code 只下载一次）。

    缓存按 standard_code 归并：同一标准号即同一份源文档（跨库共用），命中即复用；
    仅在缓存未命中真正下载时用 kb_suffix 到「请求指定库」registry 解析源文件。
    """
    with _pdf_bytes_lock:
        if standard_code in _pdf_bytes_cache:
            return _pdf_bytes_cache[standard_code]
    with _pdf_dl_locks_guard:
        code_lock = _pdf_dl_locks.setdefault(standard_code, threading.Lock())
    with code_lock:
        # 双重检查：等锁期间可能已被其他线程下载完成
        with _pdf_bytes_lock:
            if standard_code in _pdf_bytes_cache:
                return _pdf_bytes_cache[standard_code]
        pdf_bytes = _download_source_pdf(standard_code, kb_suffix)
        if pdf_bytes:
            with _pdf_bytes_lock:
                while len(_pdf_bytes_cache) >= _PDF_CACHE_MAX:
                    _pdf_bytes_cache.pop(next(iter(_pdf_bytes_cache)))
                _pdf_bytes_cache[standard_code] = pdf_bytes
        return pdf_bytes


def _get_ocr_engine():
    """懒加载本地 OCR 引擎（rapidocr-onnxruntime，onnx 本地推理零花费）"""
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    with _ocr_engine_lock:
        if _ocr_engine is not None:
            return _ocr_engine
        try:
            from rapidocr_onnxruntime import RapidOCR
            _ocr_engine = RapidOCR()
            logger.info("[highlight] 本地 OCR 引擎已加载（rapidocr-onnxruntime）")
        except Exception as e:
            logger.warning(f"[highlight] 本地 OCR 引擎不可用: {e}")
            _ocr_engine = None
        return _ocr_engine


def _ocr_snapshot_lines(png_bytes: bytes) -> dict | None:
    """本地 OCR 快照 PNG → {"lines": [(norm,(x0,y0,x1,y1))], "w", "h"}（像素坐标）"""
    engine = _get_ocr_engine()
    if engine is None or not png_bytes:
        return None
    try:
        import cv2
        import numpy as np
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        result, _elapse = engine(img)
        lines: list[tuple[str, tuple[float, float, float, float]]] = []
        for row in result or []:
            box, text = row[0], row[1]
            n = _norm_text(text)
            if not n:
                continue
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            lines.append((n, (min(xs), min(ys), max(xs), max(ys))))
        return {"lines": lines, "w": float(w), "h": float(h)}
    except Exception as e:
        logger.warning(f"[highlight] 快照 OCR 失败: {e}")
        return None


def _get_snapshot_ocr_lines(standard_code: str, page_num: int) -> dict | None:
    """获取快照页 OCR 行（带进程内缓存）：docId → pageKey → 下载 PNG → 本地 OCR"""
    try:
        from knowledge_base import page_snapshot_service as _pss
        doc_id = _pss.resolve_doc_id(standard_code)
        if not doc_id:
            return None
        key = (str(doc_id), int(page_num))
        with _ocr_cache_lock:
            if key in _ocr_lines_cache:
                return _ocr_lines_cache[key]
        page_key = _pss.get_page_key(doc_id, int(page_num))
        if not page_key:
            return None
        bucket = _pss._get_oss_bucket()
        if not bucket:
            return None
        png_bytes = bucket.get_object(page_key).read()
        data = _ocr_snapshot_lines(png_bytes)
        if data is not None:
            with _ocr_cache_lock:
                while len(_ocr_lines_cache) >= _OCR_CACHE_MAX:
                    _ocr_lines_cache.pop(next(iter(_ocr_lines_cache)))
                _ocr_lines_cache[key] = data
        return data
    except Exception as e:
        logger.debug(f"[highlight] 快照 OCR 获取失败 {standard_code} p.{page_num}: {e}")
        return None


def _get_local_page_ocr_lines(standard_code: str, page_num: int) -> dict | None:
    """本地存储页面 JPEG → 本地 OCR 行（带进程内缓存；零 API 花费、不依赖 OTS）。"""
    try:
        safe_code = standard_code.replace("/", "_").replace(" ", "_")
        key = f"{OSS_PREFIX}/{safe_code}/{int(page_num)}.jpg"
        ck = (f"local:{key}", 0)
        with _ocr_cache_lock:
            if ck in _ocr_lines_cache:
                return _ocr_lines_cache[ck]
        path = _local_path_for_key(key)
        if not path.is_file():
            return None
        data = _ocr_snapshot_lines(path.read_bytes())  # cv2.imdecode 同样支持 JPEG
        if data is not None:
            with _ocr_cache_lock:
                while len(_ocr_lines_cache) >= _OCR_CACHE_MAX:
                    _ocr_lines_cache.pop(next(iter(_ocr_lines_cache)))
                _ocr_lines_cache[ck] = data
        return data
    except Exception as e:
        logger.debug(f"[highlight] 本地图片 OCR 失败 {standard_code} p.{page_num}: {e}")
        return None


def _pdf_page_lines(pdf_bytes: bytes, page_num: int):
    """提取 PDF 页文本行（隔离子进程执行，防 fitz 原生崩溃拖垮主进程）；
    文本层不健康（乱码/扫描版）或子进程异常返回 None。

    Returns: (lines, page_w, page_h) 或 None
    """
    try:
        return run_pdf_op("page_lines", (pdf_bytes, int(page_num)), timeout=60.0)
    except Exception as e:
        logger.debug(f"[highlight] PDF 文本行提取失败 p.{page_num}: {e}")
        return None


def _match_lines_to_boxes(
    lines: list[tuple[str, tuple[float, float, float, float]]],
    page_w: float,
    page_h: float,
    chunk_text: str,
) -> list[dict]:
    """核心匹配：页面行（任意像素单位）↔ chunk 文本 → 页面百分比红框列表。

    匹配策略（容忍 OCR 个别错字）：
    1. 全页归一化文本拼接，对每个 chunk 行取 SequenceMatcher 公共块（>=6 字符）映射到行；
    2. 短行包含规则：4-8 字符的页面行（如条款标题「6.1外观」）被 chunk 行包含即命中；
    3. 零命中兜底：长行相似度 >= 0.85。
    命中行按垂直邻近合并为区域，换算百分比坐标并外扩留白。
    """
    if not lines or not chunk_text or not page_w or not page_h:
        return []
    import difflib

    # 剔除页眉/页脚区（顶部 10% / 底部 8%）的行：运行标题（标准号）、页码等
    # 会与 chunk 元数据误匹配，且不属于条款内容区域。
    lines = [(n, b) for (n, b) in lines
             if not (b[3] < page_h * 0.10 or b[1] > page_h * 0.92)]
    if not lines:
        return []

    # chunk 行归一化；丢弃「[章节层级 …]」类 KB 附加标记行（其拼接的祖先标题
    # 会造成跨行误匹配），保留「【…条款 x】标题（p.N …）」行（供标题短行包含匹配）。
    chunk_norms = []
    for l in chunk_text.split("\n"):
        if l.strip().startswith("["):
            continue
        n = _norm_text(l)
        if len(n) >= 6:
            chunk_norms.append(n)
    if not chunk_norms:
        return []

    # 全页拼接 + 字符偏移 → 行索引
    offsets: list[tuple[int, int, int]] = []
    parts: list[str] = []
    pos = 0
    for i, (n, _b) in enumerate(lines):
        parts.append(n)
        offsets.append((pos, pos + len(n), i))
        pos += len(n)
    full = "".join(parts)

    matched: set[int] = set()
    for cn in chunk_norms:
        sm = difflib.SequenceMatcher(None, cn, full, autojunk=False)
        for block in sm.get_matching_blocks():
            if block.size < 6:
                continue
            b0, b1 = block.b, block.b + block.size
            for (s, e, li) in offsets:
                ov = min(e, b1) - max(s, b0)
                if ov <= 0:
                    continue
                nlen = e - s
                # 跨行公共块按行校验：行内重叠 >=6 字符，或整行（>=4 字符）被块包含
                if ov >= 6 or (ov == nlen and nlen >= 4):
                    matched.add(li)
    # 短行包含（条款标题等）
    for i, (n, _b) in enumerate(lines):
        if 4 <= len(n) <= 8:
            for cn in chunk_norms:
                if n in cn:
                    matched.add(i)
                    break
    # 零命中兜底：长行相似度
    if not matched:
        for i, (n, _b) in enumerate(lines):
            if len(n) < 12:
                continue
            for cn in chunk_norms:
                if len(cn) < 12:
                    continue
                if difflib.SequenceMatcher(None, n, cn).ratio() >= 0.85:
                    matched.add(i)
                    break
    if not matched:
        return []

    # 垂直邻近命中行合并为区域（如：条款标题行 + 正文行）
    regions: list[list[float]] = []
    prev_i = -10
    prev_bbox = None
    gap_max = page_h * 0.015
    for i in sorted(matched):
        bbox = lines[i][1]
        merge = (
            prev_bbox is not None
            and (i - prev_i) <= 2
            and (bbox[1] - prev_bbox[3]) <= gap_max
        )
        if merge:
            r = regions[-1]
            r[0] = min(r[0], bbox[0])
            r[1] = min(r[1], bbox[1])
            r[2] = max(r[2], bbox[2])
            r[3] = max(r[3], bbox[3])
        else:
            regions.append([bbox[0], bbox[1], bbox[2], bbox[3]])
        prev_i = i
        prev_bbox = bbox

    # 换算页面百分比坐标（分辨率无关），外扩留白
    pad = 0.4
    boxes: list[dict] = []
    for x0, y0, x1, y1 in regions:
        boxes.append({
            "x0": round(max(0.0, x0 / page_w * 100 - pad), 2),
            "y0": round(max(0.0, y0 / page_h * 100 - pad), 2),
            "x1": round(min(100.0, x1 / page_w * 100 + pad), 2),
            "y1": round(min(100.0, y1 / page_h * 100 + pad), 2),
        })
    return boxes


def compute_page_highlight(
    standard_code: str, page_num: int, chunk_text: str, kb_suffix: str | None = None,
) -> list[dict]:
    """对外入口：standard_code + page_num + chunk 文本 → 红框百分比坐标列表。

    零 VLM 成本：主路径本地 OCR 快照 PNG（结果按页缓存），兜底 PDF 健康文本层。

    kb_suffix：知识库作用域（None → 全局活跃库），兜底路径解析源 PDF registry 时透传，
    保证非活跃库（如 brand_manual）文档也能命中；快照 OCR 路径走 OTS stdNo，与库无关。
    """
    if not standard_code or not chunk_text:
        return []
    if page_num is None or page_num < 1:
        return []

    # 本地存储优先：已渲染的本地 JPEG 直接本地 OCR（零 API 花费、不依赖 OTS）
    if _storage_mode() == "local":
        data = _get_local_page_ocr_lines(standard_code, page_num)
        if data and data.get("lines"):
            boxes = _match_lines_to_boxes(data["lines"], data["w"], data["h"], chunk_text)
            if boxes:
                return boxes

    # 主路径：快照 PNG 本地 OCR
    data = _get_snapshot_ocr_lines(standard_code, page_num)
    if data and data.get("lines"):
        boxes = _match_lines_to_boxes(data["lines"], data["w"], data["h"], chunk_text)
        if boxes:
            return boxes

    # 兜底：源 PDF 健康文本层（透传 kb_suffix，避免非活跃库文档解析不到 registry）
    pdf_bytes = _get_source_pdf_cached(standard_code, kb_suffix)
    if pdf_bytes:
        got = _pdf_page_lines(pdf_bytes, page_num)
        if got:
            lines, w, h = got
            return _match_lines_to_boxes(lines, w, h, chunk_text)

    return []


# ── 批量预提取 ──

_extract_status: dict = {
    "running": False,
    "paused": False,
    "cancelled": False,
    "total": 0,
    "done": 0,
    "failed": 0,
    "skipped": 0,
    "current": "",
    "logs": [],
}
_extract_lock = threading.Lock()

# 暂停 / 终止标志（线程安全，由主循环每次迭代检查）
_pause_flag = threading.Event()   # set() = 暂停中
_cancel_flag = threading.Event()  # set() = 终止


def get_extract_status() -> dict:
    """获取批量提取进度状态"""
    with _extract_lock:
        return dict(_extract_status)


def pause_extract():
    """暂停批量提取"""
    _pause_flag.set()
    with _extract_lock:
        _extract_status["paused"] = True
    logger.info("批量提取已暂停")


def resume_extract():
    """恢复批量提取"""
    _pause_flag.clear()
    with _extract_lock:
        _extract_status["paused"] = False
    logger.info("批量提取已恢复")


def cancel_extract():
    """终止批量提取"""
    _cancel_flag.set()
    _pause_flag.clear()  # 若处于暂停状态，先解除暂停以便循环能退出
    with _extract_lock:
        _extract_status["cancelled"] = True
    logger.info("批量提取已终止")


def extract_all_pages(
    codes: list[str],
    dpi: int = 150,
    max_concurrent: int = 4,
) -> None:
    """批量预提取指定文档的所有页面图片（后台线程执行）。

    优化：
    - 按文档分组，同一 PDF 只下载一次，渲染多页
    - 支持暂停 / 终止
    - 页面去重（同一文档同一页只提取一次）

    Args:
        codes: 标准号列表（空列表=全部已构建文档）
        dpi: 渲染分辨率
        max_concurrent: 并发线程数
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # 重置控制标志
    _pause_flag.clear()
    _cancel_flag.clear()

    with _extract_lock:
        if _extract_status["running"]:
            logger.warning("批量提取已在进行中")
            return
        _extract_status.update({
            "running": True, "paused": False, "cancelled": False,
            "total": 0, "done": 0, "failed": 0,
            "skipped": 0, "current": "", "logs": [],
        })

    def _log(msg: str):
        with _extract_lock:
            _extract_status["logs"].append(msg)
            if len(_extract_status["logs"]) > 200:
                _extract_status["logs"] = _extract_status["logs"][-200:]

    # OTS 快照模式（默认）：本接口语义由「渲染上传」改为「刷新快照映射缓存」。
    # 全表扫描 t_document_page_snapshot 重建 {docId:{pageSeq:pageKey}} 并回写 KV，
    # 复用现有进度/暂停/终止状态机与前端按钮；codes 参数在此模式下忽略（全量刷新）。
    if getattr(_cfg, "PAGE_IMAGE_SOURCE", "ots_snapshot") == "ots_snapshot":
        try:
            _log("开始刷新 OTS 页面快照映射缓存（全量扫描）…")
            with _extract_lock:
                _extract_status["current"] = "refreshing snapshot map"
            from knowledge_base.page_snapshot_service import refresh_snapshot_map
            res = refresh_snapshot_map()
            if res.get("ok"):
                docs = res.get("docs", 0)
                pages = res.get("pages", 0)
                with _extract_lock:
                    _extract_status["total"] = pages
                    _extract_status["done"] = pages
                _log(f"快照映射刷新完成: {docs} 个文档, {pages} 个页面")
            else:
                with _extract_lock:
                    _extract_status["failed"] = 1
                _log(f"快照映射刷新失败: {res.get('error', '未知错误')}")
        except Exception as e:
            with _extract_lock:
                _extract_status["failed"] = 1
            _log(f"快照映射刷新异常: {e}")
        finally:
            with _extract_lock:
                _extract_status["running"] = False
                _extract_status["paused"] = False
                _extract_status["current"] = ""
        return

    # 获取目标文档列表
    try:
        from retrieval.retriever import get_kb
        kb = get_kb()
    except Exception as e:
        _log(f"加载知识库失败: {e}")
        with _extract_lock:
            _extract_status["running"] = False
        return

    if not codes:
        codes = list(kb.documents.keys())

    # 按文档分组统计页面（去重）
    doc_page_map: dict[str, set[int]] = {}
    for code in codes:
        std = kb.documents.get(code)
        if not std:
            continue
        page_nums: set[int] = set()
        for c in std.clauses.values():
            if c.page_num is not None:
                page_nums.add(c.page_num)
        for t in std.tables.values():
            if t.page_num is not None:
                page_nums.add(t.page_num)
        if page_nums:
            doc_page_map[code] = page_nums

    total_pages = sum(len(pns) for pns in doc_page_map.values())
    with _extract_lock:
        _extract_status["total"] = total_pages
    _log(f"开始批量提取: {len(doc_page_map)} 个文档, {total_pages} 个页面（已去重）")

    def _extract_doc_pages(code: str, page_nums: set[int]) -> tuple[int, int, int]:
        """提取单个文档的多页图片。同一 PDF 只下载一次。

        Returns: (done_count, skipped_count, failed_count)
        """
        done = skipped = failed = 0

        # 先检查哪些页需要提取（OSS 缓存命中则跳过）
        need_render: list[int] = []
        for pn in sorted(page_nums):
            key = _make_oss_key(code, pn)
            if _check_oss_exists(key):
                skipped += 1
            else:
                need_render.append(pn)

        if not need_render:
            return done, skipped, failed

        # 下载一次 PDF，渲染多页
        pdf_bytes = _download_source_pdf(code)
        if not pdf_bytes:
            _log(f"[fail] {code}: 源 PDF 不可用，{len(need_render)} 页跳过")
            return 0, skipped, len(need_render)

        for pn in need_render:
            # 检查暂停 / 终止
            while _pause_flag.is_set() and not _cancel_flag.is_set():
                import time
                time.sleep(0.5)
            if _cancel_flag.is_set():
                return done, skipped, failed + len(need_render) - need_render.index(pn)

            with _extract_lock:
                _extract_status["current"] = f"{code} p.{pn}"

            jpeg = _render_page_from_pdf(pdf_bytes, pn, dpi=dpi)
            if not jpeg:
                failed += 1
                continue

            key = _make_oss_key(code, pn)
            if _upload_to_page_oss(key, jpeg):
                done += 1
            else:
                failed += 1

        return done, skipped, failed

    try:
        # 按文档串行处理（每个文档内多页共享 PDF 字节，避免重复下载）
        # 文档间也用线程池并行
        with ThreadPoolExecutor(max_workers=max_concurrent) as executor:
            future_map = {}
            for code, page_nums in doc_page_map.items():
                if _cancel_flag.is_set():
                    break
                f = executor.submit(_extract_doc_pages, code, page_nums)
                future_map[f] = code

            for future in as_completed(future_map):
                if _cancel_flag.is_set():
                    # 取消剩余任务
                    for fut in future_map:
                        fut.cancel()
                    _log("批量提取已被终止")
                    break
                code = future_map[future]
                try:
                    d, s, fl = future.result()
                    with _extract_lock:
                        _extract_status["done"] += d
                        _extract_status["skipped"] += s
                        _extract_status["failed"] += fl
                    if d > 0:
                        _log(f"[ok] {code}: {d} 页成功" + (f", {s} 页缓存" if s else ""))
                    elif fl > 0:
                        _log(f"[fail] {code}: {fl} 页失败")
                except Exception as e:
                    _log(f"[error] {code} 异常: {e}")
                    with _extract_lock:
                        _extract_status["failed"] += len(doc_page_map.get(code, []))

        st = _extract_status
        _log(
            f"批量提取完成: {st['done']} 成功, "
            f"{st['skipped']} 跳过(缓存命中), {st['failed']} 失败"
            + (" [已终止]" if _cancel_flag.is_set() else "")
        )
    finally:
        with _extract_lock:
            _extract_status["running"] = False
            _extract_status["paused"] = False
            _extract_status["current"] = ""
