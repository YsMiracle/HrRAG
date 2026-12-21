# -*- coding: utf-8 -*-
"""
GraphRAG 文档注册表
===================
独立于主 KB registry，维护 GraphRAG 导入的文档记录。

存储位置：data/graph_rag/graph_registry.json
字段：code, filename, oss_url, oss_key, signed_url, parse_status, built_at, error_msg
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── 注册表文件路径 ──────────────────────────────────────────────────────────
_REGISTRY_DIR = Path(__file__).parent.parent / "data" / "graph_rag"
_REGISTRY_FILE = _REGISTRY_DIR / "graph_registry.json"


def _ensure_dir() -> None:
    _REGISTRY_DIR.mkdir(parents=True, exist_ok=True)


def _load_registry() -> dict[str, Any]:
    """加载注册表：优先本地文件"""
    if not _REGISTRY_FILE.exists():
        return {"entries": []}
    try:
        with open(_REGISTRY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"[graph-registry] 加载失败，使用空注册表: {e}")
        return {"entries": []}


def _save_registry(data: dict[str, Any]) -> None:
    """写入注册表"""
    _ensure_dir()
    tmp = _REGISTRY_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(_REGISTRY_FILE)


# ── 公开 API ─────────────────────────────────────────────────────────────

def list_docs(search: str = "", page: int = 1, page_size: int = 50) -> dict[str, Any]:
    """列出已注册文档

    Args:
        search: 按文件名/standard_code 模糊搜索
        page: 页码（1-based）
        page_size: 每页条数

    Returns:
        {"total": int, "entries": list[dict], "page": int, "page_size": int}
    """
    data = _load_registry()
    entries: list[dict] = data.get("entries", [])

    if search:
        s = search.lower()
        entries = [
            e for e in entries
            if s in e.get("filename", "").lower()
            or s in e.get("code", "").lower()
        ]

    total = len(entries)
    start = (page - 1) * page_size
    page_entries = entries[start:start + page_size]
    return {"total": total, "entries": page_entries, "page": page, "page_size": page_size}


def add_doc(
    filename: str,
    oss_url: str = "",
    oss_key: str = "",
    signed_url: str = "",
    code: str = "",
    file_path: str = "",
) -> dict[str, Any]:
    """注册新文档（若 code 已存在则更新）

    Returns:
        新增/更新的条目 dict
    """
    data = _load_registry()
    entries: list[dict] = data.get("entries", [])

    # 若未指定 code，从文件名推断
    if not code:
        stem = Path(filename).stem
        code = f"GRAPH/{stem}"

    # 查找是否已存在
    existing_idx = next(
        (i for i, e in enumerate(entries) if e.get("code") == code),
        None,
    )

    entry: dict[str, Any] = {
        "code": code,
        "filename": filename,
        "oss_url": oss_url,
        "oss_key": oss_key,
        "signed_url": signed_url or oss_url,
        "file_path": file_path,
        "parse_status": "pending",
        "error_msg": "",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "built_at": "",
    }

    if existing_idx is not None:
        # 保留已有字段，合并更新
        existing = entries[existing_idx]
        existing.update({k: v for k, v in entry.items() if v or k in ("parse_status", "error_msg")})
        entry = existing
        entries[existing_idx] = entry
    else:
        entries.append(entry)

    data["entries"] = entries
    _save_registry(data)
    logger.info(f"[graph-registry] 已注册文档: {code} ({filename})")
    return entry


def update_doc(code: str, **fields: Any) -> dict[str, Any] | None:
    """更新指定文档的字段

    Returns:
        更新后的条目，不存在返回 None
    """
    data = _load_registry()
    entries: list[dict] = data.get("entries", [])

    for entry in entries:
        if entry.get("code") == code:
            entry.update(fields)
            _save_registry(data)
            return entry

    return None


def delete_doc(code: str) -> bool:
    """删除文档，成功返回 True"""
    data = _load_registry()
    entries: list[dict] = data.get("entries", [])
    new_entries = [e for e in entries if e.get("code") != code]

    if len(new_entries) == len(entries):
        return False

    data["entries"] = new_entries
    _save_registry(data)
    logger.info(f"[graph-registry] 已删除文档: {code}")
    return True


def get_doc(code: str) -> dict[str, Any] | None:
    """获取单个文档详情"""
    data = _load_registry()
    for entry in data.get("entries", []):
        if entry.get("code") == code:
            return entry
    return None


def get_all_docs() -> list[dict[str, Any]]:
    """获取全部文档列表（内部调用，构建时遍历）"""
    data = _load_registry()
    return data.get("entries", [])


def get_built_docs() -> list[dict[str, Any]]:
    """获取所有已完成解析的文档（供图谱构建使用）"""
    return [
        e for e in get_all_docs()
        if e.get("parse_status") == "completed"
    ]


def refresh_signed_urls() -> dict[str, Any]:
    """刷新注册表中所有文档的 OSS 签名 URL

    复用主 KB 的 oss2 连接配置，返回统计信息。
    """
    try:
        from nacos_config import get_config as _nget
        import oss2
    except ImportError:
        return {"error": "oss2 未安装", "refreshed": 0, "failed": 0, "skipped": 0}

    access_key = _nget("oss.access_key", "")
    access_secret = _nget("oss.access_secret", "")
    endpoint = _nget("oss.endpoint", "https://oss-cn-hangzhou.aliyuncs.com")
    bucket_name = _nget("oss.bucket", "")
    if not access_key or not access_secret or not bucket_name:
        return {"error": "OSS 未配置", "refreshed": 0, "failed": 0, "skipped": 0}

    try:
        auth = oss2.Auth(access_key, access_secret)
        bucket = oss2.Bucket(auth, endpoint, bucket_name, connect_timeout=30)
    except Exception as e:
        return {"error": f"OSS 连接失败: {e}", "refreshed": 0, "failed": 0, "skipped": 0}

    from config import OSS_SIGNED_URL_EXPIRES
    expires = OSS_SIGNED_URL_EXPIRES

    data = _load_registry()
    entries: list[dict] = data.get("entries", [])
    refreshed = failed = skipped = 0

    for entry in entries:
        oss_key = entry.get("oss_key", "")
        if not oss_key:
            # 尝试从 oss_url 解析 key
            url = entry.get("oss_url", "") or entry.get("signed_url", "")
            if url:
                try:
                    from urllib.parse import urlparse, unquote
                    parsed = urlparse(url)
                    path = parsed.path.lstrip("/")
                    oss_key = unquote(path)
                except Exception:
                    pass
        if not oss_key:
            skipped += 1
            continue

        try:
            new_url = bucket.sign_url("GET", oss_key, expires)
            entry["signed_url"] = new_url
            entry["oss_url"] = new_url
            if not entry.get("oss_key"):
                entry["oss_key"] = oss_key
            refreshed += 1
        except Exception as e:
            logger.debug(f"[graph-registry] 签名失败 {oss_key}: {e}")
            failed += 1

    if refreshed > 0:
        _save_registry(data)

    logger.info(
        f"[graph-registry] OSS 签名刷新完成: "
        f"refreshed={refreshed}, failed={failed}, skipped={skipped}"
    )
    return {"refreshed": refreshed, "failed": failed, "skipped": skipped}
