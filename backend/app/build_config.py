# -*- coding: utf-8 -*-
"""
构建参数运行时配置 — PolarDB KV 持久化
═══════════════════════════════════════════════════════════════════
构建参数（VLM 并发、Embedding 批量等）支持管理后台在线修改，
持久化到 PolarDB KV（与 API 配置方案同一存储策略），
按部署环境隔离 key（UAT/PRO 互不影响）。

优先级：KV 存储值 > config.py 硬编码默认值
子进程构建时，_do_rebuild 从本模块获取最终参数并以环境变量注入 build_kb.py。
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ── KV key（按 API profile 隔离，与 API 配置方案同步切换）────────────────
_KV_PREFIX = "build_config:"


def _kv_key() -> str:
    """当前 API profile 的 KV key：build_config:{profile}（uat/pro）"""
    from config import get_active_profile
    return f"{_KV_PREFIX}{get_active_profile()}"


# ── 各环境默认值（KV 中无记录时使用）─────────────────────────────────────
_DEFAULTS_UAT: dict[str, Any] = {
    "vlm_max_workers": 100,
    "vlm_page_delay": 0.12,
    "vlm_max_retries": 3,
    "vlm_rpm_limit": 450,
    "vlm_segment_pages": 100,
    "vlm_segment_timeout": 600,
    "embed_max_workers": 10,
    "embed_batch_size": 100,
    "embed_rpm_limit": 450,
    "sync_max_workers": 10,
    "build_simple_rag": False,
}

_DEFAULTS_PRO: dict[str, Any] = {
    # 实际生效 VLM 并发 = min(vlm_max_workers, VLM_MAX_WORKERS_CEILING)//并行槽数，
    # 默认 1024 与 ceiling 对齐（参数所见即所得），聚合 1024 路可填满 TPM 天花板。
    "vlm_max_workers": 1024,
    # 不做额外提交节流，速率完全交给 VLM RPM 滑动窗口硬限流把控。
    "vlm_page_delay": 0.0,
    "vlm_max_retries": 3,
    # VLM RPM 上限：PRO 模型 RPM=8000 但 TPM=5,000,000 才是真天花板——
    # 单页（200dpi 图经网关压缩≈1280 token + 提示词≈600 + 输出均值≈800）
    # ≈2700 token，TPM 折算≈1850 页/分。设 2500 略高于折算值吸收突发，
    # 实际速率由 TPM 自然收敛；若日志频发 429/限流应回调至 2000 以下。
    "vlm_rpm_limit": 2500,
    "vlm_segment_pages": 100,
    "vlm_segment_timeout": 600,
    # Embedding 批量请求（100 条/批）：text-embedding-v4 RPM=15000/TPM=5M，
    # 单批≈100块×300~500 token≈3~5万 token，TPM 折算≈100~160 批/分为硬约束，
    # RPM 设 6000 留足余量，突发 429 由重试退避兜底；600 并发足以填满。
    "embed_max_workers": 600,
    "embed_batch_size": 100,
    "embed_rpm_limit": 6000,
    "sync_max_workers": 10,
    "build_simple_rag": False,
}

# 参数元信息：前端展示用（名称、描述、类型）
# 说明：不设取值范围（min/max），仅做类型合法性校验——参数合法即可，
# 具体取值由管理员按实际模型 RPM/机器资源自行判断。
PARAM_META: dict[str, dict] = {
    "build_simple_rag": {
        "label": "伴随构建 SimpleRAG",
        "description": "仅影响后续构建，不关闭在线检索；关闭后新增或修改正文不会自动刷新已有 SimpleRAG 数据",
        "type": "bool",
    },
    "vlm_max_workers": {
        "label": "VLM 并发页数",
        "description": "VLM 视觉模型解析 PDF 时的并发页数（qwen3-vl-plus PRO 环境 RPM=8000，UAT环境RPM=500）",
        "type": "int",
    },
    "vlm_page_delay": {
        "label": "VLM 页面提交间隔（秒）",
        "description": "每页 VLM 请求提交间隔，越小越快（0.05s ≈ 20 页/秒）",
        "type": "float",
    },
    "vlm_max_retries": {
        "label": "VLM 单页最大重试次数",
        "description": "VLM 解析单页失败时的最大重试次数",
        "type": "int",
    },
    "vlm_rpm_limit": {
        "label": "VLM RPM 上限",
        "description": "全局 VLM 每分钟请求上限（硬限流）。PRO 模型 RPM=8000，但 TPM=5M 折算约 1850 页/分才是真天花板，建议 2000~2500；日志频发 429/限流时应下调",
        "type": "int",
    },
    "vlm_segment_pages": {
        "label": "长文档分段页数",
        "description": "超长 PDF 按此页数切分临时子文件逐段构建（避免单文件超时/网关拥塞），<=0 不分段",
        "type": "int",
    },
    "vlm_segment_timeout": {
        "label": "单段限时（秒）",
        "description": "分段构建时对每个拆分模块单独限时，段超时跳过该段继续（不整体 failed）；取代对整个文件的固定限时",
        "type": "int",
    },
    "embed_max_workers": {
        "label": "Embedding 并发线程数",
        "description": "单标准内 Embedding API 并发线程数",
        "type": "int",
    },
    "embed_batch_size": {
        "label": "Embedding 每批条数",
        "description": "每批 Embedding 调用包含的文本条数（越小并发度越高）",
        "type": "int",
    },
    "embed_rpm_limit": {
        "label": "Embedding RPM 上限",
        "description": "全局 Embedding 每分钟请求上限（略低于模型 RPM，留安全余量）",
        "type": "int",
    },
    "sync_max_workers": {
        "label": "标准级同步并发数",
        "description": "多个标准同时进行向量同步的并发数",
        "type": "int",
    },
}


def _env_defaults() -> dict[str, Any]:
    """当前 API profile 对应的默认值（pro → PRO 默认，其余 → UAT 默认）"""
    from config import get_active_profile
    return _DEFAULTS_PRO.copy() if get_active_profile() == "pro" else _DEFAULTS_UAT.copy()


# ── 进程内缓存（按 profile 隔离，避免切换 profile 后返回旧值）────────────
_cache: dict[str, dict[str, Any]] = {}


def _load_from_kv() -> dict[str, Any]:
    """从 KV 读取当前 profile 的构建参数；KV 无记录或不可用时返回空 dict"""
    try:
        from app.kb_meta_kv import kv_load
        data = kv_load(_kv_key())
        if isinstance(data, dict):
            return data
    except Exception as e:
        logger.debug(f"[build-config] KV 读取失败（降级默认值）: {e}")
    return {}


def _save_to_kv(params: dict[str, Any]) -> bool:
    """将构建参数写入 KV；失败仅告警"""
    try:
        from app.kb_meta_kv import kv_save
        return kv_save(_kv_key(), params)
    except Exception as e:
        logger.warning(f"[build-config] KV 写入失败: {e}")
        return False


def _invalidate_cache() -> None:
    """清除当前 profile 的进程内缓存"""
    from config import get_active_profile
    _cache.pop(get_active_profile(), None)


# ── 公开 API ─────────────────────────────────────────────────────────────

def get_build_config(refresh: bool = False) -> dict[str, Any]:
    """获取当前构建参数（KV 存储值 ∪ profile 默认值），返回完整参数字典"""
    from config import get_active_profile
    profile = get_active_profile()
    if not refresh and profile in _cache:
        return _cache[profile].copy()

    defaults = _env_defaults()
    kv_values = _load_from_kv()
    # KV 值覆盖默认值
    merged = {**defaults, **kv_values}
    merged["build_simple_rag"] = kv_values.get("build_simple_rag") is True
    _cache[profile] = merged
    return merged.copy()


def update_build_param(key: str, value: Any) -> dict[str, Any]:
    """更新单个构建参数，持久化到 KV 并刷新进程内缓存

    Args:
        key: 参数名（如 vlm_max_workers）
        value: 新值

    Returns:
        更新后的完整参数字典

    Raises:
        ValueError: 参数名不合法或值类型不对
    """
    if key not in PARAM_META:
        raise ValueError(f"不支持的参数: {key}，可选: {list(PARAM_META.keys())}")

    meta = PARAM_META[key]
    # 类型校验与转换
    expected_type = meta["type"]
    try:
        if expected_type == "bool":
            if type(value) is not bool:
                raise ValueError("strict boolean required")
        elif expected_type == "int":
            value = int(value)
        elif expected_type == "float":
            value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"参数 {key} 需要 {expected_type} 类型，收到: {value}")

    # 不设取值范围校验：类型合法即可（具体取值由管理员按模型 RPM/机器资源判断）

    # 读取当前 KV 值，合并更新
    current = _load_from_kv()
    current[key] = value
    if not _save_to_kv(current):
        raise RuntimeError("构建参数保存失败，请重试")
    _invalidate_cache()

    logger.info(f"[build-config] 已更新 {key} = {value}")
    return get_build_config()


def update_build_params(params: dict[str, Any]) -> dict[str, Any]:
    """批量更新构建参数"""
    for key, value in params.items():
        if key not in PARAM_META:
            raise ValueError(f"不支持的参数: {key}")
    current = _load_from_kv()
    for key, value in params.items():
        meta = PARAM_META[key]
        expected_type = meta["type"]
        try:
            if expected_type == "bool":
                if type(value) is not bool:
                    raise ValueError("strict boolean required")
            elif expected_type == "int":
                value = int(value)
            elif expected_type == "float":
                value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"参数 {key} 需要 {expected_type} 类型")
        # 不设取值范围校验：类型合法即可
        current[key] = value
    if not _save_to_kv(current):
        raise RuntimeError("构建参数保存失败，请重试")
    _invalidate_cache()
    logger.info(f"[build-config] 批量更新: {list(params.keys())}")
    return get_build_config()


def reset_build_config() -> dict[str, Any]:
    """重置为环境默认值（清空 KV 中的自定义值）"""
    if not _save_to_kv({}):
        raise RuntimeError("构建参数重置失败，请重试")
    _invalidate_cache()
    logger.info("[build-config] 已重置为环境默认值")
    return get_build_config()


def get_build_env_vars(parallel_slots: int = 1) -> dict[str, str]:
    """获取构建参数对应的环境变量字典，用于注入 build_kb.py 子进程

    Args:
        parallel_slots: 文档级并行构建的槽位数（批量重建 / OSS 并行导入的并发数）。
            >1 时把速率类参数按槽位均分，使 K 个并行子进程的聚合并发/速率
            ≈ 单个子进程独跑时的全局预算，避免聚合 RPM 超限；
            =1（单文档重建）时各参数与配置值完全一致，向后兼容。

    均分策略（slots=K）：
        VLM_MAX_WORKERS   = max(1, vlm_max_workers // K)   并发页数均分
        VLM_PAGE_DELAY    = vlm_page_delay * K             提交节奏同比放慢（额外节流）
        VLM_RPM_LIMIT     = max(1, vlm_rpm_limit // K)     VLM 硬限流均分（滑动窗口）
        EMBED_MAX_WORKERS = max(1, embed_max_workers // K) Embedding 线程均分
        EMBED_RPM_LIMIT   = max(1, embed_rpm_limit // K)   Embedding RPM 均分
        不变：VLM_MAX_RETRIES / EMBED_BATCH_SIZE / SYNC_MAX_WORKERS

    返回格式：{"VLM_MAX_WORKERS": "200", "VLM_PAGE_DELAY": "0.05", ...}
    """
    cfg = get_build_config(refresh=True)
    slots = max(1, int(parallel_slots or 1))

    vlm_max_workers = cfg["vlm_max_workers"]
    vlm_page_delay = cfg["vlm_page_delay"]
    vlm_rpm_limit = cfg.get("vlm_rpm_limit", 600)
    embed_max_workers = cfg["embed_max_workers"]
    embed_rpm_limit = cfg["embed_rpm_limit"]

    # VLM 单文档并发硬上限：读取 config.VLM_MAX_WORKERS_CEILING（默认 1024，可环境
    # 变量调）。均分前先把基数收敛到该上限，避免「超大配置值 // slots」仍过高导致
    # K 个大文件聚合并发打爆网关；封顶后每子进程 = ceiling//slots，聚合 ≤ ceiling。
    # 真实吞吐瓶颈是 TPM（折算 ~1850 页/分），ceiling=1024 已可填满并留富余。
    try:
        import config as _cfgmod
        _VLM_WORKER_CEILING = max(1, int(getattr(_cfgmod, "VLM_MAX_WORKERS_CEILING", 1024)))
    except Exception:
        _VLM_WORKER_CEILING = 1024

    if slots > 1:
        vlm_max_workers = max(1, min(int(vlm_max_workers), _VLM_WORKER_CEILING) // slots)
        vlm_page_delay = float(vlm_page_delay) * slots
        vlm_rpm_limit = max(1, int(vlm_rpm_limit) // slots)
        embed_max_workers = max(1, int(embed_max_workers) // slots)
        embed_rpm_limit = max(1, int(embed_rpm_limit) // slots)

    return {
        "VLM_MAX_WORKERS": str(vlm_max_workers),
        "VLM_PAGE_DELAY": str(vlm_page_delay),
        "VLM_MAX_RETRIES": str(cfg["vlm_max_retries"]),
        "VLM_RPM_LIMIT": str(vlm_rpm_limit),
        "VLM_SEGMENT_PAGES": str(cfg.get("vlm_segment_pages", 100)),
        "VLM_SEGMENT_TIMEOUT": str(cfg.get("vlm_segment_timeout", 600)),
        "EMBED_MAX_WORKERS": str(embed_max_workers),
        "EMBED_BATCH_SIZE": str(cfg["embed_batch_size"]),
        "EMBED_RPM_LIMIT": str(embed_rpm_limit),
        "SYNC_MAX_WORKERS": str(cfg["sync_max_workers"]),
        "BUILD_SIMPLE_RAG": "true" if cfg["build_simple_rag"] else "false",
    }


def resolve_build_simple_rag(explicit: bool | None = None) -> bool:
    import os
    if explicit is not None:
        if type(explicit) is not bool:
            raise ValueError("build_simple_rag 必须为布尔值")
        return explicit
    value = os.environ.get("BUILD_SIMPLE_RAG")
    if value is not None:
        if value.lower() not in ("true", "false", "1", "0"):
            raise ValueError("BUILD_SIMPLE_RAG 必须为 true/false/1/0")
        return value.lower() in ("true", "1")
    return get_build_config(refresh=True)["build_simple_rag"]
