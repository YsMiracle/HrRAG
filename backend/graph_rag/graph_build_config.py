# -*- coding: utf-8 -*-
"""
GraphRAG 构建参数运行时配置 — PolarDB KV 持久化
═══════════════════════════════════════════════════════════════════
图谱构建参数（遍历深度、LLM 抽取参数、孤岛阈值等）支持管理后台在线修改，
持久化到 PolarDB KV（与主 KB build_config 同一存储策略），
按部署环境隔离 key（UAT/PRO 互不影响）。

优先级：KV 存储值 > config.py 硬编码默认值
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ── KV key（按 API profile 隔离）──────────────────────────────────────────
_KV_PREFIX = "graph_build_config:"


def _kv_key() -> str:
    """当前 API profile 的 KV key：graph_build_config:{profile}"""
    from config import get_active_profile
    return f"{_KV_PREFIX}{get_active_profile()}"


# ── 各环境默认值 ─────────────────────────────────────────────────────────
_DEFAULTS_COMMON: dict[str, Any] = {
    "graph_traversal_depth": 3,
    "graph_top_k_entities": 10,
    "graph_top_k_results": 10,
    "graph_llm_max_entities": 40,
    "graph_llm_max_relations": 60,
    "graph_llm_chunk_size": 12000,
    "graph_llm_max_workers": 32,
    "graph_llm_interval": 0.0,
    "graph_llm_max_retries": 0,
    "graph_llm_gleaning": 0,  # 二次补抽轮数（0=关闭，避免抽取成本翻倍）
    "graph_island_min_size": 3,
    "graph_llm_model": "",  # 空串=使用系统默认模型
}


def _env_defaults() -> dict[str, Any]:
    """当前 API profile 对应的默认值（统一使用同一套默认值，图谱参数不区分环境）"""
    return _DEFAULTS_COMMON.copy()


# ── 参数元信息（前端展示用）───────────────────────────────────────────────
PARAM_META: dict[str, dict] = {
    "graph_traversal_depth": {
        "label": "图遍历深度",
        "description": "图谱检索时从种子节点扩展的最大跳数（越大覆盖越广，但噪声增多）",
        "type": "int", "min": 1, "max": 5,
    },
    "graph_top_k_entities": {
        "label": "检索 Top-K 实体数",
        "description": "图遍历检索时每个种子节点扩展的最大邻居实体数",
        "type": "int", "min": 1, "max": 50,
    },
    "graph_top_k_results": {
        "label": "检索结果数",
        "description": "最终返回给 LLM 的检索结果条数上限",
        "type": "int", "min": 1, "max": 50,
    },
    "graph_llm_max_entities": {
        "label": "LLM 单段最大实体数",
        "description": "文件级抽取时每个文档段最多提取的实体数量（注入 prompt 压缩输出耗时，规避网关约 120s 超时；失败段会自动对半切段降级重试）",
        "type": "int", "min": 5, "max": 200,
    },
    "graph_llm_max_relations": {
        "label": "LLM 单段最大关系数",
        "description": "文件级抽取时每个文档段最多提取的关系数量（含跨条款关系；与实体上限共同控制单次生成时长）",
        "type": "int", "min": 5, "max": 300,
    },
    "graph_llm_chunk_size": {
        "label": "LLM 文档分段大小（字符）",
        "description": "文件级抽取的单段文本上限：整份文档素材不超过该值时一次 LLM 调用完成；超限时按大段切分（段内保持条款完整）。注意网关约 120s 超时：段越大单次生成越久、越易撞墙失败，建议 12000 左右（单次约 30~50s）",
        "type": "int", "min": 2000, "max": 100000,
    },
    "graph_llm_max_workers": {
        "label": "LLM 抽取并发数",
        "description": "图谱 LLM 实体关系抽取的并发线程数（越大越快，但受模型 RPM/TPM 限制：文件级单次调用耗时长、Token 大，稳态 RPM≈并发数×60/单次耗时秒；建议 32 起步，配额充足可上调至 64+）",
        "type": "int", "min": 1, "max": 128,
    },
    "graph_llm_interval": {
        "label": "LLM 抽取请求间隔（秒）",
        "description": "每个抽取任务的提交间隔，用于限流防止瞬时打满模型 RPM（0=不节流）",
        "type": "float", "min": 0.0, "max": 5.0,
    },
    "graph_llm_max_retries": {
        "label": "LLM 单段抽取最大重试次数",
        "description": "单个文档段 LLM 抽取失败（异常或 JSON 解析失败）时的原样重试次数。失败段会自动对半切段降级重试，撞网关超时的段原样重试大概率再撞墙，建议 0~1",
        "type": "int", "min": 0, "max": 10,
    },
    "graph_llm_gleaning": {
        "label": "LLM 二次补抽轮数",
        "description": "对同一文档段追加补抽的轮数（0=关闭）。开启可提升实体/关系召回，但抽取耗时与 Token 成本按轮数倍增",
        "type": "int", "min": 0, "max": 3,
    },
    "graph_island_min_size": {
        "label": "孤岛最小分量大小",
        "description": "连通分量节点数低于此值视为孤岛，触发孤岛修复策略",
        "type": "int", "min": 1, "max": 20,
    },
    "graph_llm_model": {
        "label": "LLM 抽取模型",
        "description": "图谱 LLM 实体关系抽取使用的模型（空=跟随系统默认模型；选项按当前环境动态生成，与主模块模型列表同源）",
        "type": "string",
        "options": [],  # 运行时按 profile 动态注入（见 get_param_meta / _llm_model_options）
    },
}


def _llm_model_options() -> list[dict]:
    """按当前 profile 动态生成 LLM 抽取模型选项。

    复用 config.MODEL_OPTIONS（与主模块问答、图谱问答的模型列表同源），
    自动区分 UAT/PRO 端点 ID，避免硬编码维护。首项固定为“系统默认”。
    """
    opts: list[dict] = [{"value": "", "label": "系统默认"}]
    try:
        from config import get_active_profile, MODEL_OPTIONS, MODEL_NAMES
        profile = get_active_profile()
        for m in MODEL_OPTIONS.get("llm_model", {}).get(profile, []):
            mid = m.get("id", "")
            if not mid:
                continue
            label = m.get("display") or MODEL_NAMES.get(mid, mid)
            opts.append({"value": mid, "label": label})
    except Exception as e:
        logger.debug(f"[graph-build-config] 动态模型列表生成失败（降级）: {e}")
    return opts


def get_param_meta() -> dict[str, dict]:
    """参数元信息（深拷贝），graph_llm_model.options 按当前 profile 动态注入。

    供 API 响应与参数校验使用，确保前端下拉与后端校验都基于当前环境模型列表。
    """
    import copy
    meta = copy.deepcopy(PARAM_META)
    if "graph_llm_model" in meta:
        meta["graph_llm_model"]["options"] = _llm_model_options()
    return meta


# ── 进程内缓存 ───────────────────────────────────────────────────────────
_cache: dict[str, dict[str, Any]] = {}


def _load_from_kv() -> dict[str, Any]:
    """从 KV 读取当前 profile 的图谱构建参数；KV 无记录或不可用时返回空 dict"""
    try:
        from app.kb_meta_kv import kv_load
        data = kv_load(_kv_key())
        if isinstance(data, dict):
            return data
    except Exception as e:
        logger.debug(f"[graph-build-config] KV 读取失败（降级默认值）: {e}")
    return {}


def _save_to_kv(params: dict[str, Any]) -> bool:
    """将图谱构建参数写入 KV；失败仅告警"""
    try:
        from app.kb_meta_kv import kv_save
        return kv_save(_kv_key(), params)
    except Exception as e:
        logger.warning(f"[graph-build-config] KV 写入失败: {e}")
        return False


def _invalidate_cache() -> None:
    """清除当前 profile 的进程内缓存"""
    from config import get_active_profile
    _cache.pop(get_active_profile(), None)


# ── 公开 API ─────────────────────────────────────────────────────────────

def get_graph_build_config() -> dict[str, Any]:
    """获取当前图谱构建参数（KV 存储值 ∪ 默认值），返回完整参数字典"""
    from config import get_active_profile
    profile = get_active_profile()
    if profile in _cache:
        return _cache[profile].copy()

    defaults = _env_defaults()
    kv_values = _load_from_kv()
    merged = {**defaults, **kv_values}
    _cache[profile] = merged
    return merged.copy()


def update_graph_param(key: str, value: Any) -> dict[str, Any]:
    """更新单个图谱构建参数，持久化到 KV

    Raises:
        ValueError: 参数名不合法或值类型/范围不对
    """
    if key not in PARAM_META:
        raise ValueError(f"不支持的参数: {key}，可选: {list(PARAM_META.keys())}")

    meta = PARAM_META[key]
    expected_type = meta["type"]
    try:
        if expected_type == "int":
            value = int(value)
        elif expected_type == "float":
            value = float(value)
        elif expected_type == "string":
            value = str(value)
    except (TypeError, ValueError):
        raise ValueError(f"参数 {key} 需要 {expected_type} 类型，收到: {value}")

    # string 类型校验 options（graph_llm_model 选项按 profile 动态生成）
    if expected_type == "string":
        opts = _llm_model_options() if key == "graph_llm_model" else meta.get("options", [])
        valid_values = [opt["value"] for opt in opts]
        if valid_values and value not in valid_values:
            raise ValueError(f"参数 {key} 的值必须是 {valid_values} 之一，收到: {value}")

    if "min" in meta and isinstance(value, (int, float)) and value < meta["min"]:
        raise ValueError(f"参数 {key} 最小值为 {meta['min']}，收到: {value}")
    if "max" in meta and isinstance(value, (int, float)) and value > meta["max"]:
        raise ValueError(f"参数 {key} 最大值为 {meta['max']}，收到: {value}")

    current = _load_from_kv()
    current[key] = value
    _save_to_kv(current)
    _invalidate_cache()
    logger.info(f"[graph-build-config] 已更新 {key} = {value}")
    return get_graph_build_config()


def update_graph_params(params: dict[str, Any]) -> dict[str, Any]:
    """批量更新图谱构建参数"""
    for key, value in params.items():
        if key not in PARAM_META:
            raise ValueError(f"不支持的参数: {key}")
    current = _load_from_kv()
    for key, value in params.items():
        meta = PARAM_META[key]
        expected_type = meta["type"]
        try:
            if expected_type == "int":
                value = int(value)
            elif expected_type == "float":
                value = float(value)
            elif expected_type == "string":
                value = str(value)
        except (TypeError, ValueError):
            raise ValueError(f"参数 {key} 需要 {expected_type} 类型")
        # string 类型校验 options（graph_llm_model 选项按 profile 动态生成）
        if expected_type == "string":
            opts = _llm_model_options() if key == "graph_llm_model" else meta.get("options", [])
            valid_values = [opt["value"] for opt in opts]
            if valid_values and value not in valid_values:
                raise ValueError(f"参数 {key} 的值必须是 {valid_values} 之一")
        if "min" in meta and isinstance(value, (int, float)) and value < meta["min"]:
            raise ValueError(f"参数 {key} 最小值为 {meta['min']}")
        if "max" in meta and isinstance(value, (int, float)) and value > meta["max"]:
            raise ValueError(f"参数 {key} 最大值为 {meta['max']}")
        current[key] = value
    _save_to_kv(current)
    _invalidate_cache()
    logger.info(f"[graph-build-config] 批量更新: {list(params.keys())}")
    return get_graph_build_config()


def reset_graph_config() -> dict[str, Any]:
    """重置为默认值（清空 KV 中的自定义值）"""
    _save_to_kv({})
    _invalidate_cache()
    logger.info("[graph-build-config] 已重置为默认值")
    return get_graph_build_config()


def get_param(name: str, default: Any = None) -> Any:
    """便捷读取单个参数（优先 KV，降级默认值，再降级到 default）"""
    cfg = get_graph_build_config()
    return cfg.get(name, default)
