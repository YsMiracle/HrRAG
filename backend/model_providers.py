# -*- coding: utf-8 -*-
"""外部模型供应商注册 + 按类别绑定（面向外部开放的核心配置层）
═══════════════════════════════════════════════════════════════════
平台默认模型来自环境变量配置的默认模型服务（API_PROFILES，默认适配阿里云百炼）。
本模块支持注册外部 OpenAI 兼容供应商（OpenAI / DeepSeek / 百炼 / 自定义），
并按模型类别（回答/Embedding/Rerank/VLM/Query理解/评测/决策）绑定到
「默认服务」或某个外部供应商的具体模型。

持久化：应用库 KV（key=model_providers:{env}，UAT/PRO 隔离）为权威源，
本地文件 data/model_providers_{env}.json 降级兜底；进程内 TTL(5s) 同步，
多副本最终一致（与 api_profile overrides 同一套模式）。

生效链路：
- apply_bindings()：把外部绑定的模型名写入 config 全局模型变量
  （在 apply_kb_embed_override 之后调用，外部绑定优先于 KB override），
  由 config 的漂移检测/显式重置链刷新 LLM 客户端与向量库缓存。
- resolve_endpoint(category, model)：llm_client 请求时解析实际
  (api_base, api_key, model)，未绑定的类别仍走内部平台，行为不变。
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid

logger = logging.getLogger(__name__)

# 类别 → config 参数名（API_PROFILES 键 / _UPDATABLE_PARAMS 白名单）
CATEGORY_PARAMS: dict[str, str] = {
    "llm": "llm_model",
    "embed": "embed_model",
    "rerank": "rerank_model",
    "vlm": "vlm_model",
    "query": "query_llm_model",
    "eval": "eval_model",
    "decision": "decision_model",
}

CATEGORY_LABELS: dict[str, str] = {
    "llm": "回答模型",
    "embed": "Embedding 模型",
    "rerank": "Rerank 模型",
    "vlm": "VLM 视觉模型",
    "query": "Query 理解模型",
    "eval": "评测模型",
    "decision": "决策模型",
}

# 供应商类型预设（api_base 统一去掉尾部 /v1，运行时拼接 {base}/v1/xxx）
PROVIDER_PRESETS: dict[str, dict] = {
    "openai":   {"label": "OpenAI",        "api_base": "https://api.openai.com"},
    "deepseek": {"label": "DeepSeek",      "api_base": "https://api.deepseek.com"},
    "bailian":  {"label": "阿里云百炼",     "api_base": "https://dashscope.aliyuncs.com/compatible-mode"},
    "custom":   {"label": "自定义（OpenAI 兼容）", "api_base": ""},
}

INTERNAL_PROVIDER = "internal"

_SYNC_INTERVAL = 5.0  # 秒：云端 KV 同步 TTL（与 profile overrides 一致）
_state_lock = threading.Lock()
_state_cache: dict | None = None
_state_last_sync: float = 0.0


# ────────────────── 存储 ─────────────────────────────────────────────────

def _kv_key() -> str:
    import config
    return f"model_providers:{config.get_environment()}"


def _local_file():
    import config
    return config.DATA_DIR / f"model_providers_{config.get_environment()}.json"


def _empty_state() -> dict:
    return {"providers": [], "bindings": {}}


def _normalize_base(base: str) -> str:
    """规范化 api_base：去尾部斜杠与 /v1（运行时统一拼 {base}/v1/xxx）"""
    b = (base or "").strip().rstrip("/")
    if b.endswith("/v1"):
        b = b[:-3].rstrip("/")
    return b


def provider_base(p: dict) -> str:
    """按部署环境解析供应商实际 API Base（与 config.API_BASE_OPTIONS 同一规则）：
    ENV=UAT/PRO（容器内）→ 优先 api_base_internal，未配置回退 api_base；
    本地环境 → api_base（外部/局域网地址）。
    """
    import config
    internal = (p.get("api_base_internal") or "").strip()
    if internal and config.is_profile_locked():
        return internal
    return p.get("api_base", "")


def _load_local() -> dict | None:
    try:
        f = _local_file()
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return None


def _save_local(state: dict) -> None:
    try:
        f = _local_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning(f"[model-providers] 本地文件写入失败（云端仍生效）: {e}")


def get_state(force: bool = False) -> dict:
    """读取供应商/绑定状态：云端 KV 权威（TTL 5s），降级本地文件。

    返回缓存 dict 的浅拷贝（providers/bindings 为新容器），调用方修改后
    须显式 save_state 才生效，避免原地污染缓存。
    """
    global _state_cache, _state_last_sync
    now = time.monotonic()
    with _state_lock:
        if not force and _state_cache is not None and (now - _state_last_sync) < _SYNC_INTERVAL:
            return _copy_state(_state_cache)
        state = None
        try:
            from app.kb_meta_kv import kv_load
            data = kv_load(_kv_key())
            if isinstance(data, dict):
                state = data
        except Exception:
            pass
        if state is None:
            state = _load_local()
        if state is None:
            state = _empty_state()
        state.setdefault("providers", [])
        state.setdefault("bindings", {})
        _state_cache = state
        _state_last_sync = now
        return _copy_state(state)


def _copy_state(state: dict) -> dict:
    return {
        "providers": [dict(p) for p in state.get("providers", [])],
        "bindings": {k: dict(v) for k, v in (state.get("bindings") or {}).items()},
    }


def save_state(state: dict) -> dict:
    """持久化（云端 KV → 本地文件）并立即应用到运行时。"""
    global _state_cache, _state_last_sync
    state = _copy_state(state)
    try:
        from app.kb_meta_kv import kv_save
        kv_save(_kv_key(), state)
    except Exception as e:
        logger.warning(f"[model-providers] 云端 KV 写入失败（仅本地生效）: {e}")
    _save_local(state)
    with _state_lock:
        _state_cache = state
        _state_last_sync = time.monotonic()
    apply_bindings(force_reset=True)
    return _copy_state(state)


# ────────────────── 供应商 CRUD ──────────────────────────────────────────

def mask_key(key: str) -> str:
    if not key:
        return ""
    return key[:8] + "****" if len(key) > 8 else "****"


def list_providers_masked() -> list[dict]:
    out = []
    for p in get_state().get("providers", []):
        out.append({
            "id": p.get("id", ""),
            "name": p.get("name", ""),
            "type": p.get("type", "custom"),
            "type_label": PROVIDER_PRESETS.get(p.get("type", "custom"), {}).get("label", p.get("type", "")),
            "api_base": p.get("api_base", ""),
            "api_base_internal": p.get("api_base_internal", ""),
            "api_key_masked": mask_key(p.get("api_key", "")),
            "has_key": bool(p.get("api_key")),
        })
    return out


def upsert_provider(provider_id: str | None, name: str, ptype: str,
                    api_base: str, api_key: str | None,
                    api_base_internal: str | None = None) -> dict:
    """新增/更新供应商。api_key 传空/None 且更新时保留旧值；
    api_base_internal 为可选容器内地址（UAT/PRO 部署优先使用），传空清除。"""
    name = (name or "").strip()
    if not name:
        raise ValueError("供应商名称不能为空")
    if ptype not in PROVIDER_PRESETS:
        raise ValueError(f"未知的供应商类型: {ptype}")
    base = _normalize_base(api_base or PROVIDER_PRESETS[ptype]["api_base"])
    if not base.startswith(("http://", "https://")):
        raise ValueError("API Base 必须是 http(s) 地址")
    internal = _normalize_base(api_base_internal or "")
    if internal and not internal.startswith(("http://", "https://")):
        raise ValueError("容器内 API Base 必须是 http(s) 地址")
    state = get_state(force=True)
    providers = state["providers"]
    if provider_id:
        target = next((p for p in providers if p.get("id") == provider_id), None)
        if target is None:
            raise ValueError("供应商不存在")
        target.update({"name": name, "type": ptype, "api_base": base,
                       "api_base_internal": internal})
        if api_key:  # 留空 = 保留旧 Key
            target["api_key"] = api_key.strip()
    else:
        if not (api_key or "").strip():
            raise ValueError("新增供应商必须填写 API Key")
        target = {"id": uuid.uuid4().hex[:12], "name": name, "type": ptype,
                  "api_base": base, "api_base_internal": internal,
                  "api_key": api_key.strip()}
        providers.append(target)
    save_state(state)
    return target


def delete_provider(provider_id: str) -> None:
    state = get_state(force=True)
    before = len(state["providers"])
    state["providers"] = [p for p in state["providers"] if p.get("id") != provider_id]
    if len(state["providers"]) == before:
        raise ValueError("供应商不存在")
    # 联动清理：绑定到该供应商的类别回退内部平台
    for cat in list(state["bindings"]):
        if state["bindings"][cat].get("provider") == provider_id:
            state["bindings"].pop(cat, None)
    save_state(state)


def _find_provider(state: dict, provider_id: str) -> dict | None:
    return next((p for p in state.get("providers", []) if p.get("id") == provider_id), None)


# ────────────────── 类别绑定 ─────────────────────────────────────────────

def set_binding(category: str, provider: str, model: str, display: str = "") -> dict:
    """绑定某类别到内部平台（provider='internal'）或外部供应商的具体模型。

    model 为模型 code（接入点 ID，实际请求 API 的 model 参数，如 ep_xxx /
    gpt-4o）；display 为可选展示名（仅界面友好展示，不参与调用），留空回退 code。
    """
    if category not in CATEGORY_PARAMS:
        raise ValueError(f"未知的模型类别: {category}")
    provider = (provider or INTERNAL_PROVIDER).strip()
    model = (model or "").strip()
    display = (display or "").strip()
    state = get_state(force=True)
    if provider == INTERNAL_PROVIDER:
        state["bindings"].pop(category, None)
    else:
        if _find_provider(state, provider) is None:
            raise ValueError("供应商不存在，请先注册")
        if not model:
            raise ValueError("绑定外部供应商时必须指定模型 code（接入点）")
        binding = {"provider": provider, "model": model}
        if display and display != model:
            binding["display"] = display
        state["bindings"][category] = binding
    save_state(state)
    return state


def get_display_name(model: str) -> str:
    """模型友好名（仅展示用）：外部绑定配置的展示名优先，未配置原样返回。"""
    try:
        state = get_state()
        for b in (state.get("bindings") or {}).values():
            if b.get("model") == model and b.get("display"):
                return b["display"]
    except Exception:
        pass
    return model


def get_bindings_view() -> list[dict]:
    """按类别输出绑定详情（含内部默认模型），供前端绑定表展示。"""
    import config
    state = get_state()
    providers = {p["id"]: p for p in state.get("providers", [])}
    profile = config.API_PROFILES.get(config.get_active_profile(), {})
    out = []
    for cat, param in CATEGORY_PARAMS.items():
        b = state["bindings"].get(cat) or {}
        pid = b.get("provider", INTERNAL_PROVIDER)
        p = providers.get(pid)
        internal_model = profile.get(param, "")
        ext_model = b.get("model", "")
        ext_display = b.get("display", "")
        out.append({
            "category": cat,
            "label": CATEGORY_LABELS[cat],
            "param": param,
            "provider": pid if p else INTERNAL_PROVIDER,
            "provider_name": p["name"] if p else "平台默认模型服务",
            "model": ext_model if p else internal_model,
            "display": ext_display if p else "",
            "model_display": (ext_display or config.MODEL_NAMES.get(ext_model, ext_model)) if p
                             else config.MODEL_NAMES.get(internal_model, internal_model),
            "internal_model": internal_model,
            "internal_model_display": config.MODEL_NAMES.get(internal_model, internal_model),
            "is_external": bool(p),
        })
    return out


# ────────────────── 运行时解析与应用 ─────────────────────────────────────

def resolve_endpoint(category: str, model: str | None = None) -> tuple[str, str, str]:
    """请求时解析实际端点，返回 (api_base, api_key, model)。

    优先级：
    1. 显式 model 命中某外部绑定的模型 code 或展示名 → 用该供应商（覆盖
       chat 显式传 query/eval/decision 模型的场景），实际调用返回绑定 code
    2. 该类别存在外部绑定 → 用绑定的供应商与模型 code（接入点）
    3. 内部平台默认（config.API_BASE / API_KEY，model 原样透传）
    """
    import config
    try:
        state = get_state()
        providers = {p["id"]: p for p in state.get("providers", [])}
        bindings = state.get("bindings", {})
        if model:
            for b in bindings.values():
                p = providers.get(b.get("provider", ""))
                if p and model in (b.get("model"), b.get("display")):
                    return provider_base(p), p.get("api_key", ""), b.get("model") or model
        b = bindings.get(category) or {}
        p = providers.get(b.get("provider", ""))
        if p and b.get("model"):
            return provider_base(p), p.get("api_key", ""), b["model"]
    except Exception as e:
        logger.debug(f"[model-providers] 端点解析降级内部平台: {e}")
    return config.API_BASE, config.API_KEY, (model or "")


def has_external_embed_binding() -> bool:
    """外部 Embedding 绑定是否生效（config.apply_kb_embed_override 据此让位）"""
    try:
        state = get_state()
        b = state["bindings"].get("embed") or {}
        return any(p.get("id") == b.get("provider") for p in state.get("providers", []))
    except Exception:
        return False


def apply_bindings(force_reset: bool = False) -> None:
    """把绑定结果应用到 config 全局模型变量（外部绑定优先）。

    在 config._apply_profile_to_globals / _sync_globals_from_profile 的
    apply_kb_embed_override() 之后调用：
    - 类别有外部绑定 → 全局模型变量 = 绑定模型名
    - 无绑定 → 保持 profile / KB override 的结果不动
    force_reset=True（绑定保存后）显式重置客户端与向量库缓存；
    否则依赖 config 的漂移检测（_maybe_reset_llm_client）按需重置。
    """
    import config
    try:
        state = get_state()
        providers = {p["id"]: p for p in state.get("providers", [])}
        embed_changed = False
        for cat, param in CATEGORY_PARAMS.items():
            b = state["bindings"].get(cat) or {}
            p = providers.get(b.get("provider", ""))
            if not (p and b.get("model")):
                continue
            gvar = param.upper()  # llm_model → LLM_MODEL
            current = getattr(config, gvar, None)
            if current != b["model"]:
                setattr(config, gvar, b["model"])
                if cat == "embed":
                    embed_changed = True
        if force_reset or embed_changed:
            try:
                from api.llm_client import reset_client
                reset_client()
            except Exception:
                pass
            config._reset_vector_store_cache()
        if force_reset and ("embed" in state["bindings"] or embed_changed):
            config.reset_version_scoped_caches()
    except Exception as e:
        logger.debug(f"[model-providers] 绑定应用失败（保持内部默认）: {e}")