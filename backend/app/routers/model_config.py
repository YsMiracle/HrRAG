"""模型接入配置路由 —「模型接入配置」独立权限守卫

- admin 默认具备该权限；普通用户经权限申请审批（can_config_model）后具备
- api-profile 三端点自 admin.py 迁移注册（URL 不变，守卫从 admin 改为本权限）
- 外部供应商注册 / 按类别绑定 / 连通性测试（OpenAI / DeepSeek / 百炼 / 自定义）
"""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.deps import require_model_config
from app.models import User
from app.routers import admin as _admin

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin/settings",
    tags=["model-config"],
    dependencies=[Depends(require_model_config)],
)

# ── api-profile 路由迁移注册（处理函数保留在 admin.py，URL 保持不变）──────
router.add_api_route("/api-profile", _admin.get_api_profile_setting,
                     methods=["GET"], response_model=_admin.ApiProfileInfo)
router.add_api_route("/api-profile", _admin.set_api_profile_setting,
                     methods=["POST"], response_model=_admin.ApiProfileInfo)
router.add_api_route("/api-profile/param", _admin.update_profile_param,
                     methods=["PUT"], response_model=_admin.ApiProfileInfo)


# ────────────────── 外部供应商 Schemas ───────────────────────────────────

class ProviderUpsert(BaseModel):
    id: str | None = None      # 空 = 新增
    name: str
    type: str = "custom"       # openai | deepseek | bailian | custom
    api_base: str = ""         # 留空时用类型预设（本地/外部地址）
    api_base_internal: str = ""  # 可选容器内地址（UAT/PRO 部署优先使用）
    api_key: str | None = None  # 更新时留空 = 保留旧 Key


class BindingUpdate(BaseModel):
    category: str              # llm | embed | rerank | vlm | query | eval | decision
    provider: str = "internal"  # 'internal' 或供应商 id
    model: str = ""            # 模型 code（接入点 ID，实际请求 API 的 model 参数）
    display: str = ""          # 可选展示名（仅界面友好展示，留空回退 code）


class ProviderTest(BaseModel):
    category: str
    provider: str = "internal"
    model: str = ""


def _providers_view() -> dict:
    import model_providers as mp
    return {
        "providers": mp.list_providers_masked(),
        "bindings": mp.get_bindings_view(),
        "presets": [
            {"type": t, "label": v["label"], "api_base": v["api_base"]}
            for t, v in mp.PROVIDER_PRESETS.items()
        ],
        "categories": [
            {"category": c, "label": mp.CATEGORY_LABELS[c], "param": p}
            for c, p in mp.CATEGORY_PARAMS.items()
        ],
    }


# ────────────────── 供应商 CRUD + 绑定 ───────────────────────────────────

@router.get("/model-providers")
def get_model_providers():
    """供应商列表（脱敏 Key）+ 按类别绑定详情 + 类型预设"""
    import config
    config.sync_profile_overrides()
    return _providers_view()


@router.put("/model-providers/provider")
def upsert_model_provider(req: ProviderUpsert):
    import model_providers as mp
    try:
        mp.upsert_provider(req.id, req.name, req.type, req.api_base, req.api_key,
                           req.api_base_internal)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _providers_view()


@router.delete("/model-providers/provider/{provider_id}")
def delete_model_provider(provider_id: str):
    import model_providers as mp
    try:
        mp.delete_provider(provider_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _providers_view()


@router.put("/model-providers/bindings")
def update_model_binding(req: BindingUpdate):
    """绑定某类别到内部平台或外部供应商模型；立即持久化并刷新运行时客户端"""
    import model_providers as mp
    try:
        mp.set_binding(req.category, req.provider, req.model, req.display)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    view = _providers_view()
    if req.category == "embed":
        view["warning"] = ("Embedding 模型已切换：向量维度/语义空间可能变化，"
                           "请在知识库页重建向量索引后再进行问答，否则检索质量不可保证。")
    return view


# ────────────────── 连通性测试 ────────────────────────────────────────────

# VLM 连通性测试用小图（96x48 JPEG，含文字 "OK 123"）。
# 必须与构建链路 chat_with_image 同形态（非流式 + image_url + max_completion_tokens），
# 否则测不出「文本通、图片不通」的绑定错误（如 realtime 系列模型不支持
# chat/completions 图片调用，纯文本测试通过但构建逐页全失败 → 0 分块）。
_VLM_TEST_IMAGE_B64 = (
    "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"
)


@router.post("/model-providers/test")
def test_model_provider(req: ProviderTest):
    """按类别对绑定端点发起一次真实轻量请求，验证连通性与模型可用性。

    vlm 类别与构建链路 chat_with_image 完全同形态（非流式 + image_url），
    确保「测试通过」≈「构建可用」，杜绝纯文本测试掩盖视觉调用不兼容。
    """
    import config
    import model_providers as mp
    import requests as _rq

    if req.category not in mp.CATEGORY_PARAMS:
        raise HTTPException(status_code=400, detail=f"未知的模型类别: {req.category}")

    state = mp.get_state(force=True)
    if req.provider == "internal":
        base, key = config.API_BASE, config.API_KEY
        model = req.model or config.API_PROFILES.get(
            config.get_active_profile(), {}).get(mp.CATEGORY_PARAMS[req.category], "")
        provider_name = "平台默认模型服务"
    else:
        p = next((x for x in state["providers"] if x.get("id") == req.provider), None)
        if p is None:
            raise HTTPException(status_code=404, detail="供应商不存在")
        base, key = mp.provider_base(p), p.get("api_key", "")
        model = (req.model or "").strip()
        b = state["bindings"].get(req.category) or {}
        if b.get("provider") == req.provider:
            if not model:
                model = b.get("model", "")
            elif model == b.get("display"):
                model = b.get("model", model)  # 传入展示名 → 按绑定 code（接入点）实际调用
        if not model:
            raise HTTPException(status_code=400, detail="请指定要测试的模型 code（接入点）")
        provider_name = p["name"]

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    cat = req.category
    _is_dashscope = "dashscope.aliyuncs.com" in base
    if cat == "embed":
        url = f"{base}/v1/embeddings"
        body = {"model": model, "input": ["连通性测试"]}
    elif cat == "rerank":
        if _is_dashscope:
            # 百炼 compatible-mode 无 /v1/rerank：走原生 text-rerank 端点
            url = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
            body = {"model": model,
                    "input": {"query": "PVC-U 管材",
                              "documents": ["PVC-U 管材的公称压力", "无关文档"]},
                    "parameters": {"top_n": 2, "return_documents": False}}
        else:
            url = f"{base}/v1/rerank"
            body = {"model": model, "query": "PVC-U 管材",
                    "documents": ["PVC-U 管材的公称压力", "无关文档"], "top_n": 2}
    elif cat == "vlm":
        # 与构建链路 chat_with_image 同形态：非流式 + image_url + max_completion_tokens。
        # 预算 2048：推理型模型思考 token 计入预算，16 会思考耗尽输出为空（假通过）
        url = f"{base}/v1/chat/completions"
        body = {"model": model, "stream": False, "temperature": 0,
                "max_completion_tokens": 2048,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{_VLM_TEST_IMAGE_B64}"}},
                    {"type": "text", "text": "识别图中的文字，只输出文字本身"},
                ]}]}
    else:  # llm / query / eval / decision → chat completions
        url = f"{base}/v1/chat/completions"
        body = {"model": model, "stream": False, "temperature": 0,
                "max_completion_tokens": 16,
                "messages": [{"role": "user", "content": "回复：OK"}]}

    t0 = time.time()

    def _ret(ok: bool, detail: str, latency: int) -> dict:
        return {"ok": ok, "latency_ms": latency, "provider": provider_name,
                "model": model, "api_base": base, "detail": detail}

    try:
        resp = _rq.post(url, json=body, headers=headers,
                        timeout=60 if cat == "vlm" else 30, verify=False)
        latency = int((time.time() - t0) * 1000)
        if resp.status_code >= 400:
            return _ret(False, f"HTTP {resp.status_code}: {resp.text[:300]}", latency)
        data = resp.json() if resp.content else {}
        # 内部网关可能 HTTP 200 + body code 非 0（如 429 限流）
        if isinstance(data.get("code"), int) and data["code"] not in (0, 200):
            return _ret(False, f"网关错误 code={data['code']}: {str(data.get('message', ''))[:200]}", latency)
        if cat == "embed":
            items = data.get("data") or []
            dim = len(items[0].get("embedding", [])) if items else 0
            if not dim:
                return _ret(False, f"响应无向量数据: {str(data)[:200]}", latency)
            detail = f"向量维度 {dim}"
        elif cat == "rerank":
            if _is_dashscope:
                results = (data.get("output") or {}).get("results") or []
            else:
                results = data.get("results") or data.get("data") or []
            if not results:
                return _ret(False, f"响应无排序结果: {str(data)[:200]}", latency)
            detail = f"返回 {len(results)} 条排序结果"
        else:
            choices = data.get("choices") or []
            if not choices:
                return _ret(False, f"响应无 choices: {str(data)[:200]}", latency)
            msg = choices[0].get("message") or {}
            reply = msg.get("content", "")
            if cat == "vlm":
                if not (reply or "").strip():
                    hint = "（思考耗尽输出预算）" if msg.get("reasoning_content") else "（模型可能不支持图片输入）"
                    return _ret(False, f"图片识别响应内容为空{hint}: {str(data)[:200]}", latency)
                detail = f"图片识别: {str(reply)[:80]}"
            else:
                detail = f"模型回复: {str(reply)[:80]}"
        return _ret(True, detail, latency)
    except Exception as e:
        latency = int((time.time() - t0) * 1000)
        return _ret(False, f"请求失败: {str(e)[:300]}", latency)