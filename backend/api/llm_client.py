"""
统一 API 客户端：LLM / Embedding / Rerank
OpenAI 兼容协议（默认适配阿里云百炼 compatible-mode，亦兼容任意 OpenAI 格式网关）
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Generator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import API_BASE, API_KEY, LLM_MODEL, EMBED_MODEL, RERANK_MODEL

logger = logging.getLogger(__name__)

# ── 文本清洗：移除孤立代理字符（防止网关 400）────────────────────────────
# PDF/文档解码错误可能产生未配对的代理项（\ud800-\udfff）。requests 发送时
# 使用 json.dumps(ensure_ascii=True)，会将它们编码为 \\udXXX 转义序列；
# 网关 Jackson 反序列化出 Java 孤立代理后，上游 dashscope 拒绝该请求并
# 返回 400 Bad Request（已实测复现：content 含 \\ud800 → HTTP 400）。
_SURROGATE_RE: "re.Pattern | None" = None


def _sanitize_text(text: Any) -> Any:
    """删除字符串中的孤立代理字符；非 str 原样返回。"""
    if not isinstance(text, str):
        return text
    global _SURROGATE_RE
    if _SURROGATE_RE is None:
        _SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
    return _SURROGATE_RE.sub("", text)


def _sanitize_messages(messages: list[dict]) -> list[dict]:
    """递归清洗 messages：content 为 str 或 list[dict]（多模态）均处理。"""
    out: list[dict] = []
    for m in messages or []:
        m = dict(m)
        content = m.get("content")
        if isinstance(content, str):
            m["content"] = _sanitize_text(content)
        elif isinstance(content, list):
            cleaned_parts: list[Any] = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    part = dict(part)
                    part["text"] = _sanitize_text(part["text"])
                cleaned_parts.append(part)
            m["content"] = cleaned_parts
        out.append(m)
    return out


# ── 用户图片输入（多模态问答）───────────────────────────────────────────
# 单次问答最多携带的图片数与单张图片 data URI 上限（base64 后约 8MB ≈ 原图 6MB）
MAX_USER_IMAGES = 4
_MAX_IMAGE_DATA_URI_LEN = 8 * 1024 * 1024


def normalize_user_images(images: Any) -> list[str]:
    """校验并规范化用户上传的图片列表，返回可直接送 VLM 的 URL 列表。

    接受三种形式：
      - data:image/...;base64,xxx（前端压缩后的 data URI，首选）
      - http(s):// 图片直链
      - 裸 base64 字符串（自动补 data:image/jpeg;base64, 前缀）
    超出数量上限截断、单张超限/格式非法的条目跳过（不中断问答）。
    """
    if not isinstance(images, list):
        return []
    out: list[str] = []
    for item in images:
        if len(out) >= MAX_USER_IMAGES:
            break
        if not isinstance(item, str):
            continue
        s = item.strip()
        if not s:
            continue
        if s.startswith("data:image/"):
            if ";base64," in s and len(s) <= _MAX_IMAGE_DATA_URI_LEN:
                out.append(s)
            else:
                logger.warning("用户图片 data URI 非法或超限，已跳过（len=%d）", len(s))
        elif s.startswith(("http://", "https://")):
            out.append(s)
        elif len(s) > 100 and len(s) <= _MAX_IMAGE_DATA_URI_LEN and re.fullmatch(r"[A-Za-z0-9+/=\s]+", s[:512]):
            out.append(f"data:image/jpeg;base64,{s}")
        else:
            logger.warning("用户图片格式无法识别，已跳过（前缀=%r）", s[:40])
    return out


def build_user_content(text: str, images: Any = None) -> Any:
    """构建 user 消息 content：无图返回 str；有图返回 OpenAI 多模态 parts 列表。

    图片在前、文本在后（与 chat_with_image 的 VLM 格式一致），
    chat / chat_stream 的 _sanitize_messages 已支持该结构。
    """
    imgs = normalize_user_images(images)
    if not imgs:
        return text
    parts: list[dict] = [
        {"type": "image_url", "image_url": {"url": u}} for u in imgs
    ]
    parts.append({"type": "text", "text": text or "请理解并分析上述图片内容。"})
    return parts


# ── 图片→检索问题前置改写（多模态问答检索链路）──────────────────────────
# 有图问答时，检索仍按原始 query 文本执行会召回无关内容（纯图时 query 只是
# 泛化文案）。因此在进入检索/Wiki 路由前，先调具备视觉能力的回答模型，
# 把图片内容（含图中问题文本/标准号）与用户文字整合为一句检索问题。
_IMAGE_QUERY_SYSTEM_PROMPT = (
    "你是工业标准知识库的检索问题改写助手。用户会提供一张或多张图片以及可选的文字问题。\n"
    "请理解图片内容（含图中文字、表格、标准/文件编号），与用户文字整合为一句适合知识库检索的中文问题。\n"
    "规则：\n"
    "1. 若图片本身就是问题文本（如问题截图），忠实转写图中问题作为检索问题，保留标准号与【】等原有格式。\n"
    "2. 图片或文字中出现标准/文件编号（如 GB/T 10002.1-2023）时必须保留，并置于问题开头的【编号】格式中。\n"
    "3. 用户文字已含具体问题时，将图片中的关键信息（对象/型号/规格/标准号）补充进该问题；"
    "文字只是泛化请求（如\u201c分析图片\u201d）时，依据图片内容生成具体问题。\n"
    "4. 只输出改写后的问题本身：不要解释、不要引号、不要\u201c检索问题：\u201d等前缀，不超过 200 字。"
)


def derive_image_query(query: str, images: Any, model: str | None = None) -> str | None:
    """基于用户上传图片＋文字问题，调用视觉模型整合出检索用问题。

    返回改写后的问题文本；无图/调用失败/输出异常时返回 None（调用方回退
    原始 query，绝不因改写失败中断问答）。model 传本次问答的回答模型
    （接入点 ID），None 时用当前 profile 默认模型。
    """
    imgs = normalize_user_images(images)
    if not imgs:
        return None
    try:
        res = get_client().chat(
            [
                {"role": "system", "content": _IMAGE_QUERY_SYSTEM_PROMPT},
                {"role": "user", "content": build_user_content(
                    query or "（用户未提供文字问题，请基于图片内容生成检索问题）", imgs)},
            ],
            model=model, temperature=0.0, max_tokens=300,
            timeout=60, max_retries=1,
        )
        text = (res.get("answer") or "").strip()
        # chat 失败时返回 "[LLM ...]" 占位文案，视为改写失败
        if not text or text.startswith("[LLM"):
            return None
        # 只取首行（防模型附加解释），去掉包裹引号
        text = text.splitlines()[0].strip().strip('"').strip("'").strip()
        return text[:500] or None
    except Exception as e:
        logger.warning("图片检索问题改写失败（回退原问题）: %s", e)
        return None


class EmbeddingUnavailableError(RuntimeError):
    """Embedding API 不可达/响应异常（embed(allow_fallback=False) 时抛出）

    查询路径（embed_cached）必须 fail-fast：降级向量一旦写入缓存会污染 24h，
    即使网络恢复相同查询仍返回劣化结果（检索候选完全不相关）。
    """


_TIMEOUT = 300         # LLM chat/stream 超时（5分钟，适配长回复 + 思考阶段）
_EMBED_TIMEOUT = 30    # Embedding 请求超时（含连接建立时间）
_LLM_MAX_RETRIES = 3   # LLM chat 最大重试次数
# VLM 单页识别超时：品牌手册密集页要求逐字全量+表格全量结构化，高并发下
# 网关排队，120s 频繁读超时/connection broken → 重试退避拖慢整体构建。
# 默认放宽到 300s，可用环境变量 VLM_TIMEOUT 覆盖。
_VLM_TIMEOUT = int(os.environ.get("VLM_TIMEOUT", "300"))

# ── 请求速率限制（令牌桶，按模型维度，进程内共享）────────────────────────
# 背景：部分网关会把上游 dashscope 的 429 限流**包装成 HTTP 400** 返回
# （body 形如: {"code":400,"message":"429 Too Many Requests from POST
# https://dashscope.aliyuncs.com/..."}），导致客户端把限流误判为“请求格式错误”
# 而不重试、整批失败。因此做两层防护：
#   1) 发送前令牌桶限速（初始 RPM 可配置，遇限流自动降速，平稳后缓慢恢复）
#   2) 识别 “400 + body 含 429/Too Many Requests” → 按限流退避重试
# RPM 通过环境变量配置：LLM_CHAT_RPM（默认 120）、LLM_VLM_RPM（默认 120）、
# LLM_EMBED_RPM（默认 300）。设为 0 表示不限速。
_RATE_LOCK = threading.Lock()
_RATE_STATE: dict[tuple[str, str], dict] = {}


def _get_rpm_env(kind: str) -> int:
    key = {"chat": "LLM_CHAT_RPM", "vlm": "LLM_VLM_RPM",
           "embed": "LLM_EMBED_RPM"}.get(kind, "LLM_CHAT_RPM")
    # 默认值按实际接入点配额设置：chat/vlm 默认 480 RPM（8 QPS），
    # embed 默认 600 RPM（10 QPS）。突发超限时自动降速，见 _on_rate_limited。
    default = {"chat": "600", "vlm": "600", "embed": "600"}.get(kind, "600")
    try:
        return max(0, int(os.environ.get(key, default)))
    except Exception:
        return int(default)


def _get_bucket_capacity() -> float:
    """令牌桶容量（可并发持有的令牌数）。

    默认 4：允许少量并发突发（评测/批量任务真正并行），总量仍受 RPM 硬约束；
    设 0/1 恢复旧的严格串行发放。交互场景若担心突发，可调小。
    """
    try:
        v = int(os.environ.get("LLM_BUCKET_CAPACITY", "4"))
        return max(1.0, float(v))
    except Exception:
        return 4.0


# 全局限流冷却（进程级）：429 连续出现时全体线程统一放缓，避免“恢复后再次同时冲击”
# until=monotonic 时间戳；429 每次出现向后顺延，冷却期间所有 acquire 等待。
_GLOBAL_COOLDOWN = {"until": 0.0}
# 429（含网关包装）的独立重试次数，不受 max_retries 限制（限流是暂时的，不应放弃条款）
_RATE_LIMIT_MAX_RETRIES = 8


def _extend_global_cooldown(extra: float = 30.0) -> None:
    """每次检测到 429 将全局冷却顺延 extra 秒（默认 30s）。"""
    now = time.monotonic()
    _GLOBAL_COOLDOWN["until"] = max(_GLOBAL_COOLDOWN["until"], now + extra)


def _global_cooldown_remain() -> float:
    """返回全局冷却剩余秒数（<=0 表示无冷却）。"""
    return max(0.0, _GLOBAL_COOLDOWN["until"] - time.monotonic())


# ── 在线接口优先 / 评测随机退避（车道机制）──────────────────────────────
# 评测与在线问答接口共享同一组模型/知识库资源。冲突时以在线接口为优先：
#   1) 线程车道标记：默认 "api"（在线）；评测工作线程显式进入 eval_lane()；
#   2) 在线活动追踪：api 车道每次 LLM 请求登记在途数与最近活动时间；
#   3) eval 车道取令牌前先「让行」——在线活跃期间随机等待（抖动退避），
#      且仅当桶内令牌高于预留水位（LLM_EVAL_TOKEN_RESERVE，默认 1）时才取用，
#      为在线突发保留余量；令牌不足等待时附加随机抖动，避免同步冲击。
_LANE = threading.local()
_ONLINE_ACTIVITY = {"inflight": 0, "last": 0.0}


def current_lane() -> str:
    """当前线程车道：api（在线，默认）/ eval（离线评测）。供跨线程传播。"""
    return getattr(_LANE, "lane", "api")


def set_lane(lane: str) -> None:
    """显式设置当前线程车道（用于超时保护线程等场景的手动传播）。"""
    _LANE.lane = lane


@contextmanager
def eval_lane():
    """评测车道上下文：其中的 LLM/Embedding 调用对在线接口让行（随机退避）。"""
    prev = current_lane()
    _LANE.lane = "eval"
    try:
        yield
    finally:
        _LANE.lane = prev


def _online_enter() -> None:
    with _RATE_LOCK:
        _ONLINE_ACTIVITY["inflight"] += 1
        _ONLINE_ACTIVITY["last"] = time.monotonic()


def _online_exit() -> None:
    with _RATE_LOCK:
        _ONLINE_ACTIVITY["inflight"] = max(0, _ONLINE_ACTIVITY["inflight"] - 1)
        _ONLINE_ACTIVITY["last"] = time.monotonic()


def _request_guard():
    """api 车道请求登记在线活动（在途计数）；eval 车道不登记。"""
    if current_lane() == "eval":
        return nullcontext()

    @contextmanager
    def _scope():
        _online_enter()
        try:
            yield
        finally:
            _online_exit()

    return _scope()


def _online_busy() -> bool:
    """在线接口是否活跃：有在途请求，或最近 EVAL_YIELD_GRACE_SEC 秒内有活动。"""
    grace = float(os.environ.get("EVAL_YIELD_GRACE_SEC", "3"))
    with _RATE_LOCK:
        if _ONLINE_ACTIVITY["inflight"] > 0:
            return True
        return (time.monotonic() - _ONLINE_ACTIVITY["last"]) < grace


def eval_yield_to_online() -> float:
    """评测让行在线接口：在线活跃期间随机等待（接口优先），返回累计等待秒数。

    等待区间 [EVAL_YIELD_WAIT_MIN, EVAL_YIELD_WAIT_MAX]（默认 0.5-2.5s）随机抖动，
    避免多个评测 worker 同步醒来再次冲击；在线持续活跃则持续让行。
    """
    lo = float(os.environ.get("EVAL_YIELD_WAIT_MIN", "0.5"))
    hi = max(lo, float(os.environ.get("EVAL_YIELD_WAIT_MAX", "2.5")))
    total = 0.0
    while _online_busy():
        w = random.uniform(lo, hi)
        time.sleep(w)
        total += w
    return total


def _eval_token_reserve(cap: float) -> float:
    """eval 车道令牌预留水位：为在线突发保留余量（不超过桶容量-1，防饿死）。"""
    try:
        v = float(os.environ.get("LLM_EVAL_TOKEN_RESERVE", "1"))
    except Exception:
        v = 1.0
    return max(0.0, min(v, cap - 1.0))


def _acquire_rate_slot(kind: str, model: str) -> None:
    """令牌桶 acquire（1 token）。rpm=0 表示不限速；令牌不足时阻塞等待。

    桶容量由 LLM_BUCKET_CAPACITY 配置（默认 4）：允许少量并发突发，总量受 RPM 硬约束。
    自适应慢启动：初始速率为配置的 1/4，每 60 秒无限流则向配置值升 10%，
    遇限流立即降 50% 且 60 秒内不再升速（见 _on_rate_limited/_on_rate_recover）。
    全局冷却期间（连续 429）所有线程一起等待，避免恢复后再次集体冲击网关。
    等待令牌时不持有 _RATE_LOCK（锁外 sleep），避免批量并发被串行化。

    车道优先级：eval 车道先让行在线接口（随机退避），且仅在令牌高于预留水位时
    取用（为在线 api 车道保留突发余量）；rpm=0 不限速时让行逻辑依然生效。
    """
    lane = current_lane()
    # 全局冷却等待：冷却中则分片 sleep，不消耗令牌
    while True:
        remain = _global_cooldown_remain()
        if remain <= 0:
            break
        time.sleep(min(remain, 5.0))
    # 评测让行：在线接口活跃期间随机等待（即使 rpm=0 不限速也生效）
    if lane == "eval":
        eval_yield_to_online()
    rpm = _get_rpm_env(kind)
    if rpm <= 0:
        return
    key = (kind, model or "")
    while True:
        # eval 车道：每轮取令牌前复查在线活动，活跃则继续随机退避
        if lane == "eval" and _online_busy():
            time.sleep(random.uniform(0.3, 1.2))
            continue
        with _RATE_LOCK:
            now = time.monotonic()
            st = _RATE_STATE.get(key)
            if st is None:
                st = {"tokens": 1.0, "ts": now, "rpm": float(rpm) * 0.25,
                      "base_rpm": float(rpm), "last_429": 0.0, "last_up": now}
                _RATE_STATE[key] = st
            # 时间窗升速：距上次升速 >=60s、且 60s 内无 429 时，向 base_rpm 升 10%（按窗口倍数）
            if (st["rpm"] < st["base_rpm"] and (now - st["last_up"]) >= 60.0
                    and (now - st["last_429"]) >= 60.0):
                steps = max(1, int((now - st["last_up"]) / 60.0))
                st["rpm"] = min(st["base_rpm"], st["rpm"] * (1.10 ** steps))
                st["last_up"] = now
            _cap = _get_bucket_capacity()
            st["tokens"] = min(st["tokens"] + (now - st["ts"]) * st["rpm"] / 60.0,
                               _cap)
            st["ts"] = now
            # eval 车道需高于预留水位才取用，为在线接口保留突发令牌
            need = 1.0 + (_eval_token_reserve(_cap) if lane == "eval" else 0.0)
            if st["tokens"] >= need:
                st["tokens"] -= 1
                return
            # 令牌不足：先在锁内算出等待时长，释放锁后再 sleep，
            # 避免持锁睡眠把全部并发 worker 串行化（批量抽取吞吐瓶颈）
            wait = max((need - st["tokens"]) * 60.0 / st["rpm"], 0.0)
        # eval 车道附加随机抖动，避免与在线请求/其他 worker 同步冲击
        if lane == "eval":
            wait += random.uniform(0.05, 0.5)
        time.sleep(min(wait, 5.0))


def _on_rate_limited(kind: str, model: str) -> None:
    """检测到限流：该模型维度降速到 50%（最小 5 RPM），并重置升速窗口。"""
    rpm = _get_rpm_env(kind)
    if rpm <= 0:
        return
    key = (kind, model or "")
    with _RATE_LOCK:
        st = _RATE_STATE.get(key)
        if st is None:
            st = {"tokens": 1.0, "ts": time.monotonic(),
                  "rpm": float(rpm) * 0.25, "base_rpm": float(rpm),
                  "last_429": 0.0, "last_up": 0.0}
            _RATE_STATE[key] = st
        st["base_rpm"] = float(rpm)
        st["rpm"] = max(5.0, st["rpm"] * 0.5)
        st["last_429"] = time.monotonic()
        st["tokens"] = min(st["tokens"], 1.0)


def _on_rate_recover(kind: str, model: str) -> None:
    """一次成功后仅刷新“无限流”时间窗（升速由 _acquire_rate_slot 时间窗驱动）。"""
    rpm = _get_rpm_env(kind)
    if rpm <= 0:
        return
    key = (kind, model or "")
    with _RATE_LOCK:
        st = _RATE_STATE.get(key)
        if st is None:
            st = {"tokens": 1.0, "ts": time.monotonic(),
                  "rpm": float(rpm) * 0.25, "base_rpm": float(rpm),
                  "last_429": 0.0, "last_up": 0.0}
            _RATE_STATE[key] = st
        # last_429 距今超过 60s 才允许升速；此处仅作占位刷新，无副作用


def _gateway_429_wrapped(e: requests.exceptions.HTTPError) -> bool:
    """判断是否为网关包装的限流错误：HTTP 400/429 + body 含 429/Too Many Requests。"""
    if e.response is None:
        return False
    try:
        body = e.response.text[:500]
    except Exception:
        return False
    return ("429" in body and ("Too Many Requests" in body or "限流" in body))


@dataclass
class LLMClient:
    """OpenAI 兼容的 LLM / Embedding / Rerank 统一客户端

    所有字段均在 __post_init__ 中从 config 动态读取，
    确保 set_active_profile() 后新建的 client 使用最新配置。
    """

    base_url: str  = ""
    api_key:  str  = ""
    llm_model:    str = ""
    embed_model:  str = ""
    rerank_model: str = ""

    _headers: dict = field(init=False, repr=False)
    _session: Any = field(init=False, repr=False)

    def __post_init__(self):
        # 动态从 config 读取当前 profile 的配置（支持运行时切换）
        import config as _cfg
        if not self.base_url:
            self.base_url = _cfg.API_BASE
        if not self.api_key:
            self.api_key = _cfg.API_KEY
        if not self.llm_model:
            self.llm_model = _cfg.LLM_MODEL
        if not self.embed_model:
            self.embed_model = _cfg.EMBED_MODEL
        if not self.rerank_model:
            self.rerank_model = _cfg.RERANK_MODEL
        self._headers = {
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        # HTTP 连接池复用：避免每次 API 调用重建 TCP + TLS 握手
        # 添加传输层重试适配器：连接级临时故障自动恢复
        # 连接池参数可通过环境变量调整，适配多副本高并发场景
        import os as _os
        _pool_connections = int(_os.environ.get("LLM_POOL_CONNECTIONS", "20"))
        _pool_maxsize = int(_os.environ.get("LLM_POOL_MAXSIZE", "50"))
        self._session = requests.Session()
        _retry = Retry(
            total=3, connect=3, read=2, backoff_factor=1,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["POST", "GET"],
        )
        _adapter = HTTPAdapter(
            max_retries=_retry,
            pool_connections=_pool_connections,
            pool_maxsize=_pool_maxsize,
            pool_block=False,  # 连接池满时新建临时连接而非阻塞等待
        )
        self._session.mount("https://", _adapter)
        self._session.mount("http://", _adapter)
        self._session.headers.update(self._headers)
        # SSL 安全网：K8s 内部网关可能使用自签名证书，外部 HTTPS 域名时跳过验证
        # 内部容器域名使用 HTTP，不受影响
        self._session.verify = False
        # 抑制 InsecureRequestWarning
        try:
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        except Exception:
            pass

    # ────────────────── 外部供应商端点解析 ────────────────────────────────

    def _resolve_endpoint(self, category: str, model: str) -> tuple[str, dict | None, str]:
        """按模型类别解析实际端点（外部供应商绑定优先，未绑定走内部平台）。

        返回 (api_base, 覆盖请求头|None, model)。绑定到外部供应商时，
        base/key/model 三者整体切换；内部平台时保持本客户端固化配置。
        """
        try:
            import config as _cfg
            from model_providers import resolve_endpoint
            base, key, mid = resolve_endpoint(category, model)
            # 外部供应商与内部平台可能指向同一 api_base（如都是百炼 compatible-mode），
            # 但 Key 不同：仅按 base 不等判断会丢弃供应商 Key，误用内部 Key
            # （可能为空）调外部供应商 → 401 → 构建逐页全失败（0 分块）。
            # base 或 key 任一不同于内部平台即必须覆盖请求头。
            if base and (base != self.base_url or (key and key != _cfg.API_KEY)):
                headers = dict(self._headers)
                headers["Authorization"] = f"Bearer {key}"
                return base, headers, mid or model
            if mid and mid != model:
                return self.base_url, None, mid
        except Exception:
            pass
        return self.base_url, None, model

    # ────────────────── LLM Chat ─────────────────────────────────────────

    def chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
        timeout: int | None = None,
        max_retries: int = _LLM_MAX_RETRIES,
        extra_body: dict | None = None,
    ) -> dict:
        """非流式对话，返回 {"answer": str, "tool_calls": list | None}
        内置指数退避重试：遇到超时/连接错误时自动重试，避免单次网络抖动导致崩溃
        extra_body：透传到请求 body 的额外参数（如联网搜索 enable_search）；
        网关返回 400 时自动剔除额外参数降级重试一次，不阻断调用。
        """
        import time

        _base, _hdrs, _model = self._resolve_endpoint("llm", model or self.llm_model)
        url  = f"{_base}/v1/chat/completions"
        # 发送前清洗：删除孤立代理字符，避免网关解析后 400
        messages = _sanitize_messages(messages)
        body: dict = {
            "model": _model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
        }
        if max_tokens:
            body["max_completion_tokens"] = max_tokens
        if tools:
            body["tools"] = tools
        _extra_keys = list(extra_body.keys()) if extra_body else []
        if extra_body:
            body.update(extra_body)

        # 发送前限速（令牌桶，按模型维度）
        _acquire_rate_slot("chat", body["model"])

        last_error = None
        for attempt in range(1, max(max_retries, _RATE_LIMIT_MAX_RETRIES) + 1):
            try:
                with _request_guard():
                    resp = self._session.post(url, json=body, timeout=timeout or _TIMEOUT, headers=_hdrs)
                resp.raise_for_status()
                data = resp.json()
                _on_rate_recover("chat", body["model"])
                # HTTP 200 + body code:429 = TPM/RPM 限流（dashscope 空间配额），按限流重试
                if isinstance(data.get("code"), int) and data.get("code") == 429:
                    _on_rate_limited("chat", body["model"])
                    _extend_global_cooldown()
                    if attempt < _RATE_LIMIT_MAX_RETRIES:
                        wait = max(_global_cooldown_remain(),
                                   min(10 * (2 ** attempt), 120))
                        logger.warning(
                            f"  LLM Chat 限流(code=429, model={body['model']}, "
                            f"{data.get('message', '')[:100]})，"
                            f"全局冷却 {wait:.0f}s 后重试"
                            f"（attempt {attempt}/{_RATE_LIMIT_MAX_RETRIES}）"
                        )
                        time.sleep(wait)
                        continue
                    logger.error(
                        f"  LLM Chat 限流(code=429)重试耗尽: "
                        f"{json.dumps(data, ensure_ascii=False)[:300]}"
                    )
                    return {
                        "answer":     f"[LLM 限流: {data.get('message', '')[:120]}]",
                        "tool_calls": None,
                        "usage":      {},
                    }
                # HTTP 200 + body code:400：部分网关将参数错误包装为 200 返回；
                # 携带额外参数（如 enable_search）时剔除后降级重试一次
                if isinstance(data.get("code"), int) and data.get("code") == 400 and _extra_keys:
                    logger.warning(
                        f"  LLM Chat body code=400，疑似网关不支持额外参数 {_extra_keys}，"
                        f"剔除后降级重试: {json.dumps(data, ensure_ascii=False)[:200]}"
                    )
                    for k in _extra_keys:
                        body.pop(k, None)
                    _extra_keys = []
                    continue
                break  # 成功则跳出重试循环
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                last_error = e
                if attempt < max_retries:
                    wait = min(2 ** attempt, 30)
                    logger.warning(
                        f"  LLM Chat 请求失败，等待 {wait}s 后重试"
                        f"（attempt {attempt}/{max_retries}）: {type(e).__name__}"
                    )
                    time.sleep(wait)
                else:
                    logger.error(f"  LLM Chat 在 {max_retries} 次重试后仍然失败: {e}")
                    return {
                        "answer":     f"[LLM 调用失败: {type(e).__name__}: {str(e)[:200]}]",
                        "tool_calls": None,
                        "usage":      {},
                    }
            except requests.exceptions.HTTPError as e:
                status = e.response.status_code if e.response is not None else 0
                # 网关把上游 429 限流包装成 HTTP 400：按限流退避重试 + 降速
                if _gateway_429_wrapped(e):
                    _on_rate_limited("chat", body["model"])
                    _extend_global_cooldown()
                    if attempt < _RATE_LIMIT_MAX_RETRIES:
                        wait = max(_global_cooldown_remain(),
                                   min(10 * (2 ** attempt), 120))
                        logger.warning(
                            f"  LLM Chat 限流(model={body['model']}, "
                            f"网关 429 包装为 {status})，全局冷却 {wait:.0f}s 后重试"
                            f"（attempt {attempt}/{_RATE_LIMIT_MAX_RETRIES}）"
                        )
                        time.sleep(wait)
                        continue
                    logger.error(
                        f"  LLM Chat 限流重试耗尽(已全局冷却): {e} | body: "
                        f"{e.response.text[:200] if e.response is not None else ''}"
                    )
                    return {
                        "answer":     f"[LLM 限流: HTTP {status}]",
                        "tool_calls": None,
                        "usage":      {},
                    }
                # extra_body 参数（如联网搜索）网关不支持时：剔除后降级重试一次
                if status == 400 and _extra_keys:
                    logger.warning(
                        f"  LLM Chat HTTP 400，疑似网关不支持额外参数 {_extra_keys}，"
                        f"剔除后降级重试: {e.response.text[:200] if e.response is not None else ''}"
                    )
                    for k in _extra_keys:
                        body.pop(k, None)
                    _extra_keys = []
                    continue
                if 500 <= status < 600 and attempt < max_retries:
                    wait = min(2 ** attempt, 30)
                    logger.warning(
                        f"  LLM Chat 服务异常(HTTP {status})，等待 {wait}s 后重试"
                        f"（attempt {attempt}/{max_retries}）"
                    )
                    time.sleep(wait)
                    continue
                # 非 5xx 或重试耗尽，直接返回错误（附网关响应体便于定位）
                last_error = e
                resp_body = ""
                if e.response is not None:
                    try:
                        resp_body = f" | body: {e.response.text[:300]}"
                    except Exception:
                        pass
                logger.error(f"  LLM Chat HTTP 错误({status}): {e}{resp_body}")
                return {
                    "answer":     f"[LLM 返回异常: HTTP {status}]",
                    "tool_calls": None,
                    "usage":      {},
                }
        else:
            # for 循环正常结束（无 break）说明所有重试都失败
            return {
                "answer":     f"[LLM 调用失败: {type(last_error).__name__}]",
                "tool_calls": None,
                "usage":      {},
            }

        # 防御：记录原始响应以便排查
        if "choices" not in data or not data["choices"]:
            logger.error(f"LLM API 响应异常，无 choices 字段。响应体: {json.dumps(data, ensure_ascii=False)[:500]}")
            # 尝试提取错误信息
            err_msg = data.get("error", {}).get("message", "") if isinstance(data.get("error"), dict) else str(data.get("error", data))
            return {
                "answer":     f"[LLM 返回异常: {err_msg[:200]}]",
                "tool_calls": None,
                "usage":      {},
            }

        choice = data["choices"][0]["message"]
        return {
            "answer":     choice.get("content", ""),
            "reasoning":  choice.get("reasoning_content", ""),
            "tool_calls": choice.get("tool_calls"),
            "usage":      data.get("usage", {}),
        }

    def chat_stream(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        usage_out: dict | None = None,
    ) -> Generator[str, None, None]:
        """流式对话，逐 token yield 字符串

        usage_out: 传入一个可变 dict 时，采集流式末尾的 token 用量
        （需网关支持 stream_options.include_usage），形如
        {"prompt_tokens":..,"completion_tokens":..,"total_tokens":..}。
        """
        _base, _hdrs, _model = self._resolve_endpoint("llm", model or self.llm_model)
        url  = f"{_base}/v1/chat/completions"
        messages = _sanitize_messages(messages)
        body = {
            "model":  _model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
        }
        # 仅在需要采集用量时开启 include_usage（避免网关不支持时报错）
        if usage_out is not None:
            body["stream_options"] = {"include_usage": True}
        with _request_guard(), self._session.post(url, json=body,
                                timeout=(10, 300), stream=True, headers=_hdrs) as resp:
            resp.raise_for_status()
            resp.encoding = "utf-8"
            for raw in resp.iter_lines(decode_unicode=False):
                if not raw:
                    continue
                line = raw.decode("utf-8")
                # 兼容 "data:{...}" 和 "data: {...}" 两种 SSE 格式
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].lstrip()
                if payload == "[DONE]":
                    return
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                # usage 块（choices 为空）：先采集用量再跳过
                if usage_out is not None:
                    u = chunk.get("usage")
                    if u:
                        usage_out.update(u)
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                text  = delta.get("content", "")
                if text:
                    yield text

    # ────────────────── LLM Chat with Image (VLM) ────────────────────────

    def chat_with_image(
        self,
        image_b64: str,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> str:
        """视觉模型对话：发送图片 + 文字指令，返回识别文本"""
        _base, _hdrs, model = self._resolve_endpoint("vlm", model or self.llm_model)
        url = f"{_base}/v1/chat/completions"
        prompt = _sanitize_text(prompt)
        _acquire_rate_slot("vlm", model)
        body = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }],
            "stream": False,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        with _request_guard():
            resp = self._session.post(url, json=body, timeout=_VLM_TIMEOUT, headers=_hdrs)
        resp.raise_for_status()
        data = resp.json()
        # 检测网关限流（HTTP 200 + body 含 code:429）
        if isinstance(data.get("code"), int) and data.get("code") == 429:
            raise Exception(f"429 限流: {data.get('message', '')}")
        if "choices" not in data or not data["choices"]:
            logger.error(f"VLM API 响应异常: {str(data)[:300]}")
            return ""
        return data["choices"][0]["message"].get("content", "")

    # ────────────────── Embedding ────────────────────────────────────────

    def embed(self, texts: list[str] | str, max_retries: int = 3,
              allow_fallback: bool = True) -> list[list[float]]:
        """文本向量化，返回向量列表（顺序与输入一致）

        - allow_fallback=True（默认，构建路径容错）：API 失败时降级为随机向量，
          保证程序不崩溃（Layer 2 退化为随机排序）
        - allow_fallback=False（查询路径，embed_cached 使用）：API 失败时抛
          EmbeddingUnavailableError，由调用方决定降级方式——降级向量
          绝不能写入缓存，否则网络恢复后相同查询仍命中污染缓存（24h）。
        内置指数退避重试：遇到超时/5xx/429 时自动等待并重试。
        百炼（DashScope）embeddings 单请求最多 10 条文本：超出时自动分批。
        """
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []
        _base, _, _ = self._resolve_endpoint("embed", self.embed_model)
        batch_limit = 10 if "dashscope.aliyuncs.com" in _base else 0
        if batch_limit and len(texts) > batch_limit:
            vectors: list[list[float]] = []
            for i in range(0, len(texts), batch_limit):
                vectors.extend(self._embed_batch(
                    texts[i:i + batch_limit], max_retries, allow_fallback))
            return vectors
        return self._embed_batch(texts, max_retries, allow_fallback)

    def _embed_batch(self, texts: list[str], max_retries: int = 3,
                     allow_fallback: bool = True) -> list[list[float]]:
        """单批 embedding 请求（含重试/限流/降级逻辑），条数不超过供应商上限。"""
        import time
        texts = [_sanitize_text(t) for t in texts]
        _base, _hdrs, _model = self._resolve_endpoint("embed", self.embed_model)
        url  = f"{_base}/v1/embeddings"
        body = {"model": _model, "input": texts}
        logger.info(f"Embedding 调用: model={_model}, texts={len(texts)} 条")
        _acquire_rate_slot("embed", _model)

        last_error = None
        for attempt in range(1, max(max_retries, _RATE_LIMIT_MAX_RETRIES) + 1):
            try:
                with _request_guard():
                    resp = self._session.post(
                        url, json=body,
                        timeout=_EMBED_TIMEOUT,
                        headers=_hdrs,
                    )
                resp.raise_for_status()

                # 网关可能返回空 body（Content-Length: 0）
                if not resp.content:
                    logger.warning(
                        f"Embedding API 返回空响应，使用随机向量降级"
                        f"（Layer 2 将退化为随机排序）"
                    )
                    if not allow_fallback:
                        raise EmbeddingUnavailableError("Embedding API 返回空响应")
                    import random
                    random.seed(42)
                    return [[random.random() for _ in range(1024)] for _ in texts]

                data = resp.json()

                # 检测网关限流
                if isinstance(data.get("code"), int) and data.get("code") == 429:
                    wait = min(2 ** attempt, 30)
                    logger.warning(
                        f"  Embedding 限流(code=429)，等待 {wait}s 后重试"
                        f"（attempt {attempt}/{max_retries}）"
                    )
                    time.sleep(wait)
                    continue

                if "data" not in data:
                    logger.warning(
                        f"Embedding API 响应格式异常，降级。响应: {str(data)[:200]}"
                    )
                    if not allow_fallback:
                        raise EmbeddingUnavailableError(
                            f"Embedding API 响应格式异常: {str(data)[:200]}")
                    import random
                    random.seed(42)
                    return [[random.random() for _ in range(1024)] for _ in texts]

                # 按 index 排序保证顺序
                items = sorted(data["data"], key=lambda x: x.get("index", 0))
                return [item["embedding"] for item in items]

            except requests.exceptions.Timeout as e:
                last_error = e
                if attempt < max_retries:
                    wait = min(2 ** attempt, 60)
                    logger.warning(
                        f"  Embedding 请求超时，等待 {wait}s 后重试"
                        f"（attempt {attempt}/{max_retries}）"
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        f"  Embedding 在 {max_retries} 次重试后仍然超时：{e}"
                    )

            except requests.exceptions.ConnectionError as e:
                last_error = e
                if attempt < max_retries:
                    wait = min(2 ** attempt, 60)
                    logger.warning(
                        f"  Embedding 连接错误，等待 {wait}s 后重试"
                        f"（attempt {attempt}/{max_retries}）"
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        f"  Embedding 在 {max_retries} 次重试后仍然连接失败：{e}"
                    )

            except requests.exceptions.HTTPError as e:
                last_error = e
                status = e.response.status_code if e.response else 0
                # 网关把上游 429 包装成 HTTP 400：按限流处理
                if status == 429 or _gateway_429_wrapped(e):
                    _on_rate_limited("embed", self.embed_model)
                    _extend_global_cooldown()
                    wait = max(_global_cooldown_remain(),
                               min(10 * (2 ** attempt), 120))
                    logger.warning(
                        f"  Embedding 限流(HTTP {status}，网关 429 包装)，"
                        f"全局冷却 {wait:.0f}s 后重试"
                        f"（attempt {attempt}/{_RATE_LIMIT_MAX_RETRIES}）"
                    )
                    time.sleep(wait)
                elif 500 <= status < 600 and attempt < max_retries:
                    wait = min(2 ** attempt, 30)
                    logger.warning(
                        f"  Embedding 服务异常(HTTP {status})，等待 {wait}s 后重试"
                        f"（attempt {attempt}/{max_retries}）"
                    )
                    time.sleep(wait)
                else:
                    logger.error(f"  Embedding HTTP 错误不可重试: {e}")
                    break

            except Exception as e:
                last_error = e
                logger.error(f"  Embedding 未知错误: {e}")
                break

        # 所有重试都失败：降级为随机向量（仅 allow_fallback=True）
        if not allow_fallback:
            raise EmbeddingUnavailableError(
                f"Embedding API 全部重试失败({last_error})")
        logger.error(
            f"  Embedding API 全部重试失败({last_error})，"
            f"降级为随机向量（Layer 2 将退化为随机排序）"
        )
        import random
        random.seed(42)
        return [[random.random() for _ in range(1024)] for _ in texts]

    def embed_single(self, text: str, allow_fallback: bool = True) -> list[float]:
        return self.embed([text], allow_fallback=allow_fallback)[0]

    # ────────────────── Rerank ───────────────────────────────────────────

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
        *,
        timeout: int | None = None,
        llm_fallback: bool = True,
    ) -> list[dict]:
        """
        对候选文档重排序，返回:
        [{"index": int, "text": str, "score": float}, ...]
        按 score 降序排列。

        Rerank 接口格式：
          通用（Jina/Cohere 风格）：POST /v1/rerank  {"model", "query", "documents", "top_n"}
          百炼（DashScope）：原生 text-rerank 端点（compatible-mode 无 /v1/rerank），自动适配
        若接口不可用，自动退化为 LLM 排序。

        Args:
            timeout: 单次 rerank HTTP 超时（秒）。不传时用 _TIMEOUT（300s）。
                交互问答等对延迟敏感的路径应传入较小值，避免 rerank 端点
                慢/挂起时长时间阻塞整条问答。
            llm_fallback: rerank 接口不可用（404/异常）时是否退化为 LLM 重排序。
                LLM 退化会再发一次 chat 请求（可能叠加限流退避，耗时数分钟），
                延迟敏感路径应传 False，失败时直接返回空列表由调用方回退启发式排序。
        """
        _base, _hdrs, _model = self._resolve_endpoint("rerank", self.rerank_model)
        # 百炼 compatible-mode 无 /v1/rerank：改用 DashScope 原生 text-rerank 端点
        _is_dashscope = "dashscope.aliyuncs.com" in _base
        if _is_dashscope:
            url = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
            body = {
                "model": _model,
                "input": {
                    "query":     _sanitize_text(query),
                    "documents": [_sanitize_text(d) for d in documents],
                },
                "parameters": {"top_n": top_k, "return_documents": False},
            }
        else:
            url  = f"{_base}/v1/rerank"
            body = {
                "model":     _model,
                "query":     _sanitize_text(query),
                "documents": [_sanitize_text(d) for d in documents],
                "top_n":     top_k,
            }
        try:
            with _request_guard():
                resp = self._session.post(url, json=body, timeout=timeout or _TIMEOUT, headers=_hdrs)
            if resp.status_code == 404:
                if not llm_fallback:
                    logger.warning("Rerank 接口 404（已禁用 LLM 退化，返回空）")
                    return []
                logger.warning("Rerank 接口 404，退化为 LLM 重排序")
                return self._llm_rerank_fallback(query, documents, top_k)
            resp.raise_for_status()
            data = resp.json()
            if _is_dashscope:
                # 原生响应：{"output": {"results": [{"index", "relevance_score"}]}}
                # 错误时 HTTP 200 + code/message（无 output）
                if not isinstance(data.get("output"), dict):
                    raise Exception(f"DashScope rerank 错误: {str(data)[:200]}")
                results = data["output"].get("results", [])
            else:
                results = data.get("results", data.get("data", []))
            return [
                {
                    "index": r.get("index", i),
                    "text":  documents[r["index"]] if r.get("index") is not None else r.get("document", {}).get("text", ""),
                    "score": r.get("relevance_score", r.get("score", 0.0)),
                }
                for i, r in enumerate(results)
            ]
        except Exception as e:
            if not llm_fallback:
                logger.warning(f"Rerank API 调用失败 ({e})（已禁用 LLM 退化，返回空）")
                return []
            logger.warning(f"Rerank API 调用失败 ({e})，退化为 LLM 重排序")
            return self._llm_rerank_fallback(query, documents, top_k)

    def _llm_rerank_fallback(
        self, query: str, documents: list[str], top_k: int
    ) -> list[dict]:
        """LLM 兜底重排序：让大模型为每个文档打分"""
        numbered = "\n".join(
            f"[{i}] {doc[:200]}..." if len(doc) > 200 else f"[{i}] {doc}"
            for i, doc in enumerate(documents)
        )
        prompt = (
            f"你是一个文档相关性评分专家。请对以下编号文档与问题 '{query}' 的相关性打分（0-1 之间，精确匹配高、部分相关中等、不相关低）。\n"
            f"仅输出 JSON 数组，格式：[{{\"index\": 0, \"score\": 0.9}}, ...]\n\n"
            f"文档列表：\n{numbered}"
        )
        result = self.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=512,
        )
        try:
            scores = json.loads(result["answer"].strip())
        except json.JSONDecodeError:
            # 无法解析则按原序返回
            return [{"index": i, "text": d, "score": 0.5} for i, d in enumerate(documents)]

        ranked = sorted(scores, key=lambda x: x.get("score", 0), reverse=True)[:top_k]
        return [
            {"index": r["index"], "text": documents[r["index"]], "score": r["score"]}
            for r in ranked
            if r.get("index") is not None and r["index"] < len(documents)
        ]

    # ────────────────── 连通性检测 ────────────────────────────────────────

    def ping(self) -> dict:
        """测试三个接口是否可达"""
        results = {}
        # LLM
        try:
            r = self.chat([{"role": "user", "content": "你好，回复OK即可"}], max_tokens=8)
            results["llm"] = f"OK → {r['answer'][:20]}"
        except Exception as e:
            results["llm"] = f"FAIL → {e}"
        # Embedding
        try:
            vec = self.embed_single("测试向量化")
            results["embed"] = f"OK → dim={len(vec)}"
        except Exception as e:
            results["embed"] = f"FAIL → {e}"
        # Rerank
        try:
            r = self.rerank("测试", ["文档A", "文档B"], top_k=2)
            results["rerank"] = f"OK → {len(r)} results"
        except Exception as e:
            results["rerank"] = f"FAIL → {e}"
        return results


# ────────────────── 模块级单例 ────────────────────────────────────────────
_client: LLMClient | None = None

def get_client() -> LLMClient:
    """获取全局客户端（首次调用时从 config 动态读取模型配置，支持运行时覆盖）"""
    global _client
    if _client is None:
        import config as _cfg
        _client = LLMClient(
            base_url    = _cfg.API_BASE,
            api_key     = _cfg.API_KEY,
            llm_model   = _cfg.LLM_MODEL,
            embed_model = _cfg.EMBED_MODEL,
            rerank_model= _cfg.RERANK_MODEL,
        )
    return _client

def reset_client() -> None:
    """重置单例（模型参数变更后调用），关闭旧 session 以释放连接"""
    global _client
    if _client is not None:
        try:
            _client._session.close()
        except Exception:
            pass
    _client = None
    # 同步清理按 embed 模型缓存的独立客户端（多知识库按请求作用域）
    for c in list(_embed_clients.values()):
        try:
            c._session.close()
        except Exception:
            pass
    _embed_clients.clear()


# 按 embed 模型 ID 缓存的独立客户端（多知识库检索时同一进程可能同时
# 使用 v3/v4 等不同 Embedding 模型，不可共用全局单例）
_embed_clients: dict[str, LLMClient] = {}

def get_client_for_embed(embed_model: str | None = None) -> LLMClient:
    """获取指定 Embedding 模型的客户端（按模型 ID 缓存）。

    embed_model 为 None 或与全局单例相同时，直接复用全局单例；
    否则构造仅 embed 模型不同（复用当前 profile 的 base_url/api_key）的客户端。
    """
    import config as _cfg
    base = get_client()
    model = embed_model or _cfg.EMBED_MODEL
    if model == base.embed_model:
        return base
    client = _embed_clients.get(model)
    if client is None:
        client = LLMClient(
            base_url    = _cfg.API_BASE,
            api_key     = _cfg.API_KEY,
            llm_model   = _cfg.LLM_MODEL,
            embed_model = model,
            rerank_model= _cfg.RERANK_MODEL,
        )
        _embed_clients[model] = client
    return client


def get_fast_client() -> LLMClient:
    """
    获取轻量 LLM 客户端（用于 Query 理解等低延迟场景）。
    使用 QUERY_LLM_MODEL，与主 LLM 解耦，避免大模型慢响应拖累解析速度。
    """
    import config as _cfg
    return LLMClient(
        base_url    = _cfg.API_BASE,
        api_key     = _cfg.API_KEY,
        llm_model   = getattr(_cfg, "QUERY_LLM_MODEL", _cfg.LLM_MODEL),
        embed_model = _cfg.EMBED_MODEL,
        rerank_model= _cfg.RERANK_MODEL,
    )


# ── 缓存包装：在调用层加多级缓存，减少 Embedding / Rerank API 调用 ──────

def embed_cached(texts: list[str], embed_model: str | None = None) -> list[list[float]]:
    """带缓存的 Embedding 调用

    缓存 key = (embed_model, text_hash)，相同 query 变体不重复调用 API。
    embed_model 显式传入时用于「按请求指定知识库」的检索作用域（与全局
    活跃库的 Embedding 模型解耦）；缓存 key 已含模型 ID，跨模型不会串缓存。
    批量调用时逐条查缓存，未命中的子集合并批量请求，最后合并结果。
    """
    import config as _cfg
    from infra.cache import cached, stable_hash

    if not _cfg.CACHE_ENABLED:
        return get_client_for_embed(embed_model).embed(texts)

    from infra.cache import _get_redis, _local_lru, _namespaced_key
    import pickle

    client = get_client_for_embed(embed_model)
    model = client.embed_model
    results: list[list[float] | None] = [None] * len(texts)
    miss_indices: list[int] = []
    miss_texts: list[str] = []

    for i, text in enumerate(texts):
        key = stable_hash({"model": model, "text": text})
        local_key = f"embed:{key}"
        # L1
        cached_val = _local_lru.get(local_key)
        if cached_val is not None:
            results[i] = cached_val
            continue
        # L2
        r = _get_redis()
        hit = False
        if r is not None:
            try:
                raw = r.get(_namespaced_key("embed", key))
                if raw is not None:
                    val = pickle.loads(raw)
                    _local_lru.set(local_key, val)
                    results[i] = val
                    hit = True
            except Exception:
                pass
        if not hit:
            miss_indices.append(i)
            miss_texts.append(text)

    # 批量请求未命中的（fail-fast：降级向量绝不写缓存，避免污染 24h）
    degraded = False
    if miss_texts:
        try:
            new_vecs = client.embed(miss_texts, allow_fallback=False)
        except EmbeddingUnavailableError as e:
            logger.warning(
                f"Embedding 不可达，未命中文本降级为零向量（不写缓存）：{e}")
            new_vecs = [[0.0] * 1024 for _ in miss_texts]
            degraded = True
        except Exception:
            new_vecs = [[0.0] * 1024 for _ in miss_texts]
            degraded = True
        for idx, vec in zip(miss_indices, new_vecs):
            results[idx] = vec
            if degraded:
                continue  # 降级零向量不回填 L1/L2 缓存
            key = stable_hash({"model": model, "text": texts[idx]})
            local_key = f"embed:{key}"
            _local_lru.set(local_key, vec)
            r = _get_redis()
            if r is not None:
                try:
                    r.setex(_namespaced_key("embed", key), _cfg.CACHE_TTL_EMBED, pickle.dumps(vec))
                except Exception:
                    pass

    return results  # type: ignore


def rerank_cached(query: str, documents: list[str], top_k: int = 5,
                  *, timeout: int | None = None,
                  llm_fallback: bool = True) -> list[dict]:
    """带缓存的 Rerank 调用

    缓存 key = (rerank_model, query_hash, documents_hash)，相同候选集不重复打分。
    timeout / llm_fallback 透传至 client.rerank（仅影响未命中时的实时调用）。
    """
    import config as _cfg
    from infra.cache import cached, stable_hash

    if not _cfg.CACHE_ENABLED or not documents:
        return get_client().rerank(query, documents, top_k,
                                   timeout=timeout, llm_fallback=llm_fallback)

    from infra.cache import _get_redis, _local_lru, _namespaced_key
    import pickle

    client = get_client()
    model = client.rerank_model
    key = stable_hash({"model": model, "query": query, "docs": documents, "top_k": top_k})
    local_key = f"rerank:{key}"

    # L1
    cached_val = _local_lru.get(local_key)
    if cached_val is not None:
        return cached_val

    # L2
    r = _get_redis()
    if r is not None:
        try:
            raw = r.get(_namespaced_key("rerank", key))
            if raw is not None:
                val = pickle.loads(raw)
                _local_lru.set(local_key, val)
                return val
        except Exception:
            pass

    # 未命中：调用原函数
    result = client.rerank(query, documents, top_k,
                           timeout=timeout, llm_fallback=llm_fallback)
    # 失败返回的空结果不写缓存，避免污染（网络恢复后相同查询仍命中空缓存）
    if not result:
        return result
    _local_lru.set(local_key, result)
    if r is not None:
        try:
            r.setex(_namespaced_key("rerank", key), _cfg.CACHE_TTL_RERANK, pickle.dumps(result))
        except Exception:
            pass
    return result
