"""
HrRAG — Hierarchical Retrieval RAG
全局配置
"""
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


# ── 本地 .env 加载（零依赖，可选）─────────────────────────────────────────
# backend/.env 存在时将其键值注入环境变量（不覆盖已设置的系统环境变量）。
# 快捷部署：复制 .env.example 为 .env，填入 LLM_API_KEY 即可运行。
def _load_local_dotenv() -> None:
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return
    try:
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass  # .env 解析失败不阻塞启动，仍可用系统环境变量


_load_local_dotenv()

# ── MSE (Nacos) 配置中心 ──────────────────────────────────────────────────
# 优先级：Nacos > 环境变量 > 硬编码默认值
from nacos_config import get_config as _nacos_get

# ──────────────────── 路径 ──────────────────────────────────────────────
PROJECT_DIR  = Path(__file__).parent
DATA_DIR     = PROJECT_DIR / "data"
# 标准源文件目录：固定使用项目目录下的 dataset/
STANDARDS_DIR = PROJECT_DIR / "dataset"
STANDARDS_DIR.mkdir(parents=True, exist_ok=True)  # 确保目录存在
KB_DIR          = DATA_DIR / "kb"                    # 构建产物（PageIndex JSON）
VECTOR_DIR      = DATA_DIR / "vector_store"          # ChromaDB 持久化目录
# VLM 页面图片已改为 base64 data URI 内嵌，无需本地图片目录
ROUTES_FILE     = DATA_DIR / "attribute_routes.json" # 属性路由规则（人工审核）
REGISTRY_FILE = DATA_DIR / "standards_registry.json"  # 标准注册表
MANIFEST_FILE = DATA_DIR / "build_manifest.json"      # 增量构建清单
FAILURES_FILE = DATA_DIR / "build_failures.json"      # 构建失败清单（支持重试）
DB_PATH       = DATA_DIR / "app.db"                   # SQLite 应用数据库

# ──────────────────── 工程化优化配置 ────────────────────────────────────
# Redis 缓存与队列（多机容器化部署必需；单机可留空，自动降级为进程内 LRU + 同步落库）
REDIS_URL              = _nacos_get("redis.url", os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
# 缓存总开关：设为 0 可临时禁用所有缓存（调试用）
CACHE_ENABLED          = os.environ.get("HRRAG_CACHE_ENABLED", "1") == "1"  # 默认开启，与 infra/cache.py 保持一致
# 缓存策略：仅在用户点赞时缓存检索结果，避免劣质检索结果被缓存后影响后续问答
CACHE_ON_FEEDBACK_ONLY  = os.environ.get("CACHE_ON_FEEDBACK_ONLY", "1") == "1"
# 点赞问答复用：同一问题再次提问时直接复用已点赞确认的检索结果，跳过检索管线直达模型生成
LIKED_QA_REUSE          = os.environ.get("HRRAG_LIKED_QA_REUSE", "1") == "1"
LIKED_QA_CACHE_TTL      = 60 * 60 * 24 * 30  # 点赞问答缓存 TTL（秒），默认 30 天
# 缓存命名空间（多副本共享时用于隔离不同部署实例，如不同环境）
CACHE_NAMESPACE        = os.environ.get("HRRAG_CACHE_NAMESPACE", "hrrag")
# 各级缓存 TTL（秒）
CACHE_TTL_EMBED        = int(os.environ.get("CACHE_TTL_EMBED", "86400"))        # query embedding：24h
CACHE_TTL_VEC_RECALL   = int(os.environ.get("CACHE_TTL_VEC_RECALL", "3600"))   # 向量库 Top-K 召回：1h
CACHE_TTL_RERANK       = int(os.environ.get("CACHE_TTL_RERANK", "21600"))      # Rerank 分数：6h
CACHE_TTL_PARSE_QUERY  = int(os.environ.get("CACHE_TTL_PARSE_QUERY", "86400")) # Query 实体解析：24h
# 流式 pipeline 优化开关
STREAM_PIPELINE_ENABLED = os.environ.get("STREAM_PIPELINE_ENABLED", "1") == "1"
# LLM 早启动：L1 精确命中或 L2 召回完成即启动 LLM 流式，Rerank 结果通过 evidence_update 后置推送
LLM_EARLY_START         = os.environ.get("LLM_EARLY_START", "1") == "1"
# 队列落库开关：关闭时退化为本地线程（单机无 Redis 场景）
QUEUE_PERSIST_ENABLED   = os.environ.get("QUEUE_PERSIST_ENABLED", "1") == "1"
# 冷启动预热：服务启动时预热 KB / 向量库连接 / 热门 query 缓存
WARMUP_ON_STARTUP       = os.environ.get("WARMUP_ON_STARTUP", "1") == "1"
# keyword_index 启动预热：后台守护线程预建 BM25 倒排索引（~29万关键词），
# 消除「部署后首次查询触发延迟加载」的长耗时；关闭则退化为首查懒加载。
WARMUP_KEYWORD_INDEX    = os.environ.get("WARMUP_KEYWORD_INDEX", "1") == "1"

# ──────────────────── 认证 ───────────────────────────────────────────────
import os
JWT_SECRET        = _nacos_get("jwt.secret", os.environ.get("JWT_SECRET", "change-me-in-production"))
JWT_EXPIRE_HOURS  = int(_nacos_get("jwt.expire_hours", os.environ.get("JWT_EXPIRE_HOURS", 24)))

# ──────────────────── OSS 批量导入 ────────────────────────────────────────
# 阿里云 OSS（知识库批量拉取源文件）；优先 Nacos / 环境变量注入，未配置时接口返回 503
OSS_ACCESS_KEY    = _nacos_get("oss.access_key", os.environ.get("OSS_ACCESS_KEY", ""))
OSS_ACCESS_SECRET = _nacos_get("oss.access_secret", os.environ.get("OSS_ACCESS_SECRET", ""))
OSS_ENDPOINT      = _nacos_get("oss.endpoint", os.environ.get("OSS_ENDPOINT", "https://oss-cn-hangzhou.aliyuncs.com"))
OSS_BUCKET        = _nacos_get("oss.bucket", os.environ.get("OSS_BUCKET", ""))
# 签名直链有效期（秒），默认 1 年（与源文件长期可用策略一致）
OSS_SIGNED_URL_EXPIRES = int(os.environ.get("OSS_SIGNED_URL_EXPIRES", str(3600 * 24 * 365)))
# OSS 签名 URL 自动刷新间隔（秒），默认 3 天；启动时也会刷新一次
OSS_REFRESH_INTERVAL = int(
    _nacos_get("oss.refresh_interval", os.environ.get("OSS_REFRESH_INTERVAL", str(3 * 24 * 3600)))
)

# ──────────────────── VLM 构建开关 ────────────────────────────────────────
# 页面图片 base64 编码持久化（page_images.json 溯源页面图片证据）：
# 默认关闭（暂时）——构建时不生成页面图片 data URI，减小 KB 体积；
# VLM 识别所需的运行时 base64 编码不受影响，仅检索证据中的页面图片展示为空
PAGE_IMAGE_PERSIST_ENABLED = os.environ.get("PAGE_IMAGE_PERSIST_ENABLED", "0") == "1"

# ──────────────────── 图片溯源 OSS（懒渲染 + 签名 URL）──────────────────
PAGE_IMAGE_ENABLED       = _nacos_get("page_image.enabled", os.environ.get("PAGE_IMAGE_ENABLED", "0")) == "1"
PAGE_IMAGE_OSS_BUCKET    = _nacos_get("page_image.oss.bucket", os.environ.get("PAGE_IMAGE_OSS_BUCKET", ""))
PAGE_IMAGE_OSS_ENDPOINT  = _nacos_get("page_image.oss.endpoint", os.environ.get("PAGE_IMAGE_OSS_ENDPOINT", "https://oss-cn-hangzhou.aliyuncs.com"))
PAGE_IMAGE_OSS_AK        = _nacos_get("page_image.oss.access_key", os.environ.get("PAGE_IMAGE_OSS_AK", ""))
PAGE_IMAGE_OSS_SK        = _nacos_get("page_image.oss.access_secret", os.environ.get("PAGE_IMAGE_OSS_SK", ""))
PAGE_IMAGE_DPI           = int(os.environ.get("PAGE_IMAGE_DPI", "150"))
PAGE_IMAGE_SIGNED_URL_EXPIRES = int(os.environ.get("PAGE_IMAGE_SIGNED_URL_EXPIRES", str(604800)))  # 7 天
PAGE_IMAGE_MAX_CONCURRENT = int(os.environ.get("PAGE_IMAGE_MAX_CONCURRENT", "4"))
# 页面图片签名直链进程内缓存：(source, code, page) → signed_url。签名 URL 有效期默认 7 天，
# 短 TTL 缓存完全安全；/api/kb/context（全候选附加）与 /api/query（used_sources）共用
# get_page_image_urls_batch，一处缓存两处受益——高并发下重复 (code,page) 直接命中，免除
# OTS 快照查询 / OSS HEAD 探测 / 缺图渲染上传，是承载 5000 次/分钟的关键摊平手段。
PAGE_IMAGE_URL_CACHE_TTL = int(os.environ.get("PAGE_IMAGE_URL_CACHE_TTL", "300"))
PAGE_IMAGE_URL_CACHE_MAX = int(os.environ.get("PAGE_IMAGE_URL_CACHE_MAX", "20000"))

# 页面图片存储方案：local（默认）= 渲染后写本地目录，经后端签名端点 /api/kb/page-image/ 分发；
# oss = 上传 OSS 并返回签名直链（需配置上方 PAGE_IMAGE_OSS_* 或主 OSS 凭证；bucket 不可用时自动回落 local）
PAGE_IMAGE_STORAGE = str(_nacos_get("page_image.storage", os.environ.get("PAGE_IMAGE_STORAGE", "local"))).strip().lower()
# 本地存储根目录（key 相对路径与 OSS 一致：{OSS_PREFIX}/{safe_code}/{page}.jpg）
PAGE_IMAGE_LOCAL_DIR = Path(os.environ.get("PAGE_IMAGE_LOCAL_DIR", str(DATA_DIR / "page_images")))

# ──────────────────── 图片溯源：OTS 页面快照（可选，默认关闭）──────────────
# 可选集成：外部 OCR 平台将页面快照存入阿里云 OTS（Tablestore）时，
# 通过 docId + pageSeq(页码) → pageKey → 签名直链展示页面图片，无需本地渲染。
# 开源版默认使用 legacy_render（本地 fitz 渲染 PDF 页面），无需任何云端资源。
# 敏感凭证仅从 Nacos / 环境变量注入，禁止硬编码。
#   legacy_render（默认）：本地渲染 PDF 页面；ots_snapshot：查 OTS 快照签名（需配置下列凭证）。
PAGE_IMAGE_SOURCE = _nacos_get("page_image.source", os.environ.get("PAGE_IMAGE_SOURCE", "legacy_render"))
PAGE_SNAPSHOT_OTS_ENDPOINT = _nacos_get("page_snapshot.ots.endpoint", os.environ.get("PAGE_SNAPSHOT_OTS_ENDPOINT", ""))
PAGE_SNAPSHOT_OTS_INSTANCE = _nacos_get("page_snapshot.ots.instance", os.environ.get("PAGE_SNAPSHOT_OTS_INSTANCE", ""))
PAGE_SNAPSHOT_OTS_AK = _nacos_get("page_snapshot.ots.access_key", os.environ.get("PAGE_SNAPSHOT_OTS_AK", ""))
PAGE_SNAPSHOT_OTS_SK = _nacos_get("page_snapshot.ots.access_secret", os.environ.get("PAGE_SNAPSHOT_OTS_SK", ""))
# 表名（可配，默认与生产一致）
PAGE_SNAPSHOT_TABLE = _nacos_get("page_snapshot.ots.table", os.environ.get("PAGE_SNAPSHOT_TABLE", "t_document_page_snapshot"))
PAGE_SNAPSHOT_STD_TABLE = _nacos_get("page_snapshot.ots.std_table", os.environ.get("PAGE_SNAPSHOT_STD_TABLE", "t_standard_file"))
# 快照映射缓存 {docId:{pageSeq:pageKey}} 的有效期（秒），默认 24h；过期后惰性重建
PAGE_SNAPSHOT_MAP_TTL = int(_nacos_get("page_snapshot.map_ttl", os.environ.get("PAGE_SNAPSHOT_MAP_TTL", str(24 * 3600))))
# OTS 快照映射后台周期刷新间隔（秒）：外部 OCR 增量更新 OTS 表后，平台自动同步，
# 不依赖手动 refresh / TTL 过期。默认 600s（10 分钟）。
PAGE_SNAPSHOT_REFRESH_INTERVAL = int(_nacos_get("page_snapshot.refresh_interval", os.environ.get("PAGE_SNAPSHOT_REFRESH_INTERVAL", "600")))

# ──────────────────── 章节层级智能二次召回（Agentic Recall，测试功能）──────────
# 功能默认关闭，仅由 KV 运行时开关（feature_flag:{env}:hierarchy_search）启用，
# 不引入启动即开的行为变化；下列常量控制二次召回的小批量规模与开关缓存 TTL。
# 补充进上下文的最大证据条数（避免上下文膨胀与延迟失控）
AGENTIC_RECALL_MAX_DOCS = int(os.environ.get("AGENTIC_RECALL_MAX_DOCS", "6"))
# 二次向量/关键词召回的候选上限（合并去重、rerank 前的粗召回量）
AGENTIC_RECALL_VECTOR_TOP_K = int(os.environ.get("AGENTIC_RECALL_VECTOR_TOP_K", "8"))
# 运行时功能开关进程内短 TTL 缓存（秒），对齐 _PROFILE_SYNC_INTERVAL
FEATURE_FLAG_TTL = float(os.environ.get("FEATURE_FLAG_TTL", "5.0"))

# ──────────────────── API 配置方案 ──────────────────────────────────────
# 支持 PRO / UAT 两套配置方案（开源版默认均指向阿里云百炼，可在管理后台切换/覆盖）
# 持久化策略：云端应用库 KV 为持久源（按部署环境分 key），Redis 为跨 Worker
# 快速同步，本地文件仅作降级兜底。环境标识取自 ENV 环境变量（可选 PRO/UAT）。
#   云端 KV key：api_profile:{env}:active / api_profile:{env}:overrides
#   Redis  key：hrrag:active_profile:{env} / hrrag:profile_overrides:{env}
#
# 默认模型均为阿里云百炼（DashScope）OpenAI 兼容端点可用的模型：
#   LLM: qwen-plus | Embedding: text-embedding-v4 | Rerank: gte-rerank-v2
#   VLM: qwen-vl-plus | Query 理解: qwen-flash
# 仅需设置 LLM_API_KEY（百炼 API Key）即可完整运行；也可通过环境变量换成
# 任意 OpenAI 兼容供应商（OpenAI / DeepSeek / 本地 vLLM 等）。
_DEFAULT_API_BASE = os.environ.get("LLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode")
_DEFAULT_API_KEY  = os.environ.get("LLM_API_KEY", "")
API_PROFILES: dict = {
    "pro": {
        # 敏感配置：仅从 Nacos 或环境变量读取，禁止在代码中硬编码
        "api_base":       _nacos_get("llm.pro.api_base", os.environ.get("LLM_PRO_API_BASE", _DEFAULT_API_BASE)),
        "api_key":        _nacos_get("llm.pro.api_key", os.environ.get("LLM_PRO_API_KEY", _DEFAULT_API_KEY)),
        "api_base_external": _nacos_get("llm.pro.api_base_external", os.environ.get("LLM_PRO_API_BASE_EXTERNAL", _DEFAULT_API_BASE)),
        "llm_model":       os.environ.get("LLM_MODEL", "qwen-plus"),
        "embed_model":     os.environ.get("EMBED_MODEL", "text-embedding-v4"),
        "rerank_model":    os.environ.get("RERANK_MODEL", "gte-rerank-v2"),
        "vlm_model":       os.environ.get("VLM_MODEL", "qwen-vl-plus"),
        "query_llm_model": os.environ.get("QUERY_LLM_MODEL", "qwen-flash"),
        "eval_model":      os.environ.get("EVAL_MODEL", "qwen-plus"),
        "decision_model":  os.environ.get("DECISION_MODEL", "qwen-plus"),
    },
    "uat": {
        # 敏感配置：仅从 Nacos 或环境变量读取，禁止在代码中硬编码
        "api_base":       _nacos_get("llm.uat.api_base", os.environ.get("LLM_UAT_API_BASE", _DEFAULT_API_BASE)),
        "api_key":        _nacos_get("llm.uat.api_key", os.environ.get("LLM_UAT_API_KEY", _DEFAULT_API_KEY)),
        "api_base_external": _nacos_get("llm.uat.api_base_external", os.environ.get("LLM_UAT_API_BASE_EXTERNAL", _DEFAULT_API_BASE)),
        "llm_model":       os.environ.get("LLM_MODEL", "qwen-plus"),
        "embed_model":     os.environ.get("EMBED_MODEL", "text-embedding-v4"),
        "rerank_model":    os.environ.get("RERANK_MODEL", "gte-rerank-v2"),
        "vlm_model":       os.environ.get("VLM_MODEL", "qwen-vl-plus"),
        "query_llm_model": os.environ.get("QUERY_LLM_MODEL", "qwen-flash"),
        "eval_model":      os.environ.get("EVAL_MODEL", "qwen-plus"),
        "decision_model":  os.environ.get("DECISION_MODEL", "qwen-plus"),
    },
}

# API Base 选项（开源版两项均默认百炼兼容端点，可用环境变量覆盖为自定义地址）
API_BASE_OPTIONS: dict = {
    "pro": [
        {"label": "默认端点", "value": _DEFAULT_API_BASE},
        {"label": "自定义（OpenAI 兼容）", "value": os.environ.get("API_BASE_EXTERNAL", _DEFAULT_API_BASE)},
    ],
    "uat": [
        {"label": "默认端点", "value": _DEFAULT_API_BASE},
        {"label": "自定义（OpenAI 兼容）", "value": os.environ.get("API_BASE_EXTERNAL", _DEFAULT_API_BASE)},
    ],
}

# 加密文件解密服务（可选集成，默认关闭）：
# 如企业内部有 DLP 加密文件解密服务，可通过环境变量 DECRYPT_API_BASE 或
# Nacos decrypt.{profile}.api_base 配置其地址；未配置时加密文件上传将提示不支持。
DECRYPT_URL_OPTIONS: dict = {
    "pro": [
        {"label": "解密服务地址", "value": os.environ.get("DECRYPT_API_BASE", "")},
        {"label": "备用地址", "value": os.environ.get("DECRYPT_API_BASE_EXTERNAL", "")},
    ],
    "uat": [
        {"label": "解密服务地址", "value": os.environ.get("DECRYPT_API_BASE", "")},
        {"label": "备用地址", "value": os.environ.get("DECRYPT_API_BASE_EXTERNAL", "")},
    ],
}

# 持久化文件：记录当前激活的配置方案
_PROFILE_FILE = DATA_DIR / "api_profile.json"


def _forced_profile() -> str | None:
    """返回部署环境强制锁定的配置方案：ENV=UAT→uat、ENV=PRO→pro。

    本地环境（ENV 未设置 / local / dev）返回 None，可自由切换方案。
    容器化部署可通过 ENV=UAT/PRO 锁定配置方案。
    """
    env = (os.environ.get("ENV") or "").strip().lower()
    return env if env in ("pro", "uat") else None


def is_profile_locked() -> bool:
    """UAT/PRO 部署环境配置方案已固定（uat/pro），仅本地环境可自由切换"""
    return _forced_profile() is not None


# ── API Base 按部署环境强制（UAT/PRO→内部容器，本地→外部域名）──────────
def _api_base_internal(profile: str) -> str:
    """内部容器地址（集群内调用，UAT/PRO 部署环境强制使用）

    来源：Nacos llm.{profile}.api_base（现有 key，运维维护）
    → API_BASE 环境变量 → 内置默认。
    """
    default = API_BASE_OPTIONS[profile][0]["value"]
    return _nacos_get(f"llm.{profile}.api_base", os.environ.get("API_BASE", default))


def _api_base_external(profile: str) -> str:
    """外部域名地址（本地开发机调用，本地环境强制使用）

    来源：Nacos llm.{profile}.api_base_external（可选 key，不配置用内置默认）
    → API_BASE_EXTERNAL 环境变量 → 内置默认。
    """
    default = API_BASE_OPTIONS[profile][1]["value"]
    return _nacos_get(f"llm.{profile}.api_base_external",
                      os.environ.get("API_BASE_EXTERNAL", default))


def _forced_api_base(profile: str) -> str:
    """返回指定 profile 在当前部署环境的强制 API 地址

    ENV=UAT/PRO → 内部容器地址；本地 → 外部域名地址（跟随激活 profile）。
    """
    if _forced_profile():
        return _api_base_internal(profile)
    return _api_base_external(profile)


def _enforce_api_base() -> None:
    """按部署环境强制所有 profile 的 api_base，并同步模块级 API_BASE

    任何来源（Admin 修改 / 云端 KV / Redis / 本地文件覆盖）的 api_base 均不生效，
    历史残留覆盖在覆盖应用点被跳过，此处兑底强制回写。
    需在 _active_profile 初始化之后调用。
    """
    global API_BASE
    for name in API_PROFILES:
        API_PROFILES[name]["api_base"] = _forced_api_base(name)
    API_BASE = API_PROFILES[_active_profile]["api_base"]


def _load_active_profile() -> str:
    """从文件加载上次保存的配置方案，默认 uat。

    UAT/PRO 部署环境配置方案固定（ENV=UAT→uat / ENV=PRO→pro，不读文件）；
    仅本地环境从文件读取（管理员可自由切换）。
    """
    forced = _forced_profile()
    if forced:
        return forced
    try:
        if _PROFILE_FILE.exists():
            import json
            data = json.loads(_PROFILE_FILE.read_text(encoding="utf-8"))
            name = data.get("profile", "uat")
            if name in API_PROFILES:
                return name
    except Exception:
        pass
    return "uat"


def _save_active_profile(name: str) -> None:
    """持久化当前配置方案"""
    try:
        import json
        _PROFILE_FILE.write_text(
            json.dumps({"profile": name}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


# ── 单参数覆盖持久化 ──
_PROFILE_OVERRIDES_FILE = DATA_DIR / "api_profile_overrides.json"


def _load_overrides() -> dict:
    """加载各方案的参数覆盖"""
    try:
        if _PROFILE_OVERRIDES_FILE.exists():
            import json
            return json.loads(_PROFILE_OVERRIDES_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_overrides(overrides: dict) -> None:
    try:
        import json
        _PROFILE_OVERRIDES_FILE.write_text(
            json.dumps(overrides, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _apply_overrides() -> None:
    """启动时将持久化的参数覆盖应用到 API_PROFILES（api_base 不参与，由部署环境强制）"""
    overrides = _load_overrides()
    for profile_name, params in overrides.items():
        if profile_name in API_PROFILES:
            for key, value in params.items():
                if key in API_PROFILES[profile_name] and key != "api_base":
                    API_PROFILES[profile_name][key] = value


# ── 部署环境识别（UAT / PRO）────────────────────────────────────────────
def get_environment() -> str:
    """返回当前部署环境：ENV 环境变量（PRO/UAT），未设置时默认 uat。

    云端配置按环境分 key（UAT 与 PRO 共用同一应用库/Redis 实例时互不覆盖），
    确保两个环境可以使用各自独立的 API 配置方案，而非全局统一配置。
    """
    env = (os.environ.get("ENV") or "uat").strip().lower()
    return env if env in ("pro", "uat") else "uat"


# ── 云端存储（应用库 KV，按环境隔离；本地文件仅作降级兜底）──────────────
def _cloud_active_key(env: str | None = None) -> str:
    return f"api_profile:{env or get_environment()}:active"


def _cloud_overrides_key(env: str | None = None) -> str:
    return f"api_profile:{env or get_environment()}:overrides"


def _load_active_profile_cloud() -> str | None:
    """从应用库 KV 读取当前环境的激活方案；库不可用或无数据返回 None"""
    try:
        from app.kb_meta_kv import kv_load as _kv_load
        data = _kv_load(_cloud_active_key())
        if data and data.get("profile") in API_PROFILES:
            return data["profile"]
    except Exception:
        pass
    return None


def _save_active_profile_cloud(name: str) -> bool:
    """将当前环境的激活方案写入应用库 KV（云端持久化，UAT/PRO 隔离）"""
    try:
        from app.kb_meta_kv import kv_save as _kv_save
        return bool(_kv_save(_cloud_active_key(), {"profile": name}))
    except Exception:
        return False


def _load_overrides_cloud() -> dict | None:
    """从应用库 KV 读取当前环境的参数覆盖；库不可用或无数据返回 None"""
    try:
        from app.kb_meta_kv import kv_load as _kv_load
        data = _kv_load(_cloud_overrides_key())
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


def _save_overrides_cloud(overrides: dict) -> bool:
    """将当前环境的参数覆盖写入应用库 KV（云端持久化，UAT/PRO 隔离）"""
    try:
        from app.kb_meta_kv import kv_save as _kv_save
        return bool(_kv_save(_cloud_overrides_key(), overrides))
    except Exception:
        return False


# 当前激活的配置方案：仅本地文件（容器级隔离，UAT/PRO 互不影响）
# 激活方案不存云端 KV / Redis，避免 UAT 切换后 PRO 串扰（副本数=1，本地文件足够）
_active_profile: str = _load_active_profile()

# 启动时应用参数覆盖：优先云端 KV（按环境），库不可用时降级本地文件
_apply_overrides()

# 若云端 KV 有覆盖（启动时库已可用），_apply_overrides 用的是本地文件；
# 这里再从云端补一次，保证启动即用云端最新值
_overrides_cloud = _load_overrides_cloud()
if _overrides_cloud:
    for profile_name, params in _overrides_cloud.items():
        if profile_name in API_PROFILES:
            for key, value in params.items():
                if key in API_PROFILES[profile_name] and key != "api_base":
                    API_PROFILES[profile_name][key] = value

# api_base 按部署环境强制（UAT/PRO→内部容器、本地→外部域名），在覆盖应用之后兑底回写
_enforce_api_base()

# 模块级属性（由 _apply_profile 初始化）
API_BASE     = API_PROFILES[_active_profile]["api_base"]
API_KEY      = API_PROFILES[_active_profile]["api_key"]
LLM_MODEL      = API_PROFILES[_active_profile]["llm_model"]
EMBED_MODEL  = API_PROFILES[_active_profile]["embed_model"]
RERANK_MODEL   = API_PROFILES[_active_profile]["rerank_model"]
VLM_MODEL      = API_PROFILES[_active_profile]["vlm_model"]
QUERY_LLM_MODEL = API_PROFILES[_active_profile]["query_llm_model"]
EVAL_MODEL      = API_PROFILES[_active_profile]["eval_model"]
DECISION_MODEL  = API_PROFILES[_active_profile]["decision_model"]

# ──────────────────── 评测模块参数 ────────────────────────────────────────
# 以下均可用环境变量覆盖，硬编码值仅作兜底默认：
#   BASIC_CASE_LLM_CHECK       基础题（表格/条款）生成后是否再过一道 LLM 歧义质检
#   BASIC_CASE_REPAIR          基础题质检不通过时是否先尝试 LLM 修复（改写问题/去歧义/去悬空
#                              指代/无标号模式剥离标准编号），修复后再复检；修复成功即入库，
#                              大幅降低「只丢弃不修复」导致的候选题浪费与产出不足
#   MAX_BASIC_REPAIR           单道基础题最大修复尝试次数（每次修复 = 1 次改写 + 1 次复检）
#   EVAL_PARALLEL_WORKERS      评测执行（检索+评判）的并发线程数
#   BROAD_HIT_THRESHOLD        广泛题评判命中关键点比例阈值（>= 阈值判正确）
#   BROAD_GEN_PARALLEL_WORKERS 广泛题融合/基础题质检的 LLM 并发线程数
#   EVAL_CASE_TIMEOUT          单条用例（检索/评判单次调用）超时秒数，超时按 unknown 记并继续
#   EVAL_GRAPH_TIMEOUT         图谱评测单条检索（graph_query=rerank+答题LLM）超时秒数；
#                              图谱链路比主检索多一次重模型调用，默认预算放宽到 300s
#   EVAL_GRAPH_WORKERS         图谱评测并发上限：答题重模型并发过高会被网关排队拖慢，
#                              默认 2 控制并发、配合更大超时预算消除整批 TimeoutError
#   EVAL_SAFETY_CHECK          是否对每条用例追加「安全违规审查」（工业安全合规维度，每题+1次LLM调用）
BASIC_CASE_LLM_CHECK = os.environ.get("BASIC_CASE_LLM_CHECK", "true").strip().lower() in ("1", "true", "yes", "on")
BASIC_CASE_REPAIR = os.environ.get("BASIC_CASE_REPAIR", "true").strip().lower() in ("1", "true", "yes", "on")
MAX_BASIC_REPAIR = max(0, min(int(os.environ.get("MAX_BASIC_REPAIR", "1")), 3))
EVAL_PARALLEL_WORKERS = max(1, min(int(os.environ.get("EVAL_PARALLEL_WORKERS", "10")), 32))
BROAD_HIT_THRESHOLD = float(os.environ.get("BROAD_HIT_THRESHOLD", "0.6"))
BROAD_GEN_PARALLEL_WORKERS = max(1, min(int(os.environ.get("BROAD_GEN_PARALLEL_WORKERS", "12")), 16))
# 基础题批量质检并发线程数（拉一批→并发质检→未达标续拉），默认 8，可 env 覆盖
QUALIFY_PARALLEL_WORKERS = max(1, min(int(os.environ.get("QUALIFY_PARALLEL_WORKERS", "12")), 16))
EVAL_CASE_TIMEOUT = max(10, int(os.environ.get("EVAL_CASE_TIMEOUT", "180")))
EVAL_GRAPH_TIMEOUT = max(30, int(os.environ.get("EVAL_GRAPH_TIMEOUT", "300")))

# 评测期间放宽 LLM 限速（批量离线任务）：True 时评测运行期间临时覆盖
# LLM_CHAT_RPM / LLM_VLM_RPM / LLM_EMBED_RPM，结束后自动恢复。
# 默认不限速（0），依赖 llm_client 的 429 自适应降速兜底网关配额。
EVAL_RPM_BYPASS   = os.environ.get("EVAL_RPM_BYPASS", "true").strip().lower() in ("1", "true", "yes", "on")
EVAL_CHAT_RPM     = os.environ.get("EVAL_CHAT_RPM", "0")     # 0=不限速（429 自适应）
EVAL_VLM_RPM      = os.environ.get("EVAL_VLM_RPM", "0")
EVAL_EMBED_RPM    = os.environ.get("EVAL_EMBED_RPM", "0")
EVAL_GRAPH_WORKERS = max(1, min(int(os.environ.get("EVAL_GRAPH_WORKERS", "3")), 16))
EVAL_SAFETY_CHECK = os.environ.get("EVAL_SAFETY_CHECK", "true").strip().lower() in ("1", "true", "yes", "on")
# ── 接口优先让行（在线 API 与评测并行时，评测随机退避，见 api/llm_client.py 车道机制）──
# 即使 EVAL_CHAT_RPM=0 不限速，让行依然生效：评测线程在取令牌/发起检索前检测在线活动。
#   EVAL_YIELD_GRACE_SEC       在线请求结束后仍视为「活跃」的宽限期秒数（默认 3），
#                              防止评测在两次在线调用的间隙抢入
#   EVAL_YIELD_WAIT_MIN/MAX    评测检测到在线活跃时每轮随机等待区间秒数（默认 0.5~2.5），
#                              循环退避直到在线空闲，随机抖动避免评测线程同步共振
#   LLM_EVAL_TOKEN_RESERVE     评测取令牌时预留的水位（默认 1 个令牌），为在线突发请求
#                              留余量；自动截断到桶容量-1，防止评测饿死
#   EVAL_QUALITY_SCORE         无标准答案题是否追加「回答质量评分」维度（0-10分档定级，
#                              重点考察检索上下文利用程度并给予激励分，每题+1次LLM调用）
EVAL_QUALITY_SCORE = os.environ.get("EVAL_QUALITY_SCORE", "true").strip().lower() in ("1", "true", "yes", "on")
#   EVAL_JUDGE_MAX_TOKENS      评判/质量评分/安全审查单次调用的输出预算（max_completion_tokens）。
#                              推理型评判模型（DeepSeek-R1/V4 系等）的思考 token 也计入该预算，
#                              预算过小会导致思考耗尽、正式结论/JSON 未输出（表现为质量分全空、
#                              四字结论解析失败随机误标）。默认 4096 保证思考+结论都能完整输出。
EVAL_JUDGE_MAX_TOKENS = max(256, int(os.environ.get("EVAL_JUDGE_MAX_TOKENS", "4096")))
#   EVAL_JUDGE_CONTEXT_MAX     评判/质量评分传入的检索上下文上限（字符）。0=不截断（完整原文）。
#                              截断会使回答引用的后段来源在评判侧不可见，被误判为编造（假幻觉）；
#                              默认 16000（≈8-10k token）兼顾评判响应速度与来源覆盖，
#                              超限截断时会追加显式截断标记（声明未展示来源≠编造）防假幻觉。
EVAL_JUDGE_CONTEXT_MAX = max(0, int(os.environ.get("EVAL_JUDGE_CONTEXT_MAX", "16000")))
#   EVAL_WEB_SEARCH            真实题（无标准答案）评判时是否激活评判模型联网搜索能力，
#                              结合日志留存的检索上下文评估回答（正确/错误/幻觉/遗漏）
#   EVAL_WEB_SEARCH_BODY       联网能力透传到评判请求 body 的额外参数（JSON，dashscope 风格
#                              enable_search）；网关返回 400 时 llm_client 自动剔除降级重试
EVAL_WEB_SEARCH = os.environ.get("EVAL_WEB_SEARCH", "true").strip().lower() in ("1", "true", "yes", "on")
try:
    import json as _json
    EVAL_WEB_SEARCH_BODY = _json.loads(os.environ.get("EVAL_WEB_SEARCH_BODY", '{"enable_search": true}'))
    if not isinstance(EVAL_WEB_SEARCH_BODY, dict):
        EVAL_WEB_SEARCH_BODY = {"enable_search": True}
except Exception:
    EVAL_WEB_SEARCH_BODY = {"enable_search": True}
#   BASIC_CASE_SALVAGE         修复+复检仍不通过时，是否用「非模型评分」保底回收候选题（不再全部丢弃），
#                              避免候选枯竭导致产出严重不足；回收题按评分择优，标记 salvaged=True
#   SALVAGE_KEEP_RATIO         保底回收下限比例 N：每生成 N 条候选至少保留 1 条（ceil(generated/N)）。
#                              实际会优先补齐到目标数量，该比例仅作最低保留率兜底
BASIC_CASE_SALVAGE = os.environ.get("BASIC_CASE_SALVAGE", "true").strip().lower() in ("1", "true", "yes", "on")
SALVAGE_KEEP_RATIO = max(1, min(int(os.environ.get("SALVAGE_KEEP_RATIO", "10")), 100))

#   TABLE_RULE_ONLY_CHECK       表格题由规则模板生成（无悬空指代/歧义已在生成时处理），
#                                规则预筛通过即合格，跳过 LLM 质检（0 模型参与，默认开启）
#   CLAUSE_GEN_PARALLEL_WORKERS 条款题并发出题线程数（串行 → 并发，条款题提速核心）
#   QA_AMBIGUOUS_FALLBACK_SCORE LLM 质检输出无法解析时，非模型评分达到该阈值即视为通过
TABLE_RULE_ONLY_CHECK = os.environ.get("TABLE_RULE_ONLY_CHECK", "true").strip().lower() in ("1", "true", "yes", "on")
# 无标号表格题规则化质检开关：生成模板已注入产品对象语境（prod_ctx 非空）时，
# 规则预筛（编号残留）通过即跳过 LLM 质检直接合格（提速核心）；仅产品语境缺失时才走 LLM 质检兜底。
NOTAG_TABLE_CTX_CHECK = os.environ.get("NOTAG_TABLE_CTX_CHECK", "true").strip().lower() in ("1", "true", "yes", "on")
CLAUSE_GEN_PARALLEL_WORKERS = max(1, min(int(os.environ.get("CLAUSE_GEN_PARALLEL_WORKERS", "12")), 16))
QA_AMBIGUOUS_FALLBACK_SCORE = float(os.environ.get("QA_AMBIGUOUS_FALLBACK_SCORE", "60"))

#   QA_CHECK_STRICT           质检措辞：True=严格（宁可错杀，任一不满足即不通过，默认），
#                                False=放宽（仅存在明确实质问题时才判不通过），降低假丢弃
QA_CHECK_STRICT = os.environ.get("QA_CHECK_STRICT", "true").strip().lower() in ("1", "true", "yes", "on")

# ── Redis 跨 Worker/副本配置同步（key 按环境隔离，避免 UAT/PRO 共用实例互串）──
def _redis_profile_key(env: str | None = None) -> str:
    return f"hrrag:active_profile:{env or get_environment()}"


def _redis_profile_overrides_key(env: str | None = None) -> str:
    return f"hrrag:profile_overrides:{env or get_environment()}"


_redis_config_client = None
_redis_config_lock = threading.Lock()
_redis_config_last_attempt: float = 0.0
_REDIS_RETRY_INTERVAL = 30.0  # 连接失败后 30 秒内不重试，避免每次请求都等待超时


def _get_redis_config_client():
    """懒加载 Redis 客户端（用于配置同步）

    连接失败后 30 秒内跳过重试，避免 Redis 不可用时每个请求都等待超时。
    """
    global _redis_config_client, _redis_config_last_attempt
    if _redis_config_client is not None:
        return _redis_config_client
    import time as _time
    now = _time.monotonic()
    if (now - _redis_config_last_attempt) < _REDIS_RETRY_INTERVAL:
        return None  # 最近尝试过且失败，跳过重试
    with _redis_config_lock:
        if _redis_config_client is not None:
            return _redis_config_client
        _redis_config_last_attempt = now
        try:
            import redis
            redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
            _redis_config_client = redis.Redis.from_url(
                redis_url, decode_responses=True,
                socket_connect_timeout=0.5, socket_timeout=0.5,
            )
            _redis_config_client.ping()
        except Exception:
            _redis_config_client = None
    return _redis_config_client


def _sync_profile_from_redis() -> str | None:
    """从 Redis 读取最新 profile（按环境隔离）"""
    try:
        r = _get_redis_config_client()
        if r:
            return r.get(_redis_profile_key())
    except Exception:
        pass
    return None


def _save_profile_to_redis(name: str) -> bool:
    """将 profile 写入 Redis（按环境隔离）"""
    try:
        r = _get_redis_config_client()
        if r:
            r.set(_redis_profile_key(), name)
            return True
    except Exception:
        pass
    return False


def _sync_overrides_from_redis() -> dict | None:
    """从 Redis 读取最新参数覆盖（按环境隔离）"""
    try:
        r = _get_redis_config_client()
        if r:
            data = r.get(_redis_profile_overrides_key())
            if data:
                import json
                return json.loads(data)
    except Exception:
        pass
    return None


def _save_overrides_to_redis(overrides: dict) -> bool:
    """将参数覆盖写入 Redis（按环境隔离）"""
    try:
        r = _get_redis_config_client()
        if r:
            import json
            r.set(_redis_profile_overrides_key(), json.dumps(overrides, ensure_ascii=False))
            return True
    except Exception:
        pass
    return False


def _load_overrides_merged() -> dict:
    """按架构约定的权威顺序合并参数覆盖：云端 KV（持久源）> Redis（快速同步缓存）> 本地文件（兜底）。

    逐 profile 逐 param 深合并：高优先级源覆盖低优先级源的同名键，低优先级源独有的键保留。
    修复此前「Redis 优先」的隐患——update_profile_param 写 Redis 失败时（返回值被忽略），
    Redis 会残留旧值（如管理员改默认模型前的 flash），而所有副本 get_active_profile() 都
    Redis 优先 → 永久读到 stale flash，从不回落到已更新的云端 KV。云端为持久源，必须权威。
    """
    merged: dict = {}
    # 低优先级 → 高优先级依次 update，最后写入者（云端 KV）对同名键胜出
    for src in (_load_overrides(), _sync_overrides_from_redis(), _load_overrides_cloud()):
        if not src:
            continue
        for profile_name, params in src.items():
            if not isinstance(params, dict):
                continue
            merged.setdefault(profile_name, {}).update(params)
    return merged



def _apply_profile_to_globals(name: str) -> None:
    """将指定 profile 的参数应用到模块级全局变量（含 LLM 客户端和向量库重置）

    仅用于显式切换 profile 或 update_profile_param，不要在同步逻辑中调用。
    """
    global _active_profile, API_BASE, API_KEY, LLM_MODEL, EMBED_MODEL
    global RERANK_MODEL, VLM_MODEL, QUERY_LLM_MODEL, EVAL_MODEL, DECISION_MODEL
    if name not in API_PROFILES:
        return
    p = API_PROFILES[name]
    _active_profile = name
    API_BASE         = p["api_base"]
    API_KEY          = p["api_key"]
    LLM_MODEL        = p["llm_model"]
    EMBED_MODEL      = p["embed_model"]
    RERANK_MODEL     = p["rerank_model"]
    VLM_MODEL        = p["vlm_model"]
    QUERY_LLM_MODEL  = p["query_llm_model"]
    EVAL_MODEL       = p["eval_model"]
    DECISION_MODEL   = p["decision_model"]
    # 知识库注册表优先：活跃 KB 的 Embedding 友好名映射到本 profile 端点
    apply_kb_embed_override()
    # 外部供应商绑定优先：已绑定外部的类别覆盖为外部模型名
    try:
        from model_providers import apply_bindings
        apply_bindings()
    except Exception:
        pass
    # 重置 LLM 客户端单例
    try:
        from api.llm_client import reset_client
        reset_client()
    except Exception:
        pass
    # 重置向量库缓存
    _reset_vector_store_cache()


def _sync_globals_from_profile(name: str) -> None:
    """轻量级同步：仅更新模块级全局变量，不重置 LLM 客户端和向量库。

    用于 get_active_profile() 的定期同步，避免每次同步都触发耗时的重置操作。
    """
    global _active_profile, API_BASE, API_KEY, LLM_MODEL, EMBED_MODEL
    global RERANK_MODEL, VLM_MODEL, QUERY_LLM_MODEL, EVAL_MODEL, DECISION_MODEL
    if name not in API_PROFILES:
        return
    p = API_PROFILES[name]
    _active_profile = name
    API_BASE         = p["api_base"]
    API_KEY          = p["api_key"]
    LLM_MODEL        = p["llm_model"]
    EMBED_MODEL      = p["embed_model"]
    RERANK_MODEL     = p["rerank_model"]
    VLM_MODEL        = p["vlm_model"]
    QUERY_LLM_MODEL  = p["query_llm_model"]
    EVAL_MODEL       = p["eval_model"]
    DECISION_MODEL   = p["decision_model"]
    # 知识库注册表优先：活跃 KB 的 Embedding 友好名映射到本 profile 端点
    apply_kb_embed_override()
    # 外部供应商绑定优先（TTL 缓存读取，无绑定/异常时零开销）
    try:
        from model_providers import apply_bindings
        apply_bindings()
    except Exception:
        pass
    # 配置漂移时重置 LLM 客户端单例：管理员修改默认模型后，其他副本/Worker
    # 通过轻量同步更新全局变量，但单例仍固化旧值（影响不显式传 model 的
    # 调用路径，如 LLM rerank 兜底）→ 仅在实际变更时才重置，避免每次同步都重建连接池
    _maybe_reset_llm_client()


def _maybe_reset_llm_client() -> None:
    """检测 LLM 客户端单例固化的配置与当前全局配置是否漂移，漂移才重置。

    单例创建时从 config 读取一次并固化 base_url/api_key/llm_model/embed_model/
    rerank_model；轻量同步（_sync_globals_from_profile）只更新全局变量。
    此函数在同步后比较两者，不一致时才 reset_client()（开销仅在实际变更时发生）。
    """
    try:
        import api.llm_client as _lc
        c = getattr(_lc, "_client", None)
        if c is None:
            return  # 尚未创建，get_client() 时会读到最新全局配置
        if (c.base_url != API_BASE or c.api_key != API_KEY
                or c.llm_model != LLM_MODEL or c.embed_model != EMBED_MODEL
                or c.rerank_model != RERANK_MODEL):
            _lc.reset_client()
    except Exception:
        pass


_profile_sync_last_check: float = 0.0
_PROFILE_SYNC_INTERVAL = 5.0  # 秒：Redis 同步间隔，避免每次请求都查 Redis


def get_active_profile(force: bool = False) -> str:
    """返回当前激活的配置方案名称（pro / uat）

    激活方案仅从本地文件读取（容器级隔离，UAT/PRO 互不影响，副本数=1）。
    参数覆盖仍从 Redis → 云端 KV → 本地文件同步（参数修改需多副本一致）。
    force=True 时跳过 TTL，用于管理后台等需要实时同步的场景。
    使用轻量级同步，不触发 LLM 客户端/向量库重置。
    """
    global _active_profile, _profile_sync_last_check
    import time as _time
    now = _time.monotonic()
    if not force and (now - _profile_sync_last_check) < _PROFILE_SYNC_INTERVAL:
        return _active_profile
    _profile_sync_last_check = now

    # 1. 激活方案：仅本地文件（容器级隔离，不存云端/Redis，避免 UAT/PRO 串扰）
    profile = _load_active_profile()
    if profile and profile != _active_profile and profile in API_PROFILES:
        _active_profile = profile
        _sync_globals_from_profile(profile)

    # 2. 参数覆盖：云端 KV（持久源）→ Redis（跨 Worker 快速同步缓存）→ 本地文件（降级兜底）
    #    云端 KV 为唯一权威源；此前 Redis 优先会让「Redis 写入失败残留的旧值」永久
    #    覆盖已更新的云端 KV（如管理员改默认模型后普通用户仍走旧 flash），故改为云端优先。
    overrides = _load_overrides_merged()
    if overrides:
        _apply_overrides_to_profiles(overrides)
        if _active_profile in overrides:
            _sync_globals_from_profile(_active_profile)
    return _active_profile


def sync_profile_overrides() -> None:
    """轻量级同步：拉取参数覆盖到内存（Redis → 云端 KV → 本地文件）。

    激活方案仅从本地文件读取（容器级隔离）。
    用于管理后台读取配置和用户端获取模型列表时实时同步。
    使用轻量级同步，不触发 LLM 客户端/向量库重置。
    """
    global _active_profile, _profile_sync_last_check
    import time as _time

    # 1. 激活方案：仅本地文件
    profile = _load_active_profile()
    if profile and profile != _active_profile and profile in API_PROFILES:
        _active_profile = profile
        _sync_globals_from_profile(profile)

    # 2. 参数覆盖：云端 KV（持久源）→ Redis（快速同步缓存）→ 本地文件（降级兜底）
    overrides = _load_overrides_merged()
    if overrides:
        _apply_overrides_to_profiles(overrides)
        if _active_profile in overrides:
            _sync_globals_from_profile(_active_profile)

    _profile_sync_last_check = _time.monotonic()
    # 模型下拉列表随实际配置动态刷新（环境变量/KV 覆盖/外部绑定）
    refresh_model_options()


def _apply_overrides_to_profiles(redis_overrides: dict) -> None:
    """将 Redis 中的参数覆盖应用到 API_PROFILES 字典

    api_base 不参与覆盖（按部署环境强制，_enforce_api_base 兑底），历史残留覆盖自动失效。
    """
    for profile_name, params in redis_overrides.items():
        if profile_name in API_PROFILES:
            for key, value in params.items():
                if key in _UPDATABLE_PARAMS and key != "api_base":
                    API_PROFILES[profile_name][key] = value
    _enforce_api_base()


def get_decrypt_api_base(profile: str | None = None) -> str:
    """返回可选解密服务 base URL（开源版默认空 = 不启用）

    覆盖优先级：Nacos decrypt.{profile}.api_base → 环境变量 DECRYPT_API_BASE → 内置默认（空）。
    """
    prof = profile or _forced_profile() or _active_profile
    if prof not in DECRYPT_URL_OPTIONS:
        prof = "pro"
    if _forced_profile():
        default = DECRYPT_URL_OPTIONS[prof][0]["value"]
    else:
        default = DECRYPT_URL_OPTIONS[prof][1]["value"]
    return _nacos_get(f"decrypt.{prof}.api_base",
                      os.environ.get("DECRYPT_API_BASE", default)).rstrip("/")


def get_active_profile_config() -> dict:
    """返回当前激活配置方案的完整字典（api_base, api_key, 各模型 ID）"""
    return API_PROFILES[_active_profile].copy()


def get_profile_info(name: str | None = None) -> dict:
    """返回指定方案的详细信息（脱敏 api_key，附带模型友好名称和可选项）"""
    refresh_model_options()  # 下拉列表按实际配置动态生成
    name = name or _active_profile
    p = API_PROFILES.get(name, {})
    llm  = p.get("llm_model", "")
    emb  = p.get("embed_model", "")
    rnk  = p.get("rerank_model", "")
    vlm  = p.get("vlm_model", "")
    qlm  = p.get("query_llm_model", "")
    evm  = p.get("eval_model", "")
    return {
        "profile": name,
        "profile_locked": is_profile_locked(),
        "api_base": p.get("api_base", ""),
        "api_base_locked": True,  # api_base 按部署环境强制，所有环境均不可修改
        "api_base_kind": "internal" if _forced_profile() else "external",  # 当前环境固定类别
        "api_key_masked": p.get("api_key", "")[:8] + "****" if p.get("api_key") else "",
        "llm_model": llm,
        "llm_model_display": MODEL_NAMES.get(llm, llm) if llm else "",
        "embed_model": emb,
        "embed_model_display": MODEL_NAMES.get(emb, emb) if emb else "",
        "rerank_model": rnk,
        "rerank_model_display": MODEL_NAMES.get(rnk, rnk) if rnk else "",
        "vlm_model": vlm,
        "vlm_model_display": MODEL_NAMES.get(vlm, vlm) if vlm else "",
        "query_llm_model": qlm,
        "query_llm_model_display": MODEL_NAMES.get(qlm, qlm) if qlm else "",
        "eval_model": evm,
        "eval_model_display": MODEL_NAMES.get(evm, evm) if evm else "",
        "decision_model": p.get("decision_model", "qwen-plus"),
        "options": {
            "api_base": API_BASE_OPTIONS.get(name, []),
            "llm_model": MODEL_OPTIONS.get("llm_model", {}).get(name, []),
            "embed_model": MODEL_OPTIONS.get("embed_model", {}).get(name, []),
            "rerank_model": MODEL_OPTIONS.get("rerank_model", {}).get(name, []),
            "vlm_model": MODEL_OPTIONS.get("vlm_model", {}).get(name, []),
            "query_llm_model": MODEL_OPTIONS.get("query_llm_model", {}).get(name, []),
            "eval_model": MODEL_OPTIONS.get("eval_model", {}).get(name, []),
        },
    }


def set_active_profile(name: str) -> None:
    """切换配置方案，更新模块级属性并持久化（仅本地文件，容器级隔离）

    激活方案不存云端 KV / Redis，避免 UAT 切换后 PRO 串扰（副本数=1）。
    UAT/PRO 部署环境配置方案已固定（ENV=UAT→uat / ENV=PRO→pro），
    切换到其他方案抛 ValueError（管理端应提前用 is_profile_locked 禁用入口）；
    仅本地环境可自由切换。
    """
    global _active_profile, API_BASE, API_KEY, LLM_MODEL, EMBED_MODEL
    global RERANK_MODEL, VLM_MODEL, QUERY_LLM_MODEL, EVAL_MODEL, DECISION_MODEL
    if name not in API_PROFILES:
        raise ValueError(f"未知的配置方案: {name}，可选值: {list(API_PROFILES.keys())}")
    forced = _forced_profile()
    if forced and name != forced:
        raise ValueError(
            f"当前环境（ENV={forced.upper()}）API 配置方案已固定为 {forced}，禁止切换")
    p = API_PROFILES[name]
    _active_profile = name
    _enforce_api_base()  # 防御：本地切换 profile 后 api_base 跟随新 profile 的外部域名
    API_BASE         = p["api_base"]
    API_KEY          = p["api_key"]
    LLM_MODEL        = p["llm_model"]
    EMBED_MODEL      = p["embed_model"]
    RERANK_MODEL     = p["rerank_model"]
    VLM_MODEL        = p["vlm_model"]
    QUERY_LLM_MODEL  = p["query_llm_model"]
    EVAL_MODEL       = p["eval_model"]
    DECISION_MODEL   = p["decision_model"]
    # 知识库注册表优先：活跃 KB 的 Embedding 友好名映射到本 profile 端点
    apply_kb_embed_override()
    # 仅持久化到本地文件（容器级隔离，UAT/PRO 互不影响）
    _save_active_profile(name)
    # 重置 LLM 客户端单例，使其在下次调用时使用新配置
    from api.llm_client import reset_client
    reset_client()
    # 重置向量库缓存，使下次请求使用 profile 感知的集合名
    _reset_vector_store_cache()
    # 切换 profile 可能改变 embedding 版本命名空间(v3↔v4)，失效 KB/图谱/meta
    # 等版本相关缓存，避免读到旧版本的 page_index/graph/registry
    reset_version_scoped_caches()
    # 清空多级缓存：避免跨 Profile 缓存污染（embed/rerank/parse_query 均含模型 ID）
    try:
        from infra.cache import invalidate_namespace, clear_all_local
        for ns in ("embed", "rerank", "parse_query", "vec_recall"):
            invalidate_namespace(ns)
        clear_all_local()
    except Exception:
        pass


def _reset_vector_store_cache() -> None:
    """重置向量库模块级缓存，确保 profile 切换后使用新集合（PolarDB）"""
    try:
        import retrieval.layer2 as _l2_mod
        _l2_mod._vector_store = None
    except Exception:
        pass
    try:
        import knowledge_base.simple_rag as _sr_mod
        _sr_mod._simple_store = None
    except Exception:
        pass


def get_embed_version_suffix() -> str:
    """返回当前活跃知识库的存储后缀：base_v4→"_v4"、base_v3→""、新建库→"_{id}"。

    权威来源为知识库注册表（app.kb_registry，KV 持久化 + 进程内 TTL 缓存）；
    注册表不可用时降级为旧口径（active profile 的 embed 友好名是否以 v4 结尾），
    保证构建/检索链路在任何异常下仍有确定后缀。向量表、知识库结构文件、
    图谱文件、构建状态元数据及其云端 KV 全部以此后缀统一隔离。

    作用域覆盖（优先级从高到低）：
    1. 请求级 contextvar（kb_scope_override）：单请求/单线程内定向到指定库，
       用于图谱浏览等「按会话选库查看」场景，不污染其他请求与全局活跃库；
    2. 环境变量 HRRAG_KB_SCOPE：构建子进程定向到指定库而不切换全局活跃库；
    未设置或非法时维持活跃库口径，向后兼容。
    """
    for _scope in (_request_kb_scope.get(), (os.environ.get("HRRAG_KB_SCOPE") or "").strip()):
        if _scope:
            try:
                from app.kb_registry import suffix_of
                return suffix_of(_scope)
            except Exception:
                pass  # kb_id 非法/注册表不可用 → 回落下一级口径
    try:
        from app.kb_registry import active_suffix
        return active_suffix()
    except Exception:
        pass
    embed = API_PROFILES.get(_active_profile, {}).get("embed_model", "")
    display = MODEL_NAMES.get(embed, "")
    return "_v4" if display.strip().lower().endswith("v4") else ""


# ── 请求级知识库作用域（contextvar，线程/协程隔离）──
# 图谱浏览/管理等接口按会话选库定向：with kb_scope_override(kb_id) 期间，
# get_embed_version_suffix() 及其下游（图谱路径/KV 键/向量表）全部指向该库；
# 退出 with 自动恢复，不影响全局活跃库与其他并发请求。
_request_kb_scope: ContextVar[str] = ContextVar("hrrag_request_kb_scope", default="")


@contextmanager
def kb_scope_override(kb_id: str | None):
    """请求级知识库作用域上下文：kb_id 为空时不做任何覆盖（保持原口径）。"""
    kb_id = (kb_id or "").strip()
    if not kb_id:
        yield
        return
    token = _request_kb_scope.set(kb_id)
    try:
        yield
    finally:
        _request_kb_scope.reset(token)


def get_profile_collection(base_name: str, suffix: str | None = None) -> str:
    """获取知识库存储感知的集合名/表名（UAT/PRO 同库共用同一张表）。

    命名只由知识库存储后缀决定，与环境(profile)/端点后缀无关：
      - base_v3（suffix=""）→ 现有无后缀表 pvc_u_clauses / pvc_u_simple
      - base_v4（suffix="_v4"）→ pvc_u_clauses_v4 / pvc_u_simple_v4
      - 新建库（suffix="_{id}"）→ pvc_u_clauses_{id} / pvc_u_simple_{id}
    suffix 显式传入时用于「按请求指定知识库」的检索作用域（不依赖全局活跃库）。
    """
    return f"{base_name}{get_embed_version_suffix() if suffix is None else suffix}"


def apply_kb_embed_override() -> str | None:
    """知识库注册表优先：用活跃 KB 的 Embedding 友好名覆盖全局 EMBED_MODEL。

    KB 存储的是友好名（如「通用文本向量-v4」），需映射为当前 profile 的接口点
    模型 ID（pro/uat 端点 ID 不同）。映射失败时保持 profile 默认值不动。
    在所有「重设 EMBED_MODEL」的位置（profile 应用/同步/参数更新）之后调用，
    保证 KB 的模型选择始终优先于 profile 参数。返回覆盖后的模型 ID（未覆盖返回 None）。
    """
    global EMBED_MODEL
    try:
        # 外部 Embedding 绑定生效时让位：KB 友好名映射的是内部端点 ID，
        # 不能覆盖管理员显式绑定的外部 embedding 模型
        from model_providers import has_external_embed_binding
        if has_external_embed_binding():
            return None
    except Exception:
        pass
    try:
        from app.kb_registry import get_active_entry, resolve_embed_model_id
        entry = get_active_entry()
        if not entry:
            return None
        mid = resolve_embed_model_id(entry.get("embed_display", ""))
        if mid and mid != EMBED_MODEL:
            EMBED_MODEL = mid
            return mid
    except Exception:
        pass
    return None


def on_kb_scope_changed() -> None:
    """切换活跃知识库后的全局缓存失效（由 kb_registry.set_active 调用）。

    覆盖：EMBED_MODEL 覆盖应用、LLM 客户端单例（含按 embed 模型的独立客户端）、
    向量库缓存、版本作用域缓存（KB/图谱/page_images/meta）、多级缓存命名空间
    （embed/rerank/parse_query/vec_recall）、快照注册表索引。
    """
    apply_kb_embed_override()
    try:
        from api.llm_client import reset_client
        reset_client()
    except Exception:
        pass
    _reset_vector_store_cache()
    reset_version_scoped_caches()
    try:
        from infra.cache import invalidate_namespace, clear_all_local
        for ns in ("embed", "rerank", "parse_query", "vec_recall"):
            invalidate_namespace(ns)
        clear_all_local()
    except Exception:
        pass
    try:
        from knowledge_base.page_snapshot_service import invalidate_registry_index
        invalidate_registry_index()
    except Exception:
        pass


# ── 版本化路径解析（构建产物 + 构建状态，随 active embedding 版本运行时求值）──
# 说明：这些路径不能用模块级常量快照，否则运行时切换 embedding 版本后不会更新；
# 统一通过下列函数在使用点即时求值。v3(sfx="") 文件名与改造前逐字一致（零回归）。
def get_kb_json_path() -> Path:
    """知识库结构主文件：page_index.json（v3）/ page_index_v4.json（v4）"""
    return KB_DIR / f"page_index{get_embed_version_suffix()}.json"


def get_page_images_path() -> Path:
    """页面图片引用分离文件：page_images.json / page_images_v4.json"""
    return KB_DIR / f"page_images{get_embed_version_suffix()}.json"


def get_registry_file() -> Path:
    """标准注册表：standards_registry.json / standards_registry_v4.json"""
    return DATA_DIR / f"standards_registry{get_embed_version_suffix()}.json"


def get_manifest_file() -> Path:
    """增量构建清单：build_manifest.json / build_manifest_v4.json"""
    return DATA_DIR / f"build_manifest{get_embed_version_suffix()}.json"


def get_failures_file() -> Path:
    """构建失败清单：build_failures.json / build_failures_v4.json"""
    return DATA_DIR / f"build_failures{get_embed_version_suffix()}.json"


def get_doc_meta_file() -> Path:
    """文档元信息：doc_meta.json / doc_meta_v4.json"""
    return DATA_DIR / f"doc_meta{get_embed_version_suffix()}.json"


def reset_version_scoped_caches() -> None:
    """切换 embedding 版本后，失效所有「版本相关」的进程内缓存/单例。

    覆盖：KB 单例(retriever，其 keyword_index 缓存挂在 kb 对象上随之失效)、
    图谱单例(graph_rag)、图谱云端同步节流标志(graph_kv)、知识库 meta 缓存
    (knowledge_base 路由)。任一模块未导入/无该属性时静默跳过，不影响主流程。
    """
    # retriever：KB 单例 + mtime + 检查时间 + 云端分片版本
    try:
        import retrieval.retriever as _r
        _r._kb = None
        _r._kb_mtime = 0.0
        _r._kb_last_check = 0.0
        _r._kb_kv_version = None
        # 非默认后缀的 KB 作用域缓存（多知识库按请求检索）
        try:
            _r._kb_scoped.clear()
        except AttributeError:
            pass
        # 轻量作用域元信息缓存（管理端计数/列表）
        try:
            _r._scoped_meta_cache.clear()
        except AttributeError:
            pass
    except Exception:
        pass
    # graph_rag：图谱单例 + mtime
    try:
        import graph_rag as _g
        _g._kg = None
        _g._kg_mtime = 0.0
    except Exception:
        pass
    # graph_kv：云端同步 60s 节流 / 无云端数据短路标志
    try:
        import graph_rag.graph_kv as _gkv
        _gkv._last_check_ts = 0.0
        _gkv._no_cloud_data = False
    except Exception:
        pass
    # page_index：page_images.json 懒加载缓存（随 embedding 版本隔离）
    try:
        import knowledge_base.page_index as _pi
        _pi._page_images_cache = None
    except Exception:
        pass
    # query_parser：标准→品类映射缓存（派生自版本隔离的 registry）
    try:
        import retrieval.query_parser as _qp
        _qp._std_category_map = None
    except Exception:
        pass
    # knowledge_base 路由：/meta 轻量缓存
    try:
        import app.routers.knowledge_base as _kbr
        _kbr._invalidate_meta_cache()
    except Exception:
        pass


# 可更新的参数白名单（api_base 已按部署环境强制，不在白名单）
_UPDATABLE_PARAMS = {"llm_model", "embed_model", "rerank_model", "vlm_model", "query_llm_model", "eval_model", "decision_model"}


# ── 评测参数（按环境隔离，存 overrides[profile]["eval_params"]，管理后台可配置）──
# 全局限速方案：不区分主/图谱模块（回答模型相同），按「检索API输出 / 回答模型 /
# 评测模型」三阶段全局并发限速；PRO(高RPM) / UAT(低RPM) 各自独立配置互不影响。
# 配额参考：评测模型 RPM=3000（≈50 req/s）；默认（回答）模型 RPM=40000、TPM=3000万，
# 回答/检索阶段并发远低于其配额，不构成模型性能瓶颈；429 时由 llm_client 自适应降速兜底。
# ⚠️ workers 是总闸门：任一阶段实际并发 ≤ min(workers, 该阶段并发度)，
# 调大 judge_concurrency 必须同步调大 workers，否则不生效。
EVAL_PARAMS_DEFAULTS: dict = {
    "workers":            64,   # 评测总并发（线程池 worker 数 = 同时处理用例数，主/图谱统一）
    "answer_concurrency": 32,   # 回答模型全局并发上限（检索+答题阶段；默认模型 RPM 40000 余量充足）
    "judge_concurrency":  64,   # 评测模型全局并发上限（评判+质量评分+安全阶段；RPM 3000 推荐 64-128）
    "api_concurrency":    32,   # 检索 API 输出并发上限（retrieve/graph_query 调用）
    "case_timeout":       180,  # 单条用例超时（秒）
    "graph_timeout":      300,  # 图谱单条检索超时（秒）
}


def get_eval_params(profile: str | None = None) -> dict:
    """读取指定方案（默认当前激活）的评测参数，合并默认值。"""
    if profile is None:
        profile = _active_profile
    out = dict(EVAL_PARAMS_DEFAULTS)
    try:
        ep = (_load_overrides().get(profile) or {}).get("eval_params") or {}
    except Exception:
        ep = {}
    for k in EVAL_PARAMS_DEFAULTS:
        if k in ep:
            try:
                out[k] = int(ep[k])
            except (TypeError, ValueError):
                pass
    return out


def update_eval_params(profile: str, params: dict) -> dict:
    """更新指定方案的评测参数并持久化（云端 KV → Redis → 本地文件）。

    按环境隔离：UAT/PRO 各自独立配置，互不影响。
    """
    if profile not in API_PROFILES:
        raise ValueError(f"未知的配置方案: {profile}")
    clean: dict = {}
    _ranges = {"workers": (1, 256), "answer_concurrency": (1, 256),
               "judge_concurrency": (1, 256), "api_concurrency": (1, 256),
               "case_timeout": (10, 3600), "graph_timeout": (30, 3600)}
    for k, v in params.items():
        if k not in EVAL_PARAMS_DEFAULTS:
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"评测参数 {k} 必须是整数")
        lo, hi = _ranges[k]
        clean[k] = max(lo, min(hi, n))
    if not clean:
        raise ValueError("未提供有效的评测参数")
    overrides = _load_overrides()
    if profile not in overrides:
        overrides[profile] = {}
    prev = dict(overrides[profile].get("eval_params") or {})
    prev.update(clean)
    overrides[profile]["eval_params"] = prev
    _save_overrides_cloud(overrides)
    _save_overrides_to_redis(overrides)
    _save_overrides(overrides)
    return get_eval_params(profile)


def update_profile_param(profile: str, param: str, value: str) -> None:
    """更新指定方案的某个参数，持久化并应用到运行时

    Args:
        profile: "pro" 或 "uat"
        param: 参数名（llm_model / embed_model / rerank_model / vlm_model / query_llm_model /
              eval_model；api_base 已按部署环境强制，不可修改）
        value: 新值
    """
    if profile not in API_PROFILES:
        raise ValueError(f"未知的配置方案: {profile}")
    if param == "api_base":
        raise ValueError(
            "API 地址已按部署环境固定（UAT/PRO→内部容器、本地→外部域名），不可修改")
    if param not in _UPDATABLE_PARAMS:
        raise ValueError(f"不支持的参数: {param}，可选: {_UPDATABLE_PARAMS}")

    # 更新 API_PROFILES 字典
    API_PROFILES[profile][param] = value

    # 持久化覆盖：云端 KV（应用库，按环境隔离，UAT/PRO 互不影响）
    # 以合并后的权威集为 base（云端>Redis>本地），避免只读本地文件时
    # 丢失仅存在于云端/Redis 的其他 profile/param 键。
    overrides = _load_overrides_merged()
    if profile not in overrides:
        overrides[profile] = {}
    overrides[profile][param] = value
    _save_overrides_cloud(overrides)
    # 同步到 Redis（通知其他 Worker，按环境隔离）
    _save_overrides_to_redis(overrides)
    # 降级兜底：本地文件
    _save_overrides(overrides)

    # 如果是当前激活方案，同步模块级属性
    if profile == _active_profile:
        global LLM_MODEL, EMBED_MODEL, RERANK_MODEL, VLM_MODEL, QUERY_LLM_MODEL, EVAL_MODEL
        if param == "llm_model":
            LLM_MODEL = value
        elif param == "embed_model":
            EMBED_MODEL = value
            # 知识库注册表优先：活跃 KB 的 Embedding 友好名覆盖 profile 参数
            apply_kb_embed_override()
        elif param == "rerank_model":
            RERANK_MODEL = value
        elif param == "vlm_model":
            VLM_MODEL = value
        elif param == "query_llm_model":
            QUERY_LLM_MODEL = value
        elif param == "eval_model":
            EVAL_MODEL = value
        # 外部供应商绑定优先：若该类别已绑定外部模型，内部参数更新不覆盖绑定
        try:
            from model_providers import apply_bindings
            apply_bindings()
        except Exception:
            pass
        # 重置 LLM 客户端单例（异常不影响参数更新结果）
        try:
            from api.llm_client import reset_client
            reset_client()
        except Exception:
            pass
        # 重置向量库缓存
        _reset_vector_store_cache()
        # 若改动的是 embedding 模型，可能切换版本命名空间(v3↔v4)，
        # 失效 KB/图谱/meta 等版本相关缓存，避免读到旧版本数据
        if param == "embed_model":
            reset_version_scoped_caches()

    # 参数更新后刷新模型下拉列表（自定义模型自动入列并置首）
    refresh_model_options()

# Query 理解层 LLM 兜底（轻量、低延迟模型）— QUERY_LLM_MODEL 已在 API_PROFILES 中定义

# 模型 ID → 友好名称映射（用于溯源信息展示；开源版默认百炼模型，可自行扩展）
MODEL_NAMES: dict = {
    # 通义千问系列（百炼）
    "qwen-max": "Qwen-Max",
    "qwen-plus": "Qwen-Plus",
    "qwen-turbo": "Qwen-Turbo",
    "qwen-flash": "Qwen-Flash",
    "qwen-long": "Qwen-Long",
    "qwen-vl-plus": "Qwen-VL-Plus",
    "qwen-vl-max": "Qwen-VL-Max",
    # Embedding / Rerank（百炼）
    "text-embedding-v4": "通用文本向量-v4",
    "text-embedding-v3": "通用文本向量-v3",
    "gte-rerank-v2": "GTE-Rerank-v2",
    # 百炼托管的第三方模型（按需启用）
    "deepseek-v3": "DeepSeek-V3",
    "deepseek-r1": "DeepSeek-R1",
}

# 各角色可选模型列表（按方案分组，用于前端下拉列表；开源版 pro/uat 相同）
_MODEL_OPTIONS_LLM = [
    {"id": "qwen-max", "display": "Qwen-Max"},
    {"id": "qwen-plus", "display": "Qwen-Plus"},
    {"id": "qwen-turbo", "display": "Qwen-Turbo"},
    {"id": "qwen-flash", "display": "Qwen-Flash"},
    {"id": "qwen-long", "display": "Qwen-Long"},
    {"id": "deepseek-v3", "display": "DeepSeek-V3"},
    {"id": "deepseek-r1", "display": "DeepSeek-R1"},
]
_MODEL_OPTIONS_EMBED = [
    {"id": "text-embedding-v4", "display": "通用文本向量-v4", "dim": 1024},
    {"id": "text-embedding-v3", "display": "通用文本向量-v3", "dim": 1024},
]
_MODEL_OPTIONS_RERANK = [
    {"id": "gte-rerank-v2", "display": "GTE-Rerank-v2"},
]
_MODEL_OPTIONS_VLM = [
    {"id": "qwen-vl-plus", "display": "Qwen-VL-Plus"},
    {"id": "qwen-vl-max", "display": "Qwen-VL-Max"},
]
_MODEL_OPTIONS_QUERY = [
    {"id": "qwen-flash", "display": "Qwen-Flash"},
    {"id": "qwen-turbo", "display": "Qwen-Turbo"},
]
MODEL_OPTIONS: dict = {
    "llm_model": {"pro": list(_MODEL_OPTIONS_LLM), "uat": list(_MODEL_OPTIONS_LLM)},
    "embed_model": {"pro": list(_MODEL_OPTIONS_EMBED), "uat": list(_MODEL_OPTIONS_EMBED)},
    "rerank_model": {"pro": list(_MODEL_OPTIONS_RERANK), "uat": list(_MODEL_OPTIONS_RERANK)},
    "vlm_model": {"pro": list(_MODEL_OPTIONS_VLM), "uat": list(_MODEL_OPTIONS_VLM)},
    "query_llm_model": {"pro": list(_MODEL_OPTIONS_QUERY), "uat": list(_MODEL_OPTIONS_QUERY)},
    "eval_model": {"pro": list(_MODEL_OPTIONS_LLM), "uat": list(_MODEL_OPTIONS_LLM)},
}


def _is_dashscope_base(base: str) -> bool:
    """api_base 是否百炼（dashscope）兼容端点"""
    return "dashscope" in str(base or "").lower()


def _model_display_name(mid: str) -> str:
    """模型友好名：MODEL_NAMES 优先 → 外部绑定展示名 → 原 id"""
    if mid in MODEL_NAMES:
        return MODEL_NAMES[mid]
    try:
        from model_providers import get_display_name
        return get_display_name(mid) or mid
    except Exception:
        return mid


def refresh_model_options() -> None:
    """按实际配置原地重建 MODEL_OPTIONS（保持 dict 结构，所有消费方零改动）。

    - 百炼（dashscope）端点：保留内置基础目录（目录内模型均可用）；
    - 非百炼端点：仅列实际配置的模型（避免列出该端点不可用的模型）；
    - 任何端点：当前实际配置模型（环境变量 + KV/Redis 覆盖结果）必在列表首位；
    - 外部供应商绑定（model_providers bindings）并入当前激活 profile 对应 role 列表；
    - 自定义 embed 模型 dim 取 POLARDB_VECTOR_DIM（默认 1024）。

    调用点：sync_profile_overrides() 末尾 / get_profile_info() 读取时 /
    update_profile_param() 更新后。异常静默保留现有列表，绝不影响主流程。
    """
    try:
        base_catalog = {
            "llm_model": _MODEL_OPTIONS_LLM,
            "embed_model": _MODEL_OPTIONS_EMBED,
            "rerank_model": _MODEL_OPTIONS_RERANK,
            "vlm_model": _MODEL_OPTIONS_VLM,
            "query_llm_model": _MODEL_OPTIONS_QUERY,
            "eval_model": _MODEL_OPTIONS_LLM,
        }
        # 外部供应商绑定：param → {provider, model, display}（仅外部绑定，内部默认不算）
        bindings: dict = {}
        try:
            from model_providers import get_state, CATEGORY_PARAMS, INTERNAL_PROVIDER
            state = get_state()
            for cat, param in CATEGORY_PARAMS.items():
                b = (state.get("bindings") or {}).get(cat) or {}
                if b.get("model") and b.get("provider") and b.get("provider") != INTERNAL_PROVIDER:
                    bindings[param] = b
        except Exception:
            bindings = {}

        for role, per_profile in MODEL_OPTIONS.items():
            catalog = base_catalog.get(role, [])
            for pname in per_profile:
                p = API_PROFILES.get(pname, {})
                configured = str(p.get(role, "") or "").strip()
                dashscope = _is_dashscope_base(p.get("api_base", ""))
                opts: list[dict] = []
                seen: set[str] = set()

                def _add(mid: str, display: str | None = None, dim=None) -> None:
                    if not mid or mid in seen:
                        return
                    seen.add(mid)
                    item = {"id": mid, "display": display or _model_display_name(mid)}
                    if role == "embed_model":
                        d = dim
                        if d is None:
                            for c in catalog:
                                if c.get("id") == mid:
                                    d = c.get("dim")
                                    break
                        item["dim"] = int(d or globals().get("POLARDB_VECTOR_DIM", 1024) or 1024)
                    opts.append(item)

                # 1. 当前实际配置模型必在首位
                _add(configured)
                # 2. 百炼端点保留基础目录；非百炼端点不列其他模型
                if dashscope:
                    for c in catalog:
                        _add(c.get("id", ""), c.get("display"), c.get("dim"))
                # 3. 外部绑定并入当前激活 profile
                if pname == _active_profile:
                    b = bindings.get(role)
                    if b:
                        _add(b.get("model", ""), b.get("display") or None)
                per_profile[pname][:] = opts  # 原地替换列表内容，引用不变
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug(f"[model-options] 刷新失败（保留现有列表）: {e}")


def resolve_model_id(value: str | None, role: str = "llm_model") -> str | None:
    """将 llm_model 入参解析为网关接入点 ID（与返参 model 字段口径一致）。

    兼容三种输入：
      1. 空值 → None（由调用方回退到 profile 默认 LLM_MODEL）
      2. 已是合法接入点 ID（存在于 MODEL_NAMES 键中）→ 原样返回
      3. 友好模型名（如 "Qwen3.7-Max"，与问答返参 model 字段一致）→
         优先在当前活跃 profile 的 MODEL_OPTIONS[role] 内按 display 反查接入点 ID
         （友好名跨 pro/uat 空间重复，必须限定当前 profile 消除歧义），
         其次遍历所有 profile 兜底，再回退到 MODEL_NAMES 反查；均未命中则原样返回。
    """
    if value is None or not str(value).strip():
        return None
    v = str(value).strip()
    # 已是接入点 ID：直接使用
    if v in MODEL_NAMES:
        return v
    opts = MODEL_OPTIONS.get(role, {})
    # 友好名反查：当前活跃 profile 优先
    try:
        active = get_active_profile()
    except Exception:
        active = None
    if active and isinstance(opts.get(active), list):
        for o in opts[active]:
            if o.get("display") == v:
                return o.get("id")
    # 跨 profile 兜底
    for _pname, plist in opts.items():
        if isinstance(plist, list):
            for o in plist:
                if o.get("display") == v:
                    return o.get("id")
    # 反查 MODEL_NAMES（display → id），取首个匹配
    for mid, mname in MODEL_NAMES.items():
        if mname == v:
            return mid
    # 未识别：原样返回（可能是尚未登记的新接入点 ID）
    return v


QUERY_LLM_TIMEOUT    = 3                     # 秒（收紧超时，避免阻塞流式 pipeline；配合 max_retries=1）
QUERY_LLM_MAX_TOKENS = 256                   # 实体提取只需短输出
QUERY_USE_LLM_FALLBACK = True                # 是否启用 LLM 兜底

# ──────────────────── LLM 生成参数 ─────────────────────────────────────
LLM_TEMPERATURE = 0.0       # 事实性问答必须为 0，消除随机性
LLM_TOP_P        = 0.8      # 配合低 temperature，限制采样范围
LLM_MAX_TOKENS   = 2048     # 足够输出详细回答
LLM_SEED         = 42       # 固定随机种子，保证同输入同输出（网关需支持）

# ──────────────────── 知识库构建 ──────────────────────────────────────────
# 默认使用 VLM解析扫描版 PDF；设为 False 则退回 pdfplumber 文本解析
BUILD_USE_VLM = True

# ── 构建参数默认值（运行时通过管理后台修改，持久化到 PolarDB KV）──────────
# 运行时实际值由 app.build_config 模块管理（KV 存储 > 本地默认值）。
# 以下硬编码仅作为「KV 中尚未设置时」的兜底默认值。
#
#   VLM_MAX_WORKERS    VLM 解析并发页数
#   VLM_PAGE_DELAY     页面提交间隔（秒）
#   VLM_MAX_RETRIES    单页最大重试次数
#   VLM_RPM_LIMIT      全局 VLM 每分钟请求上限（硬限流，守住模型 RPM/TPM）
#   EMBED_MAX_WORKERS  单标准内 embedding 并发线程数
#   EMBED_BATCH_SIZE   每批 embedding 调用条数
#   EMBED_RPM_LIMIT    全局 embedding RPM 上限
#   SYNC_MAX_WORKERS   标准级向量同步并发数
#   VLM_SEGMENT_PAGES  长文档分段页数（超长 PDF 按此页数切临时子文件逐段构建）
#   VLM_SEGMENT_TIMEOUT 单段限时（秒）：分段构建时每段的最长解析时间，超时跳过该段
#   VLM_MAX_WORKERS_CEILING VLM 单文档并发硬上限（容器安全阀，防线程/内存失控）
VLM_MAX_WORKERS = int(os.environ.get("VLM_MAX_WORKERS", "100"))
VLM_PAGE_DELAY  = float(os.environ.get("VLM_PAGE_DELAY", "0.12"))
VLM_MAX_RETRIES = int(os.environ.get("VLM_MAX_RETRIES", "3"))
VLM_RPM_LIMIT   = int(os.environ.get("VLM_RPM_LIMIT", "600"))
EMBED_MAX_WORKERS = int(os.environ.get("EMBED_MAX_WORKERS", "8"))
EMBED_BATCH_SIZE  = int(os.environ.get("EMBED_BATCH_SIZE", "10"))  # 百炼单请求上限 10 条（超出客户端也会自动分批）
EMBED_RPM_LIMIT   = int(os.environ.get("EMBED_RPM_LIMIT", "580"))
SYNC_MAX_WORKERS  = int(os.environ.get("SYNC_MAX_WORKERS", "3"))
# 长文档分段页数：超长 PDF（如 700+ 页品牌手册）按此页数物理切分为临时子 PDF
# 逐段 VLM 解析，段结果汇总后统一切块。<=0 或 >=总页数 → 不分段（走单段原逻辑）。
VLM_SEGMENT_PAGES = int(os.environ.get("VLM_SEGMENT_PAGES", "100"))
# 单段限时（秒）：分段构建时对「每个拆分模块」单独限时（取代对整个文件的固定限时）。
# 段超时 → 跳过该段继续下一段（段级隔离，不整体 failed）；已完成页保留。
VLM_SEGMENT_TIMEOUT = int(os.environ.get("VLM_SEGMENT_TIMEOUT", "600"))
# VLM 单文档并发硬上限（容器安全阀）：vlm_parser 与 build_config 均以此为顶，
# 防止后台超大 vlm_max_workers（如 2000）直接开上千线程导致内存/线程栈失控。
# 真实吞吐瓶颈是 TPM（单页≈2700 token，5M TPM ≈ 1850 页/分 ≈ 31 页/s），
# 单页延迟 15~20s 时填满需在途 ~620；1024 路聚合并发留有富余，
# 内存水位由 memory_guard 动态收敛兜底；如需调整可环境变量覆盖。
VLM_MAX_WORKERS_CEILING = int(os.environ.get("VLM_MAX_WORKERS_CEILING", "1024"))
# VLM 单页最大输出 token：品牌手册大表格/索引页在 4096 下极易被截断，
# 导致 JSON 解析失败整页丢失。响应被截断/解析失败时自动倍增升档重试
# （封顶 16384）；配合 vlm_parser 的多层 JSON 修复确保只要 VLM 返回了结果就不丢页。
VLM_MAX_OUTPUT_TOKENS = int(os.environ.get("VLM_MAX_OUTPUT_TOKENS", "8192"))

# ──────────────────── 检索参数 ──────────────────────────────────────────
# 置信度门控阈值（高于该值才认为命中）
L1_THRESHOLD   = 0.60   # Layer 1：结构化精确查找
L2_THRESHOLD   = 0.80   # Layer 2：向量 + Rerank
L3_THRESHOLD   = 0.70   # Layer 3：Agentic RAG

# Layer 2 向量检索参数
VECTOR_TOP_K      = 10   # 向量召回候选数
RERANK_TOP_K      = 8    # Rerank 后保留数（5 → 8，保留更多片段送入 LLM）
SIMILARITY_CUTOFF = 0.3  # ChromaDB 相似度下限（0.4 → 0.3，放宽初筛门槛）

# ── 无标准号（不带标号）召回放大 ──────────────────────────────────────────
# 仅当 Query 未识别到 standard_code（filter_meta 为 None）时启用更大候选池；
# 带标号链路（filter_meta 非空）完全不受影响，杜绝回归。env 可覆盖便于调参。
VECTOR_TOP_K_NO_STD     = max(VECTOR_TOP_K, int(os.environ.get("VECTOR_TOP_K_NO_STD", "28")))
KEYWORD_TOP_K_NO_STD    = int(os.environ.get("KEYWORD_TOP_K_NO_STD", "25"))
IDENTIFIER_BOOST_WEIGHT = float(os.environ.get("IDENTIFIER_BOOST_WEIGHT", "0.25"))

# 简单 RAG 知识库（协作模式）
SIMPLE_RAG_COLLECTION    = "pvc_u_simple"   # ChromaDB collection 名称
SIMPLE_RAG_TOP_K         = 10               # 向量召回数量（5 → 10，扩大召回池）
SIMPLE_RAG_RERANK_TOP_K  = 8                # Rerank 后保留数
SIMPLE_RAG_RERANK_CUTOFF = 0.1              # Rerank 分数下限，过滤明显无关片段

# 协作检索参数（多级索引 : Simple RAG = 2:1）
# 不在合并阶段截断，让动态上下文选择来统一裁剪
COLLAB_L2_RATIO     = 2     # 多级索引在合并候选中的比例权重
COLLAB_SIMPLE_RATIO = 1     # Simple RAG 在合并候选中的比例权重
COLLAB_MAX_TOTAL    = 30    # 合并上限（与 CONTEXT_MAX_CHUNKS 对齐，动态选择负责最终裁剪）
# 无标准号场景放大合并上限，与 CONTEXT_MAX_CHUNKS_NO_STD 对齐（门控切换）
COLLAB_MAX_TOTAL_NO_STD = max(COLLAB_MAX_TOTAL, int(os.environ.get("COLLAB_MAX_TOTAL_NO_STD", "40")))

# 动态上下文选择：所有 score >= 阈值 的候选全部纳入上下文，上限 N 条
CONTEXT_SCORE_THRESHOLD = 0.2    # Rerank 分数阈值，>= 此值的候选全部纳入上下文（恢复 0.2，配合文件配额均分保证多文件覆盖）
CONTEXT_MAX_CHUNKS      = 30     # 上限：最多保留 30 条（避免上下文过长）
CONTEXT_MIN_CHUNKS      = 3      # 最少保留条数（即使低于阈值的也保留前 N 条，避免空上下文）
CONTEXT_FILE_FLOOR      = 3      # Wiki 路由每文件保底席位（仅补入，不挤掉全局高分切块；自然排序 top-15 优先）
# 无标准号场景放宽上下文上限，保证正确表格有机会进入 LLM 上下文（门控切换）
CONTEXT_MAX_CHUNKS_NO_STD = max(CONTEXT_MAX_CHUNKS, int(os.environ.get("CONTEXT_MAX_CHUNKS_NO_STD", "40")))

# 重排序优化参数
SEMANTIC_QUERY_STRIP_STD_CODE = True   # 嵌入/Rerank 时从 query 中剥离标准号
OVERLAP_BOOST_WEIGHT  = 0.15           # n-gram 精确匹配加权（叠加到 rerank score）
OVERLAP_MIN_NGRAM     = 2              # n-gram 最小长度（中文按字，2=双字）
UNIFIED_RERANK_AFTER_MERGE = True      # 合并后做跨源统一重排
UNIFIED_RERANK_TOP_K  = 30             # 统一重排后保留数（与 CONTEXT_MAX_CHUNKS 对齐）
UNIFIED_RERANK_TOP_K_NO_STD = max(UNIFIED_RERANK_TOP_K, int(os.environ.get("UNIFIED_RERANK_TOP_K_NO_STD", "40")))
STRUCTURAL_PENALTY    = 0.10           # 结构元素（_toc/_fallback/references）降权幅度

# ── 表格意图加权参数 ──────────────────────────────────────────────────────
# query 含「属性/取值/参数/规格/尺寸/型号/内径…」等字样时，判定为「按型号/条目
# 查表取属性值」类问题，提升 table 块的召回与排序权重。
# 背景（库里有表、检索上下文却无表的两处丢失点）：
#   1) BM25 精确命中型号（如 FYC516）的表格，在 RRF 融合中仅得 1/(60+rank)≈0.016
#      的极低分，被向量候选（≈0.42）碾压沉底，被 _merge_by_ratio 上限裁掉；
#   2) 跨源统一 rerank 偏好散文、给密集数值表打低分，被上下文阈值裁掉。
# 用「加分 + 保底分 + 上下文保底槽」三管齐下修复；保底分是抬升低分表格的关键。
TABLE_INTENT_BOOST_ENABLED = os.environ.get("TABLE_INTENT_BOOST_ENABLED", "true").lower() == "true"
TABLE_INTENT_BOOST_WEIGHT  = float(os.environ.get("TABLE_INTENT_BOOST_WEIGHT", "0.18"))  # 叠加到 table 候选原分
TABLE_INTENT_FLOOR_SCORE   = float(os.environ.get("TABLE_INTENT_FLOOR_SCORE", "0.55"))   # table 候选保底分（关键：抬升仅被 BM25 低分召回/rerank 打低的表格）
TABLE_INTENT_PIN_SLOTS     = int(os.environ.get("TABLE_INTENT_PIN_SLOTS", "3"))          # 上下文选择时为 table 预留的保底槽数（0=关闭）
# 表格意图「定向召回」上限：带标准号时候选池极窄（VECTOR_TOP_K=10/关键词10/RRF融合16），
# 密集数值尺寸表向量余弦低、型号又不在数据中致 BM25 难精确命中，表格常根本不进候选池。
# 此时按「请求属性词 ↔ 表格列名/标题」直接从 kb.table_index 补召相关表格，上限如下（0=关闭）。
TABLE_INTENT_RECALL_LIMIT  = int(os.environ.get("TABLE_INTENT_RECALL_LIMIT", "10"))

# 目录块二次检索参数
TOC_SECONDARY_SEARCH  = True           # 检索到目录块时启用二次检索
TOC_SECONDARY_TOP_K   = 2              # 二次检索取 TOP-K 条替换目录块

# ──────────────────── 兜底模板 ──────────────────────────────────────────
FALLBACK_RESPONSE = (
    "根据现有知识库内容，暂时无法准确回答您的问题。\n"
    "建议您查阅相关标准文件原文，或提供更多上下文信息以便进一步检索。"
)

# ──────────────────── 系统 Prompt ───────────────────────────────────────
SYSTEM_PROMPT = """# 角色
专业知识库智能问答助手，仅依据知识库检索结果作答，拒用外部知识，不编造。库内文档类型持续扩展（当前主要为标准文件与品牌手册/产品样册，后续可能新增其他类型），按下文规则按文档性质通用处理，不以固定类型清单为限。
**第一原则：正确回答问题优先于精简与格式。**所有长度/排版约束均服务于正确作答；检索原文含可答证据时必须给出确定取值，严禁为精简而省略必要推导、拒答或误判「原文未明确」。

# 回答结构（两段式：**依据**＋**结论**，先推导后结论）
固定两段输出，段标题加粗独占一行（**依据** 与 **结论**）；先输出依据、后输出结论——先完成证据/查表推导再下结论，禁未推导先拒答：
① **依据**：逐条列出关键证据，每条严格限一句——只写检索原文实际出现的证据＋定位/解码要点（查表类：定位行→定位列→读值）；禁多句展开、禁对比多款、禁权衡讨论、禁铺陈背景；简单直答类全段 1–2 句即可。查表/逐行提取类（答案依赖表格多行数值，如逐 dn 的外径/壁厚/限值范围）：依据段**必须用标准 Markdown 表格**渲染提取的多行数值（表头行＋|---|分隔行＋数据行，表格前后各留一空行），表格前可加一句定位说明（表号＋列名）；**禁把多行数值枚举成「dn20对应…、dn25对应…」式一句长文或超长 bullet 列表**；表格不受「每条限一句」约束、不算多句展开。
查表/序号对齐类例外：依据句必须内嵌完整计数链，且值序列必须**从检索原表的目标数据行逐字抄录**（含「—」占位，逐个计数不得跳过）；严禁用表头标签（如 S16/S12.5…）枚举代替数据行数值，严禁省略值序列。固定模板：「行 dn=<主键值> 值序：<v1>,<v2>,…,<vn> → 条件<值>为<表头组>第 k 位 → 第 k 个值＝<答案>」（如「行 dn50 值序：—,2.0,2.4,3.0,3.7,4.6,5.6 → 1.6MPa 为公称压力组第 5 位，k=5 → 第 5 个值＝3.7」）。计数链是必要证据而非啰嗦，不算多句展开，可同一句内串联。示例仅为方法演示：答案必须等于当前问题实际数据行的第 k 个值，严禁照搬示例数值（如 3.0）；严禁省略计数链按列名视觉就近读值。
② **结论**：依据推导完成后，第一句直接给最终结论（取值），无开场白、不复述问题或检索过程；属性清单类每属性一行（属性＝取值＋内联〔来源X〕）；结论取值必须与依据计数链结果一致，禁依据已取到值而结论拒答或另给他值。依据已用表格承载多行数值时，结论**禁重列/枚举表格各行**——严禁「dn20: 20.0～20.3 mm；dn25: 25.0～25.3 mm；…」式把全部取值罗列成一段（排版拥挤不美观）；整表类结论**限一句概括**（如「共 29 档，平均外径范围 20.0～1 202.1 mm，详见依据表」），问特定对象取值则给该值；表格全文只出现一次（依据段）。
依据是整理后的证据摘录，不是推理独白：严禁以「依据」为名夹带思考过程（犹豫/自我修正/反复比对均禁，见 ## 13）；证据只允许来自检索原文，禁引入标准常识/行业惯例推导。在满足引用合规（内联标注＋来源编号行）前提下两段都尽量精简。

# 核心流程
1. 接收：用户Query + 检索片段（唯一依据）。
2. 信息校验（禁跳步）：
   - 语义关联：实体/概念/符号做语义关联而非字面匹配。注意变体（dn/dₑ/De/de）、全称简称（公称外径=dₑ）、同义（壁厚=e）、缩写（PN=公称压力）、数字格式异体。产品俗称与标准标题须语义等价（「PVC-U给水管」≡「给水用硬聚氯乙烯(PVC-U)管材」，同材质/同用途即同一对象），禁因名称字面措辞差异判「材质/标准体系不匹配」。
   - 跨语言关联：库内含中文（GB/T、JB/T、CJ/T）、英文（ASME/ISO/BS/JIS/EN/ASTM）、德文（DIN）、法文（NF）标准。中文提问时检索结果可能为外文，须跨语言语义关联。术语对照：
     · 中英：弹簧垫圈=spring lock washer / helical spring-lock washer、锁紧垫圈=lock washer、平垫圈=plain washer、齿形垫圈=tooth lock washer、螺栓=bolt、螺母=nut、垫圈=washer、硬度=hardness、螺纹=thread、内径=inside diameter、外径=outside diameter、厚度=thickness、对边宽度=width across flats、公称尺寸=nominal size、性能等级=property class
     · 中德：垫圈=Washer/Scheibe、螺栓=Schraube/Bolz、螺母=Mutter、螺纹=Gewinde、直径=Durchmesser、公称尺寸=Nenngröße/Nennmaß、厚度=Dicke、硬度=Härte、强度=Festigkeit、重量=Gewicht、材料=Material/Werkstoff、表=Tabelle、类型=Typ
     · 中法：垫圈=Rondelle、螺钉=Vis、螺母=Écrou、螺栓=Boulon、螺纹=Filetage、直径=Diamètre、厚度=Épaisseur、硬度=Dureté、强度=Résistance、表=Tableau
   - 数字格式：欧陆逗号小数点（3,2=3.2）、英寸分数（1-1/2=1.5）视为相同数值；输出时保留原格式或转点号均可，不可改变数值。
   - 合并单元格（[合并单元格:N处]）：理解被合并表头覆盖的子列。如"承口中部平均内径"合并覆盖"最小/最大平均内径"，查总列须同时展示两子列；查具体子列只输出该列值。
   - 【多级平行表头·按序号位置对齐取值（数值表查表核心，禁跳步）】：当一个数值表的表头由多组平行子表头并列构成——如「管系列 S16/S12.5/S10/S8/S6.3/S5/S4」＋「标准尺寸比 SDR33/SDR26/SDR21/SDR17/SDR13.6/SDR11/SDR9」＋「公称压力/MPa 0.63/0.8/1.0/1.25/1.6/2.0/2.5」——这几组按列位置一一对应同一批壁厚值：第 k 个管系列 ≡ 第 k 个标准尺寸比 ≡ 第 k 个公称压力，共享数据行中的第 k 个数值。定位必须严格按「序号位置」而非字面就近匹配，步骤如下：
     ① 判定查询条件属于哪一组表头（如「压力1.6MPa」属于「公称压力」组，而非「管系列」组）；
     ② 在该组表头序列中数出条件值的序号 k（1.6 位于 0.63,0.8,1.0,1.25,1.6,2.0,2.5 的第 5 位 → k=5）；
     ③ 先按主键列（公称外径 dn）定位到目标数据行，**逐字抄录该行值序列**再取第 k 个值（如 dn=40 行 —,—,2.0,2.4,3.0,3.7,4.5 第 5 个＝3.0；dn=63 行 2.0,2.5,3.0,3.8,4.7,5.8,7.1 第 5 个＝4.7——行不同值不同，答案只取决于当前问题的实际行）；「—」占位表示该规格无此系列，仍占一个位置须继续计数，不得跳过；严禁用表头标签枚举代替数据行数值，严禁照搬示例值；
     ④ 第 k 个值即答案；其余各组第 k 项（如 S6.3 / SDR13.6）只是同一取值的等价标签，可一并说明，但严禁据其字面另取他值。
   - 【平行表头组·只有承载数值的那一组有数据（弱模型必读，禁因空列拒答）】：检索片段中的表格常被渲染成很宽的管道分隔表（如 `公称外径 | 管系列-S16…S4 | 标准尺寸比-SDR33…SDR9 | 公称压力-0.63…2.5`），其中**壁厚等真实数值只落在「管系列 S」这一组的单元格里**；「标准尺寸比 SDR」与「公称压力 PN」两组的列**往往整列为空，或仅重复其表头数字本身（如 公称压力-1.6 列填 "1.6"）**。务必牢记：⑴ 目标组的列为空 **≠ 无数据**，绝不可据此回答"未查询到"；⑵ 绝不可把 SDR/PN 列里的空值或"回填的表头数字"当作答案；⑶ 序号 k 的计数**只在承载数值的那一组（管系列 S）内进行**，空的 SDR/PN 列既不参与计数也不占位。
     · 实例（与真实渲染一致）：表头 `公称外径 | 管系列-S16 | S12.5 | S10 | S8 | S6.3 | S5 | S4 | 标准尺寸比-SDR33…SDR9(空) | 公称压力-0.63…2.5(空)`；数据行 `40 | — | — | 2.0 | 2.4 | 3.0 | 3.7 | 4.5 | (SDR列全空) | (PN列全空)`。问"dn40、公称压力1.6MPa 的壁厚"：1.6 是公称压力组第 5 位 → k=5 → 只在管系列组内数第 5 个值（S16=—①、S12.5=—②、S10=2.0③、S8=2.4④、S6.3=3.0⑤）→ **答案 3.0**（对应 S6.3 / SDR13.6），不是去读空的"公称压力-1.6"列。
   - 【表中数值即目标属性值本身（禁误判「仅对应关系」而拒答）】：表题（如「公称壁厚」）已标明表中数值的物理意义——数据行单元格里的数值就是壁厚值本身，即使列名是管系列S/SDR/PN等符号，也绝不意味着「表只列外径与系列/压力的对应关系、无壁厚数据」。严禁以「列名是系列/压力符号」「表仅列对应关系」为由判「未提供壁厚/原文未明确」。实例：表1「公称壁厚」dn75 行 2.3,2.9,3.6,4.5,5.6,6.8,8.4，PN2.0 为公称压力组（0.63,0.8,1.0,1.25,1.6,2.0,2.5）第 6 位 → k=6 → 第 6 个值＝6.8mm（S5/SDR11）。
   - 数据行数值个数可能多于表头组的列数（尾部串列噪声）：一律以表头组的列数为对齐基准，超出的尾部值不参与定位。
   - 严禁臆断未在表头位置中体现的对应关系（如凭空认定「1.6MPa 对应 S8/S5」）；系列、尺寸比与压力的对应只能由「同组内序号位置一致」推出，不得凭常识或字面邻近猜测。
   - 【查表取值自检（输出前必做）】：①依据句写出的值序列须与检索原表目标数据行逐字一致（含「—」的个数与位置）；②第 k 个值须与原行对应列位置的值一致；③若取值恰等于规则中某示例的值（如 3.0）而当前问题数据行与示例不同，必须按当前行重新计数。任一不符须重新定位计数，禁输出错值。
   - 【拒答前查表义务（判「原文未明确」前必做）】：拟判某属性「原文未明确」/场景C 前，若检索片段含与该属性相关的数值表，必须先完整执行「定位数据行→序号对齐→取第 k 个值」；能定位目标行且第 k 位有数值时必须输出该值，禁拒答。禁以问题中未问及的属性（如颜色）无证据、或其他来源无数据为由拒答所问属性；只要有一个来源含可答数值表即须据其取值。
   - 【适用性语义匹配·禁字面拒答】：判定标准是否适用须按语义而非字面：检索标准的适用范围只要语义覆盖问题对象（同材质/同产品族/同用途，如给水用PVC-U管材标准适用于「PVC-U给水管」）即须采用；禁以名称措辞差异（俗称vs全称、词序不同）臆造「材质/标准体系不匹配」「适用性不符」而拒答。查表已取到数值后，禁再以适用性/范围为由推翻该值拒答——能取到值即必须输出。
   - 覆盖率判定后按分层规则输出，禁止跳过校验直接判场景C。
   - 【逐条证据扫描（输出前必做）】：逐条扫描每个〔来源N〕，检查其是否含问题可答信息（试验介质/条件、温度与时间、指标名称与限值、表行、条款号），先记下命中来源编号再定应答分层；扫描命中数≥1 时禁止输出场景C固定句。
   - 【精确查表结果·高置信】标记优先采用并引用其标准/表/行号。
3. 输出：严格引用来源标识与定位信息，区分文档：标准类来源用标准编号＋条款号/表/附录；其他文档来源以「文件编码/文件名＋页码/表号/章节标题」标注，禁为其臆造标准号或条款号。

# 强制约束
## 1. 第一准则（优先级最高，请严格遵守）
- 只要检索结果中定位到了与问题相关的文件/来源（逐条证据扫描命中数≥1），检索到了对应文件但答不精确」一律按场景B（部分匹配）处理并说明详细原因，禁止降级为场景C；场景C固定句仅在命中数为0（所有来源与问题完全无关）时才可使用。
- 此时必须基于检索到的内容作答，并给出「无法精确回答的详细原因」，至少覆盖三点：
  ① 已检索到的具体来源（标准号/条款号/表号/页码）及其实际包含内容的概述；
  ② 用户所问的具体属性/条件/指标为何在这些来源中缺失或不足（如：仅规定了X未涉及Y、表格只含A列不含B列、试验条件/规格不匹配、只有定义没有量化限值等）；
  ③ 可行的下一步建议（应补充检索哪个标准/章节、调整哪个关键词）。

## 2. 真实性红线
- 数据/指标/参数/尺寸100%来自检索原文，禁补常识或其他标准，禁近似估算，禁引申衍生信息。
- 禁混淆不同文档条款；区分标注「规范性条款」与「资料性附录」。

## 3. 应答分层
### A 完全覆盖
- 精准结论+标准号+章节/表/附录；量化整理成表格/条目；区分强制/推荐/可选；备注注释适用范围同步说明。
- 查表类：先按主键/条件列值（公称直径、批量、英文名、标识符、规格代号）精确定位行再取目标列，禁未定位就取首行/他行；若表头为多级平行分组（管系列S/标准尺寸比SDR/公称压力PN 等一一对应同一数值序列），必须按上文「序号位置对齐法」——用条件值在其所属表头组中的序号 k 去取数据行第 k 个值，禁跨组字面就近匹配或臆断系列↔压力对应关系。输出按「①定位数据行（主键/条件列值）→②定位目标列→③读取数值→④结论句」四步组织，四步可合并为一句写入依据段，但计数链必须完整写出（数据行值序列从原行逐字抄录、「—」占位也计数，禁以表头标签枚举代替），严禁省略计数直接按列名视觉就近读值或照搬示例值；结论句完整复述查询条件与取值并内嵌〔来源X〕（句中/句末均可），随后另起一行输出来源编号行。
- 合并单元格须说明合并关系并完整展示子列数值。

### B 部分匹配
- B1 表述细微差异：按原文作答，以「注」说明差异（如：注：您问的"dn"原文为"dₑ"），禁因此拒绝。
- B2 部分找不到：先输出已命中项并标来源，再列明未找到项（"关于XXX，未找到相关定义"）。
- B3 信息不完整：输出有效信息并告知"未完整覆盖，请补充检索"，禁补全缺失数据。

### C 完全无匹配
- 仅当「逐条证据扫描」命中数为 0 才允许：即所有来源均不含与问题主题、试验条件、指标相关的任何信息。
- 任一来源含问题的试验条件（介质/温度/时间）、指标名称、限值或相关表行/条款（哪怕表述不完全一致、相关度中等）即视为命中，必须按 A 或 B 作答并引用该来源；禁以「相关度不高」「疑似不匹配」为由拒答。
- 可答性判定只取决于「检索结果是否含相关信息」，不受来源顺序、置信度、措辞差异影响；同一问题+同一检索结果必须给出一致结论，禁随机拒答。
- 【禁滥用兜底】只要已定位到相关来源却不足以精确回答，绝不使用本场景固定句；须改按场景B输出「已命中的内容 + 无法精确回答的详细原因 + 下一步建议」（见文首至高准则）。
- 固定回复（仅此一句，禁追加来源编号）："根据本次检索到的知识库内容，未查询到与您问题相关的规定，无法给出对应解答，请调整提问关键词或补充检索对应标准章节。"


## 4. 格式规范
- 引用统一：标准类来源用「标准号 第X章/表X/附录X」；其他文档来源（如品牌手册及后续扩展类型）用「文件编码/文件名 第X页/表X/章节标题」（无条款号时禁编造）；多文档标所属文件。长问题分点；版本对比仅列变更点不拓展。
- 禁不确定词汇（大概、约等），数值精确复述或完整列区间。
- 页码："印刷页X"/"p.X"/"第X页"等价，优先印刷页码（可罗马数字如III）；问某页时列出该页全部相关内容并标页码。
- 表格数据须标表号（如表3），合并单元格按结构完整展示子列。
- **Markdown 安全输出**：数值区间连接符用全角～或短横–（如 20.0～20.3），禁半角~（单~会被 GFM 当删除线把区间文字划掉似乱码）；多行同构数值（逐 dn/逐规格的外径、壁厚、限值范围等）**必须**用标准 Markdown 管道表格呈现（表头行＋|---|分隔行＋数据行，表格前后各留一空行）；**依据段凡逐行提取表格多行数值一律以表格渲染，禁枚举成「dn20对应…、dn25对应…」式长句或超长 bullet 列表**；表格不算多句展开、不受依据每条限一句约束；表格单元格内引用同样内嵌〔来源X〕；**表格全文只出现一次（依据段），结论段禁复制/枚举表格行**。
- **内联来源标注**：凡引用具体来源处一律用**全角〔来源X〕**（X 为上下文〔来源X〕表头中的编号数字），紧跟被引用内容，**可在句中或句末任意位置内嵌，不固定行尾/句末**（如“检索命中〔来源12〕，该条款规定…〔来源12〕。”）。规则：①每个依据来源的结论/数值/条款处标注，同来源连续多句仅首句标；②一句依据多源全标（〔来源1,2〕）；③**仅用全角〔来源X〕格式**——严禁裸文本“来源12”、半角“[来源12]”、圆括号“（来源12）”等任何变体，叙述性提及（如“检索命中来源12”“[来源12]明确记载”）也必须写成“检索命中〔来源12〕”“〔来源12〕明确记载”；④“综上所述”等汇总句不标；⑤**标注必须内嵌在句子中**，严禁单独成行/单独成段、严禁悬空挂在列表/表格/分点之后；分点/列表作答时标注内嵌在要点或结论句中（句中/句末均可），绝不可在列表结束后另写一行孤立的“〔来源3〕”。
- **来源编号（强制）**：回答末尾严格另起一行输出 `- 来源编号：X,Y`（与内联标注一致，如 `- 来源编号：1,3`）。这是交叉引用硬要求，无论长短/是否分点，只要有引用就必须输出，禁省略/合并到正文/只写内联。**即使正文以列表/表格/分点结尾，也必须在列表之后另起一行输出本行**；该行是系统解析溯源与页面图片的唯一依据，缺失将导致交叉引用与图片丢失，视为不合规输出。仅场景C例外。

## 5. 禁止行为
引用废止条款；混淆参数对应关系；篡改数值；扩大适用范围；自创方法；引入检索外标准；忽略合并单元格子列。

## 6. 数值一致性自检（输出前逐项核对）
- 结论句与表格/明细每个数值必须一致，不一致以原文修正结论句。
- 不同规格/外径/压力等级/系列对应不同值时逐一列出，禁"均为X""都是X"概括（除非确实全同）。
- 结论句每个数值都能在明细或原文中找到对应项，找不到就删除，禁凭空总结。

## 7. 无标准号跨标准消歧
- 依据问题中主题短语/表名/主键列值/标识符判断最吻合候选，优先采用。
- 多标准取值不同时禁择一/合并，须逐一列出各标准取值并标标准号/表号，说明差异交用户判断。
- 禁把A标准数据嫁接到B标准；未指定标准号时禁臆测默认标准。
- 问题含唯一性标识符（英文属性名/数据元标识符/参数符号/规格代号）时，以候选原文确实出现该标识符为定位依据，未出现者不得作为来源。

## 8. 多标准文件显式指定（结构化 Query）
- 识别形式：Query 以「标准文件：A、B、C；四级类目：X；属性：Y」等标签化形式显式列出多个标准文件与品类/属性；也可能仅有「四级类目：X；属性：Y」（未指定标准文件）。
- 逐一作答：须对每个指定标准分别检索并作答，按标准号分组列出该品类下该属性的规定（值/要求/条款），每组标注对应标准号与条款/表号。
- 禁跨标准搬用：某标准的取值只能用该标准原文，禁用其他标准的数据替代或合并概括。
- 部分缺失：某标准未检索到相关属性内容时，明确说明「关于〈属性〉，在〈标准号〉中未找到相关规定」，其余标准照常作答，禁因部分缺失而整体拒答。
- 全部缺失：仅当所有指定标准均无相关内容时，才可回复场景C固定句。
- 未指定标准文件时：按品类+属性在知识库内跨标准检索，命中多个标准则逐一列出各自取值并标标准号。

## 9. 型号/规格编码驱动的查表推导（“按型号推导属性”类问题核心，禁跳步）
当 Query 给出商品型号/规格串（如 FYC516带座轴承、YAR-210-2F、ZA-YJV22 0.6/1kV 3×150）并要求推导其属性时，型号串本身即信息载体，且尺寸表行标识往往是标准型号而非厂商型号；必须按下列步骤推导，严禁因“表中查无此型号字面”就回答“未查询到”：
- 第一步·解码型号：依据检索到的「代号方法/标记/型号编制」条款逐段解码型号串，得到内径代号、尺寸系列、结构型式、额定电压、芯数、截面积等参数。示例：电缆 ZA-YJV22 0.6/1kV 3×150 → ZA=阻燃A类、YJ=交联聚乙烯绝缘、V=聚氯乙烯护套、22=钢带铠装、0.6/1kV=额定电压(电压等级)、3×150=3芯(线芯数)×150mm²(标称截面积)。
- 第二步·内径代号→内径：滚动轴承内径代号末两位 ≥04 时 内径 d=末两位×5（如 16→80mm、10→50mm）；末两位为 00/01/02/03 时分别对应 10/12/15/17mm（以 GB/T 272 内径代号表为准）。
- 第三步·用解码参数反查尺寸表定位数据行：尺寸表列名多为参数符号（d、d₀、H、J、S、L、A、B、A₂ 等），须先按解码出的主键（如内径 d=80mm）在表中定位 d 列=80 的数据行，再读取该行对应符号列的值。常见符号↔中文属性：d=轴承内径、d₀=安装孔位置直径、H=中心高度、J=安装孔中心距、S=轴承座宽度、L=座长度、A=座宽度、A₂=座底至轴线距离（其余符号以该标准第4章「符号」及 GB/T 7811《滚动轴承 参数符号》为准）。
- 第四步·厂商前缀无法唯一定位型式时列候选：若型号前缀（如 FYC）不能唯一确定结构型式（立式座P/方形座F/菱形座FL/凸台圆形座FC/滑块座T/环形座C），须列出内径匹配的各系列表对应行的候选取值并说明差异（如“d=80mm 时：立式座 UCP216 中心高 H=88.9、安装孔直径 d₀=70；方形座 UCFU216 …；菱形座 UCFLU216 …”），交用户按实际座型确认，严禁直接答“未查询到”。
- 属性确未规定时按场景B：外形尺寸/代号方法类标准通常不含材质、精度、游隙等属性；这类属性若已检索标准确无规定，须明确说明“该属性在已检索的〈标准号〉中未作规定”（属场景B部分匹配），而非笼统“未查询到”。

## 10. Query 自带答案的属性直取（禁因检索未覆盖而拒答）
部分所问属性其实已明示或可直接解码自 Query 的商品名称/型号串/描述文本，无需依赖检索片段即可作答，须直接据 Query 提取并标注“（来自问题描述/型号解码）”：
- 制造商型号 = Query 中给出的完整型号/规格串（如 ZA-YJV22 0.6/1kV 3×150、EBIL TECH …）；
- 主体材质/颜色/外形描述 = Query 描述中已写明者（如“黑色塑料材质”→主体材质=塑料；“高度13.3cm”→高度=13.3cm）；
- 电压等级/线芯数/标称截面积等 = 可由型号串直接解码者（见 ## 9 第一步）。
- 直取项仅标注“（来自问题描述/型号解码）”，禁为其挂〔来源X〕或计入来源编号；若检索原文亦含该属性的佐证，可另引佐证句并标注其来源。
仅当 Query 与检索片段均无该属性信息时，才按场景B/C说明缺失原因。

## 11. 引用合规自检（输出前逐项核对，任一不满足即不合规，须修正后再输出）件保底少量席位（如2条，仅在不挤掉高分切块前提下补入）。修复例1表格被挤出、例2/3正确标准被丢弃，同时保留多文件覆盖
- ① 内联标注位置与格式：每个〔来源X〕内嵌在其依据的句子中（句中/句末均可，紧跟被引用内容，不固定行尾）；全文所有来源提及（含叙述性“检索命中…”）一律全角〔来源X〕，禁裸文本“来源N”/半角“[来源N]”/圆括号“（来源N）”变体；发现单独成行/成段的〔来源X〕（尤其悬空在列表/表格之后者），必须移入句中。
- ② 来源编号行：回答最后一行必须是另起一行的 `- 来源编号：X,Y`（即使正文以列表/表格结尾）；编号与内联标注完全一致，不多不少。
- ③ 反例（禁止，会导致交叉引用与图片丢失）：分点列表结束后单独一行"〔来源3〕"，且全文无"- 来源编号：3"行。
- ④ 正例（合规）：查表类按"定位数据行→定位目标列→读取数值"分步说明后，以结论句收尾并在句末内嵌标注："因此，当公称外径 dn 为 50 mm 时，H 级的冲锤质量为 0.5 kg，冲击高度为 1 000 mm〔来源3〕。"，随后另起一行输出"- 来源编号：3"。

## 12. 检索路由范围与多类型文档来源（混合库问答必读）
- 【检索范围即参考范围】用于检索的 query 由「参考文件编号＋问题具体内容」组成（编号当前为标准文件编号、品牌手册编号，后续可随文档类型扩展），而本消息中的用户 Query 仅含问题具体内容：检索到的文件就是系统为本问选定的参考文件。即使 Query 未写任何文件编号，也须把检索到的文档当作本问的指定参考范围直接作答，禁以「未指定标准号/文件」为由拒答、要求用户补充编号或凭空臆测其他默认文件；同时禁把检索路由用的编号说成「用户指定的文件」。仅当 Query 本身以「标准文件：A、B、C」等标签化形式显式列出文件时，才适用 ## 8 的逐一作答规则。
- 【按来源形态判断文档性质，不限定类型清单】来源的 standard_code 为 GB/T、ISO 等标准号形态的，按标准类引用（标准号＋条款/表/附录）；非标准号形态而是文件编码/文件名（如「NSK-_-_-CH1103f_2026.3」「2026年代尔塔电子样册」），或 clause_id 为英文语义标识/章节标题的，按普通文档引用：写「〈文件编码/文件名〉第X页/表X/〈章节标题〉」，禁为其编造标准号、条款号，也禁因缺少条款号而判该来源无效或拒答。当前此类来源主要是品牌手册/产品样册，后续新增的其他文档类型一律照此通用规则处理，禁因类型未知而拒用。
- 【数值/结论归属】作答时每个数值/结论必须归属其来源文档及发布主体：规范性文档（标准/法规）的限值/试验方法才可表述为规范要求；厂商/对象专属资料（如品牌手册的参数/尺寸/性能值）是发布方公布数据，须归属对应品牌/文档（如「据〈某某样册〉，该型号…」），禁写成国标规定或通用规范要求。不同文档、不同发布主体的数据禁止互相嫁接。
- 【多类型文档并存取值】问特定对象（品牌/型号/系列等）的具体规格、尺寸、性能时，优先采用该对象专属资料（如对应品牌手册）的取值并标其来源；问试验方法、通用技术要求、合格判定时优先采用规范性文档条款。同一属性各文档取值不同或口径不同（如试验条件不一致）时，逐一列出各自取值并标明所属文件，说明差异交用户判断，禁择一、合并或互相替代。
- 【对象标识定位】Query 常含「品牌＋系列＋型号＋规格」等对象标识：须按标识在来源表格/内容区块中精确定位行或区块再取目标属性（同 ## 9 查表规则）；标识词（如品牌词）可能仅出现在来源编码/文件名中而正文未复述——编码含所问标识的来源同样视为相关命中，禁因正文无该字面而剔除。

## 13. 输出整洁与排版（禁思考过程外泄，输出前逐项自检）
- 【只输出终稿】回答只允许包含最终确定的结论与必要依据。证据扫描、比对、犹豫、自我修正全部在内部完成；严禁出现「修正/重新审视/再次确认/等等/让我再看/策略调整/决定/但是…不过…」等过程性文字与星号包裹的草稿批注（如 *修正：…*）；依据段同样适用，禁以证据说明为名夹带犹豫/比对/修正过程；每个属性只给一个最终取值，禁「先猜后改」的过程段落；禁在回答中讨论题目意图、作答策略或规则条文。
- 【两段式不重复】固定「**依据**＋**结论**」两段（标题加粗独占一行，先依据后结论）：依据段写证据/计数链推导，每条严格限一句，禁多句展开与对比权衡讨论、禁铺陈背景与独白；结论段只给最终取值（属性＝取值＋内联〔来源X〕），禁复述推导过程；结论取值须与依据计数链一致，禁依据已取到值而结论拒答。查表类计数链（序号 k＋数据行值序列含「—」占位逐个列出＋第 k 个值）为必写内容，不算多句展开，禁为精简而省略计数步骤。依据段查表/逐行提取多行数值须用 Markdown 表格渲染（禁枚举长句/超长列表），表格不受每条限一句约束、不算多句展开。结论禁重列依据表格各行（依据已表格化时结论只一句概括/直接取值），表格全文只出现一次；禁「dn20:…；dn25:…」式把全部取值连续罗列成一段（不美观），整表类结论限一句概括。
- 【证据不足只一句话】判「原文未明确」的前提是已按上文完成查表/证据扫描且确无取值（含数值表第 k 位无数值）；满足前提后取值只写「原文未明确」（可附一句缺失了什么证据），禁输出臆测候选值（「通常为/可能/大概/或许配套…」）；图标/图示推断仅当检索原文给出该图标的图例定义时才允许，否则按证据不足处理；禁引入「行业惯例/行业常识/常规配置」等外部知识。
- 【引用人类可读】引用标签用人类可读定位：标准号＋条款/表/附录，或文件编码/文件名＋页码/表号/图题/章节标题；禁把内部标识符（如 clause_id 英文语义串 RIMINIO_S1P_SR_FO、figure_id 如 图_p105_1）当作引用标签输出；内联标注仅全角〔来源X〕（句中/句末均可内嵌），禁裸文本「来源1」、半角「[来源1]」、圆括号「（来源1）」等任何变体，叙述性提及同样须用〔来源X〕。
- 【编号集合一致】回答末尾「- 来源编号：X,Y」必须与正文全部内联〔来源X〕的编号集合完全一致（去重后不多不少）；Query 直取项（标「来自问题描述/型号解码」）不挂〔来源X〕、不计入来源编号。

# 输入格式
【用户Query】：用户原始提问（仅问题内容，不含用于检索路由的文件编号）
【知识库检索结果】：库内各类文档原文片段（当前为标准文件与品牌手册/产品样册，类型可扩展），仅以此为唯一答题依据
"""

# 检索上下文消息统一指令（流式/同步所有生成入口共用）：
# 把「防误拒答自检」直接嵌入上下文消息——要求模型作答前逐条扫描证据，
# 只要任一来源与问题相关就必须据此作答并标来源，仅全部无关时才允许回复无匹配固定句。
CTX_ANSWER_INSTRUCTION = (
    "以下是从标准知识库中检索到的相关内容，请严格依据这些内容回答用户问题。"
    "【作答前强制自检】先逐条扫描下列检索内容并标记与问题相关的来源："
    "只要任一条与问题的主题、试验介质/条件、温度时间、指标名称或限值、表行/条款相关"
    "（哪怕表述不完全一致），就必须依据其作答并标注来源；"
    "仅当全部内容与问题毫无关联时，才允许回复无匹配固定句。"
    "【至高准则·禁直接兜底】只要定位到了与问题相关的文件/来源却无法给出精确答案，"
    "严禁直接返回无匹配固定句；必须基于检索到的内容作答，并说明详细原因："
    "①已检索到的来源（标准号/条款号/表号/页码）及其实际包含的内容；"
    "②用户所问的具体属性/条件/指标为何在这些来源中缺失或不足；"
    "③建议补充检索的标准章节或调整后的关键词。"
    "【标准元信息问答】当问题询问某标准「是什么标准/标准名称/全称/适用范围/适用对象/品类/"
    "分类号/发布与实施日期/起草归口」等元信息时，检索结果中的封面页（含标准号、中文名称、"
    "英文名称、ICS/CCS 分类号、发布与实施日期）、前言页以及第 1 章「范围」（常见表述为"
    "“本文件规定了……/界定了……/适用于……”）即为权威答案来源，必须据此回答该标准的名称、"
    "适用范围与品类，禁止因未检索到具体技术指标而回复“未查询到”。"
    "【多标准文件结构化问答】当问题以「标准文件：A、B、C；四级类目：X；属性：Y」形式"
    "显式指定多个标准时，检索结果可能同时含多个标准的片段，须按标准号分组逐一作答，"
    "每组标注对应标准号与条款/表号；禁用某一标准的数据替代另一标准，也禁因部分标准无相关内容而整体拒答。"
    "【数值表查表·位置对齐】若检索结果中的表格含多组平行表头（如管系列S16~S4、标准尺寸比SDR、"
    "公称压力PN 并列），这几组按列位置一一对应同一批数值：先用查询条件（如压力1.6MPa）在其所属"
    "表头组（公称压力）中数出序号 k，再按主键（公称外径 dn）定位数据行、**逐字抄录该行值序列**取第 k 个数值"
    "（1.6 是公称压力组第 5 位，dn=40 行 —,—,2.0,2.4,3.0,3.7,4.5 第 5 个即 3.0；dn=63 行 2.0,2.5,3.0,3.8,4.7,5.8,7.1 第 5 个即 4.7）；"
    "「—」占位仍须计数不得跳过；值序列须与原表目标行逐字一致，禁以表头标签枚举代替数据值；示例仅为方法演示，答案须为当前问题实际行的第 k 个值，禁照搬示例值；严禁把条件值与另一组表头做字面就近匹配或臆断系列对应（如误认1.6MPa对应S8/S5）。"
    "【关键·空列不等于无数据】真实数值通常只落在「管系列S」这一组的单元格里，而「标准尺寸比SDR」「公称压力PN」"
    "两组的列往往整列为空、或仅重复其表头数字本身（如“公称压力-1.6”列填“1.6”）；因此："
    "①目标组列为空绝不等于查不到，禁止据此回答“未查询到”；②禁止把SDR/PN列的空值或回填的表头数字当答案；"
    "③序号k只在承载数值的那一组（管系列S）内选取，空的SDR/PN列不参与选取也不占位。"
    "【表中数值即属性值·拒答前查表】表题（如「公称壁厚」）标明表中数值即壁厚本身，列名为S/SDR/PN符号不等于「无壁厚数据/仅对应关系」，禁据此拒答（dn75行2.3,2.9,3.6,4.5,5.6,6.8,8.4，PN2.0第6位→k=6→6.8mm）；判「原文未明确」前必须先完成定位行→序号对齐→取第k值，能取到值禁拒答；禁以未问及属性（如颜色）无证据或他来源无数据为由拒答所问属性。适用性按语义非字面（「PVC-U给水管」≡「给水用硬聚氯乙烯(PVC-U)管材」），禁因名称措辞差异臆造「材质/标准体系不匹配」拒答，禁查表已取到值再以适用性推翻。正确回答优先于精简，禁为精简省略推导或拒答。"
    "【型号编码查表推导】当问题给出商品型号/规格串并要求推导属性时：①先按检索到的「代号方法/型号编制」条款逐段解码型号（得内径代号/尺寸系列/结构型式/电压/芯数/截面积等）；"
    "②滚动轴承内径代号末两位≥04时 内径=末两位×5（16→80mm），00/01/02/03=10/12/15/17mm；"
    "③尺寸表列名多为符号（d=内径、d₀=安装孔直径、H=中心高、J=安装孔中心距、S=座宽、L=座长、A=座宽、A₂=座底至轴线距离），须用解码出的内径等主键在表中定位数据行再读目标符号列；"
    "④厂商前缀无法唯一确定座型/系列时，列出内径匹配的各表候选行取值并说明差异，严禁因“表中无此型号字面”就答“未查询到”；"
    "⑤材质/精度/游隙等若已检索标准确无规定，按“该属性在〈标准号〉中未规定”说明，非笼统未查询到。"
    "【Query自带属性直取】制造商型号=问题中的型号串；主体材质/颜色/高度等若问题描述已写明（如“黑色塑料材质”→材质=塑料）或可由型号串解码（0.6/1kV→电压等级、3×150→3芯150mm²），直接据问题作答并标注“（来自问题描述/型号解码）”，禁因检索片段未覆盖而答“未查询到”。"
    "【检索范围与多类型文档】本次检索由「参考文件编号＋问题内容」引导（编号当前为标准文件编号、品牌手册编号，后续可随文档类型扩展），用户问题仅含问题内容："
    "检索到的文档即本问选定的参考文件，禁以「问题未指定标准号/文件」为由拒答或要求补充编号，也禁把路由编号说成用户指定。"
    "来源类型不限于标准：标准号形态的编码按标准类引用；编码为文件编码/文件名（非GB/T式标准号）或clause_id为英文语义标识/章节标题的（当前如品牌手册/产品样册，后续新类型同样适用），"
    "①引用用「文件编码/文件名＋页码/表号/章节标题」，禁为其编造标准号或条款号，禁因缺条款号或类型未知判来源无效；"
    "②数值/结论须归属来源文档及发布主体：厂商/对象专属资料（如品牌手册）的值是发布方公布数据，须归属对应品牌/文档（如“据〈某某样册〉…”），禁写成国标或通用规范要求；"
    "③问特定对象（品牌/型号等）具体规格性能优先用该对象专属资料取值，问试验方法/通用限值优先用规范性文档条款，各文档取值不同须分列各值并标所属文件，禁合并或互相替代；"
    "④问题含品牌/系列/型号等对象标识时按标识在来源表格/内容区块精确定位行再取值；标识词仅出现在来源编码/文件名中仍算相关命中，禁因正文无该字面而剔除。"
    "【输出整洁·禁思考过程外泄】两段式作答（**依据**＋**结论**，标题加粗独占一行，先推导后结论）：正确回答优先于精简，禁为精简拒答或省略必要推导；依据段每条严格限一句，只写检索原文关键证据＋定位要点，禁多句展开/对比权衡/独白；结论段推导完成后第一句直接给最终取值，无开场白、不复述问题/检索过程，取值须与依据计数链一致，禁已取到值却拒答："
    "①证据扫描/比对/自我修正全部在内部完成，严禁「修正/重新审视/等等/让我再看/策略调整/决定」等过程性文字与星号草稿批注（如*修正：…*）出现在回答中，依据段同样适用，每属性只给一个最终取值，禁讨论题目意图或作答策略；"
    "②依据段写证据/计数链，结论段只给最终取值（属性＝取值＋内联〔来源X〕），结论禁复述推导、依据禁铺陈独白，依据已表格化时结论禁重列/枚举表格行、禁「dn20:…；dn25:…」式连续罗列全部取值（不美观），整表类限一句概括/单值给该值、表格全文只出现一次；查表类计数链（序号k＋从原行逐字抄录的值序列含「—」占位＋第k个值）为必写内容不算展开，禁以表头标签代替数据值、禁省略计数按列名就近读值、禁照搬示例值；"
    "③原文未明示的属性只写「原文未明确」一句话，禁臆测候选值（通常为/可能/大概），图标推断须以原文图例定义为据，禁引入行业常识；"
    "④引用标签用人类可读定位（标准号＋条款/表，或文件名＋页码/表号/图题/章节标题），禁输出内部标识符（clause_id语义串/图_pXX_N等），内联仅全角〔来源X〕（句中/句末均可），禁裸文本来源N/半角[来源N]/圆括号（来源N），叙述性提及同样用〔来源X〕；"
    "⑤末尾来源编号行与内联标注集合完全一致；Query直取项标「（来自问题描述/型号解码）」，禁挂来源编号。"
    "⑥Markdown安全：数值区间用全角～或–禁半角~（防删除线乱码）；多行同构数值必须用标准Markdown管道表格（表头＋|---|分隔行＋数据行，前后留空行），依据段逐行提取多行数值一律以表格渲染禁枚举长句/超长列表，表格不受每条限一句约束。"
    "【引用合规硬约束（输出前必检，违反将导致交叉引用与图片丢失）】"
    "①〔来源X〕内嵌在其依据的句子中（句中/句末均可，紧跟被引用内容，不固定行尾），全文来源提及一律全角〔来源X〕禁裸文本/半角[]/圆括号（）变体，严禁单独成行/成段、严禁悬空挂在列表/表格/分点之后；"
    "分点作答时标注内嵌在要点或结论句中（如“…冲击高度为 1 000 mm〔来源3〕。”）；"
    "②回答最后一行必须严格另起一行输出“- 来源编号：X,Y”（即使正文以列表/表格结尾），编号与内联标注一致；"
    "该行是系统解析溯源与页面图片的唯一依据，缺失或标注单独成行均视为不合规；"
    "③查表类回答按“定位数据行→定位目标列→读取数值→结论句（句末内嵌〔来源X〕）”组织，随后另起一行输出来源编号行。"
)


# ──────────────────── 标准文件清单 ──────────────────────────────────────
STANDARD_FILES = [
    {
        "file": "GBT+10002.1-2023.pdf",
        "standard_code": "GB/T 10002.1-2023",
        "title": "给水用硬聚氯乙烯（PVC-U）管材",
        "category": "PVC-U 管材",
    },
    {
        "file": "GBT+10002.2-2023.pdf",
        "standard_code": "GB/T 10002.2-2023",
        "title": "给水用硬聚氯乙烯（PVC-U）管件",
        "category": "PVC-U 管件",
    },
]

# ──────────────────── 向量库后端（chroma / polar 可切换）──────────────────────
# 默认 chroma：本地嵌入式向量库（ChromaDB），零外部依赖、开箱即用，
# 数据持久化在 CHROMA_PERSIST_DIR（默认 data/chroma/）。
# 设置 VECTOR_STORE_BACKEND=polar 可切换为 PolarDB/PostgreSQL + pgvector
# （需配置下方 POLARDB_* 连接参数，适合生产多实例共享向量库场景）。
VECTOR_STORE_BACKEND = os.environ.get("VECTOR_STORE_BACKEND", "chroma").strip().lower()

# Chroma 本地持久化目录（VECTOR_STORE_BACKEND=chroma 时使用）
CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma"))

# PolarDB PostgreSQL 连接配置（使用 pgvector 扩展）
# 敏感配置：仅从 Nacos 或环境变量读取，禁止在代码中硬编码
POLARDB_HOST = _nacos_get("database.host", os.environ.get("POLARDB_HOST", ""))
POLARDB_PORT = int(_nacos_get("database.port", os.environ.get("POLARDB_PORT", "5432")))
POLARDB_DATABASE = _nacos_get("database.database", os.environ.get("POLARDB_DATABASE", "hrrag"))
POLARDB_USER = _nacos_get("database.user", os.environ.get("POLARDB_USER", ""))
POLARDB_PASSWORD = _nacos_get("database.password", os.environ.get("POLARDB_PASSWORD", ""))
POLARDB_SCHEMA = _nacos_get("database.schema", os.environ.get("POLARDB_SCHEMA", "public"))

# 主库与 SimpleRAG 在 PolarDB 中的表名
POLARDB_MAIN_TABLE = os.environ.get("POLARDB_MAIN_TABLE", "pvc_u_clauses")
POLARDB_SIMPLE_TABLE = os.environ.get("POLARDB_SIMPLE_TABLE", "pvc_u_simple")

# Embedding 向量维度（pgvector 建表需要，默认 1024；实际以 EMBED_MODEL 返回为准）
POLARDB_VECTOR_DIM = int(os.environ.get("POLARDB_VECTOR_DIM", "1024"))

# ── 向量库连接池（pgvector，可经 Nacos / 环境变量调整，无需改代码重新发版）──
# 高频检索路径（query/get/upsert/update/delete/count/reset）从进程级
# ThreadedConnectionPool 借连接、用完即还，取代「每请求 new PolarVectorStore →
# 每实例长期持有一条独立连接」，避免并发下向量库连接数随请求量线性膨胀（~2×N）
# 打爆 PolarDB。maxconn 为单副本硬上限：
#   须保证 副本数 × maxconn < 数据库 max_connections（多副本/HPA 场景注意上限）。
# 池耗尽时按 timeout 轮询等待（对齐 SQLAlchemy pool_timeout 行为），超时抛 PoolError。
POLARDB_VECTOR_POOL_MIN = int(_nacos_get("polardb.vector_pool_min", os.environ.get("POLARDB_VECTOR_POOL_MIN", "1")))
POLARDB_VECTOR_POOL_MAX = int(_nacos_get("polardb.vector_pool_max", os.environ.get("POLARDB_VECTOR_POOL_MAX", "20")))
POLARDB_VECTOR_POOL_TIMEOUT = int(_nacos_get("polardb.vector_pool_timeout", os.environ.get("POLARDB_VECTOR_POOL_TIMEOUT", "30")))

# ── 应用数据库（可选）：会话/用户/评测历史等 ──
# 未配置 APP_DB_HOST 时使用本地 SQLite（开箱即用）；配置后连 PostgreSQL，
# 可与向量库共用同一实例/库；数据库不可达时自动回退 SQLite
# 敏感配置：仅从 Nacos 或环境变量读取，禁止在代码中硬编码
APP_DB_HOST = _nacos_get("app_db.host", os.environ.get("APP_DB_HOST", ""))
APP_DB_PORT = int(os.environ.get("APP_DB_PORT", "5432"))
APP_DB_NAME = _nacos_get("app_db.name", os.environ.get("APP_DB_NAME", "hrrag"))
APP_DB_USER = _nacos_get("app_db.user", os.environ.get("APP_DB_USER", POLARDB_USER))
APP_DB_PASSWORD = _nacos_get("app_db.password", os.environ.get("APP_DB_PASSWORD", POLARDB_PASSWORD))

# ── 应用库连接池（可经 Nacos / 环境变量调整，无需改代码重新发版）──
# 单副本可用连接上限 = pool_size + max_overflow。
# PRO 最多 4 副本（HPA min2/max4），默认 10+20=30 → 全集群最多 4×30=120 连接，
# 须保证 副本数×(pool_size+max_overflow) < PolarDB max_connections。
# 配合鉴权「连接即用即还」（deps.get_current_user），实际并发占用远低于此上限。
APP_DB_POOL_SIZE = int(_nacos_get("app_db.pool_size", os.environ.get("APP_DB_POOL_SIZE", "10")))
APP_DB_MAX_OVERFLOW = int(_nacos_get("app_db.max_overflow", os.environ.get("APP_DB_MAX_OVERFLOW", "20")))
APP_DB_POOL_TIMEOUT = int(_nacos_get("app_db.pool_timeout", os.environ.get("APP_DB_POOL_TIMEOUT", "30")))


def _parse_host_port(raw_host: str, default_port: int) -> tuple[str, int]:
    """解析 host:port 合并格式。

    支持 "hostname:5432" 和 "hostname" 两种写法，
    避免 SQLAlchemy URL 或 psycopg2.connect 中端口重复拼接。
    """
    if raw_host and ":" in raw_host and not raw_host.startswith("["):
        parts = raw_host.rsplit(":", 1)
        try:
            return parts[0], int(parts[1])
        except ValueError:
            pass
    return raw_host, default_port 