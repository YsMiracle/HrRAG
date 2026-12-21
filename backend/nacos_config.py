"""
Nacos 配置中心加载器（可选集成，默认关闭）

读取策略：Nacos 优先 → 环境变量回退 → 调用方默认值兜底
确保 Nacos 不可用时服务仍能启动（降级到环境变量/硬编码默认值）。
开源版默认不配置 NACOS_SERVER，全部配置走环境变量（.env）即可。

Nacos 中的配置结构 (dataId=hrrag-secrets.yaml, group 可配)，使用 YAML 格式：

llm:
  pro:  { api_key: "...", api_base: "...", api_base_external: "..." }
  uat:  { api_key: "...", api_base: "...", api_base_external: "..." }

database:               # 可选：PostgreSQL/pgvector 向量库
  host: "..."
  port: 5432
  database: "..."
  user: "..."
  password: "..."
  schema: "..."

app_db:                 # 可选：PostgreSQL 应用库（不配置则用 SQLite）
  host: "...:5432"
  name: "..."
  user: "..."
  password: "..."

redis:                  # 可选：不配置则用进程内 LRU 缓存
  url: "redis://:password@host:port/db"

jwt:
  secret: "..."
  expire_hours: 24

oss:                    # 可选：OSS 批量导入
  access_key: "..."
  access_secret: "..."
  endpoint: "https://oss-cn-hangzhou.aliyuncs.com"
  bucket: "your-bucket"
  refresh_interval: 259200  # 签名 URL 自动刷新间隔（秒），默认 3 天
  upload:                   # 本地上传文件持久化专用 bucket（与批量导入源 bucket 隔离）
    endpoint: "https://oss-cn-hangzhou.aliyuncs.com"
    bucket: "your-upload-bucket"

page_image:
  enabled: "0"
  source: "legacy_render"   # legacy_render=本地 fitz 渲染（默认）；ots_snapshot=OTS 快照签名直链；off=关闭
  oss:                      # 渲染图上传 bucket；缺省回退主 OSS bucket
    bucket: "your-upload-bucket"
    endpoint: "https://oss-cn-hangzhou.aliyuncs.com"
    # access_key / access_secret 可选：缺省复用主 OSS 凭证（同一账号多 bucket）

page_snapshot:            # 可选：OTS 页面快照（需外部 OCR 平台写入）
  ots:
    endpoint: "https://your-instance.cn-hangzhou.ots.aliyuncs.com"
    instance: "your-instance"
    access_key: "..."
    access_secret: "..."
    table: "t_document_page_snapshot"
    std_table: "t_standard_file"
  map_ttl: 86400            # 快照映射缓存 TTL（秒），默认 24h
  refresh_interval: 600     # 后台周期刷新间隔（秒），默认 10min

Nacos 接入（可选）：
- 环境变量 NACOS_SERVER = your-nacos-host:8848
- 环境变量 NACOS_NAMESPACE = 命名空间 ID（非命名空间名称）
- 环境变量 NACOS_AK / NACOS_SK = 阿里云 AccessKey（MSE RAM 鉴权）
- 或 NACOS_USERNAME / NACOS_PASSWORD（账号密码鉴权）
"""
from __future__ import annotations

import copy
import logging
import os
import threading
from datetime import datetime

logger = logging.getLogger(__name__)

# ── 模块级单例 ──
_nacos_config: dict = {}
_nacos_loaded: bool = False
_nacos_lock = threading.Lock()

# ── 连接状态元数据（诊断/验证用，不含配置值本身，脱敏安全）──
_nacos_status: dict = {
    "server": "",          # NACOS_SERVER
    "namespace": "",       # 命名空间（空=public；MSE 填命名空间 ID）
    "data_id": "",         # 配置 Data ID
    "group": "",           # 分组
    "auth": "",            # 鉴权方式：ram-ak-sk（MSE RAM）/ account（账号密码）/ none
    "loaded": False,        # 是否成功拉取过配置
    "listener": False,      # 长轮询监听是否注册（控制台「监听查询」可见）
    "loaded_at": "",       # 最近一次拉取/热更新时间
    "last_error": "",      # 最近一次错误（SDK 未安装 / 连接失败 / 鉴权失败等）
    "top_keys": [],         # 配置顶层键（用于确认内容已导入）
    "pending_restart": False,  # 变更涉及启动期固化配置，建议重启
}


def _utcnow() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _apply_config(cfg: dict, source: str) -> None:
    """写入模块缓存 + 更新状态（需在 _nacos_lock 内调用）"""
    global _nacos_config
    _nacos_config = cfg if isinstance(cfg, dict) else {}
    _nacos_status["loaded"] = bool(_nacos_config)
    _nacos_status["loaded_at"] = _utcnow()
    _nacos_status["top_keys"] = list(_nacos_config.keys())
    if source == "watcher":
        # config.py 模块级常量（JWT/DB/LLM 等）在 import 时已固化，
        # 热更新仅对每次调用都重读的组件（如 get_decrypt_api_base 等函数）立即生效
        _nacos_status["pending_restart"] = True


def _on_config_changed(*args, **kwargs) -> None:
    """Nacos 长轮询回调：配置变更 → 解析新内容 → 热更新模块缓存

    回调后：
    - config.py 中每次调用重读的函数（如 get_decrypt_api_base）立即生效
    - config.py 模块级常量需重启服务才生效（状态接口会提示）
    """
    try:
        content = None
        if args and isinstance(args[0], dict):
            content = args[0].get("content")
        elif kwargs.get("content"):
            content = kwargs["content"]
        if not content:
            logger.warning("Nacos 配置变更回调缺少内容，忽略")
            return
        import yaml
        cfg = yaml.safe_load(content)
        with _nacos_lock:
            _apply_config(cfg, "watcher")
        logger.info(
            "Nacos 配置变更已热更新（keys=%s；config.py 启动期常量需重启生效）",
            _nacos_status["top_keys"],
        )
    except Exception as e:
        logger.warning("Nacos 配置变更回调处理失败: %s", e)


def _load_from_nacos() -> dict:
    """从 MSE Nacos 拉取配置并注册长轮询监听，返回空 dict 表示不可用

    两个动作：
    1. get_config：一次性 HTTP 拉取当前配置内容（导入应用）；
    2. add_config_watcher：注册长轮询监听 —— Nacos 控制台
       「配置管理 → 监听查询」由此才能看到本应用的连接，
       且控制台修改配置后应用可秒级感知热更新。
    """
    server_addr = os.environ.get("NACOS_SERVER", "")
    namespace = os.environ.get("NACOS_NAMESPACE", "")
    data_id = os.environ.get("NACOS_DATA_ID", "hrrag-secrets.yaml")
    group = os.environ.get("NACOS_GROUP", "DEFAULT_GROUP")
    ak = os.environ.get("NACOS_AK", "")
    sk = os.environ.get("NACOS_SK", "")
    username = os.environ.get("NACOS_USERNAME", "")
    password = os.environ.get("NACOS_PASSWORD", "")

    # 鉴权方式：RAM AK/SK（阿里云 MSE 等托管 Nacos）
    # 优先于控制台账号密码；两者都未配置时尝试匿名访问
    auth_mode = "ram-ak-sk" if ak else ("account" if username else "none")
    _nacos_status.update({
        "server": server_addr, "namespace": namespace or "public",
        "data_id": data_id, "group": group, "auth": auth_mode,
    })

    if not server_addr:
        _nacos_status["last_error"] = "NACOS_SERVER 未配置"
        logger.debug("NACOS_SERVER 未配置，跳过 Nacos 加载")
        return {}

    try:
        import nacos  # 延迟导入，未安装时降级
        import yaml   # 延迟导入

        client = nacos.NacosClient(
            server_addresses=server_addr,
            namespace=namespace,
            ak=ak,          # MSE RAM 鉴权（阿里云 AK/SK，Spas 签名）
            sk=sk,
            username=username,
            password=password,
        )

        # ── 1. 拉取当前配置 ──
        raw = client.get_config(data_id, group)

        # ── 2. 注册长轮询监听（无论配置当前是否存在都注册）──
        # 场景：Pod 先启动、配置后发布——若仅在配置存在时注册监听，
        # 后续控制台发布配置应用永远感知不到（PRO 环境实际踩坑：
        # 启动时配置缺失→提前 return 未注册监听→发布配置后仍走默认值）。
        try:
            client.add_config_watcher(data_id, group, _on_config_changed)
            _nacos_status["listener"] = True
            logger.info("Nacos 长轮询监听已注册（dataId=%s, group=%s）", data_id, group)
        except Exception as e:
            _nacos_status["listener"] = False
            _nacos_status["last_error"] = f"长轮询监听注册失败: {e}"
            logger.warning("Nacos 监听注册失败（不影响已拉取的配置）: %s", e)

        if not raw:
            _nacos_status["last_error"] = (
                f"配置不存在或为空（dataId={data_id}, group={group}, "
                f"namespace={namespace or 'public'}）——监听已注册，控制台"
                f"发布配置后可热感知（config.py 启动期常量仍需重启 Pod）")
            logger.warning("Nacos 配置为空：%s", _nacos_status["last_error"])
            return {}
        cfg = yaml.safe_load(raw)
        logger.info("Nacos 配置加载成功 (dataId=%s, group=%s, keys=%s)",
                    data_id, group, list(cfg.keys()) if isinstance(cfg, dict) else cfg)

        # 拉取成功；监听也注册成功才清空错误，否则保留注册失败提示
        if _nacos_status["listener"]:
            _nacos_status["last_error"] = ""
        return cfg if isinstance(cfg, dict) else {}
    except ImportError:
        _nacos_status["last_error"] = (
            "nacos-sdk-python / pyyaml 未安装——镜像需按最新 requirements.txt 重新构建")
        logger.warning("nacos-sdk-python 或 pyyaml 未安装，降级到环境变量")
    except Exception as e:
        _nacos_status["last_error"] = f"{type(e).__name__}: {e}"
        logger.warning("Nacos 配置加载失败，降级到环境变量: %s", e)
    return {}


def load_nacos_config() -> dict:
    """懒加载 + 线程安全：首次调用时从 Nacos 拉取（并注册监听），后续直接返回缓存"""
    global _nacos_config, _nacos_loaded
    if _nacos_loaded:
        return _nacos_config
    with _nacos_lock:
        if _nacos_loaded:
            return _nacos_config
        _apply_config(_load_from_nacos(), "init")
        _nacos_loaded = True
        return _nacos_config


def reload_nacos_config() -> dict:
    """强制重新从 Nacos 拉取配置（用于管理后台手动刷新）"""
    global _nacos_config, _nacos_loaded
    with _nacos_lock:
        _apply_config(_load_from_nacos(), "reload")
        _nacos_loaded = True
        return _nacos_config


def get_nacos_status() -> dict:
    """返回 Nacos 连接状态元数据（诊断/验证用，不含配置值，脱敏安全）

    验证「配置已真正导入应用」的标准：
    loaded=True 且 top_keys 非空；listener=True 则控制台「监听查询」可见。
    """
    load_nacos_config()  # 触发一次加载，确保状态就绪
    with _nacos_lock:
        return copy.deepcopy(_nacos_status)


def _key_variants(key: str) -> list[str]:
    """生成键名变体：snake_case 与 kebab-case 双向兼容（Nacos 中两种风格均可）"""
    variants = [key]
    if "_" in key:
        variants.append(key.replace("_", "-"))
    if "-" in key:
        variants.append(key.replace("-", "_"))
    return variants


def get_config(path: str, default=None):
    """
    按点分路径读取 Nacos 配置，回退环境变量，最后用 default 兜底。
    优先级：Nacos > 环境变量 > default
    键名兼容：查找时同时尝试 snake_case 与 kebab-case
    （如 auth_server_url 可匹配到 Nacos 中的 auth-server-url，兼容 Spring 风格配置键）。

    示例:
        get_config("llm.pro.api_key")           → cfg["llm"]["pro"]["api_key"]
        get_config("database.password")          → cfg["database"]["password"]
        get_config("jwt.secret", "fallback")
    """
    # 1. 尝试从 Nacos 读取（键名 snake_case / kebab-case 双向兼容）
    cfg = load_nacos_config()
    if cfg:
        val = cfg
        for k in path.split("."):
            if not isinstance(val, dict):
                val = None
                break
            for variant in _key_variants(k):
                if variant in val:
                    val = val[variant]
                    break
            else:
                val = None
                break
        if val is not None:
            return val

    # 2. 回退到环境变量（大写 + 下划线分隔）
    env_key = path.upper().replace(".", "_")
    env_val = os.environ.get(env_key)
    if env_val is not None:
        return env_val

    # 3. 兜底默认值
    return default


def get_config_int(path: str, default: int = 0) -> int:
    """读取 int 类型配置"""
    val = get_config(path, None)
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default
