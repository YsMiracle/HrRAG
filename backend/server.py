"""
HrRAG API Server — FastAPI 后端服务
====================================
将 HrRAG 检索系统封装为局域网可访问的 HTTP API 服务。

启动方式：
  python server.py                          # 默认 0.0.0.0:8000
  python server.py --port 9000              # 自定义端口
  python server.py --host 0.0.0.0 --port 8000 --workers 2

API 端点：
  GET  /                        API 信息
  # 认证
  POST /api/auth/login          用户登录
  GET  /api/auth/me             当前用户
  # 问答（需认证）
  GET  /api/profile-info        公开端点：当前配置方案的模型列表
  POST /api/query               标准问答（落库）
  POST /api/query/stream        流式问答（SSE，落库）
  GET  /api/messages/{id}/trace 溯源查询
  # 对话 CRUD
  GET  /api/conversations       对话列表（支持 search）
  POST /api/conversations       创建对话
  GET  /api/conversations/{id}  对话详情
  PATCH /api/conversations/{id} 重命名对话
  DELETE /api/conversations/{id} 删除对话
  DELETE /api/conversations/{id}/messages/{msg_id}  删除消息对
  POST /api/conversations/messages/{msg_id}/feedback 消息反馈
  # 评测与用例生成
  POST /api/eval/parse         解析测试用例文件
  POST /api/eval/run            批量评测（SSE）
  GET  /api/eval/history        评测历史列表
  GET  /api/eval/history/{id}   评测历史详情
  POST /api/eval/generate-cases 从知识库抽样生成用例（SSE）
  GET  /api/eval/generate/history 用例生成历史
  GET  /api/eval/generate/history/{id} 用例生成详情
  # 知识库统计
  GET  /api/health              健康检查
  GET  /api/info                知识库统计信息
  GET  /api/standards           标准列表
  # 知识库管理 - 用户版（需登录）
  GET  /api/kb/meta             知识库元信息
  GET  /api/kb/documents        文档列表
  GET  /api/kb/documents/count  文档总数
  GET  /api/kb/document/chunks  文档分块列表
  POST /api/kb/document/toggle  切换文档启用状态
  POST /api/kb/document/rebuild 重新解析文档
  DELETE /api/kb/document       删除文档
  POST /api/kb/documents/batch-delete 批量删除
  POST /api/kb/upload           上传 PDF/ZIP（支持 auto_build=true 自动构建）
  POST /api/kb/upload-url      通过 URL（如 OSS 直链）上传 PDF（源文件保存在 OSS，本地仅构建期间暂存）
  GET  /api/kb/document/download 下载原始 PDF（有 oss_url 时 302 重定向到 OSS 链接）
  PUT  /api/kb/document/chunk   编辑分块文本
  POST /api/kb/document/set-slice 设置切片方法
  GET  /api/kb/routes           属性路由规则列表
  POST /api/kb/full-rebuild     全量重构（需管理员密码）
  GET  /api/kb/full-rebuild/status 全量重构状态
  GET  /api/kb/full-rebuild/progress 全量重构进度
  POST /api/kb/context          检索上下文（返回 context 字符串，不经过 LLM）★核心
  POST /api/kb/recall           召回问答（返回结构化候选列表，不经过 LLM）
  # 管理员
  GET  /api/admin/users         用户列表
  POST /api/admin/users         创建用户
  DELETE /api/admin/users/{id}  删除用户
  PATCH /api/admin/users/{id}/password  重置密码
  GET  /api/admin/logs          全局 LLM 日志
  GET  /api/admin/logs/count    日志总数
  GET  /api/admin/stats         统计概览
  GET/POST /api/admin/settings/image-evidence  图片证据开关
  GET/POST /api/admin/settings/vector-store-backend  向量库后端切换
  GET/POST /api/admin/settings/api-profile  API 配置方案
  PUT  /api/admin/settings/api-profile/param  更新方案参数
  GET  /docs                    自动 API 文档（Swagger UI）

前端开发服务器：http://localhost:5173
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import types
from pathlib import Path

# ── Windows Python 3.14 asyncio 兼容性补丁 ──────────────────────
# Python 3.14 在 Windows 上 _overlapped 模块可能损坏（OSError: WinError 10038），
# 导致 asyncio 无法导入。注入 mock 模块使 import asyncio 成功。
if sys.platform == "win32":
    try:
        import _overlapped
    except (ImportError, OSError):
        _overlapped_mod = types.ModuleType('_overlapped')
        _overlapped_mod.OVERLAPPED = type('OVERLAPPED', (), {'offset': 0, 'hevt': None, 'internal': None})
        _overlapped_mod.OVERLAPPED_INHERIT = 0
        _overlapped_mod.OVERLAPPED_ALLOW_NONBLOCKING = 1
        _overlapped_mod.OVERLAPPED_IOCompletion = 2
        _overlapped_mod.OVERLAPPED_EVENT = 4
        _overlapped_mod.INVALID_HANDLE_VALUE = -1
        _overlapped_mod.INFINITE = 0xFFFFFFFF
        _overlapped_mod.WAIT_INFINITE = 0xFFFFFFFF
        _overlapped_mod.WAIT_TIMEOUT = 0x102
        _overlapped_mod.ERROR_IO_PENDING = 997
        _overlapped_mod.ERROR_OPERATION_ABORTED = 995
        # 提供空函数占位，避免 ProactorEventLoop 引用时 AttributeError
        _overlapped_mod.CreateIoCompletionPort = lambda *a, **kw: 1  # 返回假句柄
        _overlapped_mod.GetQueuedCompletionStatus = lambda *a, **kw: (False, 0, None, 0)
        _overlapped_mod.PostQueuedCompletionStatus = lambda *a, **kw: True
        _overlapped_mod.CloseHandle = lambda *a, **kw: True
        _overlapped_mod.CreateEvent = lambda *a, **kw: 1
        _overlapped_mod.SetEvent = lambda *a, **kw: True
        _overlapped_mod.ResetEvent = lambda *a, **kw: True
        _overlapped_mod.RegisterWaitWithQueue = lambda *a, **kw: 1
        _overlapped_mod.UnregisterWaitEx = lambda *a, **kw: True
        _overlapped_mod.FormatMessage = lambda *a, **kw: ""
        _overlapped_mod.Overlapped = type('Overlapped', (), {})
        sys.modules['_overlapped'] = _overlapped_mod

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).parent))


def _load_env_file(env_path: Path) -> int:
    """解析 .env 文件并注入 os.environ（不覆盖已有变量）。"""
    if not env_path.exists():
        return 0
    _count = 0
    for _raw in env_path.read_text(encoding="utf-8").splitlines():
        _line = _raw.strip()
        if not _line or _line.startswith("#"):
            continue
        if "=" not in _line:
            continue
        _k, _, _v = _line.partition("=")
        _k, _v = _k.strip(), _v.strip()
        if len(_v) >= 2 and _v[0] == _v[-1] and _v[0] in ('"', "'"):
            _v = _v[1:-1]
        if _k and _k not in os.environ:
            os.environ[_k] = _v
            _count += 1
    return _count


# 自动加载 backend/.env（主配置，与 config.py 同源）；
# .env.local 为本地开发覆盖文件（可选，先加载者优先，不覆盖已有环境变量）
_env_loaded = _load_env_file(Path(__file__).parent / ".env")
_env_loaded += _load_env_file(Path(__file__).parent / ".env.local")
if _env_loaded:
    print(f"[INFO] 已从 .env/.env.local 加载 {_env_loaded} 个环境变量")

try:
    from contextlib import asynccontextmanager
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.staticfiles import StaticFiles
except ImportError:
    print("[FATAL] 缺少 fastapi 依赖，请运行：pip install fastapi uvicorn")
    sys.exit(1)

try:
    import uvicorn
except ImportError:
    print("[FATAL] 缺少 uvicorn 依赖，请运行：pip install uvicorn")
    sys.exit(1)

from api.schemas import HealthResponse, InfoResponse, StandardInfo
from app.database import init_db
from app.routers import admin, auth, conversations, query, traces, knowledge_base, eval as eval_router
from app.routers import case_gen, wiki
from app.routers import graph_rag as graph_rag_router
from app.routers import permissions, model_config, prompts

# 设置时区为北京时间（UTC+8），确保日志时间与系统时间一致
# Windows 不支持 time.tzset()，因此使用 Formatter.converter 全局覆盖
import time
os.environ.setdefault('TZ', 'Asia/Shanghai')
try:
    time.tzset()
except AttributeError:
    pass  # Windows 不支持 time.tzset()

# 强制日志时间使用北京时间（UTC+8），兼容所有平台（含 uvicorn 内部 Formatter）
def _beijing_time_converter(timestamp):
    """将时间戳转换为北京时间（UTC+8）的 struct_time"""
    return time.gmtime(timestamp + 8 * 3600)
logging.Formatter.converter = staticmethod(_beijing_time_converter)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


# ── 控制台防冻结 + 异步日志 ─────────────────────────────────────
# Windows 控制台“快速编辑模式”(QuickEdit)：误点控制台窗口进入选择态会
# 挂起所有 stdout 写入，使整个进程看似冻结；按 Enter 解除选择后缓冲日志
# 一次性涌出。此外同步控制台写日志会在日志洪峰时阻塞业务线程。
def _disable_console_quick_edit() -> None:
    """Windows：关闭控制台快速编辑模式，防止误点窗口导致进程“假冻结”。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        STD_INPUT_HANDLE = -10
        handle = kernel32.GetStdHandle(STD_INPUT_HANDLE)
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            ENABLE_QUICK_EDIT_MODE = 0x0040
            if mode.value & ENABLE_QUICK_EDIT_MODE:
                kernel32.SetConsoleMode(handle, mode.value & ~ENABLE_QUICK_EDIT_MODE)
    except Exception:
        pass  # 尽力而为，不影响启动


def _enable_async_logging() -> None:
    """把根日志器的控制台写入交给后台监听线程。

    业务线程仅把日志记录入队（快速、纯内存），不再阻塞在控制台 I/O 上，
    避免日志洪峰（如 KV 合并、导入、批量请求）时进程“卡住”。原始处理器
    （stdout StreamHandler）在监听线程上执行，输出格式不变。
    """
    try:
        import atexit
        import queue as _queue_module
        import logging.handlers
        root = logging.getLogger()
        original_handlers = list(root.handlers)
        if not original_handlers:
            return
        for handler in original_handlers:
            root.removeHandler(handler)
        log_queue = _queue_module.Queue(-1)
        queue_handler = logging.handlers.QueueHandler(log_queue)
        root.addHandler(queue_handler)
        listener = logging.handlers.QueueListener(
            log_queue, *original_handlers, respect_handler_level=True
        )
        listener.start()
        atexit.register(listener.stop)
    except Exception:
        pass  # 尽力而为，失败则回退同步日志


_disable_console_quick_edit()
_enable_async_logging()

logger = logging.getLogger("HrRAG.server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Nacos 配置中心：启动时显式加载 + 注册长轮询监听 ──
    try:
        from nacos_config import get_nacos_status, load_nacos_config
        load_nacos_config()
        _st = get_nacos_status()
        if _st["loaded"]:
            logger.info(
                f"Nacos 配置已导入应用 (dataId={_st['data_id']}, group={_st['group']}, "
                f"namespace={_st['namespace']}, keys={_st['top_keys']}, "
                f"listener={_st['listener']})"
            )
        else:
            logger.warning(
                f"Nacos 配置未导入（降级到环境变量/默认值）：{_st['last_error'] or '未知原因'}"
            )
    except Exception as e:
        logger.warning(f"Nacos 配置加载异常：{e}")
    try:
        init_db()
    except Exception as e:
        logger.warning(f"数据库初始化失败（{e}），服务将以降级模式启动")

    # 首次启动自动创建本地账号（admin/admin123、demo/demo123，幂等；
    # 密码可通过 ADMIN_INITIAL_PASSWORD / DEMO_INITIAL_PASSWORD 环境变量覆盖）
    try:
        from app.seed import seed as _seed_users
        _seed_users()
    except Exception as e:
        logger.warning(f"种子用户初始化失败（{e}），可手动执行 python -m app.seed")

    # ── 启动重活后台串行化（端口秒级可用的关键）──
    # uvicorn 在 lifespan yield 前不绑定端口：以下重活若同步执行会直接
    # 卡住 readiness（SQLite同步 O(N) PG 往返 / 知识库全量加载数秒~数十秒 /
    # 僵尸清理逐库读大 JSON / 向量库预热）。全部移入单个后台线程【串行】
    # 执行：既不阻塞端口绑定，又避免多线程同时打 PG/抢 GIL 的风暴。
    # 首请求兼容性：get_kb 首查有懒加载双检锁兜底；队列未就绪时落库走
    # enqueue_or_fallback 本地线程兜底；其余步骤本就是启动期自愈逻辑。
    import threading

    def _deferred_startup_tasks():
        import time as _t
        _t0 = _t.monotonic()

        def _step(name, fn):
            _s = _t.monotonic()
            try:
                fn()
                logger.info(f"[startup] {name} 完成（{_t.monotonic() - _s:.1f}s）")
            except Exception as e:
                logger.warning(f"[startup] {name} 失败（不影响服务）：{e}")

        # 1) 队列消费者（轻：Redis ping ≤2s，尽早消费积压任务）
        def _start_queue():
            import config as _cfg
            if _cfg.QUEUE_PERSIST_ENABLED:
                from infra.handlers import register_all_handlers
                from infra.queue import start_consumer
                register_all_handlers()
                start_consumer()
        _step("队列消费者启动", _start_queue)

        # 2) SQLite 降级数据同步（已判空短路 + 批量存在性检查）
        def _sync_sqlite():
            from app.database import sync_sqlite_to_polardb
            sync_sqlite_to_polardb()
        _step("SQLite→PolarDB 同步", _sync_sqlite)

        # 3) 知识库预加载（首查懒加载兜底，双检锁保证只加载一次）
        def _preload_kb():
            from retrieval.retriever import get_kb
            kb = get_kb()
            logger.info(
                f"知识库预加载完成：{len(kb.documents)} 标准 / "
                f"{len(kb.clause_index)} 条款 / {len(kb.table_index)} 表格"
            )
        _step("知识库预加载", _preload_kb)

        # 4) 僵尸构建状态清理（Pod OOM/重启遗留；_is_stale_building 阈值保护跨实例不误杀）
        def _cleanup_stale():
            from app.routers.knowledge_base import cleanup_stale_builds
            cleanup_stale_builds()
        _step("僵尸构建状态清理", _cleanup_stale)

        # 5) 冷启动预热（LLM 客户端/向量库/Redis 连接）
        def _warmup():
            import config as _cfg
            if _cfg.WARMUP_ON_STARTUP:
                _warmup_connections()
        _step("冷启动连接预热", _warmup)

        # 6) 图谱云端对齐 + 预热（活跃库）：云端恢复为流式写盘（内存恒定），
        #    解析在同一后台串行线程执行，与其他启动重活错峰，避免首请求
        #    阻塞等待数分钟大图下载/解析（问答卡死根因）；并发请求由
        #    get_kg 单飞锁 + try_get_kg 非阻塞降级保护，不会重复解析 OOM。
        def _prewarm_graph():
            from graph_rag import get_graph_json_path, get_kg
            from graph_rag.graph_kv import sync_graph_from_cloud
            # 本地缺失/版本落后 → 云端流式恢复；本地新于云端时护栏跳过
            # （下载通常已由 graph-cloud-align 线程提前完成，此处经恢复锁
            #   双检版本标记后短路，仅承担解析）
            sync_graph_from_cloud()
            if get_graph_json_path().exists():
                kg = get_kg()
                logger.info(
                    f"图谱预热完成: {kg.graph.number_of_nodes()} 节点 / "
                    f"{kg.graph.number_of_edges()} 边"
                )
                # 图谱就绪后顺手预建表格全文种子缓存，首查免全量扫描
                from graph_rag.graph_retriever import prewarm_table_seed_cache
                prewarm_table_seed_cache()
        _step("图谱云端对齐与预热", _prewarm_graph)

        logger.info(f"[startup] 后台启动任务全部完成（总耗时 {_t.monotonic() - _t0:.1f}s）")

    # ── 图谱云端对齐提前：纯网络 IO，与串行启动队列并行 ──
    # 冷启动图谱 JSON（数百 MB）云端恢复是图谱问答慢速窗口的最大头，
    # 原需等串行队列第 6 步才开始。此处第一时间独立线程执行（流式写盘、
    # 内存恒定），与 SQLite 同步/KB 预加载等并行；第 6 步的
    # sync_graph_from_cloud 会经恢复锁等待在途下载并双检版本标记后短路，
    # 解析仍留在串行线程（避免 GIL 风暴）。与 is_kg_available 后台恢复
    # 共用同一恢复锁，不会重复下载。
    def _early_graph_align():
        try:
            from graph_rag.graph_kv import sync_graph_from_cloud
            if sync_graph_from_cloud():
                logger.info("[startup] 图谱云端恢复已提前完成（并行下载）")
        except Exception as e:
            logger.warning(f"[startup] 图谱云端提前对齐失败（第6步重试）：{e}")

    threading.Thread(
        target=_early_graph_align, daemon=True, name="graph-cloud-align"
    ).start()

    threading.Thread(
        target=_deferred_startup_tasks, daemon=True, name="startup-deferred"
    ).start()
    logger.info("启动重活已转后台串行执行（端口绑定不再等待）")

    # ── 标准名映射预热（后台守护线程，不阻塞启动）──
    # 回答末尾的“标准编号 → 编号《完整标准名》”替换依赖封面页提取的映射表，
    # 构建需遍历全部标准（约 30 秒）。此处在启动时后台预热，确保部署后
    # 第一次回答即带完整标准名；构建期间若有查询进来，双检锁保证只构建一次。
    try:
        import threading

        def _prewarm_std_names():
            try:
                from knowledge_base.std_name_service import get_service
                svc = get_service()
                n = len(svc._ensure())
                logger.info(f"标准名映射预热完成：{n} 个标准")
            except Exception as e:
                logger.warning(f"标准名映射预热失败（首次回答将懒加载兜底）：{e}")

        threading.Thread(
            target=_prewarm_std_names, daemon=True, name="std-name-warmup"
        ).start()
        logger.info("标准名映射后台预热已启动")
    except Exception as e:
        logger.warning(f"标准名映射预热线程启动失败（不影响服务）：{e}")

    # ── keyword_index 后台预热（守护线程，不阻塞启动）──
    # BM25 倒排索引（~29万关键词）构建 CPU 密集，若推迟到首查会显著拖慢部署后
    # 第一次提问。此处在后台线程预建，通常在首个用户查询到达前即就绪；构建期间
    # 若有查询进来，双检锁保证只构建一次（见 hybrid_search.prewarm_keyword_index）。
    try:
        import config as _ki_cfg
        if _ki_cfg.WARMUP_KEYWORD_INDEX:
            import threading

            def _prewarm_keyword_index():
                try:
                    from retrieval.retriever import get_kb
                    from retrieval.hybrid_search import prewarm_keyword_index
                    _kb = get_kb()
                    prewarm_keyword_index(_kb)
                except Exception as e:
                    logger.warning(f"keyword_index 后台预热失败（首查将懒加载兜底）：{e}")

            threading.Thread(
                target=_prewarm_keyword_index, daemon=True, name="keyword-index-warmup"
            ).start()
            logger.info("keyword_index 后台预热已启动")
    except Exception as e:
        logger.warning(f"keyword_index 预热线程启动失败（不影响服务）：{e}")

    # ── 检索附属缓存后台预热（OTS 快照映射 + fileUrl 索引，守护线程不阻塞启动）──
    # 图片直链（ots_snapshot）与 fileUrl 的首请求需加载快照映射（内存→KV→全表扫）
    # 与 registry 签名索引；启动时后台预载，使部署后首次 /context、/query 即命中
    # 内存缓存，避免冷启动把 oss_url_attach / fileUrl 附加拖慢数秒。
    try:
        import threading

        def _prewarm_retrieval_caches():
            # 1) OTS 页面快照映射：懒加载（内存→KV→全表扫），预热后首查免扫表
            try:
                from knowledge_base.page_snapshot_service import _load_snapshot_map
                m = _load_snapshot_map()
                logger.info(f"OTS 快照映射预热完成：{len(m)} 个文档")
            except Exception as e:
                logger.warning(f"OTS 快照映射预热失败（首查将懒加载兜底）：{e}")
            # 2) fileUrl 签名索引：registry→源文件签名直链（60s TTL）预建
            try:
                from app.routers.knowledge_base import _build_file_url_index
                code_map, name_map = _build_file_url_index("")
                try:
                    from app.kb_registry import resolve_api_scope
                    active_id = resolve_api_scope("").id or ""
                except Exception:
                    active_id = ""
                if active_id:
                    _build_file_url_index(active_id)
                logger.info(
                    f"fileUrl 索引预热完成：code={len(code_map)} / name={len(name_map)}"
                )
            except Exception as e:
                logger.warning(f"fileUrl 索引预热失败（首查将懒加载兜底）：{e}")

        threading.Thread(
            target=_prewarm_retrieval_caches, daemon=True, name="retrieval-cache-warmup"
        ).start()
        logger.info("检索附属缓存后台预热已启动")
    except Exception as e:
        logger.warning(f"检索附属缓存预热线程启动失败（不影响服务）：{e}")

    # ── Wiki rank 本地文件启动校验（守护线程不阻塞启动）──
    # 每库 wiki 摘要压缩为本地 rank 小文件，路由排序/评分毫秒级读取；
    # 重启后逐库比对 PG manifest 逐文档 revision，增量补齐/改写本地文件，
    # 使部署后首次问答即命中本地缓存，免全量 slim 扫描（公网数秒~数十秒）。
    try:
        import threading

        def _prewarm_wiki_rank_files():
            try:
                from retrieval.wiki_store import prewarm_rank_files
                n = prewarm_rank_files()
                logger.info(f"Wiki rank 本地文件预热完成：{n} 个知识库")
            except Exception as e:
                logger.warning(f"Wiki rank 文件预热失败（首查将懒校验兜底）：{e}")

        threading.Thread(
            target=_prewarm_wiki_rank_files, daemon=True, name="wiki-rank-warmup"
        ).start()
        logger.info("Wiki rank 本地文件后台预热已启动")
    except Exception as e:
        logger.warning(f"Wiki rank 预热线程启动失败（不影响服务）：{e}")

    # ── 僵尸构建状态后台巡检（运行期线程异常退出的兜底清理） ──
    # （启动期一次性清理已移入上方 startup-deferred 后台线程）
    try:
        from app.routers.knowledge_base import start_zombie_build_sweeper
        start_zombie_build_sweeper()
    except Exception as e:
        logger.warning(f"僵尸构建巡检线程启动失败（不影响服务）：{e}")

    # （队列消费者 + 冷启动预热已移入上方 startup-deferred 后台线程）

    # ── OSS 签名 URL 自动刷新（后台线程内首次刷新 + 每 3 天） ──
    # 首次刷新也在线程内执行：全量 registry 重签名 + 大 JSON 写回 PG
    # 不再阻塞端口绑定；签名有效期 1 年，启动后晚几秒刷新无业务影响。
    _oss_refresh_thread = None
    try:
        from app.routers.knowledge_base import refresh_oss_urls
        import threading

        # 后台定时刷新（间隔可配置，默认 3 天；线程启动时立即刷一次）
        import config as _oss_cfg
        _OSS_REFRESH_INTERVAL = _oss_cfg.OSS_REFRESH_INTERVAL

        def _periodic_oss_refresh():
            import time
            while True:
                try:
                    r = refresh_oss_urls()
                    logger.info(f"OSS 签名刷新: {r}")
                except Exception as e:
                    logger.warning(f"OSS 签名刷新失败: {e}")
                time.sleep(_OSS_REFRESH_INTERVAL)

        _oss_refresh_thread = threading.Thread(
            target=_periodic_oss_refresh, daemon=True, name="oss-url-refresher"
        )
        _oss_refresh_thread.start()
    except Exception as e:
        logger.warning(f"OSS 签名自动刷新启动失败（可手动刷新）：{e}")

    # ── 内存监护：仅在线上容器内启动（cgroup 可用）；本地开发不启用 ──
    try:
        import os as _os
        from infra.memmon import start_mem_guard
        from infra.cache import clear_all_local
        from app.memory_guard import _in_container

        if _in_container():
            def _mem_action() -> None:
                # 高压自愈：清空进程内 L1 缓存（embedding/rerank/检索结果等大对象）
                try:
                    clear_all_local()
                except Exception as _e:
                    logger.warning(f"内存自愈-清空进程内缓存失败：{_e}")

            _mem_warn = float(_os.environ.get("HRRAG_MEM_WARN_GB", "6.0"))
            _mem_action_gb = float(_os.environ.get("HRRAG_MEM_ACTION_GB", "8.5"))
            _mem_interval = int(_os.environ.get("HRRAG_MEM_CHECK_SEC", "60"))
            start_mem_guard(
                interval_sec=_mem_interval,
                warn_gb=_mem_warn,
                action_gb=_mem_action_gb,
                tracemalloc_enabled=_os.environ.get("HRRAG_TRACEMALLOC", "0") == "1",
                on_action=_mem_action,
            )
            logger.info(
            f"内存监护已启动（warn={_mem_warn}GB / action={_mem_action_gb}GB / "
            f"间隔 {_mem_interval}s，超 action 水位自动清理进程内缓存）")
    except Exception as e:
        logger.warning(f"内存监护启动失败（不影响服务）：{e}")

    from retrieval.wiki_jobs import start_scheduler, stop_scheduler
    start_scheduler()
    try:
        yield
    finally:
        stop_scheduler()

    # ── 优雅关闭：停止消费者线程 ──
    try:
        from infra.queue import stop_consumer
        stop_consumer()
        logger.info("队列消费者已停止")
    except Exception:
        pass


def _warmup_connections() -> None:
    """冷启动预热：建立 LLM/向量库连接，避免首请求冷启动延迟"""
    import logging
    log = logging.getLogger("HrRAG.warmup")
    # 1. 预热 LLM 客户端单例
    try:
        from api.llm_client import get_client
        get_client()
        log.info("LLM 客户端已预热")
    except Exception as e:
        log.warning(f"LLM 客户端预热失败：{e}")
    # 2. 预热向量库连接（轻量探活：LIMIT 1 存在性检查，免 COUNT(*) 大表全扫）
    try:
        from vector_store import get_vector_store
        import config as _cfg
        from config import SIMPLE_RAG_COLLECTION
        main_store = get_vector_store(_cfg.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
        simple_store = get_vector_store(_cfg.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)
        main_store.probe()
        simple_store.probe()
        log.info(f"向量库连接已预热（backend={_cfg.VECTOR_STORE_BACKEND}）")
    except Exception as e:
        log.warning(f"向量库预热失败：{e}")
    # 3. 预热 Redis 缓存连接
    try:
        from infra.cache import is_redis_available
        if is_redis_available():
            log.info("Redis 缓存连接已预热")
        else:
            log.info("Redis 不可用，缓存将退化为进程内 LRU")
    except Exception as e:
        log.warning(f"Redis 预热失败：{e}")


app = FastAPI(
    title="Epistis API",
    description=(
        "非结构化标准文件知识问答系统（开源版）— 层次化检索 API\n\n"
        "## 服务地址\n\n"
        "默认本地部署：`http://localhost:8000`（docker-compose 或 start_server 脚本启动）。\n"
        "生产部署时替换为你的域名/反向代理地址，接口路径完全一致。\n\n"
        "## 核心场景\n\n"
        "1. **问答**：`POST /api/query`（同步，含 LLM 生成，建议客户端超时 300 秒）/ `POST /api/query/stream`（SSE 流式，"
        "配套 `POST /api/query/stream/cancel` 停止生成）；支持 `images` 多模态图片输入（最多 4 张，先经视觉模型改写为检索问题再作答）\n"
        "2. **仅检索上下文（调用方自带 LLM）**：`POST /api/kb/context`，不经过 LLM，响应快且不消耗模型调用；"
        "`POST /api/kb/recall` 返回 Top-K 结构化候选\n"
        "3. **Wiki 文件路由**：`enable_wiki_routing` / `document_codes` 缺省跟随系统设置（管理开关开启后默认走 Wiki）；"
        "显式启用或传文件白名单须同时显式传有效 `kb_id`。命中时响应含 `routing` 路由元信息，"
        "触发章节层级智能二次召回时另含 `agentic_recall` 轨迹；轻量选档用 `POST /api/kb/route`（不检索答案）\n"
        "4. **知识库缺少相关文档时**：`POST /api/kb/upload`（multipart，`auto_build=true`）上传并构建；"
        "配置 OSS 后可用 `POST /api/kb/upload-url` 传直链、`POST /api/kb/oss/list` → "
        "`POST /api/kb/oss/import` → `GET /api/kb/oss/import/status` 批量导入；"
        "单文档用 `GET /api/kb/documents?search=<code>` 轮询 `parse_status` 至 `completed` → 再提问\n"
        "5. **文件清单与模型列表**：`GET /api/kb/files?kb_id=xx` 返回全部文件名与下载链接；"
        "`GET /api/profile-info` 公开返回可用 LLM 模型列表（供 `llm_model` 入参选择）\n\n"
        "## 鉴权方式（本地账号 + Bearer Token）\n\n"
        "开源版默认使用**本地账号**（首次启动自动创建 `admin/admin123`、`demo/demo123`，"
        "可通过环境变量 `ADMIN_INITIAL_PASSWORD` / `DEMO_INITIAL_PASSWORD` 覆盖，生产部署请务必修改）。"
        "所有 `/api/*` 接口均需携带 Bearer Token（默认有效期 24 小时）。\n\n"
        "### 在 Swagger UI 中鉴权（推荐）\n\n"
        "1. 点击页面右上角 **Authorize** 按钮\n"
        "2. 在 **username** / **password** 中输入本地账号（如 `admin` / `admin123`）\n"
        "3. 点击 **Authorize**，系统验证后签发 JWT\n"
        "4. 授权成功后，所有「Try it out」请求自动携带 `Authorization: Bearer <token>` 头\n\n"
        "### 程序化调用\n\n"
        "```bash\n"
        "# 1. 获取 Token（注意为 form 表单格式而非 JSON）\n"
        "curl -X POST http://localhost:8000/api/auth/token \\\n"
        "  -d 'username=admin&password=admin123' \\\n"
        "  -H 'Content-Type: application/x-www-form-urlencoded'\n"
        "\n"
        "# 2. 调用业务接口\n"
        "curl http://localhost:8000/api/query \\\n"
        "  -H 'Authorization: Bearer <access_token>' \\\n"
        "  -H 'Content-Type: application/json' \\\n"
        "  -d '{\"query\":\"PVC-U 管材公称外径有哪些规格？\"}'\n"
        "```\n\n"
        "### 注意事项\n\n"
        "- 首次使用需在管理后台「模型配置」中填入 LLM API Key（默认适配阿里云百炼 compatible-mode）\n"
        "- 新建账号默认 **user** 权限；管理员权限需在管理后台手动提升\n"
        "- ENV=UAT/PRO 时 API 配置方案固定（UAT→uat / PRO→pro），本地环境可自由切换\n"
        "- 构建为异步过程：上传后需轮询 `parse_status == completed` 后方可对文档提问"
    ),
    version="2.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# 大载荷压缩：日志导出/评测导入（万条级、含检索上下文）响应体积大，
# GZip 对文本压缩率高，显著降低传输体积与浏览器解析压力，保证服务稳定。
app.add_middleware(GZipMiddleware, minimum_size=1024)

app.include_router(auth.router, prefix="/api/auth")
app.include_router(conversations.router, prefix="/api/conversations")
app.include_router(query.router, prefix="/api")
app.include_router(traces.router, prefix="/api")
app.include_router(admin.router, prefix="/api")
app.include_router(permissions.router, prefix="/api")
app.include_router(model_config.router, prefix="/api")
app.include_router(prompts.router, prefix="/api")
app.include_router(knowledge_base.router, prefix="/api/kb")
app.include_router(wiki.router, prefix="/api")
app.include_router(eval_router.router, prefix="/api")
app.include_router(case_gen.router, prefix="/api")
app.include_router(graph_rag_router.router, prefix="/api/graph")


@app.get("/", include_in_schema=False)
def root():
    if _frontend_dist.is_dir():
        from fastapi.responses import FileResponse
        # index.html 不缓存：前端重新构建后刷新即加载新 hash 资源（曾致新设置卡片不显示）
        return FileResponse(_frontend_dist / "index.html", headers={"Cache-Control": "no-cache"})
    return {"message": "HrRAG API", "frontend": "http://localhost:5173", "docs": "/docs"}


@app.get("/api/health", response_model=HealthResponse, summary="健康检查")
def api_health():
    try:
        from retrieval.retriever import get_kb
        kb = get_kb()
        return HealthResponse(
            status="ok",
            kb_loaded=True,
            standards_count=len(kb.documents),
            clauses_count=len(kb.clause_index),
            tables_count=len(kb.table_index),
        )
    except Exception:
        return HealthResponse(status="degraded", kb_loaded=False)


@app.get("/api/info", response_model=InfoResponse, summary="知识库统计")
def api_info():
    from retrieval.retriever import get_kb

    try:
        kb = get_kb()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"知识库未加载：{e}")

    standards = []
    for code, std in kb.documents.items():
        standards.append(StandardInfo(
            code=code,
            title=std.title,
            category=std.category or "",
            clause_count=len(std.clauses),
            table_count=len(std.tables),
            page_count=std.page_count,
        ))

    vector_count = 0
    simple_rag_count = 0
    try:
        from vector_store import get_vector_store
        import config
        from config import SIMPLE_RAG_COLLECTION
        main_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
        simple_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)
        vector_count = main_store.count()
        simple_rag_count = simple_store.count()
    except Exception:
        pass

    return InfoResponse(
        standards=standards,
        total_clauses=len(kb.clause_index),
        total_tables=len(kb.table_index),
        total_routes=len(kb.attribute_routes),
        vector_count=vector_count,
        simple_rag_count=simple_rag_count,
        vector_store_backend=config.VECTOR_STORE_BACKEND,
    )


@app.get("/api/standards", response_model=list[StandardInfo], summary="标准列表")
def api_standards():
    from retrieval.retriever import get_kb

    try:
        kb = get_kb()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"知识库未加载：{e}")

    return [
        StandardInfo(
            code=code,
            title=std.title,
            category=std.category or "",
            clause_count=len(std.clauses),
            table_count=len(std.tables),
            page_count=std.page_count,
        )
        for code, std in kb.documents.items()
    ]


# ──────────────────── 静态文件服务（前端构建产物） ─────────────────────────
_frontend_dist = Path(__file__).parent.parent / "frontend" / "dist"
if _frontend_dist.is_dir():
    from fastapi.responses import FileResponse

    # 挂载静态资源（js/css/图片等）
    app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        """SPA fallback：所有非 API 路径返回 index.html"""
        file_path = _frontend_dist / full_path
        if file_path.is_file():
            if file_path.name == "index.html":
                return FileResponse(file_path, headers={"Cache-Control": "no-cache"})
            return FileResponse(file_path)
        return FileResponse(_frontend_dist / "index.html", headers={"Cache-Control": "no-cache"})


def main():
    parser = argparse.ArgumentParser(description="HrRAG API Server")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8000, help="端口（默认 8000）")
    parser.add_argument("--workers", type=int, default=1 if sys.platform == "win32" else 4, help="工作进程数（Windows 默认 1，Linux 默认 4）")
    parser.add_argument("--reload", action="store_true", help="开发模式（热重载）")
    args = parser.parse_args()

    logger.info(f"启动 HrRAG API Server → http://{args.host}:{args.port}")
    logger.info(f"API 文档: http://{args.host}:{args.port}/docs")
    if _frontend_dist.is_dir():
        logger.info(f"前端已构建: http://{args.host}:{args.port}/")
    else:
        logger.info(f"前端开发: http://localhost:5173 (需 cd frontend && npm run dev)")

    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        workers=args.workers if not args.reload else 1,
        reload=args.reload,
        log_level="info",
        use_colors=False,  # 禁用颜色输出，解决 Windows 乱码
        # 不使用 uvicorn 自带日志配置：其 access/error 日志器默认同步写控制台，
        # 高频轮询下每次请求都阻塞事件循环。置 None 后 uvicorn 日志器传播到
        # 根日志器，被上方 _enable_async_logging 的 QueueHandler 异步接管。
        log_config=None,
    )

    
if __name__ == "__main__":
    main()
