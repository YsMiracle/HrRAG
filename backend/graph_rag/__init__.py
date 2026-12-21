"""
GraphRAG — 知识图谱检索增强模块
=================================
独立于主检索管线（retrieval/），提供基于知识图谱的问答能力。

核心组件：
  - kg_store.py        : KnowledgeGraph 类（NetworkX 封装 + JSON 持久化）
  - kg_builder.py      : 图谱构建（PageIndex 结构化构图 + LLM 补充抽取）
  - graph_retriever.py : 图遍历检索（种子实体 → 多跳扩展 → 关联条款/表格）
  - graph_query.py     : 图谱问答（检索 + LLM 生成，支持流式）
  - llm_extractor.py   : LLM 实体关系抽取

使用方式：
  from graph_rag import get_kg
  kg = get_kg()  # 懒加载图谱单例
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graph_rag.kg_store import KnowledgeGraph

logger = logging.getLogger(__name__)

# ── 图谱数据目录 ──
GRAPH_DATA_DIR = Path(__file__).parent.parent / "data" / "graph_rag"


def get_graph_json_path() -> Path:
    """图谱 JSON 路径（按 embedding 版本隔离）：
    knowledge_graph.json（v3）/ knowledge_graph_v4.json（v4）。
    运行时求值，随 active profile 的 embedding 版本切换；不能用模块级常量快照。
    """
    from config import get_embed_version_suffix
    return GRAPH_DATA_DIR / f"knowledge_graph{get_embed_version_suffix()}.json"

# ── 图谱缓存（按「版本文件路径」隔离）──
# 原实现为单实例 _kg + _kg_mtime：切换 embedding 版本时
# config.reset_version_scoped_caches() 会清空它，导致下次 get_kg() 重新解析
# 整份 JSON（v3 208 万行≈39s，v4 839 万行更久），来回切换反复重载、体验极差。
# 改为按图谱文件路径缓存多份实例：不同版本天然隔离（key 为各自路径），
# 切换命中缓存零解析；同一版本文件更新由 mtime 校验触发重载，正确性不变。
# _MAX_CACHED_GRAPHS 限制同时驻留份数，防止内存无限增长（默认缓存 v3/v4 两份）。
_MAX_CACHED_GRAPHS = max(1, int(os.environ.get("GRAPH_MAX_CACHED", "2")))
_kg_cache: dict[str, tuple[KnowledgeGraph, float]] = {}
_kg_cache_order: list[str] = []  # LRU 顺序：最久未用在前

# 缓存体积预算（按图谱源文件字节数计）：数百 MB 大图解析后驻留内存
# 可达数 GB，两份大图同时驻留会直接撞穿容器内存上限（OOMKilled 根因之一）。
# 超预算时从 LRU 最旧开始淘汰，但至少保留最新一份（当前请求正在用）。
_GRAPH_CACHE_BUDGET_BYTES = max(64, int(os.environ.get("GRAPH_CACHE_BUDGET_MB", "600"))) * 1024 * 1024

# 单飞锁（按图谱路径隔离）：大图解析耗时数分钟且峰值内存数 GB，
# 并发请求若无锁会各自同时解析同一份 602MB JSON → 内存 ×N → OOM。
# 双检锁保证同一图谱全进程只解析一次，后来者等锁后直接命中缓存。
_kg_load_locks: dict[str, threading.Lock] = {}
_kg_locks_guard = threading.Lock()
# 后台加载中的图谱路径（try_get_kg 非阻塞取图用，防重复起线程）
_kg_background_loading: set[str] = set()
# 后台云端恢复在途的图谱路径（is_kg_available 非阻塞触发用，防重复起线程）
_graph_align_inflight: set[str] = set()


def _spawn_graph_thread(target, name: str) -> None:
    """起后台图谱线程并继承调用方 contextvars（kb_scope_override 等）。
    裸 threading.Thread 不继承 contextvar：定向浏览指定库时后台加载会
    错落到全局活跃库图谱；copy_context 保证后台与请求同作用域。"""
    import contextvars
    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(target,), daemon=True, name=name).start()


def _kg_path_lock(path_key: str) -> threading.Lock:
    with _kg_locks_guard:
        lk = _kg_load_locks.get(path_key)
        if lk is None:
            lk = threading.Lock()
            _kg_load_locks[path_key] = lk
        return lk

# 向后兼容别名（历史代码 / config.reset_version_scoped_caches 可能引用）
_kg: KnowledgeGraph | None = None
_kg_mtime: float = 0.0


def _kg_cache_get(path_key: str) -> tuple[KnowledgeGraph, float] | None:
    """按路径取缓存，命中则移到 LRU 末端（最近使用）。"""
    hit = _kg_cache.get(path_key)
    if hit is not None:
        if path_key in _kg_cache_order:
            _kg_cache_order.remove(path_key)
        _kg_cache_order.append(path_key)
    return hit


def _kg_cache_put(path_key: str, kg: KnowledgeGraph, mtime: float) -> None:
    """写入缓存，超出份数/体积预算时淘汰最久未用的图谱。"""
    _kg_cache[path_key] = (kg, mtime)
    if path_key in _kg_cache_order:
        _kg_cache_order.remove(path_key)
    _kg_cache_order.append(path_key)
    while len(_kg_cache_order) > _MAX_CACHED_GRAPHS:
        oldest = _kg_cache_order.pop(0)
        _kg_cache.pop(oldest, None)
    # 体积预算：大图（如 602MB all_labels）解析后驻留数 GB，与其他大图
    # 共存会 OOM；超预算时从最旧开始淘汰，至少保留最新一份
    while len(_kg_cache_order) > 1:
        total = 0
        for p in _kg_cache_order:
            try:
                total += os.path.getsize(p)
            except OSError:
                pass
        if total <= _GRAPH_CACHE_BUDGET_BYTES:
            break
        oldest = _kg_cache_order.pop(0)
        _kg_cache.pop(oldest, None)
        logger.info(f"图谱缓存超体积预算，淘汰: {Path(oldest).name}")


def invalidate_kg_cache(path: str | None = None) -> None:
    """失效图谱缓存：path=None 清空全部；否则仅清指定路径。

    图谱重建后文件 mtime 变化，get_kg() 会自动重载，通常无需手动调用；
    此函数用于「文件被覆盖但 mtime 未变」等需要强制刷新的场景。
    """
    global _kg, _kg_mtime
    if path is None:
        _kg_cache.clear()
        _kg_cache_order.clear()
    else:
        _kg_cache.pop(path, None)
        if path in _kg_cache_order:
            _kg_cache_order.remove(path)
    _kg = None
    _kg_mtime = 0.0


def get_kg() -> KnowledgeGraph:
    """懒加载知识图谱（按版本路径缓存 + 单飞锁）。

    首次访问某版本时从 JSON 加载并缓存；后续访问命中缓存（零解析），
    文件变化（mtime 不同）时自动重载该版本。切换 embedding 版本时
    各版本独立缓存、互不覆盖，来回切换不再反复解析大 JSON。
    加载前先与云端 KV 对齐（本地缺失/版本落后时自动从云端恢复）。
    图谱文件不存在且云端无数据时抛出 FileNotFoundError。

    并发安全：同一图谱的解析由路径级单飞锁串行化，并发请求只有
    一个线程真正解析（数百 MB 大图峰值内存数 GB，重复解析会 OOM），
    其余等锁后直接命中缓存。延迟敏感链路（问答主链路）请用
    try_get_kg() 非阻塞取图，避免阻塞等待大图解析。
    """
    global _kg, _kg_mtime

    graph_path = get_graph_json_path()
    # 云端同步：本地文件缺失或版本落后时从 KV 恢复（KV 不可用时静默降级）
    try:
        from graph_rag.graph_kv import sync_graph_from_cloud
        sync_graph_from_cloud()
    except Exception as e:
        logger.debug(f"图谱云端同步检查失败（降级本地文件）: {e}")

    if not graph_path.exists():
        raise FileNotFoundError(
            f"知识图谱文件不存在：{graph_path}\n"
            "请先通过管理后台或 API 触发图谱构建。"
        )

    path_key = str(graph_path)
    current_mtime = graph_path.stat().st_mtime

    # 命中按版本缓存且文件未变 → 直接返回，切换版本来回零重载
    cached = _kg_cache_get(path_key)
    if cached is not None and cached[1] == current_mtime:
        _kg, _kg_mtime = cached[0], cached[1]
        return cached[0]

    # 单飞锁：同一图谱全进程只解析一次（双检锁，等锁期间他人可能已完成）
    with _kg_path_lock(path_key):
        current_mtime = graph_path.stat().st_mtime
        cached = _kg_cache_get(path_key)
        if cached is not None and cached[1] == current_mtime:
            _kg, _kg_mtime = cached[0], cached[1]
            return cached[0]

        from graph_rag.kg_store import KnowledgeGraph
        logger.info(f"加载知识图谱: {graph_path}")
        _t = time.time()
        new_kg = KnowledgeGraph.from_json(path_key)
        _kg_cache_put(path_key, new_kg, current_mtime)
        _kg, _kg_mtime = new_kg, current_mtime
        logger.info(
            f"知识图谱已加载: {new_kg.graph.number_of_nodes()} 节点, "
            f"{new_kg.graph.number_of_edges()} 边, "
            f"{len(new_kg.communities)} 社区, 耗时 {time.time() - _t:.1f}s"
        )
        return new_kg


def try_get_kg() -> KnowledgeGraph | None:
    """非阻塞取图（问答主链路等延迟敏感路径专用）。

    缓存命中 → 立即返回；未就绪（首次加载/云端恢复中/文件缺失）→
    后台线程触发「云端对齐 + 解析」（单飞锁保证不重复解析），本次
    立即返回 None，调用方降级（如图谱通道跳过、仅文档通道回答），
    绝不让用户请求阻塞等待数分钟的大图下载/解析。
    后台加载完成后，后续请求自动命中缓存走完整图谱链路。
    """
    global _kg, _kg_mtime
    graph_path = get_graph_json_path()
    path_key = str(graph_path)
    try:
        if graph_path.exists():
            mtime = graph_path.stat().st_mtime
            cached = _kg_cache_get(path_key)
            if cached is not None and cached[1] == mtime:
                _kg, _kg_mtime = cached[0], cached[1]
                return cached[0]
    except OSError:
        pass
    if path_key in _kg_background_loading:
        return None  # 已有后台加载在途，不重复起线程
    _kg_background_loading.add(path_key)

    def _bg_load():
        try:
            get_kg()  # 内含云端对齐 + 单飞锁解析
        except Exception as e:
            logger.warning(f"图谱后台加载失败（问答降级文档通道）: {e}")
        finally:
            _kg_background_loading.discard(path_key)

    _spawn_graph_thread(_bg_load, f"graph-load-{graph_path.stem}")
    logger.info(f"图谱未就绪，已转后台加载（本次请求降级）: {graph_path.name}")
    return None


def is_kg_available() -> bool:
    """检查知识图谱是否可用（本地文件存在且非空）。

    本地缺失时仅触发后台云端恢复并立即返回 False——绝不在请求线程
    同步等待数百 MB 分片下载（冷启动 /graph/status 等接口阻塞数分钟
    → 网关超时 503 的根因）；后台恢复完成后后续调用自然返回 True。
    恢复在途锁＋版本标记双检保证与启动预热不重复下载。
    """
    graph_path = get_graph_json_path()
    try:
        if graph_path.exists() and graph_path.stat().st_size > 10:
            return True
    except OSError:
        pass
    path_key = str(graph_path)
    if path_key not in _graph_align_inflight and path_key not in _kg_background_loading:
        _graph_align_inflight.add(path_key)

        def _bg_align():
            try:
                from graph_rag.graph_kv import sync_graph_from_cloud
                sync_graph_from_cloud(force=True)
            except Exception as e:
                logger.warning(f"图谱后台云端恢复失败: {e}")
            finally:
                _graph_align_inflight.discard(path_key)

        _spawn_graph_thread(_bg_align, f"graph-align-{graph_path.stem}")
        logger.info(f"本地图谱缺失，已转后台云端恢复（本次请求不阻塞）: {graph_path.name}")
    return False
