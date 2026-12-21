"""
GraphRAG API 路由
=================
图谱管理 + 图谱问答 + 文档管理 + 构建配置接口，注册到 server.py：
  app.include_router(graph_rag_router.router, prefix="/api/graph")
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.deps import get_current_user, require_admin
from app.models import User

logger = logging.getLogger(__name__)
router = APIRouter(tags=["graph_rag"])


# ════════════════════════════════════════════════════════════════════════════
#  请求/响应模型
# ════════════════════════════════════════════════════════════════════════════

class GraphQueryRequest(BaseModel):
    query: str
    conversation_id: str | None = None
    model: str | None = None
    images: list[str] | None = None  # 用户上传图片（多模态问答）：data URI / http(s) 直链 / 裸 base64，最多 4 张
    # Wiki 路由接入（契约对齐主 Chat）：显式 document_codes 硬隔离；
    # enable_wiki_routing=True 走软路由引导；均缺省时保持全图检索（原行为）
    kb_id: str | None = None
    enable_wiki_routing: bool | None = None
    document_codes: list[str] | None = None


def _graph_doc_scope(req: GraphQueryRequest) -> dict | None:
    """Wiki 路由范围 → 图谱 doc_scope；未启用 Wiki 时返回 None（全图检索）。

    复用 wiki_router 路由决策（显式码校验/软路由选档），但不做受限检索预取
    （图谱通道正文回源 PageIndex，不消费文档候选池）。
    歧义路由不阻断图谱问答：无选中文档 → 无引导，保持全图检索。
    """
    if req.document_codes is None and req.enable_wiki_routing is not True:
        return None
    from app.routers.wiki import services
    from app.kb_registry import get_active_id
    from retrieval.wiki_contracts import WikiError
    try:
        kb_id = str(req.kb_id or "").strip() or get_active_id()
        service = services(kb_id)
        route = service.route(req.query, req.enable_wiki_routing is not False, req.document_codes)
    except WikiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.reason) from exc
    return {
        "codes": list(route.codes) if route.codes else None,
        "reference_codes": [d.get("code") for d in
                            (route.routing.get("selected_documents") or []) if d.get("code")],
    }


class GraphBuildRequest(BaseModel):
    mode: str = "structured_only"  # structured_only | full
    doc_codes: list[str] | None = None  # None=全量，列表=指定文档
    kb_id: str | None = None  # 定向构建指定库（不切换全局活跃库）；空=活跃库
    model: str | None = None  # 按次覆盖 LLM 抽取模型：None=跟随全局配置，''=系统默认
    force: bool = False  # True=忽略现有图谱从零重建；默认自动增量维护（仅新增/变更/删除文档）


def _maybe_rewrite_image_query(req: GraphQueryRequest) -> str:
    """多模态前置改写：有图时先调视觉模型把图片＋文字整合为检索问题。

    改写成功时直接更新 req.query（Wiki 路由/图遍历检索/生成均使用改写后问题），
    返回原始提问文本（用户消息落库保留原文）；无图或改写失败时返回 req.query 原值。
    """
    from api.llm_client import derive_image_query, normalize_user_images
    import config as _cfg
    original_query = req.query
    user_images = normalize_user_images(req.images)
    if user_images:
        _cfg.get_active_profile()
        _img_q = derive_image_query(req.query, user_images, model=_cfg.resolve_model_id(req.model))
        if _img_q and _img_q != req.query:
            req.query = _img_q
            logger.info(f"[image_query] 图片理解生成检索问题(graph): {_img_q[:80]}")
    return original_query


class ConversationCreate(BaseModel):
    title: str | None = None


class ConversationUpdate(BaseModel):
    title: str


# ════════════════════════════════════════════════════════════════════════════
#  图谱管理接口
# ════════════════════════════════════════════════════════════════════════════

@router.get("/status")
def graph_status(kb_id: str | None = None, user: User = Depends(get_current_user)):
    """图谱状态（是否已构建、节点/边/社区数、构建时间）；kb_id 定向浏览指定库"""
    from config import kb_scope_override
    from graph_rag import is_kg_available, get_graph_json_path

    with kb_scope_override(kb_id):
        if not is_kg_available():
            return {"built": False, "message": "知识图谱尚未构建"}

        try:
            import os
            graph_path = get_graph_json_path()
            stat = graph_path.stat()
            # 快速路径：只读 stats（进程缓存 / sidecar / 尾段提取），
            # 不整文件 json.load —— 概况接口毫秒级返回，完整图谱另行加载
            from graph_rag.graph_overview import read_graph_stats_fast
            stats = read_graph_stats_fast(graph_path)
            if stats is None:
                # 降级兜底：旧格式文件尾段提取失败时才整文件读取
                with open(graph_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                stats = data.get("stats", {})
                # 兜底：如果 stats 缺少 total_nodes（旧版本保存的文件），从实际数据计算
                if "total_nodes" not in stats:
                    nodes_list = data.get("nodes", [])
                    edges_list = data.get("edges", [])
                    comms = data.get("communities", {})
                    from collections import defaultdict
                    type_dist: dict = defaultdict(int)
                    for n in nodes_list:
                        type_dist[n.get("type", "Unknown")] += 1
                    stats = {
                        **stats,
                        "total_nodes": len(nodes_list),
                        "total_edges": len(edges_list),
                        "total_communities": len(comms),
                        "node_type_distribution": dict(type_dist),
                        "connected_components": 1,  # 近似值
                    }
            return {
                "built": True,
                "total_nodes": stats.get("total_nodes", 0),
                "total_edges": stats.get("total_edges", 0),
                "total_communities": stats.get("total_communities", 0),
                "node_type_distribution": stats.get("node_type_distribution", {}),
                "edge_type_distribution": stats.get("edge_type_distribution", {}),
                "connected_components": stats.get("connected_components", 0),
                "top_degree_nodes": stats.get("top_degree_nodes", []),
                "built_at": stats.get("built_at", ""),
                "build_mode": stats.get("build_mode", ""),
                "file_size": stat.st_size,
                "file_mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            }
        except Exception as e:
            return {"built": False, "message": f"图谱文件读取失败: {e}"}


@router.post("/build")
def trigger_build(
    req: GraphBuildRequest,
    user: User = Depends(get_current_user),
):
    """触发图谱构建（后台线程）；req.kb_id 定向构建指定库（不切换全局活跃库）；
    req.model 按次覆盖 LLM 抽取模型（不改动管理员全局默认配置）；
    默认自动增量维护：已有图谱且未指定 doc_codes 时仅处理新增/变更/删除文档，
    req.force=True 才从零重建整图"""
    from config import kb_scope_override
    from graph_rag.kg_builder import get_build_state, build_graph

    state = get_build_state()
    if state["running"]:
        return {"ok": False, "message": "图谱正在构建中，请勿重复触发"}

    # 按次模型校验：选项与管理员后台同源（get_param_meta 按 profile 动态注入）
    if req.model:
        from graph_rag.graph_build_config import get_param_meta
        opts = [o.get("value") for o in
                get_param_meta().get("graph_llm_model", {}).get("options", [])]
        if opts and req.model not in opts:
            raise HTTPException(status_code=400, detail=f"未知构建模型: {req.model}")

    scope_kb = (req.kb_id or "").strip()

    def _run():
        try:
            # 后台线程不继承请求 contextvar：显式重建作用域，
            # 使构建读取/保存/云端 KV 全部落到目标库后缀
            with kb_scope_override(scope_kb):
                build_graph(mode=req.mode, doc_codes=req.doc_codes,
                            llm_model=req.model, force=req.force)
        except Exception as e:
            logger.exception("后台构建失败")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return {"ok": True, "message": f"图谱构建已启动（mode={req.mode}）"}


@router.get("/build/status")
def build_status(user: User = Depends(get_current_user)):
    """构建进度"""
    from graph_rag.kg_builder import get_build_state
    return get_build_state()


@router.post("/build/pause")
def build_pause(user: User = Depends(get_current_user)):
    from graph_rag.kg_builder import pause_build
    pause_build()
    return {"ok": True}


@router.post("/build/resume")
def build_resume(user: User = Depends(get_current_user)):
    from graph_rag.kg_builder import resume_build
    resume_build()
    return {"ok": True}


@router.post("/build/terminate")
def build_terminate(user: User = Depends(get_current_user)):
    from graph_rag.kg_builder import cancel_build
    cancel_build()
    return {"ok": True}


@router.get("/stats")
def graph_stats(kb_id: str | None = None, user: User = Depends(get_current_user)):
    """图谱统计（节点类型分布、边类型分布、度数 Top-20、社区列表）"""
    from config import kb_scope_override
    from graph_rag import try_get_kg, is_kg_available

    with kb_scope_override(kb_id):
        if not is_kg_available():
            return {"error": "知识图谱尚未构建"}

        kg = try_get_kg()
        if kg is None:
            # 解析在途（冷启动预热/首次访问）：非阻塞返回 loading，前端轮询
            return {"loading": True}
        stats = kg.get_stats()
        island_stats = kg.get_island_stats()
        return {
            **stats,
            "island_stats": island_stats,
            "communities": [
                {"id": cid, "size": len(members), "sample": members[:10]}
                for cid, members in kg.communities.items()
            ],
        }


@router.get("/data")
def graph_data(kb_id: str | None = None, user: User = Depends(get_current_user)):
    """图谱完整数据（nodes + edges + communities，供前端可视化）；kb_id 定向浏览指定库"""
    from config import kb_scope_override
    from graph_rag import try_get_kg, is_kg_available

    with kb_scope_override(kb_id):
        if not is_kg_available():
            return {"error": "知识图谱尚未构建"}

        kg = try_get_kg()
        if kg is None:
            # 大图解析在途：立即返回 loading（前端 3s 轮询），绝不阻塞请求
            # 等单飞锁数分钟 → 网关超时 503（冷启动图谱页报错根因）
            return {"loading": True, "nodes": [], "edges": [], "communities": []}
        return kg.to_visualization_data()


@router.get("/search")
def search_entities(
    q: str = "",
    type: str | None = None,
    limit: int = 20,
    kb_id: str | None = None,
    user: User = Depends(get_current_user),
):
    """实体搜索（按名称/类型模糊搜索）；kb_id 定向浏览指定库"""
    from config import kb_scope_override
    from graph_rag import try_get_kg, is_kg_available

    with kb_scope_override(kb_id):
        if not is_kg_available():
            return {"results": [], "error": "知识图谱尚未构建"}

        kg = try_get_kg()
        if kg is None:
            return {"results": [], "loading": True}
        if not q:
            return {"results": []}
        return {"results": kg.search_nodes(q, node_type=type or None, limit=limit)}


@router.get("/entity/{name:path}")
def entity_detail(name: str, kb_id: str | None = None, user: User = Depends(get_current_user)):
    """实体详情（属性、邻居、所属社区）；kb_id 定向浏览指定库"""
    from config import kb_scope_override
    from graph_rag import try_get_kg, is_kg_available

    with kb_scope_override(kb_id):
        if not is_kg_available():
            return {"error": "知识图谱尚未构建"}

        kg = try_get_kg()
        if kg is None:
            return {"loading": True}
        info = kg.get_node_info(name)
        if not info:
            # 模糊搜索兜底
            results = kg.search_nodes(name, limit=1)
            if results:
                info = kg.get_node_info(results[0]["id"])

        if not info:
            return {"error": f"实体 '{name}' 不存在"}

        # 补充社区归属
        for cid, members in kg.communities.items():
            if name in members:
                info["community_id"] = cid
                info["community_size"] = len(members)
                break

        return info


# ════════════════════════════════════════════════════════════════════════════
#  图谱问答接口
# ════════════════════════════════════════════════════════════════════════════

@router.post("/query")
def graph_query_sync(
    req: GraphQueryRequest,
    user: User = Depends(get_current_user),
):
    """GraphRAG 同步问答"""
    from config import kb_scope_override
    from graph_rag.graph_query import graph_query

    original_query = _maybe_rewrite_image_query(req)
    with kb_scope_override(req.kb_id):
        result = graph_query(req.query, model=req.model, images=req.images,
                             doc_scope=_graph_doc_scope(req))
    # 多模态：记录图片理解得到的检索问题（溯源展示用）
    if req.query != original_query:
        result["image_query"] = req.query
    return result


@router.post("/query/stream")
def graph_query_stream(
    req: GraphQueryRequest,
    user: User = Depends(get_current_user),
):
    """GraphRAG 流式问答（SSE）"""
    from config import kb_scope_override
    from graph_rag.graph_query import graph_query_stream

    # 多模态前置改写须在路由解析前完成（Wiki 路由决策消费 req.query）
    original_query = _maybe_rewrite_image_query(req)
    # 路由解析在响应开始前完成：Wiki 契约错误以 HTTPException 同形返回
    doc_scope = _graph_doc_scope(req)

    def event_stream():
        # 多模态：前置改写产出的检索问题即时提示（用户可见图片理解结果）
        if req.query != original_query:
            yield f"data: {json.dumps({'type': 'searching', 'message': f'🖼️ 已结合图片内容生成检索问题：{req.query}'}, ensure_ascii=False)}\n\n".encode("utf-8")
        # SSE 生成器在独立线程迭代：作用域须在生成器内部重建
        with kb_scope_override(req.kb_id):
            yield from graph_query_stream(
                question=req.query,
                model=req.model,
                conversation_id=req.conversation_id,
                user_id=user.id,
                images=req.images,
                doc_scope=doc_scope,
                display_question=original_query,
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream; charset=utf-8",
        },
    )


# ════════════════════════════════════════════════════════════════════════════
#  文档管理接口
# ════════════════════════════════════════════════════════════════════════════

class GraphBatchRebuildRequest(BaseModel):
    codes: list[str] = []


# ── 批量重建状态（模块级） ──
_batch_rebuild_state: dict = {
    "running": False, "total": 0, "done": 0, "failed": 0,
    "current": "", "logs": [], "started_at": "", "finished_at": "",
    "paused": False, "cancelled": False,
}


@router.get("/documents")
def list_documents(
    search: str = "",
    page: int = 1,
    page_size: int = 50,
    sort_key: str = "",
    sort_asc: bool = True,
    kb_id: str | None = None,
    user: User = Depends(get_current_user),
):
    """图谱构建管理文档列表：与主 KB 文档管理同源（registry + doc_meta），
    状态列展示图谱构建状态（已构建/未构建/未解析）。kb_id 定向指定库。

    图谱构建复用主 KB 已解析的 PageIndex 数据，不再维护独立文件列表；
    解析/上传在文档管理页操作，本页仅负责入图构建与移出。
    """
    from pathlib import Path
    from config import kb_scope_override
    from app.routers.knowledge_base import (
        _load_registry_scoped, _load_doc_meta_scoped, _doc_meta_entry,
    )

    # 图谱已入图索引按请求级作用域定向；registry/doc_meta 必须用显式 kb_id
    # 的 scoped 读取（_load_registry 的归属过滤 owner 取全局活跃库，
    # 请求级 scope 下 sfx 与 owner 错位会把目标库条目全部过滤掉）
    with kb_scope_override(kb_id):
        built_map, kb_codes = _graph_doc_index()
    registry_entries = _load_registry_scoped(kb_id)
    doc_meta = _load_doc_meta_scoped(kb_id or "")

    entries: list[dict] = []
    s = search.lower().strip()
    for entry in registry_entries:
        code = entry.get("standard_code", "")
        if not code:
            continue
        filename = Path(entry.get("file_path", "") or "").name or code
        if s and s not in code.lower() and s not in filename.lower() \
                and s not in entry.get("title", "").lower():
            continue
        in_kb = code in kb_codes
        entries.append((code, filename, entry, in_kb))

    result: list[dict] = []
    for code, filename, entry, in_kb in entries:
        dm = _doc_meta_entry(code, doc_meta, in_kb)
        parse_status = dm["parse_status"]
        built_at = built_map.get(code, "")
        if code in built_map:
            graph_status = "built"
        elif parse_status in ("completed", "partial") or in_kb:
            graph_status = "unbuilt"   # 已解析，尚未入图
        else:
            graph_status = "unparsed"  # 未解析/解析中/失败，无法入图
        result.append({
            "code": code,
            "filename": filename,
            "title": entry.get("title", ""),
            "category": entry.get("category", ""),
            "graph_status": graph_status,
            "parse_status": parse_status,  # 主 KB 解析状态（参考）
            "built_at": built_at,
            "error_msg": dm["error_msg"] if graph_status == "unparsed" else "",
            "is_ref": False,
        })

    # 外部引用文档（search_refs 白名单，is_ref 虚拟条目）：数据在源库，
    # 跨库只读构图（kg_builder._build_ref_docs），与本库文档同列表展示/入图/移出。
    # 源库已解析是引用的前提，parse_status 恒为 completed。
    try:
        from graph_rag.ref_docs import ref_doc_metas
        for code, info in ref_doc_metas().items():
            filename = Path(info.get("source_file", "") or "").name or code
            if s and s not in code.lower() and s not in filename.lower() \
                    and s not in (info.get("title", "") or "").lower():
                continue
            result.append({
                "code": code,
                "filename": filename,
                "title": info.get("title", ""),
                "category": info.get("category", ""),
                "graph_status": "built" if code in built_map else "unbuilt",
                "parse_status": "completed",
                "built_at": built_map.get(code, ""),
                "error_msg": "",
                "is_ref": True,
                "kb_id": info.get("kb_id", ""),
                "kb_name": info.get("kb_name", ""),
            })
    except Exception as e:
        logger.warning(f"[graph-documents] 外部引用文档清单读取失败（跳过）: {e}")

    total = len(result)

    # 排序（与主 KB 文档管理一致）：有 sort_key 按指定字段全局排序，
    # 否则保留注册表（上传）顺序。graph_status 按构建优先级排序。
    _GRAPH_SORTABLE = {
        "filename", "code", "title", "category", "graph_status", "built_at",
    }
    _STATUS_RANK = {"built": 0, "unbuilt": 1, "unparsed": 2}
    if sort_key and sort_key in _GRAPH_SORTABLE:
        def _field_sort_key(e: dict):
            val = e.get(sort_key)
            if sort_key == "graph_status":
                return _STATUS_RANK.get(val, 9)
            if val is None or val == "":
                return (1, "")
            return (0, val)
        result.sort(key=_field_sort_key, reverse=not sort_asc)

    start = (page - 1) * page_size
    return {"total": total, "entries": result[start:start + page_size],
            "page": page, "page_size": page_size}


# 图谱文档列表辅助：已入图标准 → 入图时间；已解析标准集合
_graph_doc_cache: dict[str, dict] = {}


def _graph_doc_index() -> tuple[dict, set]:
    """返回 (已入图标准code→入图时间, PageIndex已解析标准code集合)，10s 缓存。
    缓存按知识库后缀分桶：请求级 kb scope 下不同库互不污染。"""
    from config import get_embed_version_suffix
    scope = get_embed_version_suffix() or ""
    now = time.monotonic()
    cached = _graph_doc_cache.get(scope)
    if cached and now - cached["ts"] < 10:
        return cached["built_map"], cached["kb_codes"]

    built_map: dict = {}
    try:
        from graph_rag import try_get_kg, is_kg_available
        if is_kg_available():
            kg = try_get_kg()  # 非阻塞：解析在途时文档列表先返回（入图徽标稍后刷新）
            if kg is not None:
                doc_built_at = (kg._stats or {}).get("doc_built_at", {}) or {}
                for n in kg.get_nodes_by_type("Standard"):
                    if kg.graph.nodes[n].get("built") is True:
                        built_map[n] = doc_built_at.get(n, "")
    except Exception as e:
        logger.debug(f"[graph-documents] 图谱状态读取失败: {e}")

    kb_codes: set = set()
    try:
        from retrieval.retriever import get_kb
        kb_codes = set(get_kb().documents.keys())
    except Exception:
        pass

    _graph_doc_cache[scope] = {"ts": now, "built_map": built_map, "kb_codes": kb_codes}
    return built_map, kb_codes


def _invalidate_graph_doc_cache() -> None:
    _graph_doc_cache.clear()


@router.post("/document/remove-from-graph")
def remove_document_from_graph(
    code: str = "",
    kb_id: str | None = None,
    user: User = Depends(get_current_user),
):
    """将文档移出图谱：删除该标准的全部节点并保存（主 KB 解析数据不受影响）；kb_id 定向指定库"""
    from config import kb_scope_override
    from graph_rag import get_kg, is_kg_available, get_graph_json_path

    if not code:
        raise HTTPException(status_code=400, detail="缺少 code 参数")
    with kb_scope_override(kb_id):
        if not is_kg_available():
            raise HTTPException(status_code=409, detail="图谱未构建")
        kg = get_kg()
        removed = kg.remove_nodes_for_standard(code)
        if not removed:
            raise HTTPException(status_code=404, detail=f"图谱中无该文档节点: {code}")
        # 同步清理社区成员与逐文档入图时间，避免悬空引用
        for cid in list(kg.communities.keys()):
            members = [m for m in kg.communities[cid] if m != code and not m.startswith(f"{code}::")]
            if members:
                kg.communities[cid] = members
            else:
                del kg.communities[cid]
        doc_built_at = (kg._stats or {}).get("doc_built_at")
        if isinstance(doc_built_at, dict):
            doc_built_at.pop(code, None)
        kg.save_json(str(get_graph_json_path()))
        # 同步云端 KV（失败不阻断）
        try:
            from graph_rag.graph_kv import save_graph_to_kv
            save_graph_to_kv()
        except Exception as e:
            logger.debug(f"[graph-remove] 云端 KV 同步失败（忽略）: {e}")
    _invalidate_graph_doc_cache()
    return {"message": f"已将 {code} 移出图谱（删除 {removed} 个节点）", "removed": removed}


# ── 暂停/终止辅助 ──
def _batch_rebuild_wait_if_paused() -> bool:
    """批量重建循环在文档边界的暂停/终止检查点。返回 False 表示应终止。"""
    while _batch_rebuild_state.get("paused") and not _batch_rebuild_state.get("cancelled"):
        _batch_rebuild_state["current"] = "（已暂停）"
        time.sleep(0.5)
    if _batch_rebuild_state.get("cancelled"):
        _batch_rebuild_state["paused"] = False
        return False
    return True


@router.post("/documents/batch-rebuild")
def batch_rebuild(
    body: GraphBatchRebuildRequest,
    user: User = Depends(require_admin),
):
    """批量重新解析（仅管理员可执行，普通用户返回 403）：重新从注册表文档构建知识图谱"""
    if _batch_rebuild_state["running"]:
        raise HTTPException(status_code=409, detail="已有批量重建进行中")

    from graph_rag.doc_registry import get_all_docs
    docs = get_all_docs()
    # 目标：指定的 codes 或全部
    target_codes = body.codes if body.codes else [d["code"] for d in docs]
    if not target_codes:
        raise HTTPException(status_code=400, detail="无文档可重建")

    _batch_rebuild_state.update(
        running=True, total=len(target_codes), done=0, failed=0,
        current="", logs=[], started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        finished_at="", paused=False, cancelled=False,
    )

    def _run():
        from graph_rag.doc_registry import get_doc, update_doc
        from graph_rag.kg_builder import build_graph, get_build_state

        for code in target_codes:
            if not _batch_rebuild_wait_if_paused():
                break

            doc = get_doc(code)
            if not doc:
                _batch_rebuild_state["failed"] += 1
                _batch_rebuild_state["logs"].append(f"[跳过] {code}（不存在）")
                continue

            _batch_rebuild_state["current"] = doc.get("filename", code)
            update_doc(code, parse_status="building")

            try:
                update_doc(
                    code,
                    parse_status="completed",
                    built_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    error_msg="",
                )
                _batch_rebuild_state["done"] += 1
                _batch_rebuild_state["logs"].append(f"[完成] {doc.get('filename', code)}")
            except Exception as e:
                update_doc(code, parse_status="failed", error_msg=str(e))
                _batch_rebuild_state["failed"] += 1
                _batch_rebuild_state["logs"].append(f"[失败] {doc.get('filename', code)}: {e}")

        was_cancelled = _batch_rebuild_state.get("cancelled", False)

        # 所有文档标记完成后触发图谱构建（终止时跳过）
        if not was_cancelled:
            _batch_rebuild_state["logs"].append("文档解析完成，开始触发图谱构建...")
            try:
                from graph_rag.kg_builder import get_build_state as _get_state
                if not _get_state().get("running"):
                    build_graph(mode="structured_only", doc_codes=target_codes)
                    _batch_rebuild_state["logs"].append("图谱构建完成")
            except Exception as e:
                _batch_rebuild_state["logs"].append(f"图谱构建失败: {e}")

        _batch_rebuild_state["running"] = False
        _batch_rebuild_state["paused"] = False
        _batch_rebuild_state["cancelled"] = False
        _batch_rebuild_state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _batch_rebuild_state["current"] = ""

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return {"status": "started", "total": len(target_codes)}


@router.get("/documents/batch-rebuild/status")
def batch_rebuild_status(user: User = Depends(get_current_user)):
    """批量重建进度"""
    return _batch_rebuild_state


# ── 批量重建 暂停/继续/终止 ──
@router.post("/documents/batch-rebuild/pause")
def batch_rebuild_pause(user: User = Depends(require_admin)):
    if not _batch_rebuild_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量重建")
    if _batch_rebuild_state.get("paused"):
        return _batch_rebuild_state
    _batch_rebuild_state["paused"] = True
    _batch_rebuild_state["logs"].append("[操作] 已暂停")
    return _batch_rebuild_state


@router.post("/documents/batch-rebuild/resume")
def batch_rebuild_resume(user: User = Depends(require_admin)):
    if not _batch_rebuild_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量重建")
    if not _batch_rebuild_state.get("paused"):
        return _batch_rebuild_state
    _batch_rebuild_state["paused"] = False
    _batch_rebuild_state["logs"].append("[操作] 已继续")
    return _batch_rebuild_state


@router.post("/documents/batch-rebuild/terminate")
def batch_rebuild_terminate(user: User = Depends(require_admin)):
    if not _batch_rebuild_state.get("running"):
        raise HTTPException(status_code=409, detail="当前没有进行中的批量重建")
    _batch_rebuild_state["cancelled"] = True
    _batch_rebuild_state["paused"] = False
    _batch_rebuild_state["logs"].append("[操作] 正在终止…")
    return _batch_rebuild_state


# ════════════════════════════════════════════════════════════════════════════
#  构建配置接口
# ════════════════════════════════════════════════════════════════════════════

class GraphBuildConfigInfo(BaseModel):
    values: dict
    defaults: dict
    profile: str
    environment: str
    param_meta: dict


class GraphBuildParamUpdate(BaseModel):
    key: str
    value: str | int | float


def _graph_build_config_response():
    """构造 GraphRAG 构建配置响应"""
    from graph_rag.graph_build_config import (
        get_graph_build_config, get_param_meta, _env_defaults,
    )
    from config import get_environment, get_active_profile
    return GraphBuildConfigInfo(
        values=get_graph_build_config(),
        defaults=_env_defaults(),
        profile=get_active_profile(),
        environment=get_environment(),
        param_meta=get_param_meta(),
    )


@router.get("/settings/build-config", response_model=GraphBuildConfigInfo)
def get_graph_build_config(user: User = Depends(get_current_user)):
    """获取图谱构建参数"""
    return _graph_build_config_response()


@router.put("/settings/build-config/param", response_model=GraphBuildConfigInfo)
def update_graph_build_param(
    req: GraphBuildParamUpdate,
    user: User = Depends(get_current_user),
):
    """更新单个图谱构建参数"""
    from graph_rag.graph_build_config import update_graph_param
    try:
        update_graph_param(req.key, req.value)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _graph_build_config_response()


@router.post("/settings/build-config/reset", response_model=GraphBuildConfigInfo)
def reset_graph_build_config(user: User = Depends(get_current_user)):
    """重置图谱构建参数为默认值"""
    from graph_rag.graph_build_config import reset_graph_config
    reset_graph_config()
    return _graph_build_config_response()


# ════════════════════════════════════════════════════════════════════════════
#  对话 CRUD
# ════════════════════════════════════════════════════════════════════════════

@router.get("/conversations")
def list_conversations(
    search: str | None = None,
    user: User = Depends(get_current_user),
):
    """GraphRAG 对话列表"""
    from graph_rag.graph_query import list_graph_conversations
    return list_graph_conversations(user.id, search=search)


@router.post("/conversations")
def create_conversation(
    req: ConversationCreate,
    user: User = Depends(get_current_user),
):
    """创建 GraphRAG 对话"""
    from graph_rag.graph_query import create_graph_conversation
    return create_graph_conversation(user.id, title=req.title)


@router.get("/conversations/{conv_id}")
def get_conversation(
    conv_id: str,
    user: User = Depends(get_current_user),
):
    """对话详情（含消息历史）"""
    from graph_rag.graph_query import get_graph_conversation
    result = get_graph_conversation(conv_id, user.id)
    if not result:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="对话不存在")
    return result


@router.delete("/conversations/{conv_id}")
def delete_conversation(
    conv_id: str,
    user: User = Depends(get_current_user),
):
    """删除对话"""
    from graph_rag.graph_query import delete_graph_conversation
    ok = delete_graph_conversation(conv_id, user.id)
    if not ok:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True}


@router.patch("/conversations/{conv_id}")
def rename_conversation(
    conv_id: str,
    req: ConversationUpdate,
    user: User = Depends(get_current_user),
):
    """重命名对话"""
    from graph_rag.graph_query import rename_graph_conversation
    ok = rename_graph_conversation(conv_id, user.id, req.title)
    if not ok:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True}


@router.delete("/conversations/{conv_id}/messages/{msg_id}")
def delete_message(
    conv_id: str,
    msg_id: str,
    user: User = Depends(get_current_user),
):
    """删除消息对"""
    from graph_rag.graph_query import delete_graph_message
    ok = delete_graph_message(msg_id, conv_id, user.id)
    if not ok:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="消息不存在")
    return {"ok": True}
