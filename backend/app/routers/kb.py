"""
管理员路由 — 知识库管理

提供标准源文件的上传、重建、删除、下载，以及分块查看/编辑、属性路由管理。
所有端点需要管理员权限。
"""
from __future__ import annotations

import json
import logging
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.deps import require_admin
from config import (
    ROUTES_FILE, SIMPLE_RAG_COLLECTION, STANDARDS_DIR, VECTOR_DIR,
    get_profile_collection, get_kb_json_path, get_registry_file, get_manifest_file,
)

# page_index.json / registry / manifest 路径随 embedding 版本隔离，必须运行时求值（本路由在
# 应用启动时导入，切版本后模块级常量会失效）。
from kb_framework.incremental import (
    BuildManifest, delete_standard_vectors, load_manifest, remove_standard,
    save_manifest, upsert_standard_vectors,
)
from kb_framework.models import SourceRegistry, StandardEntry
from kb_framework.registry import load_registry, save_registry
from knowledge_base.attribute_route import load_routes, save_routes
from knowledge_base.models import AttributeRoute, ClauseContent, StructuredTable
from knowledge_base.page_index import load_kb, save_kb

logger = logging.getLogger("HrRAG.admin.kb")

router = APIRouter(prefix="/kb", tags=["kb"], dependencies=[Depends(require_admin)])


def _simple_collection_name() -> str:
    """返回当前 Profile 感知的 Simple RAG 集合名"""
    return get_profile_collection(SIMPLE_RAG_COLLECTION)

# ────────────────── 后台重建任务 ──────────────────────────────────────────

# 单线程执行器：避免多个重建任务并发写 page_index.json / ChromaDB
_build_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kb_rebuild_")
_build_tasks: dict[str, dict[str, Any]] = {}


def _new_task_id() -> str:
    return uuid.uuid4().hex[:16]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_entry_by_code(registry: SourceRegistry, standard_code: str) -> StandardEntry | None:
    return registry.by_standard_code(standard_code)


def _count_main_chunks(standard_code: str) -> int:
    """统计主库（page_index）中某标准的分块数：clauses + tables + 1 document"""
    if not get_kb_json_path().exists():
        return 0
    try:
        from retrieval.retriever import get_kb
        kb = get_kb()
        std = kb.documents.get(standard_code)
        if not std:
            return 0
        return len(std.clauses) + len(std.tables) + 1
    except Exception as e:
        logger.warning(f"统计主库分块数失败 {standard_code}: {e}")
        return 0


def _count_simple_chunks(standard_code: str) -> int:
    """统计 SimpleRAG 中某标准的 chunk 数"""
    if not VECTOR_DIR.exists():
        return 0
    try:
        client = chromadb.PersistentClient(path=str(VECTOR_DIR))
        collection = client.get_collection(_simple_collection_name())
        result = collection.get(where={"standard_code": standard_code}, include=[])
        return len(result.get("ids", []))
    except Exception as e:
        logger.warning(f"统计 SimpleRAG 分块数失败 {standard_code}: {e}")
        return 0


def _resolve_status(entry: StandardEntry) -> tuple[str, str]:
    """返回 (status, error_msg)，将 registry 状态映射为前端展示状态"""
    if entry.error_msg:
        return "failed", entry.error_msg
    if entry.status == "built":
        return "built", ""
    return "pending", ""


def _update_registry_status(
    standard_code: str,
    status: str,
    error_msg: str = "",
) -> None:
    """更新 registry 中某标准的构建状态"""
    registry = load_registry(get_registry_file())
    entry = _get_entry_by_code(registry, standard_code)
    if entry is None:
        return
    entry.status = status
    entry.error_msg = error_msg
    if status == "built":
        entry.last_built = _now_iso()
    save_registry(registry, get_registry_file())


# ────────────────── Schemas ──────────────────────────────────────────────

class KbFileOut(BaseModel):
    standard_code: str
    file_name: str
    title: str
    category: str
    status: str
    error_msg: str = ""
    chunk_count_main: int
    chunk_count_simple: int
    file_size: int
    file_path: str
    created_at: str = ""
    updated_at: str = ""
    last_built: str = ""


class BuildTaskOut(BaseModel):
    task_id: str
    status: str  # pending / running / success / failed
    standard_code: str
    message: str = ""
    started_at: str = ""
    finished_at: str = ""


class KbChunkOut(BaseModel):
    id: str
    type: str
    standard_code: str
    title: str = ""
    page_num: int = 0
    text: str
    meta: dict = Field(default_factory=dict)


class KbChunkUpdate(BaseModel):
    text: str


class KbRouteOut(BaseModel):
    id: str
    category: str
    attr_aliases: list[str]
    standard_code: str
    table_id: str
    condition_cols: list[str]
    target_column: str
    pre_transform: str = ""
    priority: int = 1


class KbRouteCreate(BaseModel):
    category: str
    attr_aliases: list[str]
    standard_code: str
    table_id: str
    condition_cols: list[str] = Field(default_factory=list)
    target_column: str
    pre_transform: str = ""
    priority: int = 1


# ────────────────── 文件管理 ─────────────────────────────────────────────

@router.get("/files", response_model=list[KbFileOut])
def list_kb_files():
    """列出所有源文件及其构建状态"""
    registry = load_registry(get_registry_file())
    result: list[KbFileOut] = []

    for entry in registry.entries:
        status, error_msg = _resolve_status(entry)
        abs_path = entry.absolute_path
        created_at = ""
        updated_at = ""
        if abs_path.exists():
            stat = abs_path.stat()
            created_at = datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat()
            updated_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

        result.append(KbFileOut(
            standard_code=entry.standard_code,
            file_name=Path(entry.file_path).name,
            title=entry.title,
            category=entry.category,
            status=status,
            error_msg=error_msg,
            chunk_count_main=_count_main_chunks(entry.standard_code),
            chunk_count_simple=_count_simple_chunks(entry.standard_code),
            file_size=entry.file_size,
            file_path=entry.file_path,
            created_at=created_at,
            updated_at=updated_at,
            last_built=entry.last_built,
        ))

    return result


@router.post("/files", response_model=KbFileOut, status_code=status.HTTP_201_CREATED)
def upload_kb_file(
    file: UploadFile = File(...),
    auto_rebuild: bool = Query(False, description="上传后是否立即重建"),
):
    """上传标准源文件到 STANDARDS_DIR"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".doc"}:
        raise HTTPException(status_code=400, detail="仅支持 .pdf / .docx / .doc 文件")

    STANDARDS_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = STANDARDS_DIR / file.filename

    try:
        with dest_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件保存失败：{e}") from e
    finally:
        file.file.close()

    # 刷新注册表
    from kb_framework.registry import sync_registry
    registry = sync_registry(STANDARDS_DIR, get_registry_file())
    entry = _get_entry_by_code(registry, _infer_standard_code_from_path(dest_path))

    if entry is None:
        raise HTTPException(status_code=500, detail="文件已保存但注册表同步失败")

    if auto_rebuild:
        _submit_rebuild_task(str(dest_path.resolve()), entry.standard_code)

    status_val, error_msg = _resolve_status(entry)
    return KbFileOut(
        standard_code=entry.standard_code,
        file_name=Path(entry.file_path).name,
        title=entry.title,
        category=entry.category,
        status=status_val,
        error_msg=error_msg,
        chunk_count_main=_count_main_chunks(entry.standard_code),
        chunk_count_simple=_count_simple_chunks(entry.standard_code),
        file_size=entry.file_size,
        file_path=entry.file_path,
        created_at=_now_iso(),
        updated_at=_now_iso(),
        last_built=entry.last_built,
    )


def _infer_standard_code_from_path(path: Path) -> str:
    """从文件路径推断标准号"""
    from kb_framework.registry import infer_standard_code
    return infer_standard_code(path.name)


@router.post("/files/{standard_code}/rebuild", response_model=BuildTaskOut)
def rebuild_kb_file(standard_code: str):
    """触发单文件重建"""
    registry = load_registry(get_registry_file())
    entry = _get_entry_by_code(registry, standard_code)
    if entry is None:
        raise HTTPException(status_code=404, detail="文件不存在")

    abs_path = entry.absolute_path
    if not abs_path.exists():
        raise HTTPException(status_code=404, detail="源文件物理路径不存在")

    task_id = _submit_rebuild_task(str(abs_path), standard_code)
    return BuildTaskOut(
        task_id=task_id,
        status=_build_tasks[task_id]["status"],
        standard_code=standard_code,
        message=_build_tasks[task_id].get("message", ""),
        started_at=_build_tasks[task_id].get("started_at", ""),
    )


def _submit_rebuild_task(file_path: str, standard_code: str) -> str:
    """提交后台重建任务"""
    task_id = _new_task_id()
    _build_tasks[task_id] = {
        "task_id": task_id,
        "status": "pending",
        "standard_code": standard_code,
        "message": "等待执行",
        "started_at": _now_iso(),
        "finished_at": "",
    }
    _build_executor.submit(_run_rebuild, file_path, standard_code, task_id)
    return task_id


def _run_rebuild(file_path: str, standard_code: str, task_id: str) -> None:
    """后台执行单文件重建"""
    _build_tasks[task_id]["status"] = "running"
    _build_tasks[task_id]["message"] = "正在解析与向量化"
    _update_registry_status(standard_code, "pending")

    try:
        # 导入 build_kb 主流程，对单个文件执行增量合并
        import build_kb

        # 临时重定向 stdout/stderr 避免污染 API 日志
        import io
        import sys
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        try:
            build_kb.main(files=[file_path])
        finally:
            stdout_text = sys.stdout.getvalue()
            stderr_text = sys.stderr.getvalue()
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            # 将 build_kb 日志合并写入 API logger
            for line in stdout_text.splitlines():
                if line.strip():
                    logger.info(f"[build_kb] {line}")
            for line in stderr_text.splitlines():
                if line.strip():
                    logger.warning(f"[build_kb] {line}")

        _update_registry_status(standard_code, "built", "")
        _build_tasks[task_id]["status"] = "success"
        _build_tasks[task_id]["message"] = "重建完成"
    except Exception as e:
        logger.exception(f"重建 {standard_code} 失败")
        _update_registry_status(standard_code, "failed", str(e))
        _build_tasks[task_id]["status"] = "failed"
        _build_tasks[task_id]["message"] = str(e)
    finally:
        _build_tasks[task_id]["finished_at"] = _now_iso()


@router.get("/build/{task_id}/status", response_model=BuildTaskOut)
def get_build_status(task_id: str):
    """查询重建任务状态"""
    task = _build_tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return BuildTaskOut(**task)


@router.delete("/files/{standard_code}")
def delete_kb_file(standard_code: str):
    """删除源文件及其索引"""
    registry = load_registry(get_registry_file())
    entry = _get_entry_by_code(registry, standard_code)
    if entry is None:
        raise HTTPException(status_code=404, detail="文件不存在")

    abs_path = entry.absolute_path

    # 1. 删除物理文件
    if abs_path.exists():
        abs_path.unlink()

    # 2. 从 page_index.json 删除
    if get_kb_json_path().exists():
        kb = load_kb(get_kb_json_path())
        remove_standard(kb, standard_code)
        save_kb(kb, get_kb_json_path())

    # 3. 从主向量库删除
    if VECTOR_DIR.exists():
        try:
            client = chromadb.PersistentClient(path=str(VECTOR_DIR))
            main_col = client.get_or_create_collection(get_profile_collection("pvc_u_clauses"))
            delete_standard_vectors(main_col, standard_code)
        except Exception as e:
            logger.warning(f"删除主向量库 {standard_code} 失败：{e}")

        # 4. 从 SimpleRAG 删除
        try:
            client = chromadb.PersistentClient(path=str(VECTOR_DIR))
            simple_col = client.get_or_create_collection(_simple_collection_name())
            existing = simple_col.get(where={"standard_code": standard_code}, include=[])
            ids = existing.get("ids", [])
            if ids:
                simple_col.delete(ids=ids)
        except Exception as e:
            logger.warning(f"删除 SimpleRAG {standard_code} 失败：{e}")

    # 5. 从 manifest 删除
    if get_manifest_file().exists():
        manifest = load_manifest(get_manifest_file())
        manifest.records.pop(standard_code, None)
        save_manifest(manifest, get_manifest_file())

    # 6. 从 registry 删除
    registry.entries = [e for e in registry.entries if e.standard_code != standard_code]
    save_registry(registry, get_registry_file())

    return {"ok": True, "standard_code": standard_code}


@router.get("/files/{standard_code}/download")
def download_kb_file(standard_code: str):
    """下载源文件"""
    registry = load_registry(get_registry_file())
    entry = _get_entry_by_code(registry, standard_code)
    if entry is None:
        raise HTTPException(status_code=404, detail="文件不存在")

    abs_path = entry.absolute_path
    if not abs_path.exists():
        raise HTTPException(status_code=404, detail="源文件物理路径不存在")

    return FileResponse(
        path=abs_path,
        filename=abs_path.name,
        media_type="application/octet-stream",
    )


# ────────────────── 分块管理 ─────────────────────────────────────────────

@router.get("/chunks", response_model=list[KbChunkOut])
def list_kb_chunks(
    standard_code: str = Query(..., description="标准号"),
    branch: str = Query("main", description="main=多级索引, simple=SimpleRAG"),
):
    """列出某标准下的所有分块"""
    if branch == "main":
        return _list_main_chunks(standard_code)
    elif branch == "simple":
        return _list_simple_chunks(standard_code)
    else:
        raise HTTPException(status_code=400, detail="branch 必须为 main 或 simple")


def _list_main_chunks(standard_code: str) -> list[KbChunkOut]:
    if not get_kb_json_path().exists():
        return []
    from retrieval.retriever import get_kb
    kb = get_kb()
    std = kb.documents.get(standard_code)
    if std is None:
        return []

    chunks: list[KbChunkOut] = []
    for cid, clause in std.clauses.items():
        chunks.append(KbChunkOut(
            id=f"clause:{standard_code}:{cid}",
            type="clause",
            standard_code=standard_code,
            title=clause.title,
            page_num=clause.page_num,
            text=clause.text,
            meta={
                "clause_id": cid,
                "modality": clause.modality,
                "related_tables": clause.related_tables,
                "cross_refs": clause.cross_refs,
                "hierarchy_path": clause.hierarchy_path,
            },
        ))

    for tid, table in std.tables.items():
        chunks.append(KbChunkOut(
            id=f"table:{standard_code}:{tid}",
            type="table",
            standard_code=standard_code,
            title=table.title,
            page_num=table.page_num,
            text=table.to_text(),
            meta={
                "table_id": tid,
                "clause_id": table.clause_id,
                "columns": [{"name": c.name, "unit": c.unit} for c in table.columns],
                "rows_count": len(table.rows),
            },
        ))

    # 图片分块（VLM 生成的题注 + 内容描述）——第三类分块
    for fid, figure in getattr(std, "figures", {}).items():
        chunks.append(KbChunkOut(
            id=f"figure:{standard_code}:{fid}",
            type="figure",
            standard_code=standard_code,
            title=figure.caption or fid,
            page_num=figure.page_num,
            text=figure.to_text(),
            meta={
                "figure_id": fid,
                "clause_id": getattr(figure, "clause_id", ""),
                "description": figure.description,
            },
        ))

    chunks.append(KbChunkOut(
        id=f"doc:{standard_code}",
        type="document",
        standard_code=standard_code,
        title=std.title,
        text=std.to_text(),
        meta={"page_count": std.page_count, "category": std.category},
    ))

    return chunks


def _list_simple_chunks(standard_code: str) -> list[KbChunkOut]:
    if not VECTOR_DIR.exists():
        return []
    try:
        client = chromadb.PersistentClient(path=str(VECTOR_DIR))
        collection = client.get_collection(_simple_collection_name())
        result = collection.get(
            where={"standard_code": standard_code},
            include=["documents", "metadatas"],
        )
    except Exception as e:
        logger.warning(f"获取 SimpleRAG chunks 失败 {standard_code}: {e}")
        return []

    chunks: list[KbChunkOut] = []
    ids = result.get("ids", [])
    documents = result.get("documents", [])
    metadatas = result.get("metadatas", [])

    for cid, text, meta in zip(ids, documents, metadatas):
        meta = meta or {}
        chunks.append(KbChunkOut(
            id=cid,
            type=meta.get("type", "simple_chunk"),
            standard_code=standard_code,
            title=meta.get("clause_id", "") or meta.get("table_id", "") or "SimpleRAG chunk",
            page_num=meta.get("page_num", 0),
            text=text or "",
            meta=meta,
        ))

    return chunks


@router.get("/chunks/{chunk_id}", response_model=KbChunkOut)
def get_kb_chunk(
    chunk_id: str,
    branch: str = Query("main", description="main=多级索引, simple=SimpleRAG"),
):
    """获取单个分块详情"""
    chunks = list_kb_chunks(standard_code=_extract_standard_code(chunk_id), branch=branch)
    for chunk in chunks:
        if chunk.id == chunk_id:
            return chunk
    raise HTTPException(status_code=404, detail="分块不存在")


def _extract_standard_code(chunk_id: str) -> str:
    """从 chunk_id 提取 standard_code，用于查询分支"""
    # 形如 clause:GB/T 10002.1-2023:4.3 或 simple:GB/T 10002.1-2023:0
    parts = chunk_id.split(":")
    if len(parts) >= 3:
        return ":".join(parts[1:-1])
    return ""


@router.put("/chunks/{chunk_id}")
def update_kb_chunk(
    chunk_id: str,
    req: KbChunkUpdate,
    branch: str = Query("main", description="main=多级索引, simple=SimpleRAG"),
):
    """更新分块内容"""
    if branch == "main":
        return _update_main_chunk(chunk_id, req.text)
    elif branch == "simple":
        return _update_simple_chunk(chunk_id, req.text)
    else:
        raise HTTPException(status_code=400, detail="branch 必须为 main 或 simple")


def _update_main_chunk(chunk_id: str, new_text: str) -> dict:
    if not get_kb_json_path().exists():
        raise HTTPException(status_code=503, detail="page_index.json 不存在")

    kb = load_kb(get_kb_json_path())
    parts = chunk_id.split(":")
    if len(parts) < 3:
        raise HTTPException(status_code=400, detail="chunk_id 格式错误")

    kind = parts[0]
    standard_code = ":".join(parts[1:-1])
    sub_id = parts[-1]

    std = kb.documents.get(standard_code)
    if std is None:
        raise HTTPException(status_code=404, detail="标准不存在")

    if kind == "clause":
        clause = std.clauses.get(sub_id)
        if clause is None:
            raise HTTPException(status_code=404, detail="条款不存在")
        clause.text = new_text
    elif kind == "table":
        table = std.tables.get(sub_id)
        if table is None:
            raise HTTPException(status_code=404, detail="表格不存在")
        # 表格不支持直接编辑文本，建议编辑 rows/columns；此处仅保存到 notes 字段提示
        raise HTTPException(status_code=400, detail="表格分块暂不支持文本编辑，请通过 JSON 编辑 rows/columns")
    elif kind == "doc":
        # 文档摘要暂不支持编辑
        raise HTTPException(status_code=400, detail="文档摘要分块暂不支持编辑")
    else:
        raise HTTPException(status_code=400, detail="不支持的 chunk 类型")

    save_kb(kb, get_kb_json_path())

    # 更新主向量库
    try:
        from api.llm_client import get_client
        client = chromadb.PersistentClient(path=str(VECTOR_DIR))
        main_col = client.get_or_create_collection(get_profile_collection("pvc_u_clauses"))
        llm = get_client()
        upsert_standard_vectors(main_col, llm, std)
    except Exception as e:
        logger.exception(f"更新主向量库失败 {chunk_id}")
        raise HTTPException(status_code=500, detail=f"保存 page_index 成功，但更新向量库失败：{e}") from e

    # 同步更新 SimpleRAG
    try:
        _rebuild_simple_rag_for_standard(std)
    except Exception as e:
        logger.warning(f"同步更新 SimpleRAG 失败 {standard_code}: {e}")

    return {"ok": True, "chunk_id": chunk_id}


def _rebuild_simple_rag_for_standard(std) -> None:
    """重新生成某标准的 SimpleRAG chunks"""
    from api.llm_client import get_client
    from build_kb import _upsert_simple_rag_for_standard

    client = chromadb.PersistentClient(path=str(VECTOR_DIR))
    llm = get_client()
    _upsert_simple_rag_for_standard(client, llm, std)


def _update_simple_chunk(chunk_id: str, new_text: str) -> dict:
    if not VECTOR_DIR.exists():
        raise HTTPException(status_code=503, detail="向量库不存在")

    try:
        from api.llm_client import get_client
        client = chromadb.PersistentClient(path=str(VECTOR_DIR))
        collection = client.get_collection(_simple_collection_name())

        # 获取原 metadata
        result = collection.get(ids=[chunk_id], include=["metadatas"])
        metadatas = result.get("metadatas", [])
        meta = metadatas[0] if metadatas else {}

        # 重新嵌入
        llm = get_client()
        embedding = llm.embed_single(new_text)

        collection.update(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[new_text],
            metadatas=[meta],
        )
        return {"ok": True, "chunk_id": chunk_id}
    except Exception as e:
        logger.exception(f"更新 SimpleRAG chunk 失败 {chunk_id}")
        raise HTTPException(status_code=500, detail=f"更新失败：{e}") from e


# ────────────────── 属性路由 ─────────────────────────────────────────────

@router.get("/routes", response_model=list[KbRouteOut])
def list_kb_routes():
    """列出所有属性路由规则"""
    routes = load_routes(ROUTES_FILE)
    return [
        KbRouteOut(
            id=str(i),
            category=r.category,
            attr_aliases=r.attr_aliases,
            standard_code=r.standard_code,
            table_id=r.table_id,
            condition_cols=r.condition_cols,
            target_column=r.target_column,
            pre_transform=r.pre_transform,
            priority=r.priority,
        )
        for i, r in enumerate(routes)
    ]


@router.post("/routes", response_model=KbRouteOut, status_code=status.HTTP_201_CREATED)
def create_kb_route(req: KbRouteCreate):
    """新增属性路由规则"""
    routes = load_routes(ROUTES_FILE)
    new_route = AttributeRoute(**req.model_dump())
    routes.append(new_route)
    save_routes(routes, ROUTES_FILE)

    return KbRouteOut(
        id=str(len(routes) - 1),
        category=new_route.category,
        attr_aliases=new_route.attr_aliases,
        standard_code=new_route.standard_code,
        table_id=new_route.table_id,
        condition_cols=new_route.condition_cols,
        target_column=new_route.target_column,
        pre_transform=new_route.pre_transform,
        priority=new_route.priority,
    )


@router.put("/routes/{route_id}", response_model=KbRouteOut)
def update_kb_route(route_id: str, req: KbRouteCreate):
    """修改属性路由规则"""
    routes = load_routes(ROUTES_FILE)
    try:
        idx = int(route_id)
        if idx < 0 or idx >= len(routes):
            raise IndexError
    except (ValueError, IndexError):
        raise HTTPException(status_code=404, detail="路由不存在")

    routes[idx] = AttributeRoute(**req.model_dump())
    save_routes(routes, ROUTES_FILE)

    updated = routes[idx]
    return KbRouteOut(
        id=route_id,
        category=updated.category,
        attr_aliases=updated.attr_aliases,
        standard_code=updated.standard_code,
        table_id=updated.table_id,
        condition_cols=updated.condition_cols,
        target_column=updated.target_column,
        pre_transform=updated.pre_transform,
        priority=updated.priority,
    )


@router.delete("/routes/{route_id}")
def delete_kb_route(route_id: str):
    """删除属性路由规则"""
    routes = load_routes(ROUTES_FILE)
    try:
        idx = int(route_id)
        if idx < 0 or idx >= len(routes):
            raise IndexError
    except (ValueError, IndexError):
        raise HTTPException(status_code=404, detail="路由不存在")

    routes.pop(idx)
    save_routes(routes, ROUTES_FILE)
    return {"ok": True}
