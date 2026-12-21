"""
知识图谱构建模块
================
从 PageIndex 结构化数据 + (可选) LLM 抽取构建统一知识图谱。

构建流程：
  阶段 1 — PageIndex 结构化构图（零 LLM 开销，秒级完成）
  阶段 2 — LLM 补充抽取（可选，从 OSS 拉取源文件）
  阶段 3 — 孤岛检测与修复（4 层策略）
  阶段 4 — 社区检测 + JSON 持久化
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from graph_rag.kg_store import KnowledgeGraph
from graph_rag.config import ISLAND_MIN_COMPONENT_SIZE

logger = logging.getLogger(__name__)

# ────────────────── 构建状态（模块级，供 API 轮询） ─────────────────────

_build_state: dict[str, Any] = {
    "running": False,
    "phase": "",
    "progress": 0,
    "items_done": 0,    # 当前阶段已处理单元数（文档/条款）
    "items_total": 0,   # 当前阶段待处理单元总数
    "items_unit": "",   # 计数单位：文档 / 条款
    "llm_model": "",    # 本次构建生效的 LLM 抽取模型（''=系统默认；含页面按次指定）
    "stats": {},
    "error": "",
    "started_at": "",
    "finished_at": "",
    "log": [],
    "paused": False,
    "cancelled": False,
}


def get_build_state() -> dict[str, Any]:
    """获取当前构建状态（浅拷贝，防止外部篡改）"""
    return dict(_build_state)


def pause_build() -> None:
    """暂停构建（在阶段边界生效）"""
    if _build_state.get("running"):
        _build_state["paused"] = True
        _log("[操作] 构建已暂停（当前阶段完成后暂停）")


def resume_build() -> None:
    """继续被暂停的构建"""
    if _build_state.get("paused"):
        _build_state["paused"] = False
        _log("[操作] 构建已继续")


def cancel_build() -> None:
    """终止构建（立即响应，0.5s 内生效）"""
    if _build_state.get("running"):
        _build_state["cancelled"] = True
        _build_state["paused"] = False
        _log("[操作] 构建正在终止…")


def _check_build_pause_cancel() -> bool:
    """阶段间检查暂停/终止。返回 False 表示应终止构建。
    
    终止响应时间 ≤ 0.5s：每次 sleep 后检查 cancelled 标志。
    """
    while _build_state.get("paused") and not _build_state.get("cancelled"):
        _build_state["phase"] = "paused"
        time.sleep(0.3)
    if _build_state.get("cancelled"):
        _build_state["paused"] = False
        return False
    return True


def is_build_cancelled() -> bool:
    """快速检查构建是否已被终止（供阶段内长循环调用）"""
    return bool(_build_state.get("cancelled"))


def _log(msg: str) -> None:
    """写构建日志（同时输出到 logger 和状态）"""
    logger.info(msg)
    _build_state["log"].append(msg)
    # 保留最近 200 条
    if len(_build_state["log"]) > 200:
        _build_state["log"] = _build_state["log"][-200:]


# ════════════════════════════════════════════════════════════════════════════
#  文档代码规范化
# ════════════════════════════════════════════════════════════════════════════

def _normalize_doc_codes(doc_codes: list[str]) -> set[str]:
    """将 GRAPH/* 格式的文档代码映射为 PageIndex 标准代码。

    GraphRAG 注册表代码格式: GRAPH/GB_T_39479-2020
    PageIndex 标准代码格式:  GB/T 39479-2020

    规范化策略：
      1. 已经是 PageIndex 代码的直接保留
      2. GRAPH/ 前缀的，提取 stem 后与 PageIndex 的 stem→code 映射匹配
    """
    import config as _cfg
    import json as _json
    import re as _re

    code_set = set(doc_codes)

    # 加载 PageIndex 标准代码列表（只读 keys，轻量）
    kb_path = _cfg.get_kb_json_path()
    from knowledge_base.page_index import _store_enabled
    if _store_enabled(kb_path):
        # 分片化：读轻量 index.json 的 documents keys（P0 联动）
        from knowledge_base.page_index_store import open_store
        try:
            pi_codes = open_store(kb_path).doc_codes()
        except Exception:
            return code_set
    else:
        if not kb_path.exists():
            return code_set
        try:
            import json as _json
            with open(kb_path, 'r', encoding='utf-8') as f:
                data = _json.load(f)
            pi_codes: list[str] = list(data.get("documents", {}).keys())
        except Exception:
            return code_set

    pi_code_set = set(pi_codes)

    # 已经在 PageIndex 中的代码直接保留
    direct_matches = code_set & pi_code_set
    need_convert = code_set - pi_code_set

    if not need_convert:
        return code_set

    # 构建 stem → PageIndex code 映射
    # 例如 "GB_T_39479-2020" → "GB/T 39479-2020"
    from pathlib import PurePosixPath
    stem_to_pi: dict[str, str] = {}
    for pc in pi_codes:
        stem = PurePosixPath(pc).stem  # 去掉可能的 .pdf 后缀
        # 规范化：去掉空格、转小写、替换 / 为 _
        norm = stem.replace("/", "_").replace(" ", "_").lower()
        stem_to_pi[norm] = pc

    result = set(direct_matches)
    for code in need_convert:
        # 去掉 GRAPH/ 前缀
        stem = code.removeprefix("GRAPH/")
        norm = stem.lower()

        if norm in stem_to_pi:
            result.add(stem_to_pi[norm])
            continue

        # 尝试正则匹配：PREFIX_TYPE_NUMBER-YEAR → PREFIX/TYPE NUMBER-YEAR
        m = _re.match(r'^([A-Za-z]+)_([A-Za-z]+)_(.+)$', stem)
        if m:
            prefix, type_letter, rest = m.groups()
            candidate = f"{prefix}/{type_letter} {rest}"
            if candidate in pi_code_set:
                result.add(candidate)
                continue

        # 无法匹配，保留原始代码（可能是仅在注册表中的独立文档）
        result.add(code)

    return result


# ════════════════════════════════════════════════════════════════════════════
#  自动增量维护：文档内容指纹 + 新增/变更/删除 diff
# ════════════════════════════════════════════════════════════════════════════

def _doc_fingerprint(std) -> str:
    """文档结构化内容指纹（sha1 前 16 位）：自动增量维护的变更检测依据。

    覆盖图谱结构化构图消费的全部素材：标题/品类、条款（编号/标题/模态/正文/
    关联表）、表格（标题/列/行/表注）、图片（题注/描述/归属条款）。
    与构建参数（分段大小等）无关，参数调整不会误判为内容变更。
    """
    h = hashlib.sha1()

    def upd(v) -> None:
        h.update(str(v if v is not None else "").encode("utf-8", errors="replace"))
        h.update(b"\x1f")

    upd(getattr(std, "title", ""))
    upd(getattr(std, "category", ""))
    clauses = getattr(std, "clauses", {}) or {}
    for cid in sorted(clauses):
        c = clauses[cid]
        upd(cid)
        upd(getattr(c, "title", ""))
        upd(getattr(c, "modality", ""))
        upd(getattr(c, "text", ""))
        upd(",".join(sorted(getattr(c, "related_tables", []) or [])))
    tables = getattr(std, "tables", {}) or {}
    for tid in sorted(tables):
        t = tables[tid]
        upd(tid)
        upd(getattr(t, "title", ""))
        for col in getattr(t, "columns", []) or []:
            upd(getattr(col, "name", ""))
        for row in getattr(t, "rows", []) or []:
            try:
                upd(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str))
            except Exception:
                upd(str(row))
        for note in getattr(t, "notes", []) or []:
            upd(note)
    figures = getattr(std, "figures", {}) or {}
    for fid in sorted(figures):
        f = figures[fid]
        upd(fid)
        upd(getattr(f, "caption", ""))
        upd(getattr(f, "description", ""))
        upd(getattr(f, "clause_id", ""))
    return h.hexdigest()[:16]


def _scan_doc_universe() -> dict[str, str]:
    """扫描当前文档全集（本库 PageIndex + 外部引用白名单）→ 内容指纹。

    逐文档流式加载（内存 O(单文档)）；值为 "" 表示文档在清单中但暂不可读，
    diff 时按未变更处理（防瞬时读取失败误判）。扫描异常向上抛出，
    由调用方降级（不会拿空全集去清理现有图谱）。
    """
    import config as _cfg
    from knowledge_base.page_index import _store_enabled

    out: dict[str, str] = {}
    kb_path = _cfg.get_kb_json_path()
    if _store_enabled(kb_path):
        from knowledge_base.page_index_store import open_store
        store = open_store(kb_path)
        store.merge_cloud_shards()
        for c in store.doc_codes():
            try:
                std = store.get_doc(c)
            except Exception:
                std = None
            out[c] = _doc_fingerprint(std) if std is not None else ""
    elif kb_path.exists():
        from knowledge_base.page_index import load_kb_merged
        kb, _ = load_kb_merged(kb_path)
        for c, s in kb.documents.items():
            out[c] = _doc_fingerprint(s)

    # 外部引用文档：白名单清单为权威存在性（单文档加载失败保留 "" 占位）
    try:
        from graph_rag.ref_docs import ref_doc_sources, iter_ref_docs
        for code in ref_doc_sources():
            out.setdefault(code, "")
        for code, std, _src in iter_ref_docs(None):
            out[code] = _doc_fingerprint(std)
    except Exception as e:
        logger.warning(f"  外部引用文档扫描失败（按未变更处理）: {e}")
    return out


def _fingerprints_for_codes(codes: set[str]) -> dict[str, str]:
    """仅计算指定文档集合的内容指纹（显式增量构建后局部刷新指纹用）。"""
    import config as _cfg
    from knowledge_base.page_index import _store_enabled

    out: dict[str, str] = {}
    remaining = set(codes)
    kb_path = _cfg.get_kb_json_path()
    if _store_enabled(kb_path):
        from knowledge_base.page_index_store import open_store
        store = open_store(kb_path)
        for c in list(remaining):
            try:
                std = store.get_doc(c)
            except Exception:
                std = None
            if std is not None:
                out[c] = _doc_fingerprint(std)
                remaining.discard(c)
    elif kb_path.exists():
        from knowledge_base.page_index import load_kb_merged
        kb, _ = load_kb_merged(kb_path)
        for c in list(remaining):
            std = kb.documents.get(c)
            if std is not None:
                out[c] = _doc_fingerprint(std)
                remaining.discard(c)
    if remaining:
        try:
            from graph_rag.ref_docs import iter_ref_docs
            for code, std, _src in iter_ref_docs(remaining):
                out[code] = _doc_fingerprint(std)
        except Exception:
            pass
    return out


def _maintenance_diff(
    kg: KnowledgeGraph, universe: dict[str, str],
) -> tuple[set[str], set[str], set[str], bool]:
    """现有图谱 vs 当前文档全集 → (新增, 变更, 删除, 是否需回填指纹)。

    - 新增：在全集中但图谱无 built=True 的 Standard 节点（含仅占位被引用的）
    - 变更：指纹不一致（指纹为 "" 的不可读文档按未变更处理）
    - 删除：图谱 built=True 但已不在全集中（占位/被引用节点不受影响）
    - 旧图谱无指纹记录：按未变更回填（full 模式下台账缺失由 LLM 待抽检查兜底）
    """
    old_fps = dict(kg._stats.get("doc_fingerprints", {}) or {})
    built_codes = {n for n, d in kg.graph.nodes(data=True)
                   if d.get("type") == "Standard" and d.get("built") is True}
    new_codes: set[str] = set()
    changed: set[str] = set()
    backfill = False
    for code, fp in universe.items():
        if code not in built_codes:
            new_codes.add(code)
        elif not fp:
            continue  # 暂不可读：按未变更处理
        elif code not in old_fps:
            backfill = True
        elif old_fps[code] != fp:
            changed.add(code)
    removed = built_codes - set(universe)
    return new_codes, changed, removed, backfill


# ════════════════════════════════════════════════════════════════════════════
#  主入口
# ════════════════════════════════════════════════════════════════════════════

def build_graph(
    mode: str = "structured_only",
    graph_json_path: str | Path | None = None,
    doc_codes: list[str] | None = None,
    llm_model: str | None = None,
    force: bool = False,
) -> KnowledgeGraph:
    """构建知识图谱主入口。

    Args:
        mode: 'structured_only' 仅 PageIndex 结构化数据
              'full'            PageIndex + LLM 补充抽取
        graph_json_path: 图谱 JSON 保存路径
        doc_codes: 指定构建的文档代码列表；None 表示全量
        llm_model: 按次覆盖 LLM 抽取模型；None=跟随全局配置，''=系统默认
        force: True 时忽略现有图谱从零重建；False（默认）且已有图谱、
              未指定 doc_codes 时自动增量维护——仅处理新增/变更/删除文档，
              未变更文档零 LLM 开销，无变化时直接返回不重建

    Returns:
        构建完成的 KnowledgeGraph 实例
    """
    from graph_rag import get_graph_json_path
    from graph_rag.graph_build_config import get_param

    default_graph_path = get_graph_json_path()
    save_path = Path(graph_json_path) if graph_json_path else default_graph_path

    if _build_state["running"]:
        raise RuntimeError("图谱正在构建中，请勿重复触发")

    # 本次构建生效模型（页面按次指定优先），供 /build/status 展示
    effective_model = llm_model if llm_model is not None else get_param("graph_llm_model", "")

    _build_state.update(
        running=True, phase="", progress=0, stats={}, error="",
        items_done=0, items_total=0, items_unit="", llm_model=effective_model,
        started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        finished_at="", log=[], paused=False, cancelled=False,
    )

    _scope = _normalize_doc_codes(doc_codes) if doc_codes else None
    if _scope:
        _log(f"构建范围: 指定 {len(doc_codes)} 个文档 → 匹配 {len(_scope)} 个标准代码")
        for c in sorted(_scope):
            _log(f"  - {c}")
    else:
        _log("构建范围: 全量")

    # 断点 checkpoint 路径：与图谱同目录，命名 knowledge_graph{suffix}.checkpoint.json
    # （get_kg 按精确路径加载，不会误加载 checkpoint 文件）
    ckpt_path = save_path.with_name(save_path.stem + ".checkpoint.json")

    # 增量构建：有 doc_codes 且已有图谱文件时，加载现有图谱（force 时从零重建）
    incremental = bool(_scope) and save_path.exists() and not force
    resumed = False
    llm_ok = True
    # 结构化阶段（1+1b）是否已完整完成：add_edge 为追加式（非幂等），
    # 续建仅在 checkpoint 含完整结构化图谱时才跳过阶段 1/1b，
    # 否则从零重建（结构化零 LLM 开销，重建代价低）
    structured_done = False
    kg = None
    _ckpt_meta_mode: str | None = None  # 现存 checkpoint 的模式（清理决策用）
    # 断点续建：存在未完成构建 checkpoint 且模式/范围匹配时直接恢复
    # （checkpoint 已含结构化图谱与已抽取成果；LLM 阶段按台账跳过
    #  已提取条款，不重复消耗 LLM）
    if not incremental and not force and ckpt_path.exists():
        try:
            from graph_rag.kg_store import KnowledgeGraph as _KG
            _ck = _KG.from_json(str(ckpt_path))
            _meta = _ck._stats.get("checkpoint") or {}
            _ckpt_meta_mode = _meta.get("mode")
            _want_scope = sorted(_scope) if _scope else None
            if (_meta.get("mode") == mode
                    and (_meta.get("scope") or None) == _want_scope
                    and _meta.get("structured_done")
                    and _meta.get("extract_unit") == "document"):
                kg = _ck
                resumed = True
                structured_done = True
                _log(f"检测到未完成构建 checkpoint（{_meta.get('saved_at', '')}），断点续建: "
                     f"{kg.graph.number_of_nodes()} 节点, {kg.graph.number_of_edges()} 边, "
                     f"已提取 {len(kg._stats.get('llm_extracted', []) or [])} 文档段")
            else:
                _log("checkpoint 与本次构建模式/范围/抽取单位不匹配或结构化未完成，忽略（从零构建）")
        except Exception as e:
            _log(f"checkpoint 加载失败（忽略，从零构建）: {e}")

    # ── 自动增量维护：未指定 doc_codes + 已有图谱 + 非强制 → 只维护差异文档 ──
    # 新增/变更文档入重建范围；删除文档清理节点/台账；未变更文档零 LLM 开销。
    # full 模式下台账缺失的文档（如结构化图谱首次升级完整构建）仍会触发 LLM 补抽。
    auto_maint = False
    maint_noop = False
    maint_backfill = False
    maint_universe: dict[str, str] = {}
    skip_structure = False
    if kg is None and not _scope and not force and save_path.exists():
        _kg0 = None
        try:
            from graph_rag.kg_store import KnowledgeGraph as _KG
            _kg0 = _KG.from_json(str(save_path))
        except Exception as e:
            _log(f"自动维护：现有图谱加载失败（降级从零构建）: {e}")
        try:
            if _kg0 is None:
                raise RuntimeError("现有图谱不可用")
            _universe = _scan_doc_universe()
            if not _universe:
                # 文档全集扫描为空（库异常/未就绪）：不动现有图谱，安全退出
                _log("自动维护：文档全集扫描为空，保持现有图谱不变")
                kg = _kg0
                auto_maint = True
                maint_noop = True
            else:
                _new, _changed, _removed, _backfill = _maintenance_diff(_kg0, _universe)
                _ledger_docs = {k.split("::", 1)[0]
                                for k in (_kg0._stats.get("llm_extracted", []) or [])}
                _llm_pending = mode == "full" and any(
                    c not in _ledger_docs for c in _universe)
                _log(f"自动维护 diff: 新增 {len(_new)}、变更 {len(_changed)}、"
                     f"删除 {len(_removed)} 份文档"
                     + ("，存在缺失 LLM 抽取台账的文档" if _llm_pending else ""))
                if not _new and not _changed and not _removed and not _llm_pending:
                    kg = _kg0
                    auto_maint = True
                    maint_noop = True
                    maint_backfill = _backfill
                    maint_universe = _universe
                else:
                    kg = _kg0
                    auto_maint = True
                    incremental = True
                    maint_universe = _universe
                    _scope = _new | _changed
                    skip_structure = not _scope
                    # 删除文档清理：外部引用文档扫描为空时跳过（防瞬时故障误删）
                    if _removed:
                        _ref_in_graph = {n for n, d in kg.graph.nodes(data=True)
                                         if d.get("is_ref")}
                        if _ref_in_graph and not (_ref_in_graph & set(_universe)):
                            _skip = _removed & _ref_in_graph
                            if _skip:
                                _log(f"  外部引用文档扫描为空，暂不清理 {len(_skip)} 份外部文档（防误删）")
                                _removed = _removed - _skip
                    for code in sorted(_removed):
                        _rn = kg.remove_nodes_for_standard(code)
                        _log(f"  清理已删除文档 {code}: {_rn} 个节点")
                    if _removed:
                        _ledger_r = set(kg._stats.get("llm_extracted", []) or [])
                        kg._stats["llm_extracted"] = sorted(
                            k for k in _ledger_r
                            if k.split("::", 1)[0] not in _removed)
                        _dba = dict(kg._stats.get("doc_built_at", {}) or {})
                        for code in _removed:
                            _dba.pop(code, None)
                        kg._stats["doc_built_at"] = _dba
                        # 社区成员同步清理，避免悬空引用
                        for cid in list(kg.communities.keys()):
                            members = [m for m in kg.communities[cid]
                                       if m not in _removed
                                       and not any(m.startswith(f"{c}::") for c in _removed)]
                            if members:
                                kg.communities[cid] = members
                            else:
                                del kg.communities[cid]
        except Exception as e:
            if _kg0 is not None:
                # 图谱健康但扫描/diff 失败：保持现有图谱不变，
                # 绝不降级从零重建（防止误覆盖健康图谱与抽取成果）
                _log(f"自动维护 diff 失败（保持现有图谱不变，不重建）: {e}")
                kg = _kg0
                auto_maint = True
                maint_noop = True

    if kg is None:
        if incremental:
            from graph_rag.kg_store import KnowledgeGraph as _KG
            kg = _KG.from_json(str(save_path))
            _log(f"增量模式：已加载现有图谱 {kg.graph.number_of_nodes()} 节点, {kg.graph.number_of_edges()} 边")
        else:
            kg = KnowledgeGraph()
            if _scope:
                _log("全量构建：图谱文件不存在或无 doc_codes，从零开始")

    # 增量（显式范围/自动维护）：清除目标文档旧数据 + 提取台账。
    # 清除前保留范围外旧文档指向目标文档节点的引用边（cross_ref/llm_ref 等，
    # 无向图取邻接边），结构化构图完成后恢复——否则旧→新引用边随节点删除永久丢失。
    _preserved_in_edges: list[tuple[str, str, dict]] = []
    if incremental and _scope:
        _child_prefixes = tuple(f"{c}::" for c in _scope)
        # 仅保留跨文档引用/桥接类边；抽取衍生边（extracted_entity/llm_*）
        # 随目标文档重新抽取自然重建，保留反而产生陈旧重复关系
        _keep_rels = {"cross_ref", "cross_ref_standard", "llm_ref",
                      "island_bridge", "same_category_bridge",
                      "category_bridge", "fallback_bridge"}
        for code in sorted(_scope):
            if kg.graph.has_node(code):
                for pred in list(kg.graph.neighbors(code)):
                    if pred in _scope or pred.startswith(_child_prefixes):
                        continue
                    _edata = dict(kg.graph.edges[pred, code])
                    _edata["relations"] = [dict(r) for r in _edata.get("relations", [])]
                    if not ({r.get("relation") for r in _edata["relations"]} & _keep_rels):
                        continue
                    _preserved_in_edges.append((pred, code, _edata))
            removed = kg.remove_nodes_for_standard(code)
            if removed:
                _log(f"  清除 {code} 旧数据: {removed} 个节点")
        # 同步清除目标文档的提取台账（重建需重新抽取这些文档）
        _ledger0 = set(kg._stats.get("llm_extracted", []) or [])
        if _ledger0:
            _ledger1 = {k for k in _ledger0 if k.split("::", 1)[0] not in _scope}
            if len(_ledger1) != len(_ledger0):
                _log(f"  清除目标文档提取台账: {len(_ledger0) - len(_ledger1)} 条")
            kg._stats["llm_extracted"] = sorted(_ledger1)

    # 文档段级提取台账（"std::__seg{内容hash}"）：随 checkpoint/图谱经 _stats
    # 持久化，续建时跳过已提取段；抽取器合并成功后就地 add 新键
    ledger_keys: set[str] = set(kg._stats.get("llm_extracted", []) or [])
    _ckpt_state = {"t": time.time(), "n": len(ledger_keys)}

    def _save_checkpoint(force: bool = False) -> None:
        """持久化构建 checkpoint（原子写、紧凑格式）。

        周期调用节流：距上次保存 ≥120s 且新增 ≥20 文档段，或新增 ≥200 段
        才落盘；force=True（抽取结束/终止/异常）立即保存。
        保存失败仅记日志，绝不阻断构建。
        """
        try:
            now = time.time()
            n = len(ledger_keys)
            if not force:
                delta = n - _ckpt_state["n"]
                if delta <= 0:
                    return
                if not ((now - _ckpt_state["t"] >= 120 and delta >= 20) or delta >= 200):
                    return
            kg._stats["llm_extracted"] = sorted(ledger_keys)
            kg._stats["checkpoint"] = {
                "mode": mode,
                "scope": sorted(_scope) if _scope else None,
                "structured_done": structured_done,
                # 抽取单位标记：旧条款级 checkpoint 无此字段，续建时忽略从零重建
                "extract_unit": "document",
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_path.parent.mkdir(parents=True, exist_ok=True)
            kg.save_json(str(ckpt_path), indent=None)
            _ckpt_state["t"] = now
            _ckpt_state["n"] = n
            if force:
                _log(f"  构建 checkpoint 已保存: {ckpt_path.name}（已提取 {n} 文档段）")
        except Exception as e:
            _log(f"  checkpoint 保存失败（忽略，不影响构建）: {e}")

    try:
        # ── 自动维护：图谱已是最新，无需重建（旧图谱缺指纹时回填持久化一次） ──
        if maint_noop:
            if maint_backfill:
                kg._stats["doc_fingerprints"] = dict(maint_universe)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                kg.save_json(str(save_path))
                _log("  旧图谱文档指纹已回填持久化（后续增量维护依据）")
            _build_state["phase"] = "done"
            _build_state["progress"] = 100
            _build_state["stats"] = kg.get_stats()
            _log("图谱已是最新：无新增/变更/删除文档，无需重建")
            return kg

        # ── 阶段 1：PageIndex 结构化构图（续建时跳过：checkpoint 已含） ──
        _build_state["phase"] = "structured"
        t0 = time.time()
        if resumed:
            _log("阶段 1/4：续建模式，跳过结构化构图（checkpoint 已含）")
        elif skip_structure:
            _log("阶段 1/4：维护模式，无结构变更文档，跳过结构化构图")
        else:
            _log("阶段 1/4：PageIndex 结构化构图...")
            _build_from_page_index(kg, doc_codes=_scope)
            # 外部引用文档（search_refs 白名单，数据在源库）跨库构图
            _build_ref_docs(kg, doc_codes=_scope)
        _build_state["progress"] = 30
        _log(f"  结构化构图完成 ({time.time()-t0:.1f}s)："
             f"{kg.graph.number_of_nodes()} 节点, {kg.graph.number_of_edges()} 边")

        # 恢复范围外旧文档 → 重建文档的引用边（清除旧数据前暂存的入边）
        if _preserved_in_edges:
            _restored = 0
            for pred, code, edata in _preserved_in_edges:
                if (kg.graph.has_node(pred) and kg.graph.has_node(code)
                        and not kg.graph.has_edge(pred, code)):
                    kg.graph.add_edge(pred, code, **edata)
                    _restored += 1
            if _restored:
                _log(f"  保留旧文档指向重建文档的引用边: {_restored} 条")
    
        if not _check_build_pause_cancel():
            _save_checkpoint(force=True)
            _log("构建已终止（进度已保存至 checkpoint，再次构建可断点续建）")
            _build_state["phase"] = "cancelled"
            return kg
    
        # ── 阶段 1b：GraphRAG 文档注册表补充构图（续建时跳过：checkpoint 已含） ──
        t0b = time.time()
        if resumed:
            _log("阶段 1b：续建模式，跳过注册表构图（checkpoint 已含）")
        else:
            _log("阶段 1b：GraphRAG 文档注册表补充构图...")
            _build_from_graph_registry(kg)
        _build_state["progress"] = 40
        _log(f"  注册表构图完成 ({time.time()-t0b:.1f}s)："
             f"{kg.graph.number_of_nodes()} 节点, {kg.graph.number_of_edges()} 边")
        # 结构化阶段完整完成：此后的 checkpoint 可用于断点续建
        structured_done = True
        
        if not _check_build_pause_cancel():
            _save_checkpoint(force=True)
            _log("构建已终止（进度已保存至 checkpoint，再次构建可断点续建）")
            _build_state["phase"] = "cancelled"
            return kg
        
        # ── 阶段 2：LLM 补充抽取（可选） ──
        if mode == "full":
            _build_state["phase"] = "llm_extract"
            _log("阶段 2/4：LLM 补充抽取...")
            t0 = time.time()
            llm_ok = _build_from_llm(
                # 自动维护：LLM 范围交给台账裁决（None=遍历全部文档，
                # 未变更段命中台账零开销跳过，仅抽新增/变更/缺台账段）
                kg, doc_codes=None if auto_maint else _scope,
                extracted_keys=ledger_keys, checkpoint_cb=_save_checkpoint,
                llm_model=llm_model,
            )
            _build_state["progress"] = 60
            _log(f"  LLM 抽取完成 ({time.time()-t0:.1f}s)："
                 f"{kg.graph.number_of_nodes()} 节点, {kg.graph.number_of_edges()} 边")
            if not llm_ok:
                # 抽取异常/模块不可用：保留 checkpoint，下次同模式构建自动续建重试
                _save_checkpoint(force=True)
                _log("  LLM 抽取未完整完成，checkpoint 已保留（下次构建自动续建）")
        else:
            _build_state["progress"] = 60
            _log("阶段 2/4：跳过 LLM 抽取（mode=structured_only）")
        
        if not _check_build_pause_cancel():
            _save_checkpoint(force=True)
            _log("构建已终止（进度已保存至 checkpoint，再次构建可断点续建）")
            _build_state["phase"] = "cancelled"
            return kg
        
        # ── 阶段 3：孤岛检测与修复 ──
        _build_state["phase"] = "island_fix"
        _log("阶段 3/4：孤岛检测与修复...")
        t0 = time.time()
        island_stats = _fix_islands(kg)
        _build_state["progress"] = 80
        _log(f"  孤岛修复完成 ({time.time()-t0:.1f}s)："
             f"连通分量 {island_stats['total_components']} → "
             f"{kg.get_island_stats()['total_components']}，"
             f"修复前孤岛 {island_stats['island_count']} 个")
        
        if not _check_build_pause_cancel():
            _save_checkpoint(force=True)
            _log("构建已终止（进度已保存至 checkpoint，再次构建可断点续建）")
            _build_state["phase"] = "cancelled"
            return kg
        
        # ── 阶段 4：社区检测 + 持久化 ──
        _build_state["phase"] = "community"
        _log("阶段 4/4：社区检测 + 持久化...")
        t0 = time.time()
        kg.detect_communities()
        # 文档级节点归一化（RefStandard/引用标准/标准编号/孤儿条款 →
        # Standard + built 属性）：保存前执行，持久化后的图谱即为统一类型
        try:
            _norm = kg.normalize_doc_nodes()
            _log(f"  节点类型归一化: 合并 {_norm['merged']} 节点, "
                 f"类型改写 {_norm['retyped']} 节点")
        except Exception as e:
            _log(f"  节点类型归一化失败（忽略）: {e}")
        # 更新 _stats 元数据（built_at/build_mode/逐文档入图时间），
        # 然后 get_stats() 会合并计算值
        kg._stats.update({
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "build_mode": mode,
        })
        # 逐文档入图时间（供构建管理文档列表展示图谱构建状态）：
        # 本次构建范围内已入图的标准刷新时间，范围外保留历史值
        _now = time.strftime("%Y-%m-%d %H:%M:%S")
        doc_built_at = dict(kg._stats.get("doc_built_at", {}) or {})
        for n, d in kg.graph.nodes(data=True):
            if (d.get("type") == "Standard" and d.get("built") is True
                    and (_scope is None or n in _scope)):
                doc_built_at[n] = _now
        kg._stats["doc_built_at"] = doc_built_at
        # 文档内容指纹：下次自动增量维护的变更检测依据
        # （自动维护=全集刷新；显式增量=局部刷新；从零构建=全量扫描）
        try:
            if auto_maint:
                _fps = dict(maint_universe)
            elif incremental and _scope:
                _fps = dict(kg._stats.get("doc_fingerprints", {}) or {})
                _fps.update(_fingerprints_for_codes(_scope))
            else:
                _fps = _scan_doc_universe()
            kg._stats["doc_fingerprints"] = _fps
        except Exception as e:
            _log(f"  文档指纹更新失败（忽略，下次维护按回填处理）: {e}")
        # 提取台账随最终图谱持久化（供后续增量重建剔除/续建跳过）；
        # 构建成功完成，清除 checkpoint 标记
        kg._stats["llm_extracted"] = sorted(ledger_keys)
        kg._stats.pop("checkpoint", None)
        stats = kg.get_stats()
        # 确保目录存在
        save_path.parent.mkdir(parents=True, exist_ok=True)
        _log(f"  保存路径: {save_path}")
        kg.save_json(str(save_path))
        _build_state["progress"] = 100
        _log(f"  社区检测 + 持久化完成 ({time.time()-t0:.1f}s)："
             f"{len(kg.communities)} 个社区")

        # checkpoint 清理：仅删除已被本次成果取代的断点文件。
        # full 模式须 LLM 抽取完整完成才删（否则保留供续建重试）；
        # 异模式断点保留（如 full 中断后跑 structured_only 维护/增量，
        # full 断点仍供后续续建，不丢已抽取进度）
        # 先于云端 KV 双写执行：本地成果落盘即完成收尾，云端镜像
        # 耗时/失败不得拖住 checkpoint 清理与完成态上报。
        _ckpt_superseded = (
            resumed
            or (force and (mode != "full" or llm_ok))
            or (mode == "full" and llm_ok)
            or (_ckpt_meta_mode == mode and (mode != "full" or llm_ok or incremental))
        )
        if ckpt_path.exists() and _ckpt_superseded:
            try:
                ckpt_path.unlink()
                _log("  构建完成，断点 checkpoint 已清理")
            except Exception as e:
                _log(f"  checkpoint 清理失败（忽略）: {e}")

        _build_state["phase"] = "done"
        _build_state["stats"] = stats
        _log(f"构建完成！{stats['total_nodes']} 节点, "
             f"{stats['total_edges']} 边, "
             f"{stats['total_communities']} 社区, "
             f"{stats['connected_components']} 连通分量")

        # 双写云端 KV（仅默认路径；部署环境/多副本可从云端恢复）；
        # 后置尽力而为：跳过/失败均不影响已落盘的构建成果。
        # 流式压缩分片上传（数百 MB 大图安全），逐批进度写入构建日志
        if save_path == default_graph_path:
            try:
                from graph_rag.graph_kv import save_graph_to_kv
                if save_graph_to_kv(progress_cb=lambda m: _log(f"  [云端同步] {m}")):
                    _log("  图谱已同步云端 KV（部署环境可自动恢复）")
                else:
                    _log("  云端 KV 同步未生效（库不可用或写入失败，仅本地文件）")
            except Exception as e:
                _log(f"  云端 KV 同步失败（忽略，不影响构建）: {e}")

    except Exception as e:
        _build_state["error"] = str(e)
        _log(f"构建失败: {e}")
        logger.exception("图谱构建异常")
        # 崩溃前尽力保存进度（内部吞异常，不会掩盖原始错误）
        _save_checkpoint(force=True)
        raise
    finally:
        was_cancelled = _build_state.get("cancelled", False)
        _build_state["running"] = False
        _build_state["paused"] = False
        _build_state["cancelled"] = False
        _build_state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if was_cancelled and _build_state["phase"] != "done":
            _build_state["phase"] = "cancelled"
        # 构建收尾：显式回收构建期中间对象（实体/关系列表、LLM 抽取缓存），
        # 并记录进程 RSS，便于在监控侧对照渐进膨胀曲线定位峰值来源。
        try:
            import gc as _gc
            _gc.collect()
            from infra.memmon import get_rss_mb
            _rss = get_rss_mb()
            if _rss is not None:
                _log(f"图谱构建结束，进程 RSS ≈ {_rss:.0f}MB")
        except Exception:
            pass

    return kg


# ════════════════════════════════════════════════════════════════════════════
#  阶段 1：PageIndex 结构化构图
# ════════════════════════════════════════════════════════════════════════════

def _parent_clause_id(cid: str) -> str:
    """按条款编号推导父章节编号（确定性，零 LLM）。

    例："6.3.1" → "6.3"；"6.3" → "6"；"6" → ""（顶层章无父）。
    非编号型（如 "附录A"）无 "." 分隔，返回 ""。
    """
    parts = [p for p in str(cid).split(".") if p != ""]
    if len(parts) <= 1:
        return ""
    return ".".join(parts[:-1])


def _table_content_summary(table, max_len: int = 800) -> str:
    """表格内容摘要：列名 + 各列去重值（限采样）+ 表注。

    图节点 description 仅含标题，内容型查询（材料名/属性值）无法
    种子命中 Table 节点；摘要存入 content_summary 供 search_nodes 匹配。
    """
    parts: list[str] = []
    if table.columns:
        parts.append("列: " + "/".join(c.name for c in table.columns))
    for col in table.columns:
        vals: list[str] = []
        for row in table.rows:
            v = str(row.get(col.name, "") or "").strip()
            if v and v not in vals:
                vals.append(v)
            if len(vals) >= 12:
                break
        if vals:
            parts.append(f"{col.name}: " + "、".join(v[:24] for v in vals))
    for note in table.notes[:5]:
        parts.append("表注: " + note[:100])
    return "；".join(parts)[:max_len]


def _build_from_page_index(kg: KnowledgeGraph, doc_codes: set[str] | None = None) -> None:
    """从 PageIndex 结构化数据构建图谱（零 LLM 开销）。

    数据来源：
      - documents (StructuredStandard)  → Standard / Clause / Table 节点
      - cross_refs                      → 标准间引用边（RefStandard 节点）
      - category_index                  → Category 层级节点 + 包含边
      - attr_route_index                → Attribute 节点 + 路由边

    分片化（P0）：两遍扫描——
      ① merge_cloud_shards 轻量合并云端分片 + build_aggregate_indexes 流式重建
        跨文档聚合索引（category/attr_route/clause_table，不驻留全文）
      ② 逐标准加载分片构图（处理完即释放，内存 O(单标准)）
    旧单文件格式回退整库 load_kb_merged（行为不变）。

    Args:
        kg: 知识图谱实例
        doc_codes: 指定构建的标准代码集合；None 表示全量
    """
    import config as _cfg
    from knowledge_base.page_index import _store_enabled

    kb_path = _cfg.get_kb_json_path()

    # ── 分片化路径（P0 联动）：两遍扫描，不整库加载 ──
    if _store_enabled(kb_path):
        from knowledge_base.page_index_store import open_store
        store = open_store(kb_path)
        if not store.index_path.exists() and not store.docs_dir.exists():
            _log(f"  page_index 分片不存在: {store.root}，跳过结构化构图")
            return

        # 第一遍：轻量合并云端分片 + 流式重建跨文档聚合索引
        store.merge_cloud_shards()
        agg = store.build_aggregate_indexes(registry=None, routes=store.attribute_routes())
        _log(f"  聚合索引重建完成: {len(store.doc_codes())} 份标准")

        # 按 doc_codes 过滤文档（保留被引用标准的占位节点）
        if doc_codes:
            doc_list = [c for c in store.doc_codes() if c in doc_codes]
            _log(f"  已筛选: {len(doc_list)}/{len(store.doc_codes())} 份标准")
        else:
            doc_list = store.doc_codes()

        _total_docs = len(doc_list)
        _build_state["items_unit"] = "文档"
        _build_state["items_total"] = _total_docs
        _build_state["items_done"] = 0

        # ── 1.1 Standard / Clause / Table / Figure 节点 + 内部边（逐标准流式）──
        for _di, std_code in enumerate(doc_list, 1):
            std = store.get_doc(std_code)
            if std is None:
                continue
            _build_standard_nodes(kg, std_code, std, doc_codes)
            _build_state["items_done"] = _di
            if _total_docs > 0:
                _build_state["progress"] = int(_di / _total_docs * 30)

        # ── 1.2 cross_refs：标准间引用（与整库路径语义一致）──
        _log(f"  cross_refs 条目数: {len(agg['cross_refs'])}")
        for (src_std, src_clause), targets in agg["cross_refs"].items():
            if doc_codes and src_std not in doc_codes:
                # 增量维护：旧文档 → 范围内文档的引用也需补建，
                # 否则目标文档旧节点清除后旧→新引用边永久丢失
                targets = [t for t in targets if t[0] in doc_codes]
                if not targets or not kg.graph.has_node(src_std):
                    continue
            for (tgt_std, tgt_clause) in targets:
                if not kg.graph.has_node(tgt_std):
                    kg.add_node(tgt_std, "Standard",
                                standard_code=tgt_std,
                                description=f"被引用标准: {tgt_std}",
                                built=False)
                src_clause_id = f"{src_std}::{src_clause}" if src_clause else src_std
                if tgt_clause:
                    tgt_clause_id = f"{tgt_std}::{tgt_clause}"
                    if kg.graph.has_node(tgt_clause_id):
                        kg.add_edge(src_clause_id, tgt_clause_id, "cross_ref")
                    else:
                        kg.add_edge(src_std, tgt_std, "cross_ref_standard")
                else:
                    kg.add_edge(src_std, tgt_std, "cross_ref_standard")

        # ── 1.3 category_index：品类层级节点 + 包含边 ──
        _log(f"  category_index 条目数: {len(agg['category_index'])}")
        _build_category_nodes(kg, agg["category_index"], doc_codes)

        # ── 1.4 attr_route_index：属性节点 + 路由边 ──
        _log(f"  attr_route_index 条目数: {len(agg['attr_route_index'])}")
        _build_attr_route_nodes(kg, agg["attr_route_index"], doc_codes)

        _log(f"  结构化构图统计: {kg.graph.number_of_nodes()} 节点, "
             f"{kg.graph.number_of_edges()} 边")
        return

    # ── 旧单文件格式：整库加载（兼容回退）──
    from knowledge_base.page_index import load_kb_merged

    if not kb_path.exists():
        _log(f"  page_index.json 不存在: {kb_path}，跳过结构化构图")
        return

    kb, _merged = load_kb_merged(kb_path)
    _log(f"  PageIndex 加载完成: {len(kb.documents)} 份标准")

    # ── 按 doc_codes 过滤文档（保留被引用标准的 RefStandard 节点） ──
    if doc_codes:
        filtered_docs = {c: s for c, s in kb.documents.items() if c in doc_codes}
        _log(f"  已筛选: {len(filtered_docs)}/{len(kb.documents)} 份标准")
    else:
        filtered_docs = kb.documents

    # 文件级进度：本阶段以“文档”为计数单位，progress 在 0~30 区间按比例推进
    _total_docs = len(filtered_docs)
    _build_state["items_unit"] = "文档"
    _build_state["items_total"] = _total_docs
    _build_state["items_done"] = 0

    # ── 1.1 Standard / Clause / Table 节点 + 内部边 ──
    for _di, (std_code, std) in enumerate(filtered_docs.items(), 1):
        _build_standard_nodes(kg, std_code, std, doc_codes)

        # 更新文件级进度（文档计数 + progress 0~30 细粒度）
        _build_state["items_done"] = _di
        if _total_docs > 0:
            _build_state["progress"] = int(_di / _total_docs * 30)

    # ── 1.2 cross_refs：标准间引用（解决孤岛的核心） ──
    _log(f"  cross_refs 条目数: {len(kb.cross_refs)}")
    for (src_std, src_clause), targets in kb.cross_refs.items():
        # 仅处理已入图的标准（被筛选的或 RefStandard 外部引用）；
        # 增量维护时旧文档 → 范围内文档的引用也需补建（防引用边丢失）
        if doc_codes and src_std not in doc_codes:
            targets = [t for t in targets if t[0] in doc_codes]
            if not targets or not kg.graph.has_node(src_std):
                continue
        for (tgt_std, tgt_clause) in targets:
            # 被引用的外部标准：统一为 Standard(built=False) 占位节点
            # （历史类型 RefStandard 已由 normalize_doc_nodes 归一）
            if not kg.graph.has_node(tgt_std):
                kg.add_node(tgt_std, "Standard",
                            standard_code=tgt_std,
                            description=f"被引用标准: {tgt_std}",
                            built=False)

            # 条款级交叉引用
            src_clause_id = f"{src_std}::{src_clause}" if src_clause else src_std
            if tgt_clause:
                tgt_clause_id = f"{tgt_std}::{tgt_clause}"
                # 如果目标条款节点不存在，降级为标准级引用
                if kg.graph.has_node(tgt_clause_id):
                    kg.add_edge(src_clause_id, tgt_clause_id, "cross_ref")
                else:
                    kg.add_edge(src_std, tgt_std, "cross_ref_standard")
            else:
                kg.add_edge(src_std, tgt_std, "cross_ref_standard")

    # ── 1.3 category_index：品类层级节点 + 包含边 ──
    _log(f"  category_index 条目数: {len(kb.category_index)}")
    _build_category_nodes(kg, kb.category_index, doc_codes)

    # ── 1.4 attr_route_index：属性节点 + 路由边 ──
    _log(f"  attr_route_index 条目数: {len(kb.attr_route_index)}")
    _build_attr_route_nodes(kg, kb.attr_route_index, doc_codes)

    _log(f"  结构化构图统计: {kg.graph.number_of_nodes()} 节点, "
         f"{kg.graph.number_of_edges()} 边")


def _build_standard_nodes(kg: KnowledgeGraph, std_code: str, std, doc_codes) -> None:
    """单个标准的 Standard/Clause/Table/Figure 节点 + 内部边（分片化与整库共用）"""
    # Standard 节点（built=True 标记已由 PageIndex 结构化构建，
    # 与仅被引用的未构建标准占位节点（built=False）区分）
    kg.add_node(
        std_code, "Standard",
        title=std.title,
        category=std.category,
        description=f"{std.title}（{std.category}）",
        built=True,
    )
    # 增量重建时节点可能已存在为占位（built=False，add_node 不覆盖
    # 已有值），此处显式置位
    kg.graph.nodes[std_code]["built"] = True

    # Clause 节点 + Standard→Clause 边
    for cid, clause in std.clauses.items():
        clause_id = f"{std_code}::{cid}"
        kg.add_node(
            clause_id, "Clause",
            standard_code=std_code,
            clause_id=cid,
            title=clause.title,
            modality=clause.modality,
            description=f"{std_code} 条款 {cid}: {clause.title}",
        )
        kg.add_edge(std_code, clause_id, "has_clause")

        # Clause→Table 边
        for tid in clause.related_tables:
            table_id = f"{std_code}::{tid}"
            kg.add_edge(clause_id, table_id, "references_table")

    # Clause 父子层级边（确定性，按编号推导：6.3.1 隶属 6.3 隶属 6）
    # 使图遍历能在大章节↔小章节间上下钻取，体现章节隶属语义
    for cid in std.clauses.keys():
        parent_cid = _parent_clause_id(cid)
        if not parent_cid or parent_cid not in std.clauses:
            continue
        parent_node = f"{std_code}::{parent_cid}"
        child_node = f"{std_code}::{cid}"
        if kg.graph.has_node(parent_node) and kg.graph.has_node(child_node):
            kg.add_edge(parent_node, child_node, "has_subclause")

    # Table 节点 + 归属边
    for tid, table in std.tables.items():
        table_id = f"{std_code}::{tid}"
        kg.add_node(
            table_id, "Table",
            standard_code=std_code,
            table_id=tid,
            title=table.title,
            description=f"{std_code} {tid}: {table.title}",
            # 内容摘要（列名 + 各列去重值 + 表注）：使内容型查询
            # （如"冷拉碳素弹簧钢丝的试验切应力"）能种子命中表节点
            content_summary=_table_content_summary(table),
        )
        # 如果没有 clause 引用该表，建立 Standard→Table 直接边
        if not any(
            table_id in (c.related_tables or [])
            for c in std.clauses.values()
        ):
            kg.add_edge(std_code, table_id, "has_table")

    # Figure 节点 + 归属边（图片切块，VLM 生成题注/描述；兼容无 figures 的旧 KB）
    for fid, fig in (getattr(std, "figures", {}) or {}).items():
        figure_id = f"{std_code}::{fid}"
        caption = getattr(fig, "caption", "") or fid
        desc = getattr(fig, "description", "") or ""
        kg.add_node(
            figure_id, "Figure",
            standard_code=std_code,
            figure_id=fid,
            title=caption,
            description=f"{std_code} {caption}",
            # 内容摘要（题注 + 模型描述）：使内容型查询能种子命中图节点
            content_summary=(f"{caption} {desc}".strip())[:800],
        )
        # 就近关联到所属条款；无关联条款则挂到 Standard
        fig_clause = getattr(fig, "clause_id", "") or ""
        fig_clause_node = f"{std_code}::{fig_clause}" if fig_clause else ""
        if fig_clause_node and kg.graph.has_node(fig_clause_node):
            kg.add_edge(fig_clause_node, figure_id, "describes")
        else:
            kg.add_edge(std_code, figure_id, "has_figure")


def _build_ref_docs(kg: KnowledgeGraph, doc_codes: set[str] | None = None) -> None:
    """外部引用文档构图（跨库读取，全品类库支持）。

    全品类库经检索路由 search_refs 引用的外部文件（is_ref 虚拟条目）数据在源库，
    此前完全不在图谱链路内。此处按白名单逐文档从源库分片读取，复用
    _build_standard_nodes 构建同构节点，并：
      - Standard 节点打 kb_id/kb_name/kb_suffix/is_ref 来源标识（溯源/正文 join 跨库解析）
      - 按 std.category 挂接品类树，避免外部文档成为孤岛
    任何源库/单文档异常仅 log + 跳过，不阻断主库构建（对齐 ref_recall 降级规范）。
    """
    try:
        from graph_rag.ref_docs import iter_ref_docs
    except Exception as e:
        _log(f"  外部文档模块不可用，跳过跨库构图: {e}")
        return

    count = 0
    for code, std, source in iter_ref_docs(doc_codes):
        if _build_state.get("cancelled"):
            break
        try:
            _build_standard_nodes(kg, code, std, doc_codes)
            node = kg.graph.nodes[code]
            node["kb_id"] = source.get("kb_id", "")
            node["kb_name"] = source.get("kb_name", "")
            node["kb_suffix"] = source.get("kb_suffix", "")
            node["is_ref"] = True
            category = getattr(std, "category", "") or ""
            if category:
                _build_category_nodes(kg, {category: [code]}, doc_codes)
            count += 1
        except Exception as e:
            _log(f"  外部文档 {code} 构图失败（跳过）: {e}")
    if count:
        _build_state["items_total"] += count
        _build_state["items_done"] += count
        _log(f"  外部引用文档构图: {count} 份（跨库只读，源库数据零搬运）")


def _build_category_nodes(kg: KnowledgeGraph, category_index: dict, doc_codes) -> None:
    """category_index → Category 层级节点 + 包含边（分片化与整库共用）"""
    for cat_path, std_codes in category_index.items():
        # 按 doc_codes 过滤该品类下的标准
        scoped_codes = [sc for sc in std_codes if not doc_codes or sc in doc_codes]
        if not scoped_codes:
            continue
        # 品类路径如 "泵、阀及管路/塑料管材管件/PVC给水管材管件/PVC给水管"
        # 建立层级节点
        parts = [p.strip() for p in cat_path.split("/") if p.strip()]
        for i, part in enumerate(parts):
            cat_node_id = f"cat::{'/'.join(parts[:i+1])}"
            kg.add_node(
                cat_node_id, "Category",
                name=part,
                level=i,
                full_path="/".join(parts[:i+1]),
                description=f"品类: {part}",
            )
            # 父子品类边
            if i > 0:
                parent_id = f"cat::{'/'.join(parts[:i])}"
                kg.add_edge(parent_id, cat_node_id, "sub_category")

        # 最底层品类 → 标准
        leaf_cat_id = f"cat::{cat_path}"
        for sc in scoped_codes:
            kg.add_edge(leaf_cat_id, sc, "contains_standard")


def _build_attr_route_nodes(kg: KnowledgeGraph, attr_route_index: dict, doc_codes) -> None:
    """attr_route_index → Attribute 节点 + 路由边（分片化与整库共用）"""
    for key, route in attr_route_index.items():
        # 按 doc_codes 过滤：仅保留目标表所属标准在范围内的属性
        if doc_codes and route.standard_code not in doc_codes:
            continue
        # Attribute 节点（属性名取第一个别名）
        attr_name = route.attr_aliases[0] if route.attr_aliases else key
        attr_id = f"attr::{attr_name}"
        kg.add_node(
            attr_id, "Attribute",
            name=attr_name,
            aliases=route.attr_aliases,
            description=f"属性: {attr_name}（别名: {', '.join(route.attr_aliases[:3])}）",
        )

        # Attribute → Table 路由边
        table_id = f"{route.standard_code}::{route.table_id}"
        kg.add_edge(attr_id, table_id, "routes_to_table",
                    category=route.category,
                    target_column=route.target_column)


# ════════════════════════════════════════════════════════════════════════════
#  阶段 1b：GraphRAG 文档注册表补充构图
# ════════════════════════════════════════════════════════════════════════════

def _build_from_graph_registry(kg: KnowledgeGraph) -> None:
    """从 GraphRAG 文档注册表补充构建图谱。

    对注册表中已完成解析的文档：
    - 若对应的 Standard 节点已存在（来自 PageIndex），仅更新元数据
    - 若不存在，创建新的 Document 节点并归入品类体系
    """
    try:
        from graph_rag.doc_registry import get_built_docs
    except Exception as e:
        _log(f"  无法加载 doc_registry: {e}，跳过注册表构图")
        return

    docs = get_built_docs()
    if not docs:
        _log("  注册表无文档，跳过")
        return

    added = updated = 0
    for doc in docs:
        code = doc.get("code", "")
        filename = doc.get("filename", "")

        if not code:
            continue

        # 检查是否已在图谱中（可能已被 PageIndex 添加为 Standard 节点）
        if kg.graph.has_node(code):
            # 更新元数据：补充 oss_url/file_path 信息
            node_data = kg.graph.nodes[code]
            node_data["graph_doc_filename"] = filename
            node_data["graph_doc_oss_url"] = doc.get("oss_url", "")
            node_data["graph_doc_built_at"] = doc.get("built_at", "")
            updated += 1
        else:
            # 创建新节点（独立导入的文档：未进 PageIndex，仅占位）
            from pathlib import Path
            stem = Path(filename).stem if filename else code
            kg.add_node(
                code, "Standard",
                title=stem,
                category="GraphRAG导入",
                description=f"GraphRAG 导入文档: {filename}",
                built=False,
                graph_doc_filename=filename,
                graph_doc_oss_url=doc.get("oss_url", ""),
                graph_doc_built_at=doc.get("built_at", ""),
            )
            added += 1

    _log(f"  注册表构图: 新增 {added} 节点, 更新 {updated} 节点元数据")


# ════════════════════════════════════════════════════════════════════════════
#  阶段 2：LLM 补充抽取（可选）
# ════════════════════════════════════════════════════════════════════════════

def _build_from_llm(
    kg: KnowledgeGraph,
    doc_codes: set[str] | None = None,
    extracted_keys: set[str] | None = None,
    checkpoint_cb: "Callable[[bool], None] | None" = None,
    llm_model: str | None = None,
) -> bool:
    """从 PageIndex 文档全文进行 LLM 实体关系抽取（文件级，补充图谱）。

    流程：
    1. 遍历本库 + 外部白名单文档，整份文档素材组装为大段（PageIndex 文本）
    2. LLM 实体关系抽取（并发 + 有界窗口，每段一次调用）
    3. 实体归一化：将 LLM 抽取实体与 PageIndex 节点对齐（clause 锚定条款）
    4. 合并到统一图谱；成功文档段记入 extracted_keys 台账

    Returns:
        True 抽取流程完整执行（含用户终止后的正常收尾）；
        False 模块不可用/异常中断——调用方保留 checkpoint 供续建重试。
    """
    try:
        from graph_rag.llm_extractor import extract_entities_from_kb
        from graph_rag.graph_build_config import get_param
        # 按次覆盖优先（None=跟随全局配置；''=系统默认），与 /build/status 展示同口径
        llm_model = llm_model if llm_model is not None else get_param("graph_llm_model", "")
        if llm_model:
            _log(f"  LLM 抽取模型: {llm_model}")
        else:
            _log("  LLM 抽取模型: 系统默认")

        # 文件级进度回调：LLM 抽取以“文档”为单位，progress 在 40~60 区间推进
        def _llm_progress(done: int, total: int) -> None:
            _build_state["items_unit"] = "文档"
            _build_state["items_total"] = total
            _build_state["items_done"] = done
            if total > 0:
                _build_state["progress"] = 40 + int(min(done, total) / total * 20)

        extract_entities_from_kb(
            kg, cancel_check=is_build_cancelled,
            doc_codes=doc_codes, model=llm_model,
            progress_cb=_llm_progress,
            extracted_keys=extracted_keys,
            checkpoint_cb=checkpoint_cb,
        )
        return True
    except ImportError:
        _log("  llm_extractor 模块不可用，跳过 LLM 抽取")
        return False
    except _BuildCancelled:
        _log("  LLM 抽取已终止")
        return False
    except Exception as e:
        _log(f"  LLM 抽取异常（非致命，继续结构化图谱）: {e}")
        logger.exception("LLM 抽取异常")
        # 异常中断：强制保存已完成的抽取进度，供下次续建
        if checkpoint_cb:
            try:
                checkpoint_cb(True)
            except Exception:
                pass
        return False


class _BuildCancelled(Exception):
    """构建被终止时抛出的内部异常"""


# ════════════════════════════════════════════════════════════════════════════
#  阶段 3：孤岛检测与修复
# ════════════════════════════════════════════════════════════════════════════

def _fix_islands(kg: KnowledgeGraph) -> dict:
    """4 层孤岛修复策略。

    1. cross_refs 连接（阶段 1 已处理，此处为统计）
    2. Category 归拢：同品类标准共享 Category 父节点
    3. Attribute 共享：不同标准的相同属性指向同一 Attribute 节点
    4. 兜底连接：仍孤立的连通分量，按品类相似度建立弱连接

    Returns:
        修复前的孤岛统计
    """
    # 读取动态配置，降级到 config.py 默认值
    try:
        from graph_rag.graph_build_config import get_param
        min_size = int(get_param("graph_island_min_size", ISLAND_MIN_COMPONENT_SIZE))
    except Exception:
        min_size = ISLAND_MIN_COMPONENT_SIZE

    pre_stats = kg.get_island_stats(min_size=min_size)
    _log(f"  修复前: {pre_stats['total_components']} 连通分量, "
         f"{pre_stats['island_count']} 孤岛")

    if pre_stats["island_count"] == 0:
        _log("  无孤岛，跳过修复")
        return pre_stats

    # ── 策略 2：Category 归拢 ──
    # 已在阶段 1.3 中完成（品类包含边），此处检查效果
    _log("  策略 2 (Category 归拢): 已在结构化构图中完成")

    # ── 策略 3：Attribute 共享 ──
    # 已在阶段 1.4 中完成（属性路由边），此处检查效果
    _log("  策略 3 (Attribute 共享): 已在结构化构图中完成")

    # ── 策略 4：兜底连接 ──
    # 对仍然孤立的连通分量，按品类建立弱连接
    components = kg.get_connected_components()
    components.sort(key=len, reverse=True)

    if len(components) <= 1:
        _log("  策略 4 (兜底连接): 图已连通，无需修复")
        return pre_stats

    main_component = components[0]
    small_components = [c for c in components[1:] if len(c) < ISLAND_MIN_COMPONENT_SIZE * 3]

    connected_count = 0
    for small_comp in small_components:
        # 尝试找到该分量中的 Standard 节点，通过品类关联到主分量
        std_nodes = [n for n in small_comp
                     if kg.graph.nodes[n].get("type") in ("Standard", "RefStandard")]
        if not std_nodes:
            # 没有标准节点，找任意节点连到主分量的某个品类节点
            any_node = next(iter(small_comp))
            # 在主分量中找一个 Category 节点连接
            cat_in_main = [n for n in main_component
                          if kg.graph.nodes[n].get("type") == "Category"]
            if cat_in_main:
                kg.add_edge(any_node, cat_in_main[0], "island_bridge")
                connected_count += 1
            continue

        for std_node in std_nodes:
            node_data = kg.graph.nodes[std_node]
            category = node_data.get("category", "")
            if not category:
                continue

            # 在主分量中找同品类的标准
            matched = False
            for main_node in main_component:
                main_data = kg.graph.nodes[main_node]
                if main_data.get("type") == "Standard" and main_data.get("category") == category:
                    kg.add_edge(std_node, main_node, "same_category_bridge")
                    matched = True
                    connected_count += 1
                    break

            if not matched:
                # 在主分量中找同品类的 Category 节点
                cat_nodes = [n for n in main_component
                            if kg.graph.nodes[n].get("type") == "Category"
                            and category.lower() in kg.graph.nodes[n].get("name", "").lower()]
                if cat_nodes:
                    kg.add_edge(std_node, cat_nodes[0], "category_bridge")
                    connected_count += 1
                else:
                    # 最终兜底：连到主分量中任意 Standard 节点
                    any_main_std = next(
                        (n for n in main_component
                         if kg.graph.nodes[n].get("type") == "Standard"),
                        None
                    )
                    if any_main_std:
                        kg.add_edge(std_node, any_main_std, "fallback_bridge")
                        connected_count += 1

    _log(f"  策略 4 (兜底连接): 建立了 {connected_count} 条桥接边")
    
    post_stats = kg.get_island_stats(min_size=min_size)
    _log(f"  修复后: {post_stats['total_components']} 连通分量, "
         f"{post_stats['island_count']} 孤岛")
    return pre_stats
