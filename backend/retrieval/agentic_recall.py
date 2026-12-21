# -*- coding: utf-8 -*-
"""
章节层级智能二次召回（Agentic Hierarchical Recall）—— 测试功能
═══════════════════════════════════════════════════════════════════
让已构建的章节层级（ClauseContent.parent_id / ancestor_titles /
kb.clause_index[(std, clause_id)]）真正发挥作用：

在主问答流式链路里，先用一轮「工具决策」判断当前检索上下文是否足以完整作答；
不足时由模型生成一个聚焦 query（可带 standard_code / clause_id 锚点），后端据此做
**章节层级扩展（父/兄弟/子条款）+ 小批量向量/关键词召回**，合并去重、统一 rerank
后补充进上下文，再流式生成最终回答。

由管理后台 KV 开关（feature_flag:{env}:hierarchy_search）控制，默认关闭。
全链路容错：模型不支持 tools / 返回空 / JSON 解析失败 / 检索异常，均安全降级为
「不补充、原样返回」，绝不阻断主问答。
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

# ── 子query 偏离防护参数 ──────────────────────────────────────────────
# 核心问题字符 2-gram 在子query中的覆盖率低于此阈值，判定为「主题偏离」，
# 需把原问题核心主题融合回检索词，避免二次召回跑偏到上下文里被引用的其他标准。
_QUERY_DRIFT_COVERAGE = 0.35
_STD_PREFIX_RE = re.compile(r'^\s*[【\[][^】\]]*[】\]]\s*')
_TRAILING_PUNCT_RE = re.compile(r'[？?。！!，,、；;\s]+$')

# 工具 schema（OpenAI function-calling，供 llm_client.chat(tools=...)）
_HIERARCHICAL_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "hierarchical_search",
        "description": (
            "当且仅当现有检索上下文不足以完整回答用户问题时调用：沿标准章节层级"
            "（父章节/兄弟条款/子条款）并配合小批量语义召回补充证据。"
            "若现有上下文已足够作答，请勿调用本工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "补充检索词。构造铁律：必须【保留用户原问题的核心主题与关键技术术语】"
                        "（如物质名「氯乙烯单体」、指标名「限量」「卫生要求」等），"
                        "在此基础上只【叠加】当前上下文缺失的那个维度，绝不能【替换】掉原问题的核心主题。"
                        "若用户问题含英文术语而上下文为中文，子query 必须补充该英文术语最可能的"
                        "中文对照词与所属产品领域词（如 distance between trolleys → 小车距离 起重机）。"
                        "严禁把子query的主体换成上下文里被引用或偶然出现的其他标准号"
                        "（例如 GB/T 17219），除非用户问题本身就是在问该标准。"
                        "去掉疑问词与标点，输出精炼的陈述式检索词。"
                        "示例：原问题「饮用水管材氯乙烯单体限量及配套卫生标准」→ "
                        "子query 应为「饮用水管材 氯乙烯单体含量 限量 卫生要求」，"
                        "而不是「GB/T 17219 卫生安全性评价标准 限值」。"
                    ),
                },
                "standard_code": {
                    "type": "string",
                    "description": (
                        "可选，限定标准号（如 GB/T 10002.1-2023）。【铁律】仅当用户问题本身"
                        "明确写出了该标准号时才允许填写；若用户未指定标准号、或现有上下文与"
                        "问题主题不匹配，必须留空做全局检索——错误限定标准号会让二次召回完全失效。"
                    ),
                },
                "clause_id": {
                    "type": "string",
                    "description": "可选，锚点条款号（如 6.3.1），后端将沿其父/兄弟/子条款扩展；可从下方带编号候选的条款号中选取",
                },
            },
            "required": ["query"],
        },
    },
}

_DECISION_SYSTEM_PROMPT = (
    "你是检索充分性判定器。给定用户问题与已检索到的上下文（每条以 [来源N] 编号，"
    "条款正文可能带有「[章节层级 A > B > C]」前缀，体现小章节隶属大章节的关系）。\n"
    "请判断：仅凭现有上下文能否完整、准确地回答用户问题？\n"
    "- 若能完整回答：不要调用任何工具，直接回复「足够」。\n"
    "- 若不足（缺少父章节约定、兄弟条款、子条款细节、被引用的其他条款，或问题涉及"
    "「提出部门/归口单位/起草单位/起草人」等前言附加说明类信息而现有上下文未覆盖）："
    "调用 hierarchical_search 工具，给出一个聚焦的简单 query，并尽量附上 standard_code 与 "
    "clause_id 锚点（锚点从现有候选的条款号中选取最相关的一个），以便沿章节层级补充证据。\n"
    "【子query 构造铁律】query 必须以用户原问题的核心主题为骨架（保留其中的物质名、指标名、"
    "限量对象等关键术语），只在其上补充缺失的那个维度；不得用上下文里被引用或偶然出现的其他"
    "标准号（如 GB/T 17219）替换掉原问题的核心主题，除非用户问题本身就是在问该标准。\n"
    "特别注意：如果用户问题涉及具体试验参数（温度、时间、压力、液体型号等）或具体限值要求，"
    "必须确认上下文里已经包含这些具体数值/限值；如果上下文只是泛泛提到试验方法但缺少具体数值，"
    "判定为不足，必须调用工具补充检索。\n"
    "【标准号限定铁律】只有用户问题明确给出标准号时才允许在 standard_code 填写；用户未指定"
    "标准号时 standard_code 与 clause_id 必须留空，由后端全局检索；若现有上下文与问题主题"
    "明显不匹配（如问英文术语却召回无关中文标准），更不得沿用上下文里的标准号做限定。\n"
    "只做一次判断，不要臆造上下文里不存在的信息。"
)

# ── 补充检索词推断提示词：首轮证据缺失/主题不匹配时使用 ────────────────
# 此时现有上下文无法提供缺失信息（甚至完全无关），改由模型基于自身领域知识推断
# 检索缺口（英文术语的中文对照、所属产品领域、意图词），生成针对性补充检索词，
# 避免「子query ≈ 原query」导致跨语言/术语缺口无法弥合（如 distance between
# trolleys 需补「小车距离 起重机」才能命中中文国标条款）。
_QUERY_REWRITE_SYSTEM_PROMPT = (
    "你是国标检索词扩展专家。用户问题在当前知识库首轮检索中未找到相关证据"
    "（或召回内容与主题无关）。请基于自身领域知识推断缺失的检索维度，生成补充检索词。\n"
    "要求：\n"
    "1. 必须完整保留用户原问题的核心术语（含英文原文），严禁替换主题；\n"
    "2. 若原问题含英文术语，补充 2-3 个最可能的中文术语对照"
    "（如 distance between trolleys → 小车距离 吊车间距 拖车间距）；\n"
    "3. 补充该术语所属的产品/领域词（如 起重机 桥式起重机 门式起重机 PVC-U 管材）"
    "与意图词（定义 限值 试验方法 要求）；\n"
    "4. 输出精炼陈述式检索词（空格分隔的关键词组合，中英文均包含），"
    "不要疑问句、不要解释、不要添加标准号（除非用户问题明确给出）；\n"
    "5. 只输出检索词本身，不超过 60 字。"
)


def _core_question(query: str) -> str:
    """剔离原问题开头的【标准号】前缀与结尾疑问标点，得到核心主题文本。"""
    q = (query or "").strip()
    q = _STD_PREFIX_RE.sub("", q)
    q = _TRAILING_PUNCT_RE.sub("", q).strip()
    return q or (query or "").strip()


# 用户 query 中显式标准号（如 GB/T 27997-2026、GB/T 10002.1-2023）——
# 这是唯一可靠的文件范围信号：存在时才允许限定二次召回范围。
_QUERY_STD_RE = re.compile(
    r'((?:GB|JB|HG|QB|DB|ISO|ASTM|EN|JIS)(?:/\s*[TZ])?\s*\d+(?:\.\d+)*(?:\s*-\s*\d{4})?)',
    re.I,
)


def _extract_query_std(query: str) -> str:
    """提取用户 query 中显式给出的标准号；未给出则返回空串（表示范围未知、严禁限定）。"""
    m = _QUERY_STD_RE.search(query or "")
    return m.group(1).strip() if m else ""


def _char_bigrams(s: str) -> set:
    """字符 2-gram 集合（去空白），用于粗粒度中文重叠度量。"""
    s = re.sub(r"\s+", "", s or "")
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _coverage(core: str, cand: str) -> float:
    """core 的字符 2-gram 在 cand 中的覆盖率（0~1），衡量 cand 是否保留了 core 主题。"""
    cb = _char_bigrams(core)
    if not cb:
        return 1.0
    tb = _char_bigrams(cand)
    return len(cb & tb) / len(cb)


def _guard_query_drift(original: str, tool_query: str) -> tuple:
    """子query 偏离防护：若模型生成的 tool_query 丢失了原问题核心主题（例如问
    「氯乙烯单体限量」却生成「GB/T 17219 卫生安全性评价标准」），则将核心主题
    融合回检索词（核心在前、模型补充维度在后），确保向量/关键词/rerank 都忠于用户意图。
    返回 (final_query, drifted)。"""
    core = _core_question(original)
    if not core or not tool_query:
        return tool_query, False
    cov = _coverage(core, tool_query)
    if cov >= _QUERY_DRIFT_COVERAGE:
        return tool_query, False
    blended = f"{core} {tool_query}".strip()
    logger.info(
        f"  ⚠️ 子query 偏离原问题核心（覆盖率 {cov:.2f} < {_QUERY_DRIFT_COVERAGE}）："
        f"'{tool_query}' → '{blended}'"
    )
    return blended, True


def _rewrite_recall_query(query: str, context: str | None, model: str | None) -> str:
    """首轮证据缺失/主题不匹配时：让模型基于领域知识 + 现有上下文推断缺失检索维度，
    生成针对性补充检索词。失败返回空串（调用方回退原问题）。"""
    try:
        from api.llm_client import get_client
        messages = [
            {"role": "system", "content": _QUERY_REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"用户问题：{query}\n\n"
                f"首轮已检索到的上下文（可能与问题无关或信息不足）：\n{(context or '')[:2500]}\n\n"
                f"请生成补充检索词。"
            )},
        ]
        res = get_client().chat(messages, model=model, timeout=8, max_retries=0)
        text = ((res or {}).get("answer") or "").strip()
        # 容错：模型可能多行输出/带引号，只取首行并去引号
        text = text.splitlines()[0].strip() if text else ""
        text = text.strip().strip('"').strip('「」').strip()
        if text and len(text) <= 120:
            logger.info(f"  🧠 补充检索词推断：'{query}' → '{text}'")
            return text
        return ""
    except Exception as e:
        logger.warning(f"补充检索词生成失败（回退原问题）: {e}")
        return ""


def _resolve_anchor(standard_code: str, clause_id: str, existing: list[dict]) -> tuple[str, str]:
    """确定层级扩展锚点：优先用模型显式给出的 (std, cid)；否则回退到现有 top 候选的 meta。"""
    std = (standard_code or "").strip()
    cid = (clause_id or "").strip()
    if std and cid:
        return std, cid
    for c in existing or []:
        m = c.get("meta", {}) or {}
        s = (m.get("standard_code", "") or "").strip()
        cl = (m.get("clause_id", "") or "").strip()
        if s and cl:
            return (std or s), (cid or cl)
    return std, cid


def _expand_hierarchy(kb, std: str, cid: str) -> list[dict]:
    """沿章节层级扩展锚点条款：自身 + 父条款 + 兄弟条款（同父）+ 子条款，限同一标准。"""
    out: list[dict] = []
    clause_index = getattr(kb, "clause_index", {}) or {}
    anchor = clause_index.get((std, cid))
    if anchor is None:
        return out

    targets: list[tuple[str, object, str]] = [(cid, anchor, "self")]
    pid = getattr(anchor, "parent_id", "") or ""

    # 父条款
    if pid:
        parent = clause_index.get((std, pid))
        if parent is not None:
            targets.append((pid, parent, "parent"))

    # 兄弟条款（同 parent_id）+ 子条款（parent_id == 锚点）
    for (s, c), cl in clause_index.items():
        if s != std or c == cid:
            continue
        cpid = getattr(cl, "parent_id", "") or ""
        if pid and cpid == pid:
            targets.append((c, cl, "sibling"))
        elif cpid == cid:
            targets.append((c, cl, "child"))

    for clause_id, cl, origin in targets:
        try:
            out.append({
                "text": cl.to_text(),
                "score": 0.5,  # 占位分，随后由 _unified_rerank 覆盖为语义相关度
                "meta": {
                    "type": "clause",
                    "standard_code": std,
                    "clause_id": clause_id,
                    "page_num": getattr(cl, "page_num", 0),
                    "page_label": getattr(cl, "page_label", ""),
                    "hierarchy_origin": origin,
                },
                "source": "层级召回",
            })
        except Exception as e:
            logger.debug(f"层级扩展条款 {std} {clause_id} 序列化失败: {e}")
    return out


def _hierarchy_secondary_recall(
    query: str, standard_code: str, clause_id: str, existing: list[dict],
    global_recall: bool = False,
    kb_suffix: str | None = None,
    embed_model: str | None = None,
    enable_simple_rag: bool | None = None,
) -> tuple[list[dict], str, str]:
    """执行二次召回：层级扩展 + 小批量向量/关键词/SimpleRAG 召回 → 去重 → 统一 rerank → 限量。

    global_recall=True 时不从首轮候选推导锚点标准（保持全局、不硬过滤标准号），
    用于首轮召回弱/无关（如误锚 GB/T 10002.1）时的全局补救召回。

    kb_suffix / embed_model：多知识库按请求作用域（None 时跟随全局活跃库）。

    enable_simple_rag：SimpleRAG 集合二次召回三态开关。None=跟随全局功能开关
    simple_rag（默认开启）；True/False=请求级显式开/关。关闭时二次召回也不混入
    SimpleRAG 切块（与「关闭后检索仅使用多级索引」的开关语义全链路一致）。

    返回 (added_candidates, anchor_std, anchor_cid)。added 为空表示无可补充证据。
    """
    from config import AGENTIC_RECALL_MAX_DOCS, AGENTIC_RECALL_VECTOR_TOP_K
    from retrieval.retriever import get_kb, _unified_rerank
    from retrieval.layer2 import search_layer2
    from retrieval.hybrid_search import keyword_search
    from vector_store import get_vector_store
    from config import SIMPLE_RAG_COLLECTION

    kb = get_kb(kb_suffix)
    # 作用域向量表（与首轮检索同一知识库；None 时 get_vector_store 跟随全局活跃库）
    main_store = get_vector_store(None, collection_name="pvc_u_clauses", suffix=kb_suffix)
    simple_store = get_vector_store(None, collection_name=SIMPLE_RAG_COLLECTION, suffix=kb_suffix)
    # global_recall：首轮证据不可信时不从候选推导锚点，保持全局（不硬过滤标准）
    if global_recall:
        anchor_std, anchor_cid = "", ""
    else:
        anchor_std, anchor_cid = _resolve_anchor(standard_code, clause_id, existing)
    existing_texts = {(c.get("text", "") or "") for c in (existing or [])}

    batch: list[dict] = []

    # 0. 元信息证据保底：封面/前言/附加说明（_fallback_*）+ 范围条款（第 1 章）。
    # 这类条款 BM25 词面分低、rerank 易打低分，但它们承载「标准是什么/名称/适用范围/
    # 品类/起草单位」等元信息。打 meta_evidence 标记后，统一 rerank 分数保底、
    # 动态上下文选择无条件保留，避免「是什么标准」类问题漏召回封面页而误答未查询到。
    if anchor_std:
        clause_index = getattr(kb, "clause_index", {}) or {}
        meta_targets: list[tuple[str, str]] = []
        fallback_n = 0
        for (s, c) in clause_index.keys():
            if s != anchor_std:
                continue
            if c.startswith("_fallback"):
                # 仅前 3 个 fallback（通常为封面/前言/标准名）保底，避免占满上下文配额
                if fallback_n < 3:
                    meta_targets.append((c, "preface"))
                fallback_n += 1
            elif c == "1":  # 第 1 章通常为「范围」
                meta_targets.append((c, "scope"))
        for c, origin in meta_targets:
            try:
                cl = clause_index.get((anchor_std, c))
                if cl is None:
                    continue
                batch.append({
                    "text": cl.to_text(),
                    "score": 0.9,  # 占位高分，随后由 _unified_rerank 按 meta_evidence 保底
                    "meta": {
                        "type": "clause",
                        "standard_code": anchor_std,
                        "clause_id": c,
                        "page_num": getattr(cl, "page_num", 0),
                        "page_label": getattr(cl, "page_label", ""),
                        "hierarchy_origin": origin,
                        "meta_evidence": "cover" if c.startswith("_fallback") else "scope",
                    },
                    "source": "封面范围召回" if origin == "scope" else "前言召回",
                })
            except Exception as e:
                logger.debug(f"纳入元信息条款失败 {c}: {e}")

    # 1. 章节层级扩展
    if anchor_std and anchor_cid:
        try:
            batch.extend(_expand_hierarchy(kb, anchor_std, anchor_cid))
        except Exception as e:
            logger.warning(f"层级扩展失败（跳过）: {e}")

    # 2. 小批量向量召回（有锚点标准号则硬过滤到该标准）
    filter_meta = {"standard_code": anchor_std} if anchor_std else None
    try:
        _, vec_cands = search_layer2(query, kb=kb, filter_meta=filter_meta, skip_rerank=True,
                                     vector_store=main_store, embed_model=embed_model)
    except Exception as e:
        logger.warning(f"二次向量召回失败（跳过）: {e}")
        vec_cands = []
    for c in (vec_cands or [])[:AGENTIC_RECALL_VECTOR_TOP_K]:
        c.setdefault("source", "二次召回")
        batch.append(c)

    # 2.5 SimpleRAG 集合二次召回：全局问答时正确块常落在 SimpleRAG 集合（原始文档
    # 直切），主库向量召回易漏。但该通道必须受「SimpleRAG 协作检索」开关约束
    # （全局 KV 功能开关 simple_rag，请求级 enable_simple_rag 覆盖优先）：开关关闭后
    # 检索全链路（含二次召回）应仅用多级索引。旧「始终召回」设计导致开关关闭后
    # 品牌手册问答等场景（A-RAG 开启且首轮上下文不足触发二次召回）检索上下文仍混入
    # SimpleRAG 切块，与「关闭后不再混合 SimpleRAG」的开关语义矛盾。
    if enable_simple_rag is None:
        try:
            from retrieval.feature_flags import get_flag
            _simple_on = get_flag("simple_rag", default=True)
        except Exception:
            _simple_on = True
    else:
        _simple_on = bool(enable_simple_rag)
    simple_cands: list[dict] = []
    if _simple_on:
        try:
            from knowledge_base.simple_rag import search_simple_rag
            simple_cands = search_simple_rag(
                query, top_k=AGENTIC_RECALL_VECTOR_TOP_K,
                filter_standard_code=anchor_std or None, skip_rerank=True,
                vector_store=simple_store, embed_model=embed_model,
            )
        except Exception as e:
            logger.warning(f"二次 SimpleRAG 召回失败（跳过）: {e}")
            simple_cands = []
    else:
        logger.info("  SimpleRAG 开关关闭：二次召回跳过 SimpleRAG 集合")
    for c in (simple_cands or [])[:AGENTIC_RECALL_VECTOR_TOP_K]:
        # 标为 SimpleRAG（而非「二次召回」），使其享受 _select_context_candidates 的
        # SimpleRAG 保底槽，确保即使 rerank 分偏低也能进入最终上下文。
        c["source"] = "SimpleRAG"
        batch.append(c)

    # 3. 小批量关键词召回
    try:
        kw_cands = keyword_search(
            query, kb, top_k=AGENTIC_RECALL_VECTOR_TOP_K,
            filter_standard_code=anchor_std or None,
        )
    except Exception as e:
        logger.warning(f"二次关键词召回失败（跳过）: {e}")
        kw_cands = []
    for c in (kw_cands or []):
        c.setdefault("source", "二次召回")
        batch.append(c)

    # 4. 去重（剔除已在现有上下文中的、以及批次内重复的文本）
    seen = set(existing_texts)
    deduped: list[dict] = []
    for c in batch:
        t = c.get("text", "") or ""
        if not t or t in seen:
            continue
        seen.add(t)
        deduped.append(c)
    if not deduped:
        return [], anchor_std, anchor_cid

    # 5. 统一 rerank 排序后限量（与主模块排序口径一致）
    try:
        deduped = _unified_rerank(query, deduped, top_k=AGENTIC_RECALL_MAX_DOCS)
    except Exception as e:
        logger.warning(f"二次召回 rerank 失败，退回启发式序: {e}")
        deduped = deduped[:AGENTIC_RECALL_MAX_DOCS]

    return deduped[:AGENTIC_RECALL_MAX_DOCS], anchor_std, anchor_cid


def _parse_tool_call(tool_calls: list) -> tuple[str, dict] | None:
    """从 chat() 返回的 tool_calls 中解析第一个 hierarchical_search 调用（容错 JSON）。"""
    for tc in tool_calls or []:
        try:
            fn = tc.get("function", {}) or {}
            name = fn.get("name", "")
            if name != "hierarchical_search":
                continue
            raw = fn.get("arguments", "") or "{}"
            if isinstance(raw, dict):
                args = raw
            else:
                try:
                    args = json.loads(raw)
                except Exception:
                    # 容错：模型偶尔返回非法 JSON，尝试截取第一个 {...}
                    s = str(raw)
                    l, r = s.find("{"), s.rfind("}")
                    args = json.loads(s[l:r + 1]) if 0 <= l < r else {}
            return name, (args if isinstance(args, dict) else {})
        except Exception as e:
            logger.debug(f"解析 tool_call 失败: {e}")
    return None


def maybe_agentic_recall(
    query: str,
    context: str | None,
    merged_candidates: list[dict],
    hint,
    model: str | None = None,
    on_step=None,
    kb_suffix: str | None = None,
    embed_model: str | None = None,
    enable_simple_rag: bool | None = None,
    use_raw_tool_query: bool = False,
    max_total_chunks: int | None = None,
    file_quota_codes: list[str] | None = None,
    added_filter=None,
) -> tuple[str | None, list[dict], dict | None]:
    """判断上下文是否充分；不足则沿章节层级二次召回补充证据。

    on_step: 回调 (step: str) -> None，流式推送检索过程。
    kb_suffix / embed_model：多知识库按请求作用域（None 时跟随全局活跃库）。
    enable_simple_rag: SimpleRAG 集合二次召回三态开关（None=跟随全局功能开关
        simple_rag；True/False=请求级显式开/关），透传 _hierarchy_secondary_recall。
    use_raw_tool_query: True 时直接使用模型生成的原始子query（跳过偏离防护的
        原问题核心融合）——Wiki 插件链路用：决策模型已看到完整上下文与原问题，
        其聚焦检索词即最优补充维度，融合原问题长文本反而稀释检索信号。
    max_total_chunks: 两轮合并后最终上下文条数硬上限（None=默认
        CONTEXT_MAX_CHUNKS + AGENTIC_RECALL_MAX_DOCS）；Wiki 链路传 30。
    file_quota_codes: 合并终选时的路由文件配额（与首轮 Wiki 选择同口径）。
    added_filter: 可选 callable(added)->list，对二次召回补充候选做作用域过滤/
        源校验（Wiki 链路 keep_allowed + rehydrate）；过滤后为空则保持原上下文。
    返回 (aug_context, aug_candidates, trace)。
    """
    # 首轮无有效上下文/候选时不再原样返回：这正是「distance between trolleys」类问题的
    # 典型症状（首轮只召回无关低分块或完全无召回）。改为进入全局二次召回补救。
    no_evidence = not context or not merged_candidates

    # ── 弱证据判定：决定二次召回是否锚定标准 ──
    # 首轮 top 分低于阈值，或完全无候选，且用户 query 未显式指定标准号时，说明首轮召回的
    # 「主标准」不可信（如把 GB/T 10002.1 当锚点硬过滤），此时二次召回转全局（不锚定标准），
    # 避免继续把错误标准的无关内容召回进上下文。
    try:
        from config import CONTEXT_SCORE_THRESHOLD
    except Exception:
        CONTEXT_SCORE_THRESHOLD = 0.2
    _top_score = max(
        (float(c.get("score", 0.0) or 0.0) for c in (merged_candidates or [])),
        default=0.0,
    )
    _weak_first_round = (not merged_candidates) or _top_score < CONTEXT_SCORE_THRESHOLD
    _query_has_std = bool(re.search(r'(GB|JB|HG|ISO|ASTM|EN|JIS)[\s/TZ\-]*\d', query or "", re.I))
    # ── 主题匹配度门禁：词面覆盖率识别「高分但无关」──
    # 分数阈值无法识别无关标准（rerank 对 GB/T 10002.1 也可能给 ≥0.2 的分），导致
    # 决策模型误判「上下文充分」或 _resolve_anchor 回退锚定无关标准、把二次召回锁死。
    # 用核心问题字符 2-gram 在上下文中的覆盖率做词面校验：覆盖率过低即判定上下文与
    # 主题不匹配（如问 distance between trolleys 却召回无关中文标准），此时强制二次
    # 召回且严禁锚定首轮标准（无法确定文件范围时限定死范围会让二次召回失效）。
    _CONTEXT_COVERAGE_MIN = 0.15
    _ctx_cov = _coverage(_core_question(query), context) if context else 0.0
    _topic_mismatch = bool(context) and _ctx_cov < _CONTEXT_COVERAGE_MIN
    if _topic_mismatch:
        logger.info(
            f"  ⚠️ 上下文主题不匹配（覆盖率 {_ctx_cov:.2f} < {_CONTEXT_COVERAGE_MIN}），"
            f"将强制全局二次召回"
        )
    weak_anchor_suppress = (_weak_first_round or _topic_mismatch) and not _query_has_std

    def _step(s):
        if on_step:
            try: on_step(s)
            except Exception: pass

    # 前言/封面/范围元信息类信号词：跳过 LLM 决策直接二次召回（既提速又保证命中
    # _fallback_* 封面/前言与第 1 章范围），避免「某标准是什么/名称/适用范围/品类」
    # 因首轮只命中正文条款而误答「未查询到」。
    _PREFACE_HINTS = (
        "提出", "归口", "起草", "哪个部门", "谁提出", "谁归口", "谁起草",
        "替代了", "代替", "引用了哪些",
        # 标准元信息（名称/性质/范围/品类）
        "是什么标准", "什么标准", "什么规范", "什么规程", "什么技术规范",
        "标准名称", "标准全名", "标准叫什么", "叫什么标准", "叫什么",
        "适用范围", "范围是什么", "适用哪些", "适用于哪些", "适用领域",
        "属于什么", "什么品类", "什么类型的标准", "是什么类型", "是什么类",
        "是关于什么", "是一项什么", "讲了什么", "规定了什么", "涵盖什么",
        "封面", "封面页", "前言",
    )
    force_secondary = no_evidence or _topic_mismatch or any(w in query for w in _PREFACE_HINTS)

    try:
        from api.llm_client import get_client
        from config import AGENTIC_RECALL_MAX_DOCS, CONTEXT_MAX_CHUNKS
        from retrieval.retriever import (
            _format_hint_context, _format_merged_context, _select_context_candidates,
        )

        tool_query = query
        tool_std = ""
        tool_cid = ""

        if not force_secondary:
            _step("🔍 正在判断检索上下文是否充分…")
            # 1. 组决策消息：user 含原始问题 + 现有带编号与章节层级链的上下文
            messages = [
                {"role": "system", "content": _DECISION_SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f"用户问题：{query}\n\n"
                    f"已检索上下文：\n{context}\n\n"
                    f"请判断上下文是否足以完整回答；不足则调用 hierarchical_search 工具。"
                )},
            ]

            # 2. 工具决策轮（非流式）
            res = get_client().chat(messages, tools=[_HIERARCHICAL_SEARCH_TOOL], model=model, timeout=8, max_retries=0)
            tool_calls = (res or {}).get("tool_calls")
            if not tool_calls:
                _step("✅ 上下文充分，直接作答")
                return context, merged_candidates, None

            parsed = _parse_tool_call(tool_calls)
            if not parsed:
                return context, merged_candidates, None
            _, args = parsed
            tool_query = (args.get("query") or query).strip()
            tool_std = (args.get("standard_code") or "").strip()
            tool_cid = (args.get("clause_id") or "").strip()
            # 模型未给标准号但用户 query 显式指定时，锚定 query 的标准（唯一可靠范围信号）
            if not tool_std:
                tool_std = _extract_query_std(query)
            # 弱证据抑制：忽略模型从无关上下文继承的标准锚点，转全局二次召回
            if weak_anchor_suppress:
                tool_std, tool_cid = "", ""
        else:
            if no_evidence:
                _step("🔍 首轮检索无有效证据，触发全局二次召回（不限定标准）")
            elif _topic_mismatch:
                _step("🔍 首轮上下文与问题主题不匹配，触发全局二次召回（不限定标准）")
            else:
                _step("🔍 检测到封面/前言/标准元信息问题，主动触发二次召回")
            # 证据缺失/主题不匹配时：现有上下文无法提供缺口信息，改由模型基于领域知识
            # 推断缺失检索维度（英文术语中文对照/产品领域/意图词）生成针对性子query，
            # 避免「子query ≈ 原query」导致跨语言术语缺口无法弥合。
            if no_evidence or _topic_mismatch:
                _rw = _rewrite_recall_query(query, context, model)
                if _rw:
                    tool_query = _rw
                    _step(f"🧠 已推断补充检索维度：「{_rw}」")
            # 首轮证据可信时才从候选取主标准号做硬过滤/封面注入；弱证据时保持 tool_std 为空
            # → 全局二次召回，避免把无关主标准（如 GB/T 10002.1）锁死进二次召回。
            if not tool_std and not weak_anchor_suppress:
                # 优先锚定用户 query 显式指定的标准号；query 未指定才回退首轮候选
                tool_std = _extract_query_std(query)
                if not tool_std:
                    tool_std, tool_cid = _resolve_anchor(tool_std, tool_cid, merged_candidates)

        # 子query 偏离防护：模型可能把主题换成上下文里被引用的其他标准号
        # （如问「氯乙烯单体限量」却生成「GB/T 17219 卫生安全性评价标准」），
        # 检测到偏离时把原问题核心主题融合回检索词，保证二次召回忠于用户意图。
        # use_raw_tool_query=True（Wiki 插件链路）：直接使用模型生成的原始子query，
        # 不做核心融合——长问题文本融合会稀释聚焦检索词（如型号/属性维度）。
        if use_raw_tool_query:
            _drifted = False
        else:
            tool_query, _drifted = _guard_query_drift(query, tool_query)
        if _drifted:
            _step("🛠️ 子query 偏离原问题核心，已融合原问题主题重新检索")

        _step(f"📝 子query：「{tool_query}」" + (f"（限定 {tool_std}）" if tool_std else ""))

        # 3. 执行二次召回
        added, anchor_std, anchor_cid = _hierarchy_secondary_recall(
            tool_query, tool_std, tool_cid, merged_candidates,
            global_recall=weak_anchor_suppress,
            kb_suffix=kb_suffix, embed_model=embed_model,
            enable_simple_rag=enable_simple_rag,
        )
        # 3.5 补充候选作用域过滤/源校验（Wiki 链路：keep_allowed + rehydrate，
        # 确保补充证据同样来自 Wiki 允许文件且文本为校验后原文）
        if added and added_filter is not None:
            try:
                added = list(added_filter(added) or [])
            except Exception as e:
                logger.warning(f"二次召回补充证据过滤失败（丢弃补充）: {e}")
                added = []
            # 过滤/rehydrate 可能改写文本，与首轮上下文再按文本去重
            _existing_texts = {(c.get("text", "") or "") for c in (merged_candidates or [])}
            _seen_texts: set = set()
            _deduped: list[dict] = []
            for c in added:
                t = c.get("text", "") or ""
                if not t or t in _existing_texts or t in _seen_texts:
                    continue
                _seen_texts.add(t)
                _deduped.append(c)
            added = _deduped
        if not added:
            logger.info("  agentic 二次召回：无可补充证据，保持原上下文")
            _step("⚠️ 二次召回未找到补充证据")
            return context, merged_candidates, None

        _step(f"✅ 二次召回完成，新增 {len(added)} 条证据（合并后共 {len(merged_candidates) + len(added)} 条候选）")

        # 4. 合并 + 重建上下文（两轮上下文整合为一份传给模型）
        # 默认放宽上限以容纳补充证据；max_total_chunks 显式传入时为硬上限
        # （Wiki 链路至多 30 条），仍受阈值/最小条数约束。
        # 打标 agentic_added：二次召回刻意补来的证据在 _select_context_candidates
        # 中享受保底槽，不会被阈值静默裁掉（否则召回了却进不了上下文，形同虚设）
        for c in added:
            _m = c.get("meta")
            if not isinstance(_m, dict):
                _m = {}
                c["meta"] = _m
            _m.setdefault("agentic_added", True)
        combined = list(merged_candidates) + added
        _total_cap = (max_total_chunks if max_total_chunks is not None
                      else CONTEXT_MAX_CHUNKS + AGENTIC_RECALL_MAX_DOCS)
        selected = _select_context_candidates(
            combined, max_chunks=_total_cap, file_quota_codes=file_quota_codes
        )
        parts = []
        hint_ctx = _format_hint_context(hint) if hint else ""
        if hint_ctx:
            parts.append(hint_ctx)
        merged_ctx = _format_merged_context(selected)
        if merged_ctx:
            parts.append(merged_ctx)
        aug_context = "\n\n---\n\n".join(parts) if parts else context

        trace = {
            "query": tool_query,
            "standard_code": anchor_std,
            "clause_id": anchor_cid,
            "added": len(added),
            "sources": [
                {
                    "standard_code": (c.get("meta", {}) or {}).get("standard_code", ""),
                    "clause_id": (c.get("meta", {}) or {}).get("clause_id", ""),
                    "table_id": (c.get("meta", {}) or {}).get("table_id", ""),
                    "origin": c.get("source", ""),
                }
                for c in added
            ],
        }
        logger.info(
            f"  🔎 agentic 二次召回：锚点 {anchor_std} {anchor_cid}，"
            f"补充 {len(added)} 条证据（query='{tool_query}'）"
        )
        return aug_context, selected, trace
    except Exception as e:
        logger.warning(f"agentic 二次召回异常，降级为原上下文: {e}")
        return context, merged_candidates, None
