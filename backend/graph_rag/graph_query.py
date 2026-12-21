"""
图谱问答模块
============
GraphRAG 页面的核心后端逻辑，独立于主 Chat 的 query.py。

提供：
  - graph_query()        : 同步问答
  - graph_query_stream() : 流式问答（SSE generator）
  - 对话 CRUD（复用现有 Conversation/Message ORM）
"""
from __future__ import annotations

import json
import logging
import math
import time
import uuid
from typing import Any, Generator

from graph_rag.config import (
    GRAPH_QUERY_SYSTEM_PROMPT,
    GRAPH_ANSWER_CONTEXT_MAX_CHARS,
)

logger = logging.getLogger(__name__)

# ── 对话标记前缀（用于区分 GraphRAG 对话与主 Chat 对话） ──
_GRAPH_CONV_PREFIX = "[GraphRAG] "

# ── LLM 日志（LlmTrace）留存标识与上下文截断上限 ──
_GRAPH_LOG_SOURCE = "图谱问答(GraphRAG)"
_GRAPH_TRACE_CONTEXT_MAX = 20000

# ── 混合召回：图遍历 miss 时回退向量检索（定义性/单点事实问题图检索常 miss）──
_VECTOR_FALLBACK_TOP_K = 6


def _vector_fallback_sources(question: str, top_k: int = _VECTOR_FALLBACK_TOP_K) -> list[dict]:
    """图遍历检索无结果时，回退 HrRAG 多级检索候选作为上下文来源。

    返回与 graph_traverse_retrieve 兼容的 graph_results 结构：
      [{"text", "source": {standard_code, clause_id, table_id, type}, "traversal_path": [], "score", "fallback": True}]
    仅在「图谱未构建 / 图检索零结果」时触发；正常图命中不叠加，避免稀释图证据。
    """
    try:
        from retrieval.retriever import retrieve
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[graph-query] 向量回退不可用: {e}")
        return []
    try:
        res = retrieve(question)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[graph-query] 向量回退检索失败: {e}")
        return []
    cands = list(getattr(res, "candidates", None) or [])
    out: list[dict] = []
    for c in cands[:top_k]:
        text = str(c.get("text", "")).strip()
        if not text:
            continue
        meta = c.get("meta") or {}
        out.append({
            "text": text,
            "source": {
                "standard_code": meta.get("standard_code", ""),
                "clause_id": meta.get("clause_id", ""),
                "table_id": meta.get("table_id", ""),
                "type": meta.get("type", "vector_fallback"),
            },
            "traversal_path": [],
            "score": float(c.get("score", 0.0) or 0.0),
            "fallback": True,
        })
    if out:
        logger.info(f"[graph-query] 图遍历 miss，向量回退补充 {len(out)} 条上下文")
    return out


# ════════════════════════════════════════════════════════════════════════════
#  图谱问答
# ════════════════════════════════════════════════════════════════════════════

def graph_query(question: str, model: str | None = None,
                timeout: int | None = None,
                images: list[str] | None = None,
                doc_scope: dict | None = None) -> dict:
    """图谱同步问答。

    Args:
        timeout: 可选的总时间预算（秒）。评测等受限调用方传入后，内部 LLM 单次
            HTTP 超时与重试次数会相应收敛，避免 chat 内部重试风暴超出外部超时
            （默认不传时保持交互场景的宽松重试）。
        images: 用户上传图片列表（多模态问答），随用户消息送具备视觉能力的模型。
        doc_scope: 可选 Wiki 路由文档范围（codes 硬隔离 / reference_codes 软引导），
            契约同 graph_traverse_retrieve；硬隔离时不做向量兜底以免破坏范围。

    Returns:
        {"answer": str, "sources": list, "traversal": list, "confidence": float}
    """
    from api.llm_client import get_client, build_user_content, normalize_user_images
    from graph_rag.graph_retriever import graph_traverse_retrieve
    from graph_rag import is_kg_available

    user_images = normalize_user_images(images)

    # 1. 图遍历检索
    graph_results = []
    if is_kg_available():
        try:
            graph_results = graph_traverse_retrieve(question, doc_scope=doc_scope)
        except Exception as e:
            logger.warning(f"图遍历检索失败: {e}")

    # 1b. 混合召回：图检索零结果时回退向量检索（定义性/单点事实问题）
    #     显式文档范围硬隔离时跳过（向量兜底无范围过滤，会破坏隔离）
    if not graph_results and not (doc_scope and doc_scope.get("codes")):
        graph_results = _vector_fallback_sources(question)

    # 2. 构建上下文
    context, sources, traversal = _build_context(graph_results)

    # 3. 置信度（基于检索证据的相关度得分与数量）
    confidence = _compute_graph_confidence(sources)

    # 4. LLM 生成（上下文按预算瘦身，evidence/落库仍用完整来源）
    client = get_client()
    llm_context = _slim_context_for_llm(sources, GRAPH_ANSWER_CONTEXT_MAX_CHARS)
    messages = [
        {"role": "system", "content": GRAPH_QUERY_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(_build_user_message(question, llm_context, traversal), user_images)},
    ]
    chat_kwargs: dict = {"model": model, "temperature": 0.0}
    if timeout:
        chat_kwargs["timeout"] = timeout
        chat_kwargs["max_retries"] = 1
    resp = client.chat(messages, **chat_kwargs)
    answer = resp.get("answer", "")

    return {
        "answer": answer,
        "sources": sources,
        "traversal": traversal,
        "confidence": confidence,
    }


def graph_query_stream(
    question: str,
    model: str | None = None,
    conversation_id: str | None = None,
    user_id: int | None = None,
    images: list[str] | None = None,
    doc_scope: dict | None = None,
    display_question: str | None = None,
) -> Generator[bytes, None, None]:
    """图谱流式问答（SSE generator）。

    display_question：用户消息落库展示文本（多模态前置改写时保留原始提问，
    检索/生成仍用 question）；缺省与 question 一致。

    事件格式：
      data: {"type": "searching", "message": "图谱检索中..."}
      data: {"type": "graph_hit", "sources": [...], "traversal": [...], "confidence": 0.0, "entity_count": N}
      data: {"type": "generating"}
      data: {"type": "token", "content": "..."}
      data: {"type": "done", "answer": "...", "sources": [...], "traversal": [...], "confidence": 0.0}
      data: {"type": "error", "message": "..."}
    """
    from api.llm_client import get_client, build_user_content, normalize_user_images
    from graph_rag.graph_retriever import graph_traverse_retrieve
    from graph_rag import is_kg_available

    user_images = normalize_user_images(images)
    t0 = time.time()
    answer_parts: list[str] = []
    first_token_ms: int | None = None
    # 本轮回答生成的 token 用量采集（仅回答生成）
    gen_usage: dict = {}
    logger.info(
        "[graph-query] 开始 | model=%s conv=%s question=%r",
        model or "default", conversation_id or "-", question,
    )

    def _sse(data: dict) -> bytes:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")

    # ── 阶段 1：图谱检索 ──
    yield _sse({"type": "searching", "message": "图谱检索中..."})

    graph_results = []
    if is_kg_available():
        try:
            graph_results = graph_traverse_retrieve(question, doc_scope=doc_scope)
        except Exception as e:
            logger.warning(f"图遍历检索失败: {e}")
            yield _sse({"type": "searching", "message": f"图谱检索异常: {e}，尝试直接回答..."})
    else:
        yield _sse({"type": "searching", "message": "知识图谱未构建，将直接回答..."})

    # 混合召回：图检索零结果时回退向量检索（定义性/单点事实问题）
    # 显式文档范围硬隔离时跳过（向量兜底无范围过滤，会破坏隔离）
    used_fallback = False
    if not graph_results and not (doc_scope and doc_scope.get("codes")):
        graph_results = _vector_fallback_sources(question)
        used_fallback = bool(graph_results)
    retrieve_ms = int((time.time() - t0) * 1000)

    # ── 阶段 2：返回检索结果 ──
    context, sources, traversal = _build_context(graph_results)
    confidence = _compute_graph_confidence(sources)
    yield _sse({
        "type": "graph_hit",
        "sources": sources,
        "traversal": traversal,
        "confidence": confidence,
        "entity_count": len(sources),
        "fallback": used_fallback,
        "timing": {"retrieve_ms": retrieve_ms},
    })
    # 阶段提示：检索已完成、进入生成，避免长时间静默造成“无响应”错觉
    yield _sse({"type": "searching", "message": f"检索完成 {len(sources)} 条，生成中…"})

    # ── 阶段 3：LLM 流式生成（上下文按预算瘦身，evidence/落库仍用完整来源） ──
    yield _sse({"type": "generating"})

    gen_error: str | None = None
    completed = False
    try:
        client = get_client()
        llm_context = _slim_context_for_llm(sources, GRAPH_ANSWER_CONTEXT_MAX_CHARS)
        messages = [
            {"role": "system", "content": GRAPH_QUERY_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_content(_build_user_message(question, llm_context, traversal), user_images)},
        ]

        for token in client.chat_stream(messages, model=model, temperature=0.0, usage_out=gen_usage):
            if first_token_ms is None:
                first_token_ms = int((time.time() - t0) * 1000)
            answer_parts.append(token)
            yield _sse({"type": "token", "content": token})
        completed = True

    except Exception as e:
        logger.exception("LLM 流式生成失败")
        gen_error = str(e)
    finally:
        # 无论正常结束、生成异常，还是客户端断连（GeneratorExit 在 yield 处抛出），
        # 都在此落库已生成内容，避免长回答/断连导致“历史记录点开无内容、无响应时间”。
        total_ms = int((time.time() - t0) * 1000)
        timing = {
            "retrieve_ms": retrieve_ms,
            "first_token_ms": first_token_ms if first_token_ms is not None else total_ms,
            "total_ms": total_ms,
        }
        # 本轮问答花费的 tokens 总数（仅回答生成阶段）
        _tokens = gen_usage.get("total_tokens")
        full_answer = "".join(answer_parts)
        # 仅当已有回答内容或正常生成完毕时落库；首 token 前断连不写入空记录。
        if conversation_id and user_id and (full_answer or completed):
            try:
                _save_messages(conversation_id, user_id, display_question or question,
                               full_answer, sources,
                               traversal, confidence, context=context, model=model,
                               latency_ms=total_ms, timing=timing, tokens=_tokens,
                               user_images=user_images,
                               image_query=(question if user_images and display_question
                                            and display_question != question else None))
            except Exception:
                logger.warning("图谱问答落库失败（不影响已生成内容）", exc_info=True)
        logger.info(
            "[graph-query] 结束 | model=%s sources=%d retrieve_ms=%d first_token_ms=%d "
            "total_ms=%d answer_chars=%d completed=%s error=%s",
            model or "default", len(sources), retrieve_ms, timing["first_token_ms"],
            total_ms, len(full_answer), completed, gen_error or "-",
        )

    # 生成阶段异常：向客户端回报错误（此时连接可能仍在）
    if gen_error is not None:
        yield _sse({"type": "error", "message": f"生成失败: {gen_error}"})
        return

    # ── 阶段 4：完成 ──
    yield _sse({
        "type": "done",
        "answer": full_answer,
        "sources": sources,
        "traversal": traversal,
        "confidence": confidence,
        "timing": timing,
        "tokens": _tokens,
    })


# ════════════════════════════════════════════════════════════════════════════
#  辅助函数
# ════════════════════════════════════════════════════════════════════════════

def _build_context(graph_results: list[dict]) -> tuple[str, list[dict], list[dict]]:
    """从检索结果构建 LLM 上下文。

    Returns:
        (context_text, sources_list, traversal_list)
    """
    if not graph_results:
        return "（无图谱检索结果）", [], []

    context_parts = []
    sources = []
    traversal_paths = []

    for i, r in enumerate(graph_results, 1):
        text = r.get("text", "")
        source = r.get("source", {})
        path = r.get("traversal_path", [])

        # 证据带出处标注（标准编号/条款号/表号），供 LLM 精确引用
        tag = _source_tag(source)
        context_parts.append(f"[{i}]（{tag}）{text}" if tag else f"[{i}] {text}")

        sources.append({
            "rank": i,
            "standard_code": source.get("standard_code", ""),
            "clause_id": source.get("clause_id", ""),
            "table_id": source.get("table_id", ""),
            "type": source.get("type", ""),
            "score": round(float(r.get("score", 0.0)), 4),
            "text_preview": text[:200],
            "text": text,
        })

        if path:
            traversal_paths.append({
                "path": path,
                "target": source.get("standard_code", ""),
                "hops": len(path) - 1,
            })

    context = "\n\n".join(context_parts)
    return context, sources, traversal_paths


def _source_tag(source: dict) -> str:
    """从来源字段拼出处标注（标准编号 + 条款号/表号）。"""
    code = source.get("standard_code", "")
    loc = source.get("clause_id") or source.get("table_id") or ""
    return " ".join(x for x in (code, loc) if x)


def _slim_context_for_llm(sources: list[dict], max_chars: int) -> str:
    """按预算拼接送 LLM 的上下文（仅影响 prompt，不影响 evidence/落库）。

    高分来源（sources 已按 rank/score 降序）保留完整正文；超预算的尾部来源逐条截断；
    预算耗尽后仅保留出处标记，避免过长 prompt 拉长首 token 时间。
    """
    if not sources:
        return "（无图谱检索结果）"

    parts: list[str] = []
    if max_chars <= 0:
        for i, s in enumerate(sources, 1):
            tag = _source_tag(s)
            rank = s.get("rank", i)
            parts.append(f"[{rank}]（{tag}）{s.get('text') or ''}" if tag else f"[{rank}] {s.get('text') or ''}")
        return "\n\n".join(parts)

    used = 0
    for i, s in enumerate(sources, 1):
        rank = s.get("rank", i)
        tag = _source_tag(s)
        header = f"[{rank}]（{tag}）" if tag else f"[{rank}] "
        text = s.get("text") or ""
        remaining = max_chars - used - len(header) - 2  # 预留分隔符
        if remaining <= 0:
            parts.append(f"{header}（内容因长度预算限制省略）")
            continue
        if len(text) <= remaining:
            body = text
        else:
            body = text[:remaining] + "…"
        part = header + body
        parts.append(part)
        used += len(part) + 2

    return "\n\n".join(parts)


def _compute_graph_confidence(sources: list[dict]) -> float:
    """计算图谱问答置信度（参照 HrRAG `_compute_dynamic_confidence` 结构，适配图谱检索特性）。

    HrRAG 依据「答案中引用的来源编号」挑选证据算分；图谱问答无引用编号回填机制，
    故直接基于全部检索证据的相关度得分与数量综合评估（证据 score 现为 rerank
    模型相关度，未开启 rerank 时回退为图遍历启发式打分）：

      confidence = base + w_quality * quality + w_count * (1 - e^(-k * n))

    其中：
      - quality = 0.6 * top_score + 0.4 * avg_score
        最强命中主导（图谱种子精确匹配可得 0.9），平均相关度辅助，避免"一条高分撑门面"。
      - n = 证据条数，数量增益边际递减（来源越多、覆盖越全，可信度越高）。
      - base = 图谱检索一旦命中即具备的基础可信度。

    完美情形（top=avg=1, n→∞）趋近上限 1.0；无检索结果时返回 0.0。
    """
    if not sources:
        return 0.0

    scores = [float(s.get("score", 0.0)) for s in sources]
    top = max(scores)
    avg = sum(scores) / len(scores)
    n = len(scores)

    base = 0.42
    w_quality = 0.40
    w_count = 0.18
    k = 0.40

    quality = 0.6 * top + 0.4 * avg
    count_gain = 1.0 - math.exp(-k * n)
    confidence = base + w_quality * quality + w_count * count_gain
    return round(min(1.0, max(0.0, confidence)), 3)


def _build_user_message(question: str, context: str, traversal: list[dict]) -> str:
    """构建用户消息（含检索上下文）"""
    parts = [f"【用户问题】：{question}"]

    parts.append(f"\n【图谱检索结果】：\n{context}")

    if traversal:
        path_strs = []
        for t in traversal[:5]:
            path_strs.append(f"  {' → '.join(t['path'][:5])}（{t['hops']} 跳）")
        parts.append(f"\n【遍历路径】：\n" + "\n".join(path_strs))

    return "\n".join(parts)


def _save_messages(
    conversation_id: str,
    user_id: int,
    question: str,
    answer: str,
    sources: list[dict],
    traversal: list[dict],
    confidence: float = 0.0,
    context: str = "",
    model: str | None = None,
    latency_ms: int | None = None,
    timing: dict | None = None,
    tokens: int | None = None,
    user_images: list[str] | None = None,
    image_query: str | None = None,
) -> None:
    """将问答消息对保存到数据库，并同步写入 LLM 日志（LlmTrace）留存。

    LlmTrace 与主问答链路口径一致，使图谱问答记录同样可在
    管理后台「LLM 调用日志」中按用户/关键词检索查看。
    """
    try:
        from app.database import SessionLocal
        from app.models import Message, LlmTrace

        db = SessionLocal()
        try:
            # 用户消息（上传图片存 evidence_json.user_images，与主问答链路口径一致）
            user_msg = Message(
                conversation_id=conversation_id,
                role="user",
                content=question,
                evidence_json=(json.dumps({"user_images": user_images}, ensure_ascii=False)
                               if user_images else None),
            )
            db.add(user_msg)

            # 助手消息（evidence 存图谱溯源数据；正文裁剪以控制落库体积）
            persist_sources = [
                {**s, "text": (s.get("text") or "")[:500]}
                for s in sources
            ]
            evidence = json.dumps({
                "sources": persist_sources,
                "traversal": traversal,
                "confidence": confidence,
                **({"timing": timing} if timing else {}),
                **({"tokens": tokens} if tokens is not None else {}),
                # 多模态：图片理解得到的检索问题（溯源展示用）
                **({"image_query": image_query} if image_query else {}),
            }, ensure_ascii=False)

            # 显式生成助手消息 id，供 LlmTrace.message_id 外键引用
            assistant_msg_id = str(uuid.uuid4())
            assistant_msg = Message(
                id=assistant_msg_id,
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
                layer="graph_rag",
                hit=len(sources) > 0,
                confidence=confidence,
                evidence_json=evidence,
            )
            db.add(assistant_msg)

            # LLM 日志留存（与主问答链路写入同一张 LlmTrace 表）
            try:
                import config as _cfg
                from config import MODEL_NAMES
                _model_id = model or _cfg.LLM_MODEL
                model_display = MODEL_NAMES.get(_model_id, _model_id)
            except Exception:
                model_display = model or ""
            trace_context = (context or "")[:_GRAPH_TRACE_CONTEXT_MAX]
            db.add(LlmTrace(
                message_id=assistant_msg_id,
                user_id=user_id,
                query=question,
                context=trace_context,
                source=_GRAPH_LOG_SOURCE,
                model=model_display,
                latency_ms=latency_ms,
            ))

            # 更新对话的 updated_at 和 title
            from app.models import Conversation
            conv = db.query(Conversation).filter(
                Conversation.id == conversation_id
            ).first()
            if conv:
                conv.updated_at = __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                )
                # 用第一个问题自动命名
                if conv.title == f"{_GRAPH_CONV_PREFIX}新对话":
                    conv.title = f"{_GRAPH_CONV_PREFIX}{question[:30]}"

            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
    except Exception as e:
        logger.warning(f"消息落库失败（不影响回答）: {e}")


# ════════════════════════════════════════════════════════════════════════════
#  对话 CRUD
# ════════════════════════════════════════════════════════════════════════════

def list_graph_conversations(user_id: int, search: str | None = None) -> list[dict]:
    """列出 GraphRAG 对话"""
    from app.database import SessionLocal
    from app.models import Conversation, to_local

    db = SessionLocal()
    try:
        q = db.query(Conversation).filter(
            Conversation.user_id == user_id,
            Conversation.title.like(f"{_GRAPH_CONV_PREFIX}%"),
        )
        if search:
            q = q.filter(Conversation.title.like(f"%{search}%"))

        convs = q.order_by(Conversation.updated_at.desc()).limit(100).all()
        return [
            {
                "id": c.id,
                "title": c.title.replace(_GRAPH_CONV_PREFIX, "", 1),
                "created_at": to_local(c.created_at),
                "updated_at": to_local(c.updated_at),
            }
            for c in convs
        ]
    finally:
        db.close()


def create_graph_conversation(user_id: int, title: str | None = None) -> dict:
    """创建 GraphRAG 对话"""
    from app.database import SessionLocal
    from app.models import Conversation, to_local

    db = SessionLocal()
    try:
        conv = Conversation(
            user_id=user_id,
            title=f"{_GRAPH_CONV_PREFIX}{title or '新对话'}",
        )
        db.add(conv)
        db.commit()
        db.refresh(conv)
        result = {
            "id": conv.id,
            "title": conv.title.replace(_GRAPH_CONV_PREFIX, "", 1),
            "created_at": to_local(conv.created_at),
            "updated_at": to_local(conv.updated_at),
        }
        return result
    finally:
        db.close()


def get_graph_conversation(conversation_id: str, user_id: int) -> dict | None:
    """获取 GraphRAG 对话详情（含消息历史）"""
    from app.database import SessionLocal
    from app.models import Conversation, Message, to_local

    db = SessionLocal()
    try:
        conv = db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        ).first()
        if not conv:
            return None

        messages = db.query(Message).filter(
            Message.conversation_id == conversation_id
        ).order_by(Message.created_at).all()

        msg_list = []
        for m in messages:
            msg_data = {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "created_at": to_local(m.created_at),
                "feedback": m.feedback,
                "confidence": m.confidence,
            }
            # 解析 evidence（图谱溯源）
            if m.evidence_json:
                try:
                    msg_data["evidence"] = json.loads(m.evidence_json)
                except json.JSONDecodeError:
                    msg_data["evidence"] = None
            msg_list.append(msg_data)

        return {
            "id": conv.id,
            "title": conv.title.replace(_GRAPH_CONV_PREFIX, "", 1),
            "created_at": to_local(conv.created_at),
            "updated_at": to_local(conv.updated_at),
            "messages": msg_list,
        }
    finally:
        db.close()


def delete_graph_conversation(conversation_id: str, user_id: int) -> bool:
    """删除 GraphRAG 对话"""
    from app.database import SessionLocal
    from app.models import Conversation

    db = SessionLocal()
    try:
        conv = db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        ).first()
        if not conv:
            return False
        db.delete(conv)
        db.commit()
        return True
    finally:
        db.close()


def rename_graph_conversation(conversation_id: str, user_id: int, new_title: str) -> bool:
    """重命名 GraphRAG 对话"""
    from app.database import SessionLocal
    from app.models import Conversation

    db = SessionLocal()
    try:
        conv = db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        ).first()
        if not conv:
            return False
        conv.title = f"{_GRAPH_CONV_PREFIX}{new_title}"
        db.commit()
        return True
    finally:
        db.close()


def delete_graph_message(message_id: str, conversation_id: str, user_id: int) -> bool:
    """删除消息对（用户消息 + 紧随其后的助手回复）"""
    from app.database import SessionLocal
    from app.models import Conversation, Message

    db = SessionLocal()
    try:
        # 验证对话归属
        conv = db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        ).first()
        if not conv:
            return False

        msg = db.query(Message).filter(Message.id == message_id).first()
        if not msg or msg.conversation_id != conversation_id:
            return False

        # 删除该消息及紧随其后的下一条（用户+助手对）
        if msg.role == "user":
            # 找紧随其后的助手消息
            next_msg = db.query(Message).filter(
                Message.conversation_id == conversation_id,
                Message.role == "assistant",
                Message.created_at > msg.created_at,
            ).order_by(Message.created_at).first()
            if next_msg:
                db.delete(next_msg)
        db.delete(msg)
        db.commit()
        return True
    finally:
        db.close()
