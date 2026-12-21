# -*- coding: utf-8 -*-
"""
推荐问题（按知识库配置）
═══════════════════════════════════════════════════════════════════
问答页空态/输入栏展示的预设推荐问题，支持管理员在系统设置中按知识库
手动编辑：

- 持久化：应用库 KV（feature_flags.set_str_setting，键 preset_questions:{kb_id}，
  按部署环境隔离），多副本一致、重启保留；
- 缺省：某库未配置时返回内置默认列表（与问答页历史硬编码一致）；
- 空列表：管理员显式保存空列表 = 该库问答页不展示推荐问题；
- 清洗：trim、去空、去重、单条 ≤500 字、总数 ≤20。
"""
from __future__ import annotations

import json
import logging

logger = logging.getLogger(__name__)

# 内置默认推荐问题（未配置任何库时的兜底，与问答页前端兜底一致）
DEFAULT_PRESET_QUESTIONS: list[str] = [
    "【GB/T 10002.1-2023】的冲锤质量和冲击高度中，公称外径 dₙ/mm为 50 时，H 级是多少？",
    "【GB/T 10002.1-2023】PVC-U管材外观、端面有哪些强制性质量要求？",
    "【GB/T 10002.1-2023】饮用水管材氯乙烯单体限量及配套卫生标准？",
    "对于耐油密封圈，若采用 IRM 903 标准油作为试验液体，在 100 ℃、70 h 的条件下，其体积变化应满足怎样的限值要求？",
    "对于同一密封圈，或沿挤出型材最大长度方向切割而成的密封圈，其硬度均匀性方面有什么具体限制？最大硬度和最小硬度之间的差值不应超过多少 IRHD？",
    "给水用硬聚氯乙烯（PVC-U）管材中，平均外径和不圆度下，平均外径的枚举值有哪些？",
]

MAX_QUESTIONS = 20
MAX_QUESTION_LEN = 500


def _resolve_kb_id(kb_id: str | None) -> str:
    """kb_id 为空 → 系统默认活跃库（与问答检索同口径）。"""
    kid = (kb_id or "").strip()
    if kid:
        return kid
    try:
        from app.kb_registry import get_active_id
        return get_active_id()
    except Exception as e:
        logger.debug(f"[preset-questions] 解析默认活跃库失败: {e}")
        return ""


def _sanitize(questions: list) -> list[str]:
    """清洗：trim、去空、去重、单条 ≤500 字、总数 ≤20（保序）。"""
    out: list[str] = []
    seen: set[str] = set()
    for q in questions or []:
        s = str(q or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s[:MAX_QUESTION_LEN])
        if len(out) >= MAX_QUESTIONS:
            break
    return out


def get_preset_questions(kb_id: str | None = None) -> tuple[str, list[str]]:
    """读取指定库（空=默认活跃库）的推荐问题；未配置返回内置默认。

    Returns: (生效 kb_id, 问题列表)
    """
    kid = _resolve_kb_id(kb_id)
    try:
        from retrieval.feature_flags import get_str_setting
        raw = get_str_setting(f"preset_questions:{kid}", "")
        if raw:
            data = json.loads(raw)
            if isinstance(data, list):
                return kid, _sanitize(data)
    except Exception as e:
        logger.debug(f"[preset-questions] 读取 {kid} 失败，降级内置默认: {e}")
    return kid, list(DEFAULT_PRESET_QUESTIONS)


def set_preset_questions(kb_id: str | None, questions: list) -> tuple[str, list[str]]:
    """清洗并持久化指定库的推荐问题（允许空列表=不展示）。

    Returns: (生效 kb_id, 归一化后的问题列表)
    """
    kid = _resolve_kb_id(kb_id)
    cleaned = _sanitize(questions)
    try:
        from retrieval.feature_flags import set_str_setting
        set_str_setting(f"preset_questions:{kid}", json.dumps(cleaned, ensure_ascii=False))
    except Exception as e:
        logger.warning(f"[preset-questions] 写入 {kid} 失败: {e}")
    return kid, cleaned