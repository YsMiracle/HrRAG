"""
多级索引构建模块：
- category_index：四级目录 → 标准号列表
- keyword_index：关键词 → (std_code, clause_id/table_id)
- attr_route_index：品类+属性 → 路由规则

这些索引在 PageIndexKB 加载后自动构建（见 page_index.py _postprocess_kb），
也可在构建阶段显式调用。
"""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from knowledge_base.models import PageIndexKB, AttributeRoute

logger = logging.getLogger(__name__)


# ────────────────── category_index ────────────────────────────────────────

def build_category_index(kb, registry) -> dict[str, list[str]]:
    """
    从注册表构建层级索引：四级目录路径 → standard_code 列表。
    若 registry 为空，则从 kb.documents 的 category / metadata 中推断。
    """
    index: dict[str, list[str]] = {}

    if registry and getattr(registry, "entries", None):
        for entry in registry.entries:
            path = entry.hierarchy_path
            if not path:
                continue
            index.setdefault(path, []).append(entry.standard_code)
        logger.info(f"category_index 构建完成：{len(index)} 个层级")
        return index

    # 无注册表时的兜底：使用标准自身的 category
    for std_code, std in kb.documents.items():
        path = std.category or std.metadata.get("category", "")
        if path:
            index.setdefault(path, []).append(std_code)

    logger.info(f"category_index 构建完成（从 KB 推断）：{len(index)} 个层级")
    return index


# ────────────────── keyword_index ─────────────────────────────────────────

# 简单停用词
_STOP_WORDS = {
    "的", "了", "和", "与", "或", "在", "是", "为", "有", "等",
    "及", "其", "该", "本", "中", "上", "下", "如", "应", "可",
    "the", "and", "or", "of", "in", "for", "to", "a", "an",
}


def _tokenize(text: str) -> list[str]:
    """
    对文本分词：保留中文单字/双字、英文单词、数字编号。
    """
    if not text:
        return []

    tokens = []
    # 中文：连续 2-4 个中文字符作为一个词，同时保留单字
    for m in re.finditer(r'[\u4e00-\u9fff]{1,4}', text):
        seg = m.group(0)
        tokens.append(seg)
        # 额外提取相邻双字（避免长词覆盖短词）
        for i in range(len(seg) - 1):
            tokens.append(seg[i:i + 2])

    # 英文单词 / 字母数字混合（如 PN10, SDR11, dn110）
    for m in re.finditer(r'[A-Za-z0-9][A-Za-z0-9./\-]*', text):
        tok = m.group(0).strip(". -")
        if len(tok) >= 2:
            tokens.append(tok.lower())

    # 数字编号（如 10002.1）
    for m in re.finditer(r'\d+(?:\.\d+)?', text):
        tok = m.group(0)
        if len(tok) >= 2:
            tokens.append(tok)

    return [t for t in tokens if t not in _STOP_WORDS and len(t.strip()) >= 1]


def _add_to_keyword_index(index: dict, token: str, ref: tuple[str, str]) -> None:
    """将引用加入倒排索引（构建期用 set 去重，O(1)）。

    注意：index 的 value 为 set；build_keyword_index 结束时统一转回 list。
    早期实现对 list 用 `if ref not in lst` 线性扫描去重，热词 postings 达数千条时
    退化为 O(n²)，是启动预热/首查延迟加载耗时的主因。改用 set 后降为 O(1)。
    """
    if not token:
        return
    token = token.strip().lower()
    if not token or token in _STOP_WORDS:
        return
    index.setdefault(token, set()).add(ref)


def build_keyword_index(kb) -> dict[str, list[tuple[str, str]]]:
    """
    从条款标题/正文、表格标题/列名提取关键词，构建倒排索引。
    返回：{keyword: [(std_code, clause_id/table_id), ...]}

    构建期以 set 去重（避免 O(n²) list 扫描），结束时转回 list 以保持
    既有返回类型与下游 BM25Index/调用方兼容（均不依赖 postings 顺序）。
    """
    index: dict[str, set[tuple[str, str]]] = {}

    for std_code, std in kb.documents.items():
        # ── 文档级关键词 ──
        doc_tokens = _tokenize(std.title) + _tokenize(std.category)
        for tok in doc_tokens:
            _add_to_keyword_index(index, tok, (std_code, "__doc__"))

        # ── 条款级关键词 ──
        for cid, clause in std.clauses.items():
            text = f"{clause.title}\n{clause.text}"
            for tok in _tokenize(text):
                _add_to_keyword_index(index, tok, (std_code, cid))

        # ── 表格级关键词 ──
        for tid, table in std.tables.items():
            text = table.title
            for col in table.columns:
                text += f" {col.name}"
                if col.unit:
                    text += f" {col.unit}"
            for tok in _tokenize(text):
                _add_to_keyword_index(index, tok, (std_code, tid))

            # 表格行数据中的关键值也加入索引（如 dn110, PN10）
            for row in table.rows[:100]:
                for val in row.values():
                    if isinstance(val, str):
                        for tok in _tokenize(val):
                            _add_to_keyword_index(index, tok, (std_code, tid))

        # ── 图片级关键词（VLM 图注 + 内容描述，使 BM25 可命中图片切块）──
        for fid, figure in getattr(std, "figures", {}).items():
            text = f"{getattr(figure, 'caption', '')}\n{getattr(figure, 'description', '')}"
            for tok in _tokenize(text):
                _add_to_keyword_index(index, tok, (std_code, fid))

    result: dict[str, list[tuple[str, str]]] = {t: list(refs) for t, refs in index.items()}
    logger.info(f"keyword_index 构建完成：{len(result)} 个关键词")
    return result


# ────────────────── attr_route_index ──────────────────────────────────────

def build_attr_route_index(kb, routes: list["AttributeRoute"] | None = None) -> dict[str, "AttributeRoute"]:
    """
    合并人工规则与自动推断的路由，构建 category+attr -> AttributeRoute 的映射。
    自动推断逻辑：
      - 扫描所有表格的列名，发现类似 "公称外径 dₑ/mm"、"公称壁厚 eₙ/mm" 等
      - 把列名归一化后的关键词作为属性别名
    """
    from knowledge_base.models import AttributeRoute, _route_key

    index: dict[str, AttributeRoute] = {}

    # 1. 自动推断：从表格列名提取
    for std_code, std in kb.documents.items():
        for tid, table in std.tables.items():
            if not table.columns:
                continue

            # 第一个 is_key 列或第一列作为主键条件列
            key_col = None
            for col in table.columns:
                if col.is_key:
                    key_col = col.name
                    break
            if key_col is None:
                key_col = table.columns[0].name

            # 其他数值列作为目标属性列
            for col in table.columns:
                if col.name == key_col:
                    continue
                aliases = _infer_attr_aliases(col.name)
                if not aliases:
                    continue

                route = AttributeRoute(
                    category=std.category or "",
                    attr_aliases=aliases,
                    standard_code=std_code,
                    table_id=tid,
                    condition_cols=[key_col],
                    target_column=col.name,
                    priority=5,  # 自动推断优先级低于人工规则
                )

                for alias in aliases:
                    key = _route_key(std.category or "", alias)
                    if key not in index:
                        index[key] = route

    # 2. 人工规则覆盖自动推断（priority 更小 = 更优先）
    if routes:
        for route in routes:
            for alias in route.attr_aliases:
                key = _route_key(route.category, alias)
                # 人工规则直接覆盖
                index[key] = route

    logger.info(f"attr_route_index 构建完成：{len(index)} 条路由")
    return index


# 常见属性同义词映射
_ATTR_SYNONYMS = {
    "公称外径": ["外径", "dn", "de", "dₑ", "nominal outside diameter"],
    "公称壁厚": ["壁厚", "en", "eₙ", "wall thickness"],
    "公称压力": ["压力", "pn", "nominal pressure"],
    "最大工作压力": ["工作压力", "mop", "max operating pressure"],
    "落锤冲击": ["冲击试验", "冲击", "falling weight impact"],
    "维卡软化温度": ["维卡", "软化点", "vicat"],
    "拉伸屈服应力": ["拉伸强度", "屈服应力", "tensile yield"],
    "断裂伸长率": ["伸长率", "elongation"],
}


def _infer_attr_aliases(col_name: str) -> list[str]:
    """
    从列名归一化出属性别名列表。
    例如 "公称壁厚 eₙ/mm" -> ["公称壁厚", "eₙ", "壁厚"]
    """
    if not col_name:
        return []

    # 去掉单位和常见前缀后缀
    cleaned = re.sub(r'[（(][^）)]*[）)]', '', col_name)  # 去掉括号内容
    cleaned = re.sub(r'/\s*\w+', '', cleaned)            # 去掉 /mm 等单位
    cleaned = cleaned.strip()

    aliases = [cleaned]

    # 提取符号（如 eₙ, dₑ, PN）
    for m in re.finditer(r'[A-Za-z][A-Za-z₀-₉ₓᵢₙₘ₀]?', cleaned):
        sym = m.group(0).strip()
        if len(sym) >= 1 and sym not in ("mm", "MPa", "cm"):
            aliases.append(sym)

    # 数字
    for m in re.finditer(r'\d+(?:\.\d+)?', cleaned):
        aliases.append(m.group(0))

    # 同义词扩展
    for canonical, syns in _ATTR_SYNONYMS.items():
        if canonical in cleaned:
            aliases.extend([canonical] + syns)

    # 去重并过滤
    seen = set()
    result = []
    for a in aliases:
        a = a.strip().lower()
        if a and a not in seen and len(a) >= 1:
            seen.add(a)
            result.append(a)
    return result


# ────────────────── 统一入口 ──────────────────────────────────────────────

def rebuild_indexes(kb, registry=None, routes=None) -> None:
    """
    一次性重建多级索引。通常在 load_kb 后处理中调用。
    keyword_index 设为 None（延迟加载），首次 BM25 查询时按需构建，
    避免加载 KB 时立即消耗大量内存和时间。
    """
    kb.category_index = build_category_index(kb, registry)
    kb.keyword_index = None  # 延迟加载：首次 keyword_search 时按需构建
    kb.attr_route_index = build_attr_route_index(kb, routes)
