"""
Layer 1：PageIndex 结构化精确查找 → StructuredHint 提供者

L1 不再直接返回最终答案，而是产出 StructuredHint：
- 属性路由 / 条款直查 / 表格主键查找的精确结果
- 推断的相关 clause_id / table_id
- 供 L2 过滤/加权、L3 上下文合并使用
"""
from __future__ import annotations

import logging
from typing import Any

from knowledge_base.models import (
    PageIndexKB, StructuredHint, AttributeRoute, StructuredTable,
)
from knowledge_base.attribute_route import find_route

logger = logging.getLogger(__name__)


# ────────────────── PN/系列 → SDR 转换映射 ────────────────────────────────
# S 系列与 SDR 的对应关系（PVC-U 管材常用）
PRESSURE_TO_SDR: dict[str, dict[str, int]] = {
    # 系列  → {PN值 → SDR}
    "S4":  {"2.5": 9, "2.0": 11, "1.6": 13.6, "1.25": 17},
    "S5":  {"2.0": 11, "1.6": 13.6, "1.25": 17, "1.0": 21},
    "S6.3":{"1.6": 13.6, "1.25": 17, "1.0": 21, "0.8": 26},
    "S8":  {"1.25": 17, "1.0": 21, "0.8": 26, "0.63": 33},
    "S10": {"1.0": 21, "0.8": 26, "0.63": 33, "0.5": 41},
    "S12.5":{"0.8": 26, "0.63": 33, "0.5": 41},
    "S16": {"0.63": 33, "0.5": 41},
}

# 直接 SDR 系列映射
SDR_DIRECT: dict[str, int] = {
    "SDR9": 9, "SDR11": 11, "SDR13.6": 13, "SDR17": 17,
    "SDR21": 21, "SDR26": 26, "SDR33": 33, "SDR41": 41,
}


def transform_pressure_to_sdr(series: str, pn: str) -> int | None:
    """将 S系列 + PN 值转换为 SDR"""
    series = series.upper().replace(" ", "")
    pn = str(pn).strip()
    # 直接 SDR
    if series in SDR_DIRECT:
        return SDR_DIRECT[series]
    # S 系列查找
    if series in PRESSURE_TO_SDR:
        return PRESSURE_TO_SDR[series].get(pn)
    return None


# ────────────────── Layer 1 主入口 ────────────────────────────────────────

def search_layer1(
    kb: PageIndexKB,
    query_entities: dict[str, Any],
) -> StructuredHint:
    """
    L1 主入口：产出 StructuredHint，供 L2/L3 使用。

    query_entities 由 query_parser 提供，结构示例：
    {
        "standard_code": "GB/T 10002.1-2023" | None,
        "clause_id":     "4.3" | None,
        "table_id":      "表1" | None,
        "dn":            "110" | None,
        "series":        "S4" | None,
        "pn":            "2.5" | None,
        "attr":          "壁厚" | None,
        "category":      "PVC-U 管材" | None,
    }
    """
    hint = StructuredHint(
        standard_code=query_entities.get("standard_code"),
        standard_codes=list(query_entities.get("standard_codes") or []),
        category=query_entities.get("category"),
        attr=query_entities.get("attr"),
        dn=query_entities.get("dn"),
        series=query_entities.get("series"),
        pn=query_entities.get("pn"),
        intent=query_entities.get("intent", "general"),
    )

    # 加载 Query 理解层推断的 clause/table（关键词映射 / LLM 增强）
    for cid in query_entities.get("inferred_clauses", []):
        hint.add_inferred_clause(cid)
    for tid in query_entities.get("inferred_tables", []):
        hint.add_inferred_table(tid)

    # ── 优先级 1：属性路由 ────────────────────────────────────────────────
    if hint.category and hint.attr:
        route = find_route(kb.attribute_routes, hint.category, hint.attr)
        if route:
            logger.info(f"  L1 属性路由命中 → {route.standard_code} {route.table_id}")
            _route_table_lookup(kb, route, query_entities, hint)

    # ── 优先级 2：条款直查 ────────────────────────────────────────────────
    std_code  = hint.standard_code
    clause_id = query_entities.get("clause_id")
    if std_code and clause_id:
        logger.info(f"  L1 条款直查命中 → {std_code} §{clause_id}")
        _clause_lookup(kb, std_code, clause_id, hint)

    # ── 优先级 3：表格主键查找 ────────────────────────────────────────────
    table_id = query_entities.get("table_id")
    if std_code and table_id:
        logger.info(f"  L1 表格主键命中 → {std_code} {table_id}")
        _table_key_lookup(kb, std_code, table_id, query_entities, hint)

    # ── 优先级 4：条款标题模糊匹配（处理"规范性引用文件"等章节标题类查询）────
    if not hint.has_exact_hit:
        _match_clause_titles(kb, query_entities, hint)

    # ── 推断扩展：基于 attr 关键词推断相关条款/表格 ─────────────────────────
    if hint.attr and not hint.has_exact_hit:
        _infer_by_attr(kb, hint)

    # ── 推断扩展：基于 clause-table 关联反向扩展 ───────────────────────────
    _expand_related_tables(kb, hint)

    if hint.has_exact_hit:
        logger.info(f"  L1 精确命中：{hint.source}（conf={hint.confidence:.2f}）")
    else:
        logger.debug(f"  L1 未精确命中，产出 hint：clauses={hint.inferred_clauses}, tables={hint.inferred_tables}")

    return hint


# ────────────────── 条件列→实体字段映射（L1-2）──────────────────────────────

_CONDITION_ENTITY_MAP: list[tuple[str, str]] = [
    # (条件列名归一化模式, 实体字段名)
    ("dn", "dn"),
    ("公称外径", "dn"),
    ("平均外径", "dn"),
    ("外径", "dn"),
    ("series", "series"),
    ("系列", "series"),
    ("sdr", "series"),
    ("pn", "pn"),
    ("公称压力", "pn"),
    ("压力", "pn"),
]


def _map_condition_to_entity(col_name: str, entities: dict) -> str | None:
    """将条件列名映射到实体值（L1-2）"""
    norm = _normalize_column_name(col_name)
    for pattern, field in _CONDITION_ENTITY_MAP:
        if pattern in norm:
            val = entities.get(field)
            if val:
                return str(val)
    return None


# ────────────────── 属性路由查表 ──────────────────────────────────────────

def _normalize_column_name(name: str) -> str:
    """归一化列名：去除 LaTeX $、空格、上下标，便于模糊匹配"""
    if not name:
        return ""
    import unicodedata
    # 去除 $ 和 _
    name = name.replace("$", "").replace("_", "")
    # Unicode NFKD 分解（部分上下标可分解）
    name = unicodedata.normalize("NFKD", name)
    # 手动映射常见上下标字符到基字符
    sub_super_map = {
        'ₐ': 'a', 'ₑ': 'e', 'ₕ': 'h', 'ᵢ': 'i', 'ⱼ': 'j', 'ₖ': 'k', 'ₗ': 'l',
        'ₘ': 'm', 'ₙ': 'n', 'ₒ': 'o', 'ₚ': 'p', 'ᵣ': 'r', 'ₛ': 's', 'ₜ': 't',
        'ᵤ': 'u', 'ᵥ': 'v', 'ₓ': 'x',
        'ᵃ': 'a', 'ᵇ': 'b', 'ᶜ': 'c', 'ᵈ': 'd', 'ᵉ': 'e', 'ᶠ': 'f', 'ᵍ': 'g',
        'ʰ': 'h', 'ⁱ': 'i', 'ʲ': 'j', 'ᵏ': 'k', 'ˡ': 'l', 'ᵐ': 'm', 'ⁿ': 'n',
        'ᵒ': 'o', 'ᵖ': 'p', 'ʳ': 'r', 'ˢ': 's', 'ᵗ': 't', 'ᵘ': 'u', 'ᵛ': 'v',
        'ʷ': 'w', 'ˣ': 'x', 'ʸ': 'y', 'ᶻ': 'z',
        '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6',
        '⁷': '7', '⁸': '8', '⁹': '9',
        '⁺': '+', '⁻': '-', '⁼': '=', '⁽': '(', '⁾': ')',
    }
    name = "".join(sub_super_map.get(ch, ch) for ch in name)
    # 去除换行、空格，转小写
    return name.replace("\n", "").replace(" ", "").lower()


def _match_column(row: dict, target: str) -> tuple[str, str]:
    """在 row 中查找目标列，先精确后模糊匹配"""
    # 精确匹配
    if target in row:
        return target, row[target]
    # 模糊匹配
    norm_target = _normalize_column_name(target)
    for col_name, col_val in row.items():
        norm_col = _normalize_column_name(col_name)
        if norm_target in norm_col or norm_col in norm_target:
            return col_name, col_val
    return target, ""


import re


def _extract_column_keywords(name: str) -> list[str]:
    """从列名中提取有意义的匹配 token（中文词、英文变量、单位）"""
    norm = _normalize_column_name(name)
    chinese = re.findall(r'[\u4e00-\u9fff]+', norm)
    english = re.findall(r'[a-z]+', norm)
    units = re.findall(r'(?:mm|mpa|cm|kg|℃|°c)', norm)
    return list(dict.fromkeys(chinese + english + units))


def _score_column_match(
    target: str,
    candidate: str,
    target_keywords: list[str],
    attr_hints: list[str],
) -> float:
    """为候选列打分（0-1），综合考虑中文词、英文变量、单位和属性提示"""
    norm_target = _normalize_column_name(target)
    norm_candidate = _normalize_column_name(candidate)

    # 中文词重叠
    target_ch = set(re.findall(r'[\u4e00-\u9fff]+', norm_target))
    cand_ch = set(re.findall(r'[\u4e00-\u9fff]+', norm_candidate))
    ch_score = len(target_ch & cand_ch) / len(target_ch) if target_ch else 0.0

    # 英文变量/下标重叠
    target_eng = set(re.findall(r'[a-z]+', norm_target))
    cand_eng = set(re.findall(r'[a-z]+', norm_candidate))
    eng_score = len(target_eng & cand_eng) / len(target_eng) if target_eng else 0.0

    # 单位匹配
    unit_pattern = r'(?:mm|mpa|cm|kg|℃|°c)'
    target_units = set(re.findall(unit_pattern, norm_target))
    cand_units = set(re.findall(unit_pattern, norm_candidate))
    if target_units and cand_units:
        unit_score = len(target_units & cand_units) / len(target_units)
    elif target_units or cand_units:
        unit_score = 0.0
    else:
        unit_score = 0.5

    # 属性提示命中（如 "壁厚"）
    attr_score = 0.0
    for hint in attr_hints:
        norm_hint = _normalize_column_name(hint)
        if not norm_hint:
            continue
        if norm_hint in norm_candidate:
            attr_score = 1.0
            break
        hint_ch = set(re.findall(r'[\u4e00-\u9fff]+', norm_hint))
        if hint_ch and hint_ch.issubset(cand_ch):
            attr_score = 1.0
            break

    return 0.50 * ch_score + 0.20 * eng_score + 0.15 * unit_score + 0.15 * attr_score


def _find_value_in_row(
    row: dict,
    target: str,
    attr_hints: list[str] | None = None,
) -> tuple[str | None, str]:
    """
    更健壮的列值查找：
    1. 精确匹配 target
    2. 归一化后精确匹配
    3. 归一化后互相包含
    4. 关键词+相似度回退（解决 eₜ/eₙ 等下标不一致问题）
    返回 (实际列名, 值)；未找到返回 (None, "")
    """
    attr_hints = attr_hints or []

    # 1. 精确匹配
    if target in row:
        return target, row[target]

    # 2. 归一化 target，在归一化 key 映射中查找
    norm_target = _normalize_column_name(target)
    norm_to_orig: dict[str, str] = {}
    for col_name in row.keys():
        norm_col = _normalize_column_name(col_name)
        norm_to_orig[norm_col] = col_name
        if norm_col == norm_target:
            return col_name, row[col_name]

    # 3. 互相包含
    for norm_col, col_name in norm_to_orig.items():
        if norm_target in norm_col or norm_col in norm_target:
            return col_name, row[col_name]

    # 4. 关键词+相似度回退
    target_keywords = _extract_column_keywords(target)
    best_col: str | None = None
    best_score = 0.0
    for col_name in row.keys():
        score = _score_column_match(target, col_name, target_keywords, attr_hints)
        if score > best_score:
            best_score = score
            best_col = col_name

    if best_col and best_score >= 0.5:
        return best_col, row[best_col]

    return None, ""


def _route_table_lookup(
    kb: PageIndexKB,
    route: AttributeRoute,
    entities: dict[str, Any],
    hint: StructuredHint,
) -> None:
    """通过属性路由规则查表，填充 hint"""
    key = (route.standard_code, route.table_id)
    table = kb.table_index.get(key)
    if not table:
        return

    if not hint.standard_code:
        hint.standard_code = route.standard_code
    hint.add_inferred_table(route.table_id)
    hint.add_inferred_clause(table.clause_id)
    hint.exact_table_text = table.to_text()
    hint.confidence = max(hint.confidence, 0.85)
    hint.source = "属性路由"

    # 处理前置转换（pressure → SDR）
    sdr_val = None
    if route.pre_transform == "pressure_to_sdr":
        series = entities.get("series", "")
        pn     = entities.get("pn", "")
        if series and pn:
            sdr_val = transform_pressure_to_sdr(series, pn)

    # 定位行（L1-2：遍历 condition_cols 构造过滤条件，而非仅按 dn）
    row = None
    matched_cond = None

    # 1. 优先用主键列（query_row）精确匹配
    dn = entities.get("dn")
    if dn:
        row = table.query_row(dn)
        if row:
            matched_cond = f"dn={dn}"

    # 2. 若主键未命中，遍历 condition_cols 按条件列值匹配
    if row is None and route.condition_cols:
        for col in route.condition_cols:
            cond_val = _map_condition_to_entity(col, entities)
            if cond_val:
                row = table.query_row_by_col(col, cond_val)
                if row:
                    matched_cond = f"{col}={cond_val}"
                    break

    # 3. 回退：用 dn 在所有列中模糊查找
    if row is None and dn:
        for col in table.columns:
            row = table.query_row_by_col(col.name, dn)
            if row:
                matched_cond = f"{col.name}={dn}（模糊回退）"
                break

    if row is None:
        hint.exact_table_text = table.to_text()
        return

    # 定位目标列
    target = route.target_column
    attr_hints = list(route.attr_aliases)
    if hint.attr and hint.attr not in attr_hints:
        attr_hints.append(hint.attr)
    actual_col, value = _find_value_in_row(row, target, attr_hints=attr_hints)

    if actual_col and actual_col in row:
        hint.has_exact_hit = True
        hint.confidence = 0.99
        hint.exact_row_data = row
        hint.exact_target_column = actual_col
        hint.exact_value = value
        hint.source = f"属性路由精确行（{matched_cond}）"

        if sdr_val:
            hint.exact_value = f"{value}（对应 SDR={sdr_val}）"
    else:
        # 找到行但目标列未匹配，仍把行数据作为参考上下文
        hint.exact_row_data = row
        hint.confidence = max(hint.confidence, 0.85)
        hint.source = f"属性路由行命中但列未匹配（{matched_cond}）"


# ────────────────── 条款直查 ─────────────────────────────────────────────

def _clause_lookup(
    kb: PageIndexKB,
    std_code: str,
    clause_id: str,
    hint: StructuredHint,
) -> None:
    clause = kb.clause_index.get((std_code, clause_id))
    if not clause:
        # 尝试前缀匹配（"4.3.1" → "4.3"）
        parts = clause_id.split(".")
        while len(parts) > 1:
            parts = parts[:-1]
            candidate = ".".join(parts)
            clause = kb.clause_index.get((std_code, candidate))
            if clause:
                break
    if not clause:
        return

    if not hint.standard_code:
        hint.standard_code = std_code
    hint.add_inferred_clause(clause.clause_id)
    hint.exact_clause_text = clause.to_text()
    hint.has_exact_hit = True
    hint.confidence = max(hint.confidence, 0.98)
    hint.source = f"条款直查 §{clause.clause_id}"

    # 扩展该条款关联的表格
    for tid in clause.related_tables:
        hint.add_inferred_table(tid)


# ────────────────── 表格主键查找 ──────────────────────────────────────────

def _table_key_lookup(
    kb: PageIndexKB,
    std_code: str,
    table_id: str,
    entities: dict[str, Any],
    hint: StructuredHint,
) -> None:
    table = kb.table_index.get((std_code, table_id))
    if not table:
        return

    if not hint.standard_code:
        hint.standard_code = std_code
    hint.add_inferred_table(table_id)
    hint.add_inferred_clause(table.clause_id)
    hint.exact_table_text = table.to_text()
    hint.confidence = max(hint.confidence, 0.88)
    hint.source = f"表格主键查找 {table_id}"

    dn = entities.get("dn")
    row = table.query_row(dn) if dn else None

    if row:
        hint.has_exact_hit = True
        hint.confidence = max(hint.confidence, 0.97)
        hint.exact_row_data = row
        hint.source = f"表格主键精确行（dn={dn}）"


# ────────────────── 推断扩展 ──────────────────────────────────────────────

# attr 关键词 → 可能关联的条款/表格（用于 L1 未精确命中时扩展检索范围）
ATTR_INFERENCE_MAP: dict[str, dict] = {
    "壁厚":      {"clauses": ["6.3.2"], "tables": ["表1", "表2", "表3"]},
    "外径":      {"clauses": ["6.3.3"], "tables": ["表4"]},
    "不圆度":    {"clauses": ["6.3.3"], "tables": ["表4"]},
    "长度":      {"clauses": ["6.3.4"], "tables": []},
    "接合长度":  {"clauses": ["6.3.5"], "tables": ["表5"]},
    "承口":      {"clauses": ["6.3.5", "6.3.6"], "tables": ["表5"]},
    "弯曲度":    {"clauses": ["6.3.7"], "tables": ["表6"]},
    "落锤":      {"clauses": ["8.10", "9.5"], "tables": ["表11"]},
    "冲击":      {"clauses": ["8.10", "9.5"], "tables": ["表11"]},
    "静液压":    {"clauses": ["6.5", "6.6", "8.9"], "tables": ["表8", "表9"]},
    "环应力":    {"clauses": ["6.5", "8.9"], "tables": ["表8"]},
    "液压试验":  {"clauses": ["8.9"], "tables": ["表8", "表9"]},
    "密封":      {"clauses": ["7.1", "8.14"], "tables": ["表10", "表12"]},
    "出厂检验":  {"clauses": ["9.3"], "tables": []},
    "型式检验":  {"clauses": ["9.4"], "tables": []},
    "检验":      {"clauses": ["9"], "tables": []},
    "标志":      {"clauses": ["10.1"], "tables": []},
    "运输":      {"clauses": ["10.2"], "tables": []},
    "贮存":      {"clauses": ["10.3"], "tables": []},
    "原料":      {"clauses": ["4"], "tables": []},
    "材料":      {"clauses": ["4"], "tables": []},
    "维卡":      {"clauses": ["6.4"], "tables": ["表7"]},
    "拉伸":      {"clauses": ["6.4"], "tables": ["表7"]},
    "密度":      {"clauses": ["6.4"], "tables": ["表7"]},
    "透光率":    {"clauses": ["6.4"], "tables": ["表7"]},
    "回缩率":    {"clauses": ["6.4"], "tables": ["表7"]},
}


def _infer_by_attr(kb: PageIndexKB, hint: StructuredHint) -> None:
    """基于 attr 关键词推断相关条款/表格"""
    if not hint.attr:
        return

    # 完全匹配
    inference = ATTR_INFERENCE_MAP.get(hint.attr)
    if inference:
        for cid in inference.get("clauses", []):
            hint.add_inferred_clause(cid)
        for tid in inference.get("tables", []):
            hint.add_inferred_table(tid)
        return

    # 部分匹配（如"壁厚系列"包含"壁厚"）
    for kw, inf in ATTR_INFERENCE_MAP.items():
        if kw in hint.attr or hint.attr in kw:
            for cid in inf.get("clauses", []):
                hint.add_inferred_clause(cid)
            for tid in inf.get("tables", []):
                hint.add_inferred_table(tid)


def _expand_related_tables(kb: PageIndexKB, hint: StructuredHint) -> None:
    """
    基于 clause-table 反向索引扩展：
    - 如果推断出了表格，把引用该表格的条款也加入推断
    - 如果推断出了条款，把该条款关联的表格也加入推断
    """
    std_code = hint.standard_code
    if not std_code:
        return

    # table → clauses
    for tid in list(hint.inferred_tables):
        clauses = kb.clause_table_index.get((std_code, tid), [])
        for cid in clauses:
            hint.add_inferred_clause(cid)

    # clause → tables
    for cid in list(hint.inferred_clauses):
        clause = kb.clause_index.get((std_code, cid))
        if clause:
            for tid in clause.related_tables:
                hint.add_inferred_table(tid)


# ────────────────── 条款标题模糊匹配 ────────────────────────────────────────

def _match_clause_titles(
    kb: PageIndexKB,
    query_entities: dict[str, Any],
    hint: StructuredHint,
) -> None:
    """
    当 Query 中的关键词匹配某条款标题时，把该条款加入 inferred_clauses。
    用于处理"规范性引用文件"、"术语和定义"、"技术要求"等章节标题类查询。
    """
    query = query_entities.get("raw_query", "")
    if not query:
        return

    query_norm = query.lower().replace(" ", "")
    std_code = hint.standard_code

    # 若已指定标准，仅在该标准内查找；否则遍历所有标准
    target_std_codes = [std_code] if std_code else list(kb.documents.keys())

    matched_any = False
    for code in target_std_codes:
        std = kb.documents.get(code)
        if not std:
            continue
        for cid, clause in std.clauses.items():
            title = (clause.title or "").lower().replace(" ", "")
            if not title:
                continue
            # 标题被 query 包含，或 query 被标题包含（互含）
            if title in query_norm or query_norm in title:
                hint.add_inferred_clause(cid)
                matched_any = True

    if matched_any:
        logger.info(f"  L1 条款标题匹配：{hint.inferred_clauses}")
