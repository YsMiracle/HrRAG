"""
DOCX 结构化解析器
从 Word 文档中抽取条款、表格、目录，构建 PageIndex 三级索引
与 pdf_parser.py 输出格式完全一致（StructuredStandard）
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from docx import Document

from .models import (
    ClauseContent, StructuredTable, TableColumn,
    StructuredStandard, TOCEntry,
)

logger = logging.getLogger(__name__)

# ────────────────── 正则模式 ─────────────────────────────────────────────

CLAUSE_RE = re.compile(
    r'^(?P<num>'
    r'\d+(?:\.\d+)*'
    r'|附录\s*[A-Z](?:\.\d+)*'
    r')'
    r'[\s ]+'
    r'(?P<title>.+)$'
)

TABLE_TITLE_RE = re.compile(r'^表\s*(?P<id>[A-Z]?\d+(?:\.\d+)?)\s*(?P<title>.*)$')

XREF_RE = re.compile(r'GB/T\s*\d+(?:\.\d+)*(?:-\d{4})?')

# a/b/c 子节标记（如 "a)" "(b)" "c."），应合并到当前父条款，不单独成块
SUB_CLAUSE_RE = re.compile(
    r'^(\([a-zA-Z]\)|[a-zA-Z][)）]|[a-zA-Z][、.．])'
)

# 参考文献章节标记
REFERENCES_RE = re.compile(r'参考\s*文\s*献|references?', re.IGNORECASE)

MODALITY_MAP = {
    "应":   "SHALL",
    "不应": "SHALL_NOT",
    "不得": "SHALL_NOT",
    "禁止": "SHALL_NOT",
    "宜":   "SHOULD",
    "不宜": "SHOULD_NOT",
    "可":   "MAY",
    "必须": "SHALL",
}


# ────────────────── 主入口 ───────────────────────────────────────────────

def parse_standard_docx(
    docx_path: Path,
    standard_code: str,
    title: str,
    category: str = "",
) -> StructuredStandard:
    """
    解析 DOCX 文件，返回 StructuredStandard（与 pdf_parser 输出格式一致）
    """
    logger.info(f"解析 DOCX: {docx_path.name}")
    doc = Document(str(docx_path))

    # 1. 抽取段落文本（带样式信息）
    paragraphs = _extract_paragraphs(doc)

    # 2. 构建目录树
    toc = _build_toc(paragraphs)

    # 3. 抽取条款（按 heading 样式或正则匹配）
    clauses = _extract_clauses(paragraphs, standard_code)

    # 4. 抽取表格
    tables = _extract_tables(doc, paragraphs, standard_code)

    # 5. 关联条款 ↔ 表格
    _link_clauses_tables(clauses, tables)

    # 估算页数（按 40 行/页）
    total_lines = sum(1 for p in paragraphs if p["text"].strip())
    page_count = max(1, total_lines // 40)

    return StructuredStandard(
        standard_code=standard_code,
        title=title,
        category=category,
        toc=toc,
        clauses=clauses,
        tables=tables,
        page_count=page_count,
        metadata={"file": docx_path.name, "format": "docx"},
    )


# ────────────────── 段落抽取 ─────────────────────────────────────────────

def _extract_paragraphs(doc: Document) -> list[dict]:
    """
    抽取所有段落，返回:
    [{"text": str, "style": str, "is_heading": bool, "heading_level": int}, ...]
    """
    results = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = para.style.name if para.style else ""
        is_heading = style_name.startswith("Heading") or style_name.startswith("标题")
        heading_level = 0
        if is_heading:
            # 提取层级数字：Heading 1 → 1，标题 2 → 2
            m = re.search(r'(\d+)', style_name)
            heading_level = int(m.group(1)) if m else 1
        results.append({
            "text":          text,
            "style":         style_name,
            "is_heading":    is_heading,
            "heading_level": heading_level,
        })
    return results


# ────────────────── 目录树 ───────────────────────────────────────────────

def _build_toc(paragraphs: list[dict]) -> list[TOCEntry]:
    """从 heading 样式构建目录树"""
    toc: list[TOCEntry] = []
    page_num = 1
    for p in paragraphs:
        if not p["is_heading"]:
            continue
        text = p["text"]
        # 尝试匹配条款号
        m = re.match(r'^(\d+(?:\.\d+)*)\s*(.*)', text)
        if m:
            num   = m.group(1)
            title = m.group(2).strip() or text
            level = p["heading_level"] - 1  # Heading 1 → level 0
            toc.append(TOCEntry(
                level=level,
                number=num,
                title=title,
                page_num=page_num,
            ))
    return toc


# ────────────────── 条款抽取 ─────────────────────────────────────────────

def _normalize_table_id(tid: str) -> str:
    """
    归一化表格编号，用于跨页表格合并：
      - 去掉"表"与编号之间的空格：表 1 → 表1，表 B.8 → 表B.8
      - 去掉"（续）"、"(续)"等后缀
    """
    if not tid:
        return tid
    m = re.search(r'表\s*([A-Z]?\d+(?:\.\d+)?)', tid)
    if m:
        return f"表{m.group(1)}"
    return tid


def _clean_table_title(title: str) -> str:
    """去掉标题中的"（续）"后缀"""
    if not title:
        return title
    return re.sub(r'[（(][^）)]*续[^）)]*[）)]', '', title).strip()


def _detect_modality(text: str) -> str:
    for keyword, modality in MODALITY_MAP.items():
        if keyword in text:
            return modality
    return "SHALL"


def _build_hierarchy_path(clause_id: str, title: str) -> str:
    parts = clause_id.split(".")
    if len(parts) == 1:
        return f"第{parts[0]}章 / {clause_id} {title}"
    else:
        parent = ".".join(parts[:-1])
        return f"第{parts[0]}章 / {parent} / {clause_id} {title}"


def _extract_clauses(
    paragraphs: list[dict],
    standard_code: str,
) -> dict[str, ClauseContent]:
    """
    从段落中抽取条款：
    - 优先使用 Heading 样式识别（含自然语言标题）
    - 降级使用正则（CLAUSE_RE）匹配数字条款号
    - a/b/c 子节标记合并到当前父条款，不单独成块
    - "参考文献"章节开始后，后续内容统一整合为一个块
    - 兜底：若两种方式均未命中任何条款，则按段落分组切块
    """
    clauses: dict[str, ClauseContent] = {}
    current_clause: ClauseContent | None = None
    in_references = False
    references_clause: ClauseContent | None = None
    page_num = 1

    for p in paragraphs:
        text = p["text"]

        # 进入参考文献章节后，所有后续内容统一追加到参考文献块
        if in_references:
            if references_clause is not None:
                references_clause.text += text + "\n"
            continue

        # 检测参考文献章节标题
        if REFERENCES_RE.search(text):
            if current_clause:
                clauses[current_clause.clause_id] = current_clause
            ref_id = "references"
            references_clause = ClauseContent(
                clause_id=ref_id,
                title=text,
                text=text + "\n",
                page_num=page_num,
                modality="INFO",
                hierarchy_path="参考文献",
                standard_code=standard_code,
            )
            clauses[ref_id] = references_clause
            current_clause = references_clause
            in_references = True
            continue

        clause_id = None
        title = ""

        # 方式 1：Heading 样式（数字标题 "4.3 xxx"）
        if p["is_heading"]:
            m = re.match(r'^(\d+(?:\.\d+)*)\s*(.*)', text)
            if m:
                clause_id = m.group(1)
                title     = m.group(2).strip()

        # 方式 2：正则匹配（行首数字条款号）
        if clause_id is None:
            m = CLAUSE_RE.match(text)
            if m:
                clause_id = m.group("num")
                title     = m.group("title").strip()

        # a/b/c 子节标记：不开启新条款，合并到当前父条款
        is_sub_clause = bool(SUB_CLAUSE_RE.match(text))

        if clause_id is not None and not is_sub_clause:
            # 保存上一个条款
            if current_clause:
                clauses[current_clause.clause_id] = current_clause
            modality  = _detect_modality(title)
            hierarchy = _build_hierarchy_path(clause_id, title)
            current_clause = ClauseContent(
                clause_id=clause_id,
                title=title,
                text="",
                page_num=page_num,
                modality=modality,
                hierarchy_path=hierarchy,
                standard_code=standard_code,
            )
        elif current_clause:
            current_clause.text += text + "\n"

    # 最后一个条款
    if current_clause:
        clauses[current_clause.clause_id] = current_clause

    # ── 兜底：无任何条款被识别 → 按 heading 切块 ──────────────────────────
    if not clauses:
        logger.info("  未识别到数字条款号，切换为 heading 分段切块模式")
        clauses = _chunk_by_headings(paragraphs, standard_code)

    # 抽取交叉引用
    for clause in clauses.values():
        clause.cross_refs = list(set(XREF_RE.findall(clause.text)))

    logger.info(f"  条款数: {len(clauses)}")
    return clauses


def _chunk_by_headings(
    paragraphs: list[dict],
    standard_code: str,
) -> dict[str, ClauseContent]:
    """
    通用切块兜底：
    - 每个 Heading 段落开启一个新 chunk
    - 无 Heading 时，每 10 个非空段落为一个 chunk
    保证文档内容不会丢失
    """
    chunks: dict[str, ClauseContent] = {}
    chunk_id = 0
    current_title = ""
    current_text_lines: list[str] = []
    page_num = 1

    def _save_chunk():
        nonlocal chunk_id, current_text_lines
        if not current_text_lines:
            return
        chunk_id += 1
        cid = f"chunk{chunk_id}"
        text = "\n".join(current_text_lines)
        chunks[cid] = ClauseContent(
            clause_id=cid,
            title=current_title or f"段落{chunk_id}",
            text=text,
            page_num=page_num,
            modality="SHALL",
            hierarchy_path=f"section {chunk_id}",
            standard_code=standard_code,
        )
        current_text_lines = []

    para_since_heading = 0

    for p in paragraphs:
        text = p["text"]

        if p["is_heading"]:
            # 遇到新 heading → 保存上一个 chunk，开启新 chunk
            _save_chunk()
            current_title = text
            para_since_heading = 0
        else:
            current_text_lines.append(text)
            para_since_heading += 1
            # 无 heading 的长文档：每 10 段切一次
            if not any(pp["is_heading"] for pp in paragraphs[:20]) and para_since_heading >= 10:
                _save_chunk()
                para_since_heading = 0

    # 保存最后一个 chunk
    _save_chunk()

    logger.info(f"  heading 切块数: {len(chunks)}")
    return chunks


# ────────────────── 表格抽取 ─────────────────────────────────────────────

def _extract_tables(
    doc: Document,
    paragraphs: list[dict],
    standard_code: str,
) -> dict[str, StructuredTable]:
    """
    抽取文档中所有表格，并尝试从前序段落匹配表标题（表X ...）
    """
    tables: dict[str, StructuredTable] = {}

    # 收集所有段落文本，用于向前查找表格标题
    all_para_texts = [p["text"] for p in paragraphs]

    pending_id:    str | None = None
    pending_title: str | None = None
    table_counter = 0

    for table_idx, docx_table in enumerate(doc.tables):
        # 向前查找最近的 "表X ..." 标题
        for prev_text in reversed(all_para_texts[:50]):  # 最多回溯50段
            m = TABLE_TITLE_RE.match(prev_text.strip())
            if m:
                pending_id    = f"表{m.group('id')}"
                pending_title = m.group("title").strip() or pending_id
                break
        else:
            table_counter += 1
            pending_id    = f"表{table_counter}"
            pending_title = pending_id

        st = _docx_table_to_structured(
            docx_table, pending_id, _clean_table_title(pending_title), 0, standard_code
        )
        if st and st.rows:
            norm_id = _normalize_table_id(st.table_id)
            st.table_id = norm_id
            if norm_id in tables:
                existing = tables[norm_id]
                existing.rows.extend(st.rows)
                if "续" in existing.title and "续" not in st.title:
                    existing.title = st.title
                logger.info(
                    f"  表格 {norm_id} 跨页合并：+{len(st.rows)}行，"
                    f"共 {len(existing.rows)} 行"
                )
            else:
                tables[norm_id] = st
                logger.info(f"  表格 {norm_id}: {len(st.columns)}列 × {len(st.rows)}行")

        # 重置
        pending_id    = None
        pending_title = None

    # 构建主键索引
    for t in tables.values():
        t.build_row_index()

    logger.info(f"  表格数: {len(tables)}")
    return tables


def _docx_table_to_structured(
    docx_table,
    table_id: str,
    title: str,
    page_num: int,
    standard_code: str,
) -> StructuredTable | None:
    """将 python-docx Table 对象转为 StructuredTable"""
    rows_raw = []
    for row in docx_table.rows:
        row_data = [cell.text.strip() for cell in row.cells]
        rows_raw.append(row_data)

    if len(rows_raw) < 2:
        return None

    # 第一行为表头
    header_row = rows_raw[0]
    data_rows  = rows_raw[1:]

    # 处理合并单元格：去掉重复连续值（docx 合并单元格每列都重复）
    def dedup_row(row: list[str]) -> list[str]:
        result = []
        prev = None
        for v in row:
            if v != prev:
                result.append(v)
            prev = v
        return result

    header_dedup = dedup_row(header_row)

    # 构建列定义
    columns = []
    for i, name in enumerate(header_dedup):
        unit = ""
        unit_m = re.search(r'[（(](mm|MPa|kPa|kg|°C|m|cm|s|min)[）)]', name, re.IGNORECASE)
        if unit_m:
            unit = unit_m.group(1)
            name = re.sub(r'[（(][^）)]*[）)]', '', name).strip()
        columns.append(TableColumn(
            name=name,
            unit=unit,
            is_key=(i == 0),
        ))

    # 构建行数据（用 dedup 后的列数截取）
    rows = []
    n_cols = len(columns)
    for raw_row in data_rows:
        deduped = dedup_row(raw_row)
        row = {}
        for col_idx, col in enumerate(columns):
            val = deduped[col_idx] if col_idx < len(deduped) else ""
            row[col.name] = val
        if all(v == "" for v in row.values()):
            continue
        rows.append(row)

    return StructuredTable(
        table_id=table_id,
        title=title,
        page_num=page_num,
        columns=columns,
        rows=rows,
        standard_code=standard_code,
    )


# ────────────────── 条款↔表格关联 ────────────────────────────────────────

def _link_clauses_tables(
    clauses: dict[str, ClauseContent],
    tables:  dict[str, StructuredTable],
) -> None:
    for tid, table in tables.items():
        for cid, clause in clauses.items():
            if tid in clause.text or tid in clause.title:
                if tid not in clause.related_tables:
                    clause.related_tables.append(tid)
                if not table.clause_id:
                    table.clause_id = cid
