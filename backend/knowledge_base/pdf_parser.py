"""
PDF 结构化解析器
从标准 PDF 中抽取条款、表格、目录，构建 PageIndex 三级索引
对应 Hierarchical_Retrieval_设计方案.md 第 6 章
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pdfplumber

from .models import (
    ClauseContent, StructuredTable, TableColumn,
    StructuredStandard, TOCEntry,
)

logger = logging.getLogger(__name__)

# ────────────────── 正则模式 ─────────────────────────────────────────────

# 条款号（"4" "4.3" "9.4.4" "附录 A"），必须出现在行首
CLAUSE_RE = re.compile(
    r'^(?P<num>'
    r'\d+(?:\.\d+)*'         # 数字条款号：4 / 4.3 / 9.4.4
    r'|附录\s*[A-Z](?:\.\d+)*'  # 附录：附录A / 附录 A.1
    r')'
    r'[\s ]+'                 # 全角或半角空格
    r'(?P<title>.+)$'         # 条款标题
)

# 表格标题行（"表 1 管材壁厚系列" / "表1  公称外径和壁厚" / "表 B.8 异径接头..."）
TABLE_TITLE_RE = re.compile(r'^表\s*(?P<id>[A-Z]?\d+(?:\.\d+)?)\s*(?P<title>.*)$')

# 交叉引用（"GB/T 10002.1" 类）
XREF_RE = re.compile(r'GB/T\s*\d+(?:\.\d+)*(?:-\d{4})?')

# a/b/c 子节标记（如 "a)" "(b)" "c."），应合并到当前父条款，不单独成块
SUB_CLAUSE_RE = re.compile(
    r'^(\([a-zA-Z]\)|[a-zA-Z][)）]|[a-zA-Z][、.．])'
)

# 参考文献章节标记
REFERENCES_RE = re.compile(r'参考\s*文\s*献|references?', re.IGNORECASE)

# 强制级关键词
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

def parse_standard_pdf(
    pdf_path: Path,
    standard_code: str,
    title: str,
    category: str = "",
) -> StructuredStandard:
    """
    解析单份标准 PDF，返回 StructuredStandard
    """
    logger.info(f"解析 PDF: {pdf_path.name}")
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages
        page_count = len(pages)

        # 1. 逐页抽取原始文本
        page_texts = [_extract_page_text(p) for p in pages]

        # 1.5 扫描件兜底：老标准无文本层（总字符 < 200），逐页渲染图片调 VLM OCR 转录
        total_chars = sum(len(t.strip()) for t in page_texts)
        if total_chars < 200:
            logger.warning(
                f"  检测到扫描件/低质量 PDF（全文本仅 {total_chars} 字符），"
                f"启用 VLM OCR 逐页转录…"
            )
            page_texts = _ocr_scanned_pages(pdf_path, page_texts)

        # 2. 构建目录树
        toc = _build_toc(page_texts)

        # 3. 抽取条款
        clauses = _extract_clauses(page_texts, standard_code)

        # 4. 抽取表格
        tables = _extract_tables(pdf, page_texts, standard_code)

        # 5. 关联条款 ↔ 表格
        _link_clauses_tables(clauses, tables)

    return StructuredStandard(
        standard_code=standard_code,
        title=title,
        category=category,
        toc=toc,
        clauses=clauses,
        tables=tables,
        page_count=page_count,
        metadata={"file": pdf_path.name, "ocr": total_chars < 200},
    )


# ────────────────── 文本抽取 ─────────────────────────────────────────────

def _extract_page_text(page) -> str:
    """单页文本抽取，处理常见 PDF 乱码"""
    text = page.extract_text() or ""
    # 合并多余空白，保留换行
    text = re.sub(r'[ \t]+', ' ', text)
    return text


_OCR_PROMPT = (
    "你是一个 OCR 引擎。请逐字、逐行转录这一页标准扫描件中的全部可见文字，"
    "包括标题、条款编号、正文、表格内容和图注。不要翻译、不要解释、不要总结，"
    "只输出转录出的原始文本，保持原有换行结构。表格内容用竖线分隔单元格。"
    "如果某页完全空白，直接输出（空白页）。"
)


def _ocr_scanned_pages(pdf_path: Path, page_texts: list[str]) -> list[str]:
    """对无文本层的扫描件逐页渲染图片，调 VLM 做 OCR 转录。

    复用 api.llm_client 的 chat_with_image；失败页保留原空文本（不阻断构建）。
    """
    import base64
    import time
    import fitz  # PyMuPDF
    import config as _cfg
    from api.llm_client import get_client

    try:
        llm = get_client()
    except Exception as e:
        logger.warning(f"  VLM OCR 不可用（{e}），扫描件将无文本内容")
        return page_texts

    vlm_model = getattr(_cfg, "VLM_MODEL", None)

    out: list[str] = []
    doc = fitz.open(pdf_path)
    try:
        for i, _page_text in enumerate(page_texts):
            # 已有文本层的页不重复 OCR（混合文档兜底）
            if len(_page_text.strip()) >= 50:
                out.append(_page_text)
                continue
            try:
                pix = doc[i].get_pixmap(dpi=180)
                img_b64 = base64.b64encode(pix.tobytes("jpeg")).decode()
                resp = llm.chat_with_image(
                    img_b64, _OCR_PROMPT,
                    model=vlm_model,
                    temperature=0.0, max_tokens=4096,
                )
                text = (resp or "").strip()
                if text and text != "（空白页）":
                    out.append(text)
                    logger.info(f"  OCR 第 {i+1}/{len(page_texts)} 页：{len(text)} 字符")
                else:
                    out.append("")
            except Exception as e:
                logger.warning(f"  OCR 第 {i+1} 页失败：{e}")
                out.append("")
                time.sleep(2)
    finally:
        doc.close()
    return out


# ────────────────── 目录树 ───────────────────────────────────────────────

def _build_toc(page_texts: list[str]) -> list[TOCEntry]:
    """从文本中构建目录树（启发式：前 10 页寻找目次）"""
    toc: list[TOCEntry] = []
    # 在前 15 页寻找"目次"或"目录"段落
    in_toc = False
    for page_idx, text in enumerate(page_texts[:15]):
        lines = text.split("\n")
        for line in lines:
            line = line.strip()
            if re.match(r'^(目\s*次|目\s*录)\s*$', line):
                in_toc = True
                continue
            if in_toc:
                # 解析 TOC 行：条款号 + 标题 + 页码
                m = re.match(r'^(?P<num>\d+(?:\.\d+)*)\s+(?P<title>.*?)\s*(?P<pg>\d+)$', line)
                if m:
                    level = m.group("num").count(".")
                    toc.append(TOCEntry(
                        level=level,
                        number=m.group("num"),
                        title=m.group("title").strip(),
                        page_num=int(m.group("pg")),
                    ))
                elif not line:
                    continue
                elif re.match(r'^附录', line):
                    continue
                elif toc and not m:
                    # 非 TOC 格式行，可能 TOC 结束
                    if len(toc) > 5:
                        in_toc = False
    return toc


# ────────────────── 条款抽取 ─────────────────────────────────────────────

def _extract_clauses(
    page_texts: list[str],
    standard_code: str,
) -> dict[str, ClauseContent]:
    """
    从全文中抽取条款（Level 2 索引）：
    - 优先使用 CLAUSE_RE 匹配数字条款号（如 4.3 xxx）
    - a/b/c 子节标记（如 "a) xxx"）合并到当前父条款，不单独成块
    - "参考文献"章节开始后，后续内容统一整合为一个块
    - 兜底：若无任何条款被识别，则按页面段落分组切块（保证内容不丢失）
    """
    clauses: dict[str, ClauseContent] = {}
    current_clause: ClauseContent | None = None
    in_references = False
    references_clause: ClauseContent | None = None

    for page_idx, text in enumerate(page_texts):
        page_num = page_idx + 1
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue

            # 进入参考文献章节后，所有后续内容统一追加到参考文献块
            if in_references:
                if references_clause is not None:
                    references_clause.text += line + "\n"
                continue

            # 检测参考文献章节标题行
            if REFERENCES_RE.search(line):
                if current_clause:
                    clauses[current_clause.clause_id] = current_clause
                ref_id = "references"
                references_clause = ClauseContent(
                    clause_id=ref_id,
                    title=line,
                    text=line + "\n",
                    page_num=page_num,
                    modality="INFO",
                    hierarchy_path="参考文献",
                    standard_code=standard_code,
                )
                clauses[ref_id] = references_clause
                current_clause = references_clause
                in_references = True
                continue

            m = CLAUSE_RE.match(line)
            is_sub_clause = bool(SUB_CLAUSE_RE.match(line))

            if m and not is_sub_clause:
                # 保存上一个条款
                if current_clause:
                    clauses[current_clause.clause_id] = current_clause
                clause_id = m.group("num")
                title     = m.group("title").strip()
                modality  = _detect_modality(title)
                hierarchy = _build_hierarchy_path(clause_id, title, clauses)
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
                # 累加条款正文（含 a/b/c 子节）
                current_clause.text += line + "\n"

    # 最后一个条款
    if current_clause:
        clauses[current_clause.clause_id] = current_clause

    # ── 兜底：无任何条款被识别 → 按页面段落分组切块 ──────────────────────
    if not clauses:
        logger.info("  未识别到数字条款号，切换为页面段落分组切块模式")
        clauses = _chunk_by_page_paragraphs(page_texts, standard_code)

    # 抽取交叉引用
    for clause in clauses.values():
        clause.cross_refs = list(set(XREF_RE.findall(clause.text)))

    logger.info(f"  条款数: {len(clauses)}")
    return clauses


def _chunk_by_page_paragraphs(
    page_texts: list[str],
    standard_code: str,
) -> dict[str, ClauseContent]:
    """
    PDF 通用切块兜底：
    - 每页最多切 1 个 chunk（保留页面边界信息）
    - 单页内容过长（> 15 行非空文本）时，按 10 行一组进一步切分
    保证文档内容不会丢失
    """
    chunks: dict[str, ClauseContent] = {}
    chunk_id = 0

    for page_idx, text in enumerate(page_texts):
        page_num = page_idx + 1
        # 收集该页所有非空行
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if not lines:
            continue

        # 单页内容较短：整页作为一个 chunk
        if len(lines) <= 15:
            chunk_id += 1
            cid = f"chunk{chunk_id}"
            chunks[cid] = ClauseContent(
                clause_id=cid,
                title=f"第{page_num}页",
                text="\n".join(lines),
                page_num=page_num,
                modality="SHALL",
                hierarchy_path=f"page {page_num}",
                standard_code=standard_code,
            )
        else:
            # 单页内容较长：按 10 行一组切分
            for start in range(0, len(lines), 10):
                batch = lines[start:start + 10]
                chunk_id += 1
                cid = f"chunk{chunk_id}"
                chunks[cid] = ClauseContent(
                    clause_id=cid,
                    title=f"第{page_num}页 段落{chunk_id}",
                    text="\n".join(batch),
                    page_num=page_num,
                    modality="SHALL",
                    hierarchy_path=f"page {page_num} / block {(start // 10) + 1}",
                    standard_code=standard_code,
                )

    logger.info(f"  页面切块数: {len(chunks)}")
    return chunks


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


def _build_hierarchy_path(clause_id: str, title: str, clauses: dict | None = None) -> str:
    """构建章节层级路径。

    传入 clauses（已解析条款字典）时，父章节附带标题，体现大小章节语义：
    例 "6.3.1" → "第6章 力学性能 / 6.3 冲击性能 / 6.3.1 落锤冲击试验"。
    无 clauses 时降级为仅编号（旧行为）。
    """
    clauses = clauses or {}
    parts = [p for p in str(clause_id).split(".") if p != ""]
    if not parts:
        return f"{clause_id} {title}".strip()

    def _t(cid: str) -> str:
        c = clauses.get(cid)
        return (getattr(c, "title", "") or "").strip() if c else ""

    if len(parts) == 1:
        return f"第{parts[0]}章 / {clause_id} {title}".strip()

    segs = [f"第{parts[0]}章 {_t(parts[0])}".strip()]
    for i in range(2, len(parts) + 1):
        anc = ".".join(parts[:i])
        anc_title = _t(anc) or (title if anc == clause_id else "")
        segs.append(f"{anc} {anc_title}".strip())
    return " / ".join(s for s in segs if s)


# ────────────────── 表格抽取 ─────────────────────────────────────────────

def _extract_tables(
    pdf,
    page_texts: list[str],
    standard_code: str,
) -> dict[str, StructuredTable]:
    """从 PDF 中抽取所有表格（Level 3 索引）"""
    tables: dict[str, StructuredTable] = {}
    pending_title: str | None = None
    pending_id:    str | None = None
    pending_page:  int = 0

    for page_idx, page in enumerate(pdf.pages):
        page_num = page_idx + 1
        text = page_texts[page_idx]

        # 在本页文本中寻找表格标题
        for line in text.split("\n"):
            m = TABLE_TITLE_RE.match(line.strip())
            if m:
                pending_id    = f"表{m.group('id')}"
                pending_title = m.group("title").strip() or pending_id
                pending_page  = page_num

        # 用 pdfplumber 抽取本页表格
        try:
            raw_tables = page.extract_tables({
                "vertical_strategy":   "text",
                "horizontal_strategy": "text",
            }) or []
        except Exception as e:
            logger.warning(f"  页 {page_num} 表格抽取失败: {e}")
            continue

        for raw in raw_tables:
            if not raw or len(raw) < 2:
                continue

            table_id = _normalize_table_id(pending_id or f"表_unnamed_{page_num}")
            title    = _clean_table_title(pending_title or table_id)

            st = _raw_to_structured_table(
                raw, table_id, title, page_num, standard_code
            )
            if st and st.rows:
                if st.table_id in tables:
                    existing = tables[st.table_id]
                    existing.rows.extend(st.rows)
                    if "续" in existing.title and "续" not in st.title:
                        existing.title = st.title
                    logger.info(
                        f"  表格 {st.table_id} 跨页合并：+{len(st.rows)}行，"
                        f"共 {len(existing.rows)} 行（p.{page_num}）"
                    )
                else:
                    tables[st.table_id] = st
                    logger.info(f"  表格 {st.table_id}: {len(st.columns)}列 × {len(st.rows)}行（p.{page_num}）")

            # 重置 pending
            pending_id    = None
            pending_title = None

    # 构建主键索引
    for t in tables.values():
        t.build_row_index()

    logger.info(f"  表格数: {len(tables)}")
    return tables


def _raw_to_structured_table(
    raw: list[list],
    table_id: str,
    title: str,
    page_num: int,
    standard_code: str,
) -> StructuredTable | None:
    """将 pdfplumber 抽取的原始二维数组转为 StructuredTable"""
    if not raw or len(raw) < 2:
        return None

    # 第一行（或多行）作为列名
    header_rows = raw[:1]
    # 尝试检测是否有多层表头（第一行有很多 None 或空）
    if len(raw) > 2 and all(v is None or str(v).strip() == "" for v in raw[0]):
        header_rows = raw[:2]
        data_rows   = raw[2:]
    else:
        data_rows = raw[1:]

    # 构建列名（合并多层表头）
    col_names = []
    for col_idx in range(max(len(r) for r in header_rows)):
        parts = []
        for hr in header_rows:
            if col_idx < len(hr) and hr[col_idx] is not None:
                val = str(hr[col_idx]).strip()
                if val:
                    parts.append(val)
        col_names.append(" ".join(parts) if parts else f"col{col_idx}")

    # 推断单位（从列名中提取）
    columns = []
    for i, name in enumerate(col_names):
        unit = ""
        unit_m = re.search(r'[（(](mm|MPa|kPa|kg|°C|m|cm|s|min)[）)]', name, re.IGNORECASE)
        if unit_m:
            unit = unit_m.group(1)
            name = re.sub(r'[（(][^）)]*[）)]', '', name).strip()
        columns.append(TableColumn(
            name=name,
            unit=unit,
            is_key=(i == 0),  # 默认第一列为主键
        ))

    # 构建行数据
    rows = []
    for raw_row in data_rows:
        row = {}
        for col_idx, col in enumerate(columns):
            val = raw_row[col_idx] if col_idx < len(raw_row) else ""
            val = str(val).strip() if val is not None else ""
            row[col.name] = val
        # 跳过全空行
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
    """双向关联：条款. related_tables / 表格. clause_id"""
    for tid, table in tables.items():
        # 在条款文本中搜索该表格号
        for cid, clause in clauses.items():
            if tid in clause.text or tid in clause.title:
                if tid not in clause.related_tables:
                    clause.related_tables.append(tid)
                if not table.clause_id:
                    table.clause_id = cid
