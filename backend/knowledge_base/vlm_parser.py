"""
VLM 结构化解析器
使用 pymupdf 将 PDF 每页渲染为图片，调用 GPT-4o 视觉模型识别文字，
构建与 pdf_parser / docx_parser 一致的 StructuredStandard 输出。

适用场景：扫描版 PDF（pdfplumber 抽取乱码）
"""
from __future__ import annotations

import base64
import glob
import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import fitz  # pymupdf

import config as _cfg

from .models import (
    ClauseContent, StructuredTable, TableColumn,
    StructuredStandard, TOCEntry, FigureContent,
)
from .pdf_orientation import apply_upright_rotation

logger = logging.getLogger(__name__)


def _to_data_uri(img_b64: str) -> str:
    """将纯 base64 字符串转为 data URI"""
    return f"data:image/jpeg;base64,{img_b64}"


# ────────────────── VLM Prompt（统一兼容版）────────────────────────────────
# 背景：标准文件库与品牌手册库原各用一套专属提示词（VLM_PROMPT /
# BRAND_MANUAL_VLM_PROMPT）。全品类知识库将两类文档放在一起统一检索，故合并
# 为单一 UNIFIED_VLM_PROMPT：先判定页面类型（标准条款页 / 品牌手册页），再
# 分别适用 A / B 规则组，C 通用规则组对所有页面生效。两套原提示词的全部规则
# 均已并入（A1~A8 ← 原国标 14 条；B1~B5 ← 原品牌手册 11 条；C1~C8 ← 二者
# 公共与表格规则超集），零丢失。旧常量名保留为别名，兼容既有引用。
UNIFIED_VLM_PROMPT = """你是一个标准文档与品牌手册 / 产品型录识别专家。请先判定这一页 PDF 的类型，再按对应规则逐字识别本页全部内容，按以下 JSON 格式输出（仅输出 JSON，不要其他文字）：

{
  "page_label": "本页印刷页码。优先从页面最下方居中位置识别（阿拉伯数字如 1、20、35，或罗马数字如 III、II），其次检查页眉/页脚处的页码数字。必须先检查是否有页码，如果有，该页码适用于本页的所有条款、表格和图。若无页码，填空字符串",
  "clauses": [
    {
      "clause_id": "内容块标识。标准文档页：条款号，如 1 / 2 / 4.3 / 9.4.4 / 附录A；封面/前言/引言等无编号内容留空字符串。品牌手册页：优先用产品系列名/型号/章节标题的英文或拼音短标识；索引页统一用 _index 前缀（如 _index_sku、_index_model、_index_brand、_index_name）；页眉页脚与无合适标识的普通正文块留空字符串",
      "title": "该块的标题（条款标题 / 产品系列名 / 型号 / 章节名 / 卖点小标题 / 索引名 / 封面 / 前言 / 引言）",
      "block_type": "区块类型（品牌手册页必填；标准文档页可省略），取值之一：heading(标题) / body(正文) / table(表格文字) / figure(图) / index(索引页) / header_footer(页眉页脚)",
      "text": "该块的完整正文，逐字保留所有数值、单位、标点、型号、SKU、价格、参数，不可省略、概括或近似"
    }
  ],
  "tables": [
    {
      "table_id": "表格标识。标准文档：表格编号，如 表1 / 表4，标题带（续）字样时编号保留原表号；品牌手册：优先用表名/型号系列（如 价格表、型号规格表、SKU表），无则填 表_p页码",
      "title": "表格标题",
      "is_continuation": false,
      "header": ["列名1", "列名2", ...],
      "rows": [["值1", "值2", ...], ...],
      "notes": ["表下方的注/脚注，每条一个字符串，如 注1：… / a) …；无则填 []"]
    }
  ],
  "figures": [
    {
      "figure_id": "图号或产品图标识。技术插图用题注中的图号（多语言：图/圖/Figure/Fig.，如 图1 / Figure 1 / Fig.3）；产品图无编号时用 图_p页码",
      "caption": "图的完整题注（含图号与图题，如 图1 液压试验装置示意图）或产品名（若有）",
      "description": "对图片内容的客观描述：技术图写图类型（示意图/曲线图/装置图/结构图等）、关键标注、坐标轴/图例含义、所示部件或流程；产品图写产品类型、外观、颜色、材质。尽量保留图中出现的所有文字标签与数值，不要主观美化或臆测"
    }
  ]
}

【第 0 步·页面类型判定（必须先做）】
- 类型 S·标准文档页：国标/行标/国际标准版式，内容按条款号（1 / 2 / 4.3 / 附录A）组织，或为封面、前言、引言、目次、参考文献等标准前置/后置页 → 适用规则组 A。
- 类型 B·品牌手册页：产品型录 / 选型手册 / 价格册 / 产品样本，特征为以产品系列名/型号为标题、SKU/型号-规格/价格/参数表、产品图与卖点文案、多栏版面、SKU/型号索引 → 适用规则组 B。
- 混合页（少见）：按内容归属逐块判定，标准块按 A、品牌块按 B。
- 规则组 C 对所有页面生效。

【C·通用规则（所有页面必须遵守）】
C1. **逐字全量提取**：必须提取本页出现的每一个字，包括卖点文案、脚注、小字说明、水印文字；所有壁厚、压力、温度、公差等数值与单位、型号、SKU 编码、价格、参数必须原样保留；**任何情况下都不得省略、概括、合并或近似正文**
C2. **多栏版面阅读顺序**：双栏/多栏排版必须按正确阅读顺序（通常从左栏到右栏、从上到下）识别文字，不要跨栏错读；每个栏目内的独立产品块/段落/条款作为独立 clause
C3. **页码识别（最高优先级）**：首先检查页面最下方居中是否有页码（阿拉伯数字或罗马数字），其次检查页眉/页脚。如果有页码，必须填入 page_label，且本页所有条款、表格和图共享同一个页码。忽略页眉、页脚中的标语/版权文字，但页码不能忽略
C4. **旋转页**：若本页内容整体旋转 90°/270°（横排版面、文字竖着读），先在心中旋转扶正再识别，按扶正后的阅读顺序输出行列；不得按旋转朝向输出
C5. **跨页内容**：只识别本页开始的部分，后续页会继续识别
C6. **图片识别**：本页的技术插图（示意图、装置图、曲线图、结构图等）与产品图、场景图必须输出到 figures。技术图通过题注关键词定位（中文"图"、繁体"圖"、英文"Figure"/"Fig."等），figure_id 用题注中的图号；产品图无编号时用 图_p页码。caption 为完整题注或产品名；description 客观描述图片内容与可见文字标签。表格不算图，不要放入 figures。若本页无图，figures 返回空数组
C7. **空页**：若本页 genuinely 无任何内容（纯空白页），返回 {"page_label": "", "clauses": [], "tables": [], "figures": []}；否则至少输出一个 clause 保留本页文字
C8. **表格识别（重点，必须严格遵守）**：
   a. 表格必须完整识别所有行列，不可遗漏或合并；每个单元格逐字识别，空单元格输出空字符串 ""，占位符"—"原样保留。SKU 表、型号-规格表、价格表、参数表一行都不能遗漏，价格、型号、规格等关键列不可省略
   b. **多级表头**：表头有多行/多级分组时（如组标题"管系列"横跨 S16/S12.5/S10/S8/S6.3/S5/S4 等子列，"标准尺寸比"横跨 SDR33/SDR26/… 子列，"公称压力/MPa"横跨 0.63/0.8/… 子列），header 数组**只允许放最底层叶级列名**（每个数据列实际对应的那一级），组标题行绝对不能压平混入 header；若叶级列名本身有歧义，可用"组名-叶名"拼接（如"管系列-S16"、"公称压力-1.0"）
   c. **行列宽度必须一致**：rows 中每一行的单元格数量必须与 header 长度完全相等；绝对禁止把表头组标题行、列名行当作数据行输出到 rows
   d. **跨页续表**：若本页表格是上一页同编号/同标识表格的延续（常见标志：标题带"（续）"、无表标题直接从表头或数据行开始），is_continuation 填 true，table_id 沿用原表号/原标识（去掉"（续）"）；续表页即使版式与上页不完全对齐（列宽/缩进/起始位置不同），**单元格顺序是确定的**：每行第 i 个单元格的含义与首页表头第 i 列严格一致，必须按此顺序完整输出该行所有单元格
   e. 续表页若印有表头则正常输出 header；若没有表头，header 填空数组 []，rows 照常按单元格顺序输出
   f. **输出前自检列数**：逐列清点表格实际数据列（**含最右列**，如最后一组速度/工况列"25 km/h"），header 叶级列数必须等于该列数，rows 每行单元格数必须与 header 长度一致；不得遗漏最右列、不得重复任何列
   g. **表注/脚注**：表格下方或侧边的注（如"注1：…"、"注2：…"、"a) …"、"b) …"等）逐条放入该表的 notes 数组（每条一个字符串，保留完整文字与数值），绝对不要放入 rows，也不要放入 header；无表注时 notes 填 []

【A·标准文档页规则（类型 S 适用）】
A1. **章节必须拆分**：每个带编号的章节必须是独立的 clause，不得合并。例如"1 范围"、"2 规范性引用文件"、"3 术语、定义和符号"、"4 材料"等必须分别是独立的 clause，clause_id 分别为 "1"、"2"、"3"、"4"，即使它们出现在同一页也要分开
A2. **子章节也必须拆分**：如"3.1 术语和定义"、"3.2 符号"、"3.3 缩略语"必须是独立 clause，clause_id 分别为 "3.1"、"3.2"、"3.3"
A3. **无编号内容**：封面、前言、引言等无编号的正文，clause_id 设为空字符串，title 设为对应标题（如"封面"、"前言"、"引言"），每个不同标题的内容必须是独立 clause
A4. **子节合并**：a)、b)、c)、(a)、(b)、A.、B. 等字母子节标记不要单独列为 clause，应作为所属父条款正文的一部分连续输出
A5. **参考文献整体输出**：仅在文档末尾的"参考文献"章节使用 clause_id="references"；目录页中的"参考文献"只是目录条目，不要使用 references 作为 clause_id
A6. **目录页整体输出**：如果当前页是"目次/目录"页（含"目次"标题及多条"前言 …… 3"、"1 范围 …… 4"等带省略号和页码的目录条目），请把所有目录内容合并为一个 clause，clause_id 填"_toc"，title 填"目次"，text 包含完整目录文字
A7. **前言独立**：前言内容必须作为独立 clause 输出，clause_id 为空字符串，title 为"前言"，不得与封面或范围合并
A8. **条款号原样**：clause_id 必须用原文条款号（含附录号），不得改用语义标识或臆造编号

【B·品牌手册页规则（类型 B 适用）】
B1. **区块类型标注**：为每个 clause 标注 block_type（heading/body/table/figure/index/header_footer），便于后续按产品条目聚合
B2. **产品/章节切块**：正文按产品条目或章节标题切块——每个独立产品（不同型号/系列）或每个带标题的章节作为一个独立 clause，clause_id/title 用其产品系列名或型号；同一产品的多段卖点文字可合并在同一 clause
B3. **索引页整体保留**：若本页是 SKU 索引 / 型号索引 / 品牌索引 / 名称索引 / 目录页（大量「术语 …… 页码」或「型号 → 页码」的查找型条目），请把整页索引合并为一个 clause，clause_id 用 _index 前缀（如 _index_sku、_index_model、_index_name），block_type 填 index，title 填索引名，text 保留完整的「术语→页码」映射文字，不得拆散成多条
B4. **页眉页脚**：品牌名、页眉标语、页脚版权等作为 block_type=header_footer 的 clause 保留（不要丢弃），但 clause_id 留空
B5. **无标准号假设**：品牌手册没有国标条款号，不要臆造 1/2/3.1 之类的条款编号；clause_id 优先用产品/型号/系列的语义标识，无合适标识时留空字符串"""

# 旧常量名兼容别名：标准文件库与品牌手册库统一使用同一提示词（全品类混建兼容）。
VLM_PROMPT = UNIFIED_VLM_PROMPT


# 仅表格极简提示词（截断页兜底重试用）。
# 背景：密集表格页（如 GB/T 10823-2009 p8 含 表2(续)+表3 两个超宽表）在标准
# VLM_PROMPT 下输出量大，模型/网关侧易早停截断（响应中途断、JSON 不可解析），
# 升档 max_tokens 无效（非 token 上限）。改为只输出 tables 的极简提示词可大幅
# 缩短输出、提高完整率，作为重试耗尽后的兜底救回表格结构。
VLM_PROMPT_TABLES_ONLY = """你是一个国标表格识别专家。这一页 PDF 含一个或多个表格。请只识别表格，按以下 JSON 输出（仅输出 JSON，不要其他文字，不要识别条款正文）：
{"tables": [{"table_id": "表号如 表2/表3；带（续）保留原表号", "title": "表格标题", "is_continuation": false, "header": ["叶级列名1", ...], "rows": [["值1", ...], ...], "notes": ["表注/脚注，每条一个字符串", ...]}]}
要求：
1. 多级表头只放最底层叶级列名（组名-叶名拼接，如"负荷能力/kg-平衡重式叉车-10 km/h-驱动轮"），组标题行不得混入 header 也不得作数据行
2. 逐列清点含最右列；rows 每行单元格数必须等于 header 长度；空单元格填 ""，"—" 原样保留
3. 表注行（注1：/注2：/a /b 开头）逐条放入该表的 notes 数组（每条一个字符串，保留完整文字），不要放入 rows 也不放入 header
4. 若本页有多个表格（如 表X（续）与 表Y），分别输出
5. 若本页内容整体旋转 90°/270°，先扶正再按扶正后阅读顺序输出"""


# ────────────────── 品牌手册提示词（已并入统一版）──────────────────────────
# 品牌手册（产品型录 / 选型手册 / 价格册）与国标条款文档结构迥异：多栏版面、
# 大量 SKU/型号-规格/价格/参数表、SKU 与型号索引页、产品图与卖点文案。原专属
# 提示词的全部规则（逐字全量/多栏阅读顺序/block_type/索引页 _index/页眉页脚
# 保留/禁臆造条款号/产品章节切块）已并入 UNIFIED_VLM_PROMPT 的 B 规则组与
# C 通用规则组，由第 0 步页面类型判定自动适用，两类文档混建（全品类库）时
# 逐页自适应。旧常量名保留为别名，兼容既有引用。
BRAND_MANUAL_VLM_PROMPT = UNIFIED_VLM_PROMPT



# ────────────────── VLM 单页重试调用 ────────────────────────────────────────

def _vlm_page_call_with_retry(
    llm,
    img_b64: str,
    page_num: int,
    max_retries: int = 3,
    prompt: str = "",
) -> dict | None:
    """
    调用 VLM 识别单页，返回解析后的 dict；
    prompt 为空 → 默认统一提示词 UNIFIED_VLM_PROMPT（标准/品牌手册逐页自适应）。
    对以下失败场景均重试（最多 max_retries 次）：
      - 网络异常 / 超时 / 429 限流
      - 空响应
      - JSON 解析失败
    """
    _prompt = prompt or UNIFIED_VLM_PROMPT
    # 单页最大输出 token：大表格/索引页在 4096 下易被截断 → JSON 解析失败 →
    # 整页丢失。截断/解析失败时倍增升档（封顶 16384）重试；temperature=0 下
    # 同参数重试只会复现同样的截断，升档才有效。
    _max_out = max(1024, int(getattr(_cfg, "VLM_MAX_OUTPUT_TOKENS", 8192) or 8192))
    _last_good: dict | None = None   # 截断但修复成功的结果（兜底，好过整页丢失）
    for attempt in range(1, max_retries + 1):
        # 0) 硬限流：滑动窗口守住 VLM RPM（config.VLM_RPM_LIMIT，已按并行槽均分），
        #    避免并发叠加超模型 RPM/TPM 触发 429 限流风暴。
        try:
            from infra.rate_limiter import get_vlm_limiter
            get_vlm_limiter().acquire()
        except Exception:
            pass  # 限流器不可用时不阻断构建
        # 1) 调用 VLM
        try:
            response = llm.chat_with_image(
                img_b64, _prompt,
                model=_cfg.VLM_MODEL,
                temperature=0.0,
                max_tokens=_max_out,
            )
        except Exception as e:
            err_str = str(e)
            _is_429 = ("429" in err_str or "限流" in err_str)
            # 4xx 客户端错误（400 Bad Request / 401 / 403 / 404）：同图同参数重试
            # 几乎必然复现，旧逻辑满额重试 3 次 + 5/10/15s 退避，每个永久失败页
            # 白耗 ~30s。现改为快速失败：400 仅允许 1 次快速重试（防网关偶发
            # 误报），401/403/404 直接跳过该页。
            if not _is_429 and any(t in err_str for t in ("400", "Bad Request")):
                if attempt >= 2:
                    logger.error(
                        f"  第 {page_num} 页 VLM 400 错误重试后仍失败：{e}，跳过该页")
                    return None
                wait = 2
            elif not _is_429 and any(t in err_str for t in ("401", "403", "404")):
                logger.error(
                    f"  第 {page_num} 页 VLM 客户端错误（不可重试）：{e}，跳过该页")
                return None
            else:
                # 429/限流：已有滑动窗口硬限流兜底，退避无需过长，缩短以加快恢复
                wait = 6 + 3 * attempt if _is_429 else 5 * attempt
            logger.warning(
                f"  第 {page_num} 页 VLM 调用异常：{e}"
                f"（重试 {attempt}/{max_retries}，等待 {wait}s）"
            )
            time.sleep(wait)
            continue

        # 2) 空响应
        if not response.strip():
            logger.warning(
                f"  第 {page_num} 页 VLM 返回空"
                f"（重试 {attempt}/{max_retries}）"
            )
            time.sleep(3 * attempt)
            continue

        # 3) JSON 解析（多层修复：括号配平 → 截断修复 → regex 抢救）
        page_data, _mode = _parse_vlm_json_ex(response)
        if page_data is None:
            _max_out = min(_max_out * 2, 16384)
            logger.warning(
                f"  第 {page_num} 页 JSON 解析失败"
                f"（重试 {attempt}/{max_retries}，最大输出升至 {_max_out}），"
                f"原始响应前200字：{response[:200]}"
            )
            time.sleep(3 * attempt)
            continue

        if _mode == "truncated":
            # 响应被截断：先保留修复结果兜底，还有重试机会则升档输出上限重试整页
            _last_good = page_data
            if attempt < max_retries:
                _max_out = min(_max_out * 2, 16384)
                logger.warning(
                    f"  第 {page_num} 页 VLM 响应被截断（已修复保留 "
                    f"{len(page_data.get('clauses', []))} 块），升档最大输出至 "
                    f"{_max_out} 重试（{attempt}/{max_retries}）"
                )
                time.sleep(1)
                continue
            logger.warning(
                f"  第 {page_num} 页响应仍被截断，采用修复结果"
                f"（{len(page_data.get('clauses', []))} 块）")
            # 截断修复的 tables 不可信（常在宽表中途断裂产生残缺表），强制
            # 用 tables-only 兜底重取 tables；仅当兜底失败时才保留残缺表。
            return _merge_tables_fallback(llm, img_b64, page_num, page_data, force=True)

        if _mode == "salvaged":
            logger.warning(
                f"  第 {page_num} 页 JSON 语法损坏，已按文本抽取抢救 "
                f"{len(page_data.get('clauses', []))} 块")
        return page_data

    # 重试耗尽兜底：标准提示词失败/截断时，用仅表格极简提示词再试一次补 tables。
    if _last_good is not None:
        merged = _merge_tables_fallback(llm, img_b64, page_num, _last_good, force=True)
        logger.warning(
            f"  第 {page_num} 页重试耗尽，采用截断修复结果"
            f"（{len(merged.get('clauses', []))} 块 / {len(merged.get('tables', []))} 表）")
        return merged
    fb = _tables_only_fallback(llm, img_b64, page_num)
    if fb is not None and fb.get("tables"):
        logger.warning(
            f"  第 {page_num} 页标准提示词重试耗尽，tables-only 兜底救回 "
            f"{len(fb['tables'])} 个表")
        return fb
    logger.error(f"  第 {page_num} 页重试 {max_retries} 次仍失败，跳过")
    return None


def _merge_tables_fallback(
    llm, img_b64: str, page_num: int, base: dict | None, force: bool = False
) -> dict:
    """截断修复结果 base 的 tables 用 tables-only 兜底补/替换（保留 base 正文）。

    force=False：仅当 base 无 tables 时才兜底补表（普通重试耗尽路径）。
    force=True ：base 来自截断修复，其 tables 常在宽表中途断裂而残缺不可信，
                 无条件用 tables-only 兜底重取并替换 tables；兜底失败才保留残缺表。
    """
    if base and base.get("tables") and not force:
        return base
    fb = _tables_only_fallback(llm, img_b64, page_num)
    if fb is None or not fb.get("tables"):
        return base or {"page_label": "", "clauses": [], "tables": [], "figures": []}
    merged = dict(base or {})
    merged.setdefault("page_label", "")
    merged.setdefault("clauses", [])
    merged.setdefault("figures", [])
    merged["tables"] = fb["tables"]
    logger.warning(
        f"  第 {page_num} 页截断修复表不可信，tables-only 兜底救回 "
        f"{len(fb['tables'])} 个表")
    return merged


def _tables_only_fallback(llm, img_b64: str, page_num: int) -> dict | None:
    """截断页兜底：仅表格极简提示词单次调用，返回解析 dict 或 None。"""
    try:
        from infra.rate_limiter import get_vlm_limiter
        get_vlm_limiter().acquire()
    except Exception:
        pass
    try:
        resp = llm.chat_with_image(
            img_b64, VLM_PROMPT_TABLES_ONLY,
            model=_cfg.VLM_MODEL, temperature=0.0, max_tokens=16384,
        )
    except Exception as e:
        logger.warning(f"  第 {page_num} 页 tables-only 兜底调用异常: {e}")
        return None
    if not resp.strip():
        return None
    data, _mode = _parse_vlm_json_ex(resp)
    return data


# ────────────── 长文档分段构建（物理切分临时子 PDF）──────────────────

class BuildTerminatedError(Exception):
    """构建被用户终止（分段边界检测到 terminate 信号时抛出，触发临时文件清理）。"""


def _safe_seg_name(standard_code: str) -> str:
    """把 standard_code 转为可作临时目录前缀的安全字符串。"""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", standard_code or "doc")[:60]


def _cleanup_stale_seg_dirs(standard_code: str, exclude: str = "") -> None:
    """清理系统 temp 下该 code 的历史分段临时目录（kill 残留兼底，幂等）。"""
    pattern = os.path.join(
        tempfile.gettempdir(), f"hrrag_seg_{_safe_seg_name(standard_code)}_*")
    for p in glob.glob(pattern):
        if exclude and os.path.abspath(p) == os.path.abspath(exclude):
            continue
        shutil.rmtree(p, ignore_errors=True)


def _parse_pdf_segment_to_page_results(
    seg_pdf_path,
    page_offset: int,
    *,
    llm,
    dpi: int,
    pages_to_process: int,
    max_workers: int,
    page_delay: float,
    max_retries: int,
    vlm_prompt: str,
    persist_images: bool,
    total_pages_for_log: int,
    segment_timeout: float = 0,
) -> tuple[dict[int, dict], dict[int, str]]:
    """解析单个（子）PDF 的前 pages_to_process 页，返回全局页号坐标的结果。

    滑动窗口渲染 + 并发 VLM 识别；段内 local_idx（0-based）加 page_offset 映射回
    原文档全局 page_idx；日志用全局页号（兼容前端进度正则 `✓ 第 X/Y 页识别完成`）。
    segment_timeout>0 时对该段单独限时：超时取消未开始任务、保留已完成页并返回
    （段级隔离，调用方跳过该段继续）；<=0 不限时。
    返回 (page_results{全局page_idx: data}, data_uris{全局page_num: uri})。
    """
    from concurrent.futures import (
        ThreadPoolExecutor, as_completed, TimeoutError as _FutTimeout)
    import threading as _threading
    import config as _cfg

    # 并发硬上限（容器安全阀）：尊重后台 vlm_max_workers 但不超 ceiling，
    # 防上千线程导致内存/线程栈失控；真实节流由 VLM RPM 限流器负责。
    _ceiling = max(1, int(getattr(_cfg, "VLM_MAX_WORKERS_CEILING", 512)))
    workers = max(1, min(int(max_workers), _ceiling))

    doc = fitz.open(str(seg_pdf_path))
    page_results: dict[int, dict] = {}
    data_uris: dict[int, str] = {}

    window_size = workers   # 页图片在途窗口上限 = 并发数
    in_flight = _threading.BoundedSemaphore(window_size)

    seg_start = time.monotonic()
    seg_timeout = float(segment_timeout or 0)   # <=0 表示该段不限时
    timed_out = False
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        future_map: dict = {}
        for local_idx in range(pages_to_process):
            # 段级限时：提交/渲染阶段也检查 deadline，避免渲染就耗尽段预算
            if seg_timeout > 0 and (time.monotonic() - seg_start) > seg_timeout:
                timed_out = True
                break
            # 窗口有位置才渲染下一页：驻留峰值 = 窗口上限
            in_flight.acquire()
            page = doc[local_idx]
            # 旋转页扶正：横排表格旋转 90° 绘制且无 /Rotate 标记的页面（如
            # GB/T 10823-2009 表1）按原朝向送 VLM 会大面积丢列/表头错乱；
            # 扶正后渲染，且与 page_image_service 溯源渲染朝向自洽
            apply_upright_rotation(page)
            pix = page.get_pixmap(dpi=dpi)
            img_b64 = base64.b64encode(pix.tobytes("jpeg")).decode()
            del pix  # 释放原始位图内存（JPEG 已编码）
            global_idx = page_offset + local_idx
            global_page_num = global_idx + 1
            if persist_images:
                data_uris[global_page_num] = _to_data_uri(img_b64)
            future = executor.submit(
                _vlm_page_call_with_retry,
                llm, img_b64, global_page_num, max_retries, vlm_prompt,
            )
            future.add_done_callback(lambda _f: in_flight.release())
            future_map[future] = (global_idx, img_b64)
            if page_delay > 0:
                time.sleep(page_delay)

        try:
            _ac_timeout = (
                max(0.0, seg_timeout - (time.monotonic() - seg_start))
                if seg_timeout > 0 else None)
            for future in as_completed(future_map, timeout=_ac_timeout):
                global_idx, _img_b64 = future_map.pop(future)  # 移除引用，base64 随任务完成释放
                page_data = future.result()
                if page_data is not None:
                    page_results[global_idx] = page_data
                    logger.info(f"  ✓ 第 {global_idx + 1}/{total_pages_for_log} 页识别完成")
                else:
                    logger.warning(f"  ✗ 第 {global_idx + 1}/{total_pages_for_log} 页识别失败")
        except _FutTimeout:
            timed_out = True
    finally:
        if timed_out:
            # 段超时：取消未开始任务，不阻塞等待在跑任务（后台自行结束、结果丢弃）
            executor.shutdown(wait=False, cancel_futures=True)
            logger.warning(
                f"  ⏱ [段超时] 页 {page_offset + 1}-{page_offset + pages_to_process} "
                f"超过 {seg_timeout:.0f}s，已完成 {len(page_results)}/{pages_to_process} 页，跳过该段")
        else:
            executor.shutdown(wait=True)
        doc.close()

    return page_results, data_uris


# ────────────────── 主入口 ───────────────────────────────────────────────

def parse_standard_pdf_vlm(
    pdf_path: Path,
    standard_code: str,
    title: str,
    category: str = "",
    *,
    dpi: int = 200,
    max_pages: int | None = None,
    max_workers: int | None = None,
    page_delay: float | None = None,
    max_retries: int | None = None,
    doc_kind: str = "standard",
    segment_pages: int | None = None,
    segment_timeout: float | None = None,
    cancel_check: Callable[[], str] | None = None,
) -> StructuredStandard:
    """
    用 VLM 解析扫描版 PDF，返回 StructuredStandard

    参数：
      dpi:         渲染分辨率（200 适合国标 A4 页面）
      max_pages:   最多识别页数（None = 全部）
      max_workers: 并发处理页数（默认从 config.VLM_MAX_WORKERS 读取）
      page_delay:  并发任务提交间隔（秒，默认从 config.VLM_PAGE_DELAY 读取）
      max_retries: 单页最大重试次数（默认从 config.VLM_MAX_RETRIES 读取）
      doc_kind:    文档类别——"standard"（国标条款切块）| "brand_manual"
                   （品牌手册：专属 VLM prompt + 产品/章节聚合切块）
      segment_pages: 长文档分段页数（None → 读 config.VLM_SEGMENT_PAGES）；
                   <=0 或 >=总页数 → 不分段（单段原逻辑）
      segment_timeout: 单段限时秒数（None → 读 config.VLM_SEGMENT_TIMEOUT）；
                   >0 时对每个拆分模块单独限时，超时跳过该段；<=0 不限时
      cancel_check: 可选回调，返回 "terminate" 时在分段边界中断构建
                   （抛 BuildTerminatedError），用于响应用户终止
    """
    import config as _cfg
    from api.llm_client import get_client

    if max_workers is None:
        max_workers = getattr(_cfg, "VLM_MAX_WORKERS", 3)
    if page_delay is None:
        page_delay = getattr(_cfg, "VLM_PAGE_DELAY", 3.0)
    if max_retries is None:
        max_retries = getattr(_cfg, "VLM_MAX_RETRIES", 3)
    if segment_pages is None:
        segment_pages = getattr(_cfg, "VLM_SEGMENT_PAGES", 0)
    segment_pages = int(segment_pages or 0)
    if segment_timeout is None:
        segment_timeout = getattr(_cfg, "VLM_SEGMENT_TIMEOUT", 600)
    segment_timeout = float(segment_timeout or 0)

    is_brand = (doc_kind or "standard").strip().lower() == "brand_manual"
    # 统一提示词：标准文件与品牌手册共用 UNIFIED_VLM_PROMPT（第 0 步页面类型
    # 判定 → A 标准规则组 / B 品牌规则组逐页自适应），全品类库混建两类文档时
    # 规则零丢失。is_brand 仅决定下游切块归一化路径（品牌聚合 vs 国标条款）。
    vlm_prompt = UNIFIED_VLM_PROMPT

    logger.info(f"VLM 解析 PDF: {pdf_path.name}（doc_kind={doc_kind}）")
    llm = get_client()

    doc = fitz.open(str(pdf_path))
    page_count = len(doc)
    pages_to_process = min(page_count, max_pages) if max_pages else page_count

    # persist_images 开启时收集 data URI 用于持久化到 KB（显式开关，代价可接受）
    persist_images = getattr(_cfg, "PAGE_IMAGE_PERSIST_ENABLED", False)
    page_image_data_uris: dict[int, str] = {}    # 全局 page_num → data URI
    page_results: dict[int, dict] = {}           # 全局 page_idx → VLM 页结果

    import time as _time
    vlm_start = _time.monotonic()

    # 分段构建：超长 PDF 物理切分为临时子 PDF 逐段解析（避免单文件撞构建超时/
    # 网关拥塞），段结果按全局页号汇总后走统一 normalize，下游切块/向量化零改动。
    # segment_pages<=0 或 pages_to_process<=segment_pages → 单段（原逻辑，无临时文件）。
    _seg_kwargs = dict(
        llm=llm, dpi=dpi, max_workers=max_workers, page_delay=page_delay,
        max_retries=max_retries, vlm_prompt=vlm_prompt, persist_images=persist_images,
        total_pages_for_log=pages_to_process, segment_timeout=segment_timeout,
    )
    if segment_pages <= 0 or pages_to_process <= segment_pages:
        logger.info(
            f"  总页数: {page_count}，将识别 {pages_to_process} 页（单段，"
            f"并发 {max_workers}，间隔 {page_delay}s，重试 {max_retries} 次）"
        )
        doc.close()  # 单段：解析函数自行 open pdf_path，主句柄不再需要
        seg_results, seg_uris = _parse_pdf_segment_to_page_results(
            pdf_path, 0, pages_to_process=pages_to_process, **_seg_kwargs)
        page_results.update(seg_results)
        page_image_data_uris.update(seg_uris)
    else:
        n_segments = (pages_to_process + segment_pages - 1) // segment_pages
        logger.info(
            f"  总页数: {page_count}，将识别 {pages_to_process} 页，分 {n_segments} 段构建"
            f"（每段 {segment_pages} 页，并发 {max_workers}，间隔 {page_delay}s，重试 {max_retries} 次）"
        )
        tmp_dir = tempfile.mkdtemp(prefix=f"hrrag_seg_{_safe_seg_name(standard_code)}_")
        _cleanup_stale_seg_dirs(standard_code, exclude=tmp_dir)  # kill 残留兼底清理
        try:
            for seg_i in range(n_segments):
                start = seg_i * segment_pages
                end = min(start + segment_pages, pages_to_process)
                # 段边界终止检查：收到 terminate 立即抛出，finally 清理临时文件后传播
                if cancel_check is not None:
                    try:
                        _action = cancel_check()
                    except Exception:
                        _action = "run"
                    if _action == "terminate":
                        raise BuildTerminatedError(
                            f"收到终止信号，停止于第 {seg_i + 1}/{n_segments} 段（页 {start + 1}-{end}）")
                seg_path = Path(tmp_dir) / f"seg_{seg_i:03d}.pdf"
                try:
                    # 物理切分：从原文档抽取 [start, end) 页存为临时子 PDF
                    seg_doc = fitz.open()
                    seg_doc.insert_pdf(doc, from_page=start, to_page=end - 1)
                    seg_doc.save(str(seg_path))
                    seg_doc.close()
                    logger.info(f"  [段 {seg_i + 1}/{n_segments}] 页 {start + 1}-{end} 已切分，开始解析")
                    seg_results, seg_uris = _parse_pdf_segment_to_page_results(
                        seg_path, start, pages_to_process=(end - start), **_seg_kwargs)
                    page_results.update(seg_results)
                    page_image_data_uris.update(seg_uris)
                    logger.info(
                        f"  ✓ [段 {seg_i + 1}/{n_segments}] 页 {start + 1}-{end} 解析完成"
                        f"（本段 {len(seg_results)}/{end - start} 页成功）")
                except BuildTerminatedError:
                    raise
                except Exception as seg_e:
                    # 段级隔离：单段异常不整体 failed，跳过该段继续（该段页缺失）
                    logger.warning(
                        f"  ✗ [段 {seg_i + 1}/{n_segments}] 页 {start + 1}-{end} 解析异常，跳过该段: {seg_e}")
                finally:
                    try:
                        if seg_path.exists():
                            seg_path.unlink()  # 段完成即删临时子 PDF
                    except Exception:
                        pass
        finally:
            doc.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)  # 兼底删除整个临时目录

    vlm_elapsed = _time.monotonic() - vlm_start
    success_pages = len(page_results)
    pps = success_pages / vlm_elapsed if vlm_elapsed > 0 else 0
    logger.info(
        f"  [VLM 解析完成] {success_pages}/{pages_to_process} 页成功, "
        f"耗时 {vlm_elapsed:.1f}s, 吞吐 {pps:.1f} 页/s"
    )

    # 3. 按页顺序合并条款与表格（确保跨页条款/表格顺序正确）
    all_page_clauses: list[tuple[int, dict]] = []  # (page_num, raw_clause)，保留 VLM 返回顺序
    all_tables: dict[str, StructuredTable] = {}
    table_page_nums: dict[str, set[int]] = {}
    all_figures: dict[str, FigureContent] = {}
    figure_page_nums: dict[str, set[int]] = {}
    # 页码标签映射：page_num → page_label（印刷页码）
    page_label_map: dict[int, str] = {}

    for page_idx in sorted(page_results.keys()):
        page_data = page_results[page_idx]
        page_num = page_idx + 1
        # 提取印刷页码标签
        page_label = str(page_data.get("page_label", "")).strip()
        if page_label:
            page_label_map[page_num] = page_label
        for c in page_data.get("clauses", []):
            all_page_clauses.append((page_num, c))
        _merge_page_tables(page_data, page_num, standard_code, all_tables, table_page_nums, page_label)
        _merge_page_figures(page_data, page_num, standard_code, all_figures, figure_page_nums, page_label)

    # 3.5 / 4. 切块归一化：品牌手册与国标走完全不同的规则
    if is_brand:
        # 品牌手册：不复用国标的目录页合并/条款号合并/参考文献逻辑；
        # 按产品条目/章节标题聚合，索引页（_index 前缀）整体保留为查找型 chunk。
        all_clauses, clause_page_nums = _normalize_brand_chunks(
            all_page_clauses, standard_code, page_label_map
        )
    else:
        # 3.5 目录页合并为单一 chunk
        all_page_clauses, toc_page_nums = _merge_toc_pages(all_page_clauses)

        # 4. 后处理：合并 a/b/c 子节到父条款；合并参考文献为一个整体块；兜底无编号段落
        all_clauses, clause_page_nums = _normalize_clauses(all_page_clauses, standard_code, page_label_map)
        if toc_page_nums:
            clause_page_nums["_toc"] = toc_page_nums


    # 4.5 为 clause/table 关联页面图片 data URI + 印刷页码标签
    for cid, clause in all_clauses.items():
        pages = sorted(clause_page_nums.get(cid, {clause.page_num}))
        clause.page_image_refs = [
            page_image_data_uris[p] for p in pages if p in page_image_data_uris
        ]
        # 设置印刷页码标签（取起始页的标签）
        if not clause.page_label:
            clause.page_label = page_label_map.get(clause.page_num, "")
    for tid, table in all_tables.items():
        pages = sorted(table_page_nums.get(tid, {table.page_num}))
        table.page_image_refs = [
            page_image_data_uris[p] for p in pages if p in page_image_data_uris
        ]
        # 设置印刷页码标签
        if not table.page_label:
            table.page_label = page_label_map.get(table.page_num, "")
    for fid, figure in all_figures.items():
        pages = sorted(figure_page_nums.get(fid, {figure.page_num}))
        # 图片切块保留首个可溯源页面图片引用
        refs = [page_image_data_uris[p] for p in pages if p in page_image_data_uris]
        if refs and not figure.image_ref:
            figure.image_ref = refs[0]
        if not figure.page_label:
            figure.page_label = page_label_map.get(figure.page_num, "")

    # 5. 关联条款 ↔ 表格 / 图片
    _link_clauses_tables(all_clauses, all_tables)
    _link_figures_clauses(all_clauses, all_figures)

    # 6. 构建目录树（从条款号推断）
    toc = _build_toc_from_clauses(all_clauses)

    logger.info(
        f"  VLM 解析完成: {len(all_clauses)} 条款 / {len(all_tables)} 表格 / {len(all_figures)} 图片"
    )

    return StructuredStandard(
        standard_code=standard_code,
        title=title,
        category=category,
        toc=toc,
        clauses=all_clauses,
        tables=all_tables,
        figures=all_figures,
        page_count=page_count,
        metadata={"file": pdf_path.name, "format": "pdf", "parser": "vlm", "doc_kind": doc_kind},
    )


def _merge_page_tables(
    page_data: dict,
    page_num: int,
    standard_code: str,
    all_tables: dict[str, StructuredTable],
    table_page_nums: dict[str, set[int]],
    page_label: str = "",
) -> None:
    """将单页 VLM 识别结果中的表格合并到全局表格字典，并记录表格出现的所有页号

    跨页对齐原则：续表页与首页在版式坐标上不一定完全对齐（列宽/缩进/起始
    位置可能不同），但**单元格顺序是确定的**——每行第 i 个单元格对应第 i 列。
    因此：
      - 续表（is_continuation 或已存在的同表号）一律按位置对齐合并
        （add_continuation_rows），不做列名映射，避免续表表头识别差异导致错位；
      - 首页建表时 rows 同样按位置 raw[i]→columns[i] 映射；若 VLM 仍把多级
        表头压平进 header（列数 > 行宽），合并收尾统一走
        repair_flattened_header 做 best-effort 重建。
    """
    page_tables = page_data.get("tables", [])
    for t in page_tables:
        tid = t.get("table_id", "").strip()
        if not tid:
            tid = f"表_p{page_num}"
        ttitle = t.get("title", "").strip() or tid
        header = t.get("header", []) or []
        rows   = t.get("rows", []) or []

        # 归一化表格编号：表 B.8（续）→ 表B.8
        norm_tid = _normalize_table_id(tid)
        clean_title = _clean_table_title(ttitle)
        table_page_nums.setdefault(norm_tid, set()).add(page_num)

        raw_rows = [r for r in rows if isinstance(r, (list, tuple)) and any(str(v).strip() for v in r)]

        if norm_tid in all_tables:
            # 跨页续表：按单元格顺序位置对齐追加（坐标不一定对齐，顺序确定）
            existing = all_tables[norm_tid]
            added = existing.add_continuation_rows(raw_rows)
            # 续表页可能携带本页表注，合并去重追加
            for _n in (t.get("notes") or []):
                _n = str(_n).strip()
                if _n and _n not in existing.notes:
                    existing.notes.append(_n)
            if "续" in existing.title and "续" not in clean_title:
                existing.title = clean_title
            logger.info(
                f"    表格 {norm_tid} 跨页合并（顺序位置对齐）：+{added}行，"
                f"共 {len(existing.rows)} 行"
            )
            continue

        if not raw_rows:
            continue

        if header:
            columns = [
                TableColumn(name=str(h).strip(), unit="", is_key=(i == 0))
                for i, h in enumerate(header)
            ]
            # 推断单位
            for col in columns:
                unit_m = re.search(r'[（(](mm|MPa|kPa|kg|°C|m|cm|s|min)[）)]', col.name, re.IGNORECASE)
                if unit_m:
                    col.unit = unit_m.group(1)
                    col.name = re.sub(r'[（(][^）)]*[）)]', '', col.name).strip()
        else:
            # 续表页无表头且首页未见过（极端场景）：按最大行宽生成占位列
            width = max((len(r) for r in raw_rows), default=0)
            columns = [
                TableColumn(name=f"列{i+1}", unit="", is_key=(i == 0))
                for i in range(width)
            ]

        # 重复列名防御：VLM 未遵守叶级列名约束、把组标题压平进 header 时
        # （如 7 列全名"公称壁厚 eₙ/mm"），下游 row[col.name] 行字典会同名覆盖、
        # 不可逆丢列。此处先保证列名唯一：优先用「前导表头残留行」（首格为空且
        # ≥2 非空、即被误输出进 rows 的 S16…/SDR…/PN… 行）限定列名，恢复多级
        # 表头语义并把这些行从数据区消费掉；无残留行可用时加 -#k 后缀兜底。
        # 空串列名（header 空单元格，如并排复合表头）先按位置占位改名，
        # 否则同名空串同样会在行字典 zip 时互相覆盖丢列。
        for _i, _c in enumerate(columns):
            if not _c.name:
                _c.name = f"列{_i + 1}"
        _names = [c.name for c in columns]
        _dup_bases = {n for n in _names if _names.count(n) > 1}
        if _dup_bases:
            _levels: list[list[str]] = []
            _cut = 0
            for _r in raw_rows:
                _vals = [str(v).strip() for v in _r]
                _ne = [v for v in _vals if v]
                if _vals and _vals[0] == "" and len(_ne) >= 2:
                    _levels.append(_vals)
                    _cut += 1
                else:
                    break
            if _cut:
                raw_rows = raw_rows[_cut:]
            _seen: dict[str, int] = {}
            for _i, _col in enumerate(columns):
                if _col.name not in _dup_bases:
                    continue
                _quals = [lv[_i] for lv in _levels if _i < len(lv) and lv[_i]]
                if _quals:
                    _col.name = f"{_col.name}-{'-'.join(_quals)}"
                else:
                    _seen[_col.name] = _seen.get(_col.name, 0) + 1
                    _col.name = f"{_col.name}-#{_seen[_col.name] + 1}"
            # 限定后仍重名（残留行值自身重复）的最终兜底去重
            _seen2: dict[str, int] = {}
            for _col in columns:
                _seen2[_col.name] = _seen2.get(_col.name, 0) + 1
                if _seen2[_col.name] > 1:
                    _col.name = f"{_col.name}-#{_seen2[_col.name]}"
            logger.warning(
                f"    VLM header 重复列名 {sorted(_dup_bases)}：消费前导表头残留行 {_cut} 行限定列名，"
                f"限定后列名前10: {[c.name for c in columns][:10]}"
            )

        # 首页建表：rows 按位置 raw[i]→columns[i] 映射（单元格顺序确定）
        structured_rows = []
        for raw_row in raw_rows:
            row = {}
            for i, col in enumerate(columns):
                val = str(raw_row[i]).strip() if i < len(raw_row) else ""
                row[col.name] = val
            if not all(v == "" for v in row.values()):
                structured_rows.append(row)

        if not structured_rows:
            continue

        table = StructuredTable(
            table_id=norm_tid,
            title=clean_title,
            page_num=page_num,
            page_label=page_label,
            columns=columns,
            rows=[],
            standard_code=standard_code,
        )
        # 首页同样走清洗：去掉混入数据区的多级表头残留行/脚注行
        table.merge_table_rows(structured_rows)
        # VLM 显式返回的表注（notes 字段）合并入表（与 _clean_rows 从数据行
        # 抽取的表注去重共存），避免表注文本随清洗丢失
        for _n in (t.get("notes") or []):
            _n = str(_n).strip()
            if _n and _n not in table.notes:
                table.notes.append(_n)
        # 压平多级表头兜底重建（VLM 未遵守叶级列名约束时）
        if table.repair_flattened_header():
            logger.info(
                f"    表格 {norm_tid} 检测到压平多级表头，已重建为 "
                f"{len(table.columns)} 列: {[c.name for c in table.columns][:12]}"
            )
        table.build_row_index()
        all_tables[norm_tid] = table
        logger.info(f"    表格 {norm_tid}: {len(columns)}列 x {len(table.rows)}行")


def _normalize_figure_id(fid: str) -> str:
    """归一化图号，用于跨页图合并：去空格，兼容中英文题注。

    "图 1" → "图1"；"Figure 2" → "Figure2"；"Fig.3" → "Fig.3"（保留原样）。
    """
    if not fid:
        return fid
    f = fid.strip()
    m = re.search(r'(图|圖)\s*([A-Z]?\d+(?:\.\d+)?)', f)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    m = re.search(r'(Figure|Fig\.?)\s*([A-Z]?\d+(?:\.\d+)?)', f, re.IGNORECASE)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return re.sub(r'\s+', '', f)


def _merge_page_figures(
    page_data: dict,
    page_num: int,
    standard_code: str,
    all_figures: dict[str, FigureContent],
    figure_page_nums: dict[str, set[int]],
    page_label: str = "",
) -> None:
    """将单页 VLM 识别结果中的图片合并到全局图片字典（跨页同图号合并描述）。"""
    page_figures = page_data.get("figures", []) or []
    for f in page_figures:
        if not isinstance(f, dict):
            continue
        fid = str(f.get("figure_id", "") or "").strip()
        caption = str(f.get("caption", "") or "").strip()
        description = str(f.get("description", "") or "").strip()
        # 无图号时用页号兜底，避免丢失
        if not fid:
            fid = f"图_p{page_num}"
        norm_fid = _normalize_figure_id(fid)
        if not caption:
            caption = norm_fid

        figure_page_nums.setdefault(norm_fid, set()).add(page_num)

        if norm_fid in all_figures:
            # 跨页/重复识别：补全缺失的题注与描述
            existing = all_figures[norm_fid]
            if description and description not in (existing.description or ""):
                existing.description = (
                    f"{existing.description}\n{description}".strip()
                    if existing.description else description
                )
            if caption and not existing.caption:
                existing.caption = caption
        else:
            all_figures[norm_fid] = FigureContent(
                figure_id=norm_fid,
                caption=caption,
                description=description,
                page_num=page_num,
                page_label=page_label,
                standard_code=standard_code,
            )
            logger.info(f"    图片 {norm_fid}: {caption[:40]}")


# 子节标记（a), (a), a., a、 等）
_SUB_CLAUSE_RE = re.compile(
    r'^(\([a-zA-Z]\)|[a-zA-Z][)）]|[a-zA-Z][.．、])'
)

# 参考文献章节标记
_REFERENCES_RE = re.compile(r'参考\s*文\s*献|references?', re.IGNORECASE)

# 目录页标题标记
_TOC_TITLE_RE = re.compile(r'目\s*次|目\s*录|contents?', re.IGNORECASE)
# 目录条目典型格式："前言 …… 3"、"1 范围 ……… 4"
_TOC_ENTRY_RE = re.compile(r'[…·.．]+\s*\d+\s*$')


def _is_toc_page(page_clauses: list[dict], page_num: int) -> bool:
    """
    判断当前页是否为目录页：
    - 通常出现在文档前 5 页
    - 文本中包含"目次/目录/Contents"标题
    - 至少包含 3 条"标题 …… 页码"格式的目录条目
    """
    if page_num > 5:
        return False

    full_text = "\n".join(
        (c.get("title", "").strip() + "\n" + c.get("text", "").strip()).strip()
        for c in page_clauses
    )
    if not full_text or not _TOC_TITLE_RE.search(full_text):
        return False

    toc_lines = [line for line in full_text.splitlines() if _TOC_ENTRY_RE.search(line)]
    return len(toc_lines) >= 3


def _merge_toc_pages(
    page_clauses: list[tuple[int, dict]],
) -> tuple[list[tuple[int, dict]], set[int]]:
    """
    将连续目录页的所有 clause 合并为单一 chunk（clause_id="_toc"），
    保证目录页作为一个整体写入知识库且不与其他正文混淆。

    返回：
        (合并后的 page_clauses, 被合并为目录的页号集合)
    """
    if not page_clauses:
        return page_clauses, set()

    # 按页号归集 clause
    page_map: dict[int, list[dict]] = {}
    for page_num, c in page_clauses:
        page_map.setdefault(page_num, []).append(c)

    result: list[tuple[int, dict]] = []
    toc_buffer: list[tuple[int, list[dict]]] = []
    toc_page_nums: set[int] = set()

    def _flush_toc_buffer() -> None:
        nonlocal toc_buffer
        if not toc_buffer:
            return
        first_page = toc_buffer[0][0]
        parts: list[str] = []
        for _, clauses in toc_buffer:
            for c in clauses:
                title = c.get("title", "").strip()
                text = c.get("text", "").strip()
                if title or text:
                    parts.append((title + "\n" + text).strip() if title else text)
        merged_text = "\n\n".join(parts)
        result.append((first_page, {
            "clause_id": "_toc",
            "title": "目次",
            "text": merged_text,
        }))
        toc_buffer = []

    for page_num in sorted(page_map.keys()):
        clauses = page_map[page_num]
        if _is_toc_page(clauses, page_num):
            toc_buffer.append((page_num, clauses))
            toc_page_nums.add(page_num)
        else:
            _flush_toc_buffer()
            for c in clauses:
                result.append((page_num, c))

    _flush_toc_buffer()
    return result, toc_page_nums


def _is_references_clause(cid: str, title: str, text: str, page_num: int) -> bool:
    """判断该 clause 是否为真正的"参考文献"章节标题（排除目录页误判）"""
    combined = (cid + " " + title + " " + text).strip()
    if not _REFERENCES_RE.search(combined):
        return False
    # 目录页过滤：前 5 页出现"参考文献"且文本含省略号线和页码，视为目录条目
    if page_num <= 5:
        # 目录典型格式：参考文献 ………… 22
        if re.search(r'[．.…·]+\s*\d+\s*$', text):
            return False
    return True


def _normalize_clauses(
    page_clauses: list[tuple[int, dict]],
    standard_code: str,
    page_label_map: dict[int, str] | None = None,
) -> tuple[dict[str, ClauseContent], dict[str, set[int]]]:
    """
    将 VLM 按页返回的 clauses 后处理为规范的条款字典：
    - 按 VLM 返回的页内顺序遍历，保证原始内容顺序
    - a/b/c 等子节标记合并到上一个父条款正文
    - "参考文献"标题及其后所有内容合并为单一 clause（id="references"）
    - 无 clause_id 的段落（前言/封面文字等）按 title 拆分为独立兜底块，
      确保文件内容不丢失且不过度合并
    - 统一提示词品牌风格块兼容（全品类库混建场景）：block_type=header_footer
      去重聚合为单一 "_header_footer" 信息块；_index 前缀索引块整体保留为
      查找型 chunk（跨页同名合并、不充当父条款），与品牌专属归一化同口径

    返回：
        (clause_dict, clause_page_nums) 其中 clause_page_nums 记录每个 clause 出现的页号集合
    """
    if page_label_map is None:
        page_label_map = {}
    result: dict[str, ClauseContent] = {}
    clause_page_nums: dict[str, set[int]] = {}
    current_parent: ClauseContent | None = None
    references_clause: ClauseContent | None = None
    fallback_clause: ClauseContent | None = None
    fallback_idx = 0
    # 记录上一个无编号 clause 的 title，用于判断是否需要新建兜底块
    last_fallback_title: str = ""
    # 品牌风格页眉页脚聚合状态（统一提示词 B4 输出，去重后汇总为单一信息块）
    header_lines: list[str] = []
    header_seen: set[str] = set()
    header_first_page: int = 0

    def _add_page(cid: str, page_num: int) -> None:
        clause_page_nums.setdefault(cid, set()).add(page_num)

    for page_num, c in page_clauses:
        cid = c.get("clause_id", "").strip()
        ctitle = c.get("title", "").strip()
        ctext = c.get("text", "").strip()
        full_text = (ctitle + "\n" + ctext).strip() if ctitle or ctext else ""
        block_type = str(c.get("block_type", "") or "").strip().lower()

        # 0. 品牌风格页眉页脚块（统一提示词 B4）：去重聚合为单一信息块，
        #    保留品牌/版权信息，避免逐页重复碎片化污染检索
        if block_type == "header_footer":
            for line in full_text.splitlines():
                line = line.strip()
                if line and line not in header_seen:
                    header_seen.add(line)
                    header_lines.append(line)
            if not header_first_page:
                header_first_page = page_num
            continue

        # 0.5 品牌风格索引块（_index 前缀，统一提示词 B3）：整体保留为
        #     「术语→页码」查找型 chunk，跨页同名合并、绝不拆散；
        #     不充当后续无编号段落的父条款（与 _toc 同口径）
        if cid.startswith("_index"):
            if cid in result:
                if full_text and full_text not in result[cid].text:
                    result[cid].text = (result[cid].text + "\n\n" + full_text).strip()
                if ctitle and not result[cid].title:
                    result[cid].title = ctitle
            else:
                result[cid] = ClauseContent(
                    clause_id=cid,
                    title=ctitle or "索引",
                    text=full_text,
                    page_num=page_num,
                    page_label=page_label_map.get(page_num, ""),
                    modality="INFO",
                    hierarchy_path=f"品牌手册 / 索引 / {ctitle or cid}",
                    standard_code=standard_code,
                )
            _add_page(cid, page_num)
            current_parent = None
            fallback_clause = None
            continue

        # 1. 参考文献模式：标题及其后所有内容合并为一个块
        if references_clause is not None or _is_references_clause(cid, ctitle, ctext, page_num):
            if references_clause is None:
                references_clause = ClauseContent(
                    clause_id="references",
                    title="参考文献",
                    text=full_text,
                    page_num=page_num,
                    page_label=page_label_map.get(page_num, ""),
                    modality="INFO",
                    hierarchy_path="参考文献",
                    standard_code=standard_code,
                )
                result["references"] = references_clause
                _add_page("references", page_num)
            else:
                references_clause.text += "\n\n" + full_text
                _add_page("references", page_num)
            continue

        # 2. 无 clause_id 段落：前言/封面等兜底内容
        #    按 title 拆分为独立块，避免不同章节合并成一个超长块
        if not cid:
            # 如果有 title 且与上一个兜底块 title 不同，则新建兜底块
            should_new_fallback = (
                fallback_clause is None
                or (ctitle and ctitle != last_fallback_title)
                or (not ctitle and last_fallback_title)
            )
            if should_new_fallback:
                fallback_idx += 1
                fb_title = ctitle if ctitle else "正文"
                fallback_clause = ClauseContent(
                    clause_id=f"_fallback_{fallback_idx}",
                    title=fb_title,
                    text=full_text,
                    page_num=page_num,
                    page_label=page_label_map.get(page_num, ""),
                    modality="INFO",
                    hierarchy_path=f"正文 / {fb_title}",
                    standard_code=standard_code,
                )
                result[fallback_clause.clause_id] = fallback_clause
                _add_page(fallback_clause.clause_id, page_num)
                last_fallback_title = fb_title
            else:
                fallback_clause.text += "\n\n" + full_text
                _add_page(fallback_clause.clause_id, page_num)
            continue

        # 3. 子节标记：合并到当前父条款
        if _SUB_CLAUSE_RE.match(cid):
            if current_parent is not None:
                current_parent.text += "\n\n" + full_text
                _add_page(current_parent.clause_id, page_num)
            else:
                # 无父条款时独立保留（避免丢失）
                result[cid] = ClauseContent(
                    clause_id=cid,
                    title=ctitle,
                    text=ctext,
                    page_num=page_num,
                    page_label=page_label_map.get(page_num, ""),
                    modality=_detect_modality(full_text),
                    hierarchy_path=f"子节 / {cid} {ctitle}",
                    standard_code=standard_code,
                )
                _add_page(cid, page_num)
            continue

        # 4. 正常条款：跨页追加或新建
        if cid in result:
            result[cid].text += "\n\n" + ctext
            if ctitle and not result[cid].title:
                result[cid].title = ctitle
            _add_page(cid, page_num)
        else:
            clause = ClauseContent(
                clause_id=cid,
                title=ctitle,
                text=ctext,
                page_num=page_num,
                page_label=page_label_map.get(page_num, ""),
                modality=_detect_modality(full_text),
                hierarchy_path=_build_hierarchy_path(cid, ctitle),
                standard_code=standard_code,
            )
            result[cid] = clause
            _add_page(cid, page_num)

        # 目录页作为独立整体，不充当后续无编号段落的父条款
        if cid == "_toc":
            current_parent = None
        else:
            current_parent = result[cid]
        # 切换父条款后，重置连续兜底块（无编号段落通常属于新父条款上下文）
        fallback_clause = None

    # 页眉页脚聚合块（若有）：置于结果末尾，作为库级信息块（与品牌专属归一化同口径）
    if header_lines:
        hf_key = "_header_footer"
        result[hf_key] = ClauseContent(
            clause_id=hf_key,
            title="页眉页脚信息",
            text="\n".join(header_lines),
            page_num=header_first_page or 1,
            page_label=page_label_map.get(header_first_page, "") if header_first_page else "",
            modality="INFO",
            hierarchy_path="品牌手册 / 页眉页脚",
            standard_code=standard_code,
        )
        _add_page(hf_key, header_first_page or 1)

    return result, clause_page_nums


def _normalize_brand_chunks(
    page_clauses: list[tuple[int, dict]],
    standard_code: str,
    page_label_map: dict[int, str] | None = None,
) -> tuple[dict[str, ClauseContent], dict[str, set[int]]]:
    """品牌手册专属切块归一化（不复用国标 _normalize_clauses）。

    规则：
    - 按产品条目 / 章节标题聚合：clause_id 非空且非内部前缀（产品/型号/系列标识）
      → 以 clause_id 为键跨页合并同一产品的全部文字。
    - 索引页（clause_id 以 "_index" 前缀）→ 整体保留为「术语→页码」查找型 chunk，
      跨页同名索引合并、绝不拆散。
    - 页眉页脚（block_type=header_footer）→ 去重后聚合为单一 "_header_footer" 块，
      既保留品牌名/版权等信息，又不污染产品检索。
    - clause_id 为空的正文/标题块 → 按 title 聚合（同 title 合并），生成 "_sec_{n}"
      稳定键；title 也缺失时按出现顺序独立成块（"_blk_{n}"），确保内容零丢失。

    品牌手册无规范级语义，modality 统一置 INFO；hierarchy_path 标注「品牌手册 / 标题」。
    """
    if page_label_map is None:
        page_label_map = {}
    result: dict[str, ClauseContent] = {}
    clause_page_nums: dict[str, set[int]] = {}
    # title → 已分配的 chunk 键（正文块按标题聚合，避免同名产品被拆散）
    title_to_key: dict[str, str] = {}
    sec_idx = 0
    blk_idx = 0
    header_lines: list[str] = []
    header_seen: set[str] = set()
    header_first_page: int = 0

    def _add_page(cid: str, page_num: int) -> None:
        clause_page_nums.setdefault(cid, set()).add(page_num)

    def _append_text(existing: ClauseContent, add: str) -> None:
        add = (add or "").strip()
        if not add:
            return
        if add not in existing.text:
            existing.text = (existing.text + "\n\n" + add).strip() if existing.text else add

    for page_num, c in page_clauses:
        cid = str(c.get("clause_id", "") or "").strip()
        ctitle = str(c.get("title", "") or "").strip()
        ctext = str(c.get("text", "") or "").strip()
        block_type = str(c.get("block_type", "") or "").strip().lower()
        full_text = (ctitle + "\n" + ctext).strip() if ctitle or ctext else ""
        if not full_text and block_type != "header_footer":
            continue

        # 1. 页眉页脚：去重聚合为单一信息块（保留品牌/版权，不污染产品检索）
        if block_type == "header_footer":
            for line in full_text.splitlines():
                line = line.strip()
                if line and line not in header_seen:
                    header_seen.add(line)
                    header_lines.append(line)
            if not header_first_page:
                header_first_page = page_num
            continue

        # 2. 索引页（_index 前缀）：整体保留为查找型 chunk，跨页同名合并
        if cid.startswith("_index"):
            key = cid
            if key in result:
                _append_text(result[key], full_text)
            else:
                result[key] = ClauseContent(
                    clause_id=key,
                    title=ctitle or "索引",
                    text=full_text,
                    page_num=page_num,
                    page_label=page_label_map.get(page_num, ""),
                    modality="INFO",
                    hierarchy_path=f"品牌手册 / 索引 / {ctitle or key}",
                    standard_code=standard_code,
                )
            _add_page(key, page_num)
            continue

        # 3. 产品/型号/系列标识（clause_id 非空、非内部前缀）：按 id 跨页合并
        if cid and not cid.startswith("_"):
            if cid in result:
                _append_text(result[cid], full_text)
                if ctitle and not result[cid].title:
                    result[cid].title = ctitle
            else:
                result[cid] = ClauseContent(
                    clause_id=cid,
                    title=ctitle,
                    text=full_text,
                    page_num=page_num,
                    page_label=page_label_map.get(page_num, ""),
                    modality="INFO",
                    hierarchy_path=f"品牌手册 / {ctitle or cid}",
                    standard_code=standard_code,
                )
            _add_page(cid, page_num)
            continue

        # 4. 无 clause_id：按 title 聚合为章节块；title 缺失则按顺序独立成块
        if ctitle:
            key = title_to_key.get(ctitle)
            if key is None:
                sec_idx += 1
                key = f"_sec_{sec_idx}"
                title_to_key[ctitle] = key
                result[key] = ClauseContent(
                    clause_id=key,
                    title=ctitle,
                    text=full_text,
                    page_num=page_num,
                    page_label=page_label_map.get(page_num, ""),
                    modality="INFO",
                    hierarchy_path=f"品牌手册 / {ctitle}",
                    standard_code=standard_code,
                )
            else:
                _append_text(result[key], full_text)
            _add_page(key, page_num)
        else:
            blk_idx += 1
            key = f"_blk_{blk_idx}"
            result[key] = ClauseContent(
                clause_id=key,
                title="正文",
                text=full_text,
                page_num=page_num,
                page_label=page_label_map.get(page_num, ""),
                modality="INFO",
                hierarchy_path="品牌手册 / 正文",
                standard_code=standard_code,
            )
            _add_page(key, page_num)

    # 页眉页脚聚合块（若有）：置于结果末尾，作为库级信息块
    if header_lines:
        hf_key = "_header_footer"
        result[hf_key] = ClauseContent(
            clause_id=hf_key,
            title="页眉页脚信息",
            text="\n".join(header_lines),
            page_num=header_first_page or 1,
            page_label=page_label_map.get(header_first_page, "") if header_first_page else "",
            modality="INFO",
            hierarchy_path="品牌手册 / 页眉页脚",
            standard_code=standard_code,
        )
        _add_page(hf_key, header_first_page or 1)

    # 6. 产品手册专属「去碎片化」合并：VLM 常把连续正文/小节切成大量无产品标识的
    #    小块（_sec_*/_blk_*），单份手册动辄数千块，既稀释向量语义又拖慢检索与展示。
    #    此处按插入顺序（≈页序）把连续的生成键小块聚合到目标粒度（≈TARGET 字符）；
    #    真实产品/型号块（clause_id 非空且非下划线前缀）、索引块（_index*）与页眉
    #    页脚块（_header_footer）保持独立、绝不并入，确保查找型语义不受损。
    TARGET_CHUNK_CHARS = 1000
    merged_result: dict[str, ClauseContent] = {}
    merged_pages: dict[str, set[int]] = {}
    buf_keys: list[str] = []
    buf_len = 0

    def _is_generated_key(k: str) -> bool:
        return k.startswith("_sec_") or k.startswith("_blk_")

    def _flush_buf() -> None:
        nonlocal buf_keys, buf_len
        if not buf_keys:
            return
        if len(buf_keys) == 1:
            k0 = buf_keys[0]
            merged_result[k0] = result[k0]
            merged_pages[k0] = clause_page_nums.get(k0, set())
        else:
            first = result[buf_keys[0]]
            combined_text = "\n\n".join(result[k].text for k in buf_keys)
            # 合并块标题：取各块标题去重拼接（截断防膨胀）
            titles = list(dict.fromkeys(result[k].title for k in buf_keys if result[k].title))
            combined_title = (" / ".join(titles))[:80] or first.title or "正文"
            pages: set[int] = set()
            for k in buf_keys:
                pages |= clause_page_nums.get(k, set())
            grp_key = f"_grp_{buf_keys[0]}"
            merged_result[grp_key] = ClauseContent(
                clause_id=grp_key,
                title=combined_title,
                text=combined_text,
                page_num=first.page_num,
                page_label=first.page_label,
                modality="INFO",
                hierarchy_path=f"品牌手册 / {combined_title}",
                standard_code=standard_code,
            )
            merged_pages[grp_key] = pages
        buf_keys = []
        buf_len = 0

    for k in result:  # dict 保序（插入顺序 = 页序）
        if _is_generated_key(k):
            klen = len(result[k].text or "")
            # 单块已达/超目标粒度：独立成块，不并入缓冲
            if klen >= TARGET_CHUNK_CHARS:
                _flush_buf()
                merged_result[k] = result[k]
                merged_pages[k] = clause_page_nums.get(k, set())
            else:
                buf_keys.append(k)
                buf_len += klen
                if buf_len >= TARGET_CHUNK_CHARS:
                    _flush_buf()
        else:
            # 产品/型号块、索引块、页眉页脚块：先冲刷缓冲再原样保留
            _flush_buf()
            merged_result[k] = result[k]
            merged_pages[k] = clause_page_nums.get(k, set())
    _flush_buf()

    logger.info(
        f"  [品牌手册切块] 合并前 {len(result)} 块 → 合并后 {len(merged_result)} 块"
        f"（目标粒度 ≈{TARGET_CHUNK_CHARS} 字符，产品/索引块保持独立）"
    )
    return merged_result, merged_pages


# ────────────────── 辅助函数 ─────────────────────────────────────────────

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

XREF_RE = re.compile(r'GB/T\s*\d+(?:\.\d+)*(?:-\d{4})?')


def _normalize_table_id(tid: str) -> str:
    """
    归一化表格编号，用于跨页表格合并：
      - 去掉"表"与编号之间的空格：表 1 → 表1，表 B.8 → 表B.8
      - 去掉"（续）"、"(续)"等后缀：表B.8（续）→ 表B.8
      - 支持附录表：表B.1、表B.8
    """
    if not tid:
        return tid
    # 匹配 "表 X.Y" / "表X.Y" / "表 B.8（续）"
    m = re.search(r'表\s*([A-Z]?\d+(?:\.\d+)?)', tid)
    if m:
        return f"表{m.group(1)}"
    return tid


def _clean_table_title(title: str) -> str:
    """去掉标题中的"（续）"后缀，保留主标题"""
    if not title:
        return title
    return re.sub(r'[（(][^）)]*续[^）)]*[）)]', '', title).strip()


def _detect_modality(text: str) -> str:
    for keyword, modality in MODALITY_MAP.items():
        if keyword in text:
            return modality
    return "SHALL"


def _build_hierarchy_path(clause_id: str, title: str) -> str:
    if clause_id == "_toc":
        return "目录 / 目次"
    if clause_id.startswith("_fallback_"):
        return f"正文 / {title}"
    parts = clause_id.split(".")
    if len(parts) == 1:
        return f"第{parts[0]}章 / {clause_id} {title}"
    else:
        parent = ".".join(parts[:-1])
        return f"第{parts[0]}章 / {parent} / {clause_id} {title}"


def _build_toc_from_clauses(clauses: dict[str, ClauseContent]) -> list[TOCEntry]:
    toc: list[TOCEntry] = []
    for cid, clause in sorted(clauses.items(), key=lambda x: _clause_sort_key_for_toc(x[0])):
        # 跳过特殊内部块：目录页、兜底块、参考文献
        if cid == "_toc" or cid.startswith("_fallback_") or cid == "references":
            continue
        level = cid.count(".")
        toc.append(TOCEntry(
            level=level,
            number=cid,
            title=clause.title,
            page_num=clause.page_num,
        ))
    return toc


def _clause_sort_key_for_toc(cid: str) -> tuple:
    """为 _build_toc_from_clauses 提供与 simple_rag 一致的排序键。

    【类型安全】与 _clause_sort_key 同步：所有分支返回全 int 元组，数字段逐项
    try/except 提取，避免 Unicode 上标数字使 int() 抛 ValueError 而落入返回字符串的
    旧分支（会触发 '<' not supported between str and int 的构建失败）。
    """
    def _digits(parts) -> list:
        out = []
        for p in parts:
            if p.isdigit():
                try:
                    out.append(int(p))
                except ValueError:
                    pass
        return out

    if cid == "references":
        return (2, 0)
    if cid == "_toc":
        return (-1, 0)
    if cid.startswith("_fallback_"):
        idx = _digits(cid.split("_")[-1:])
        return (1, idx[0] if idx else 0)
    if cid.startswith("附录"):
        suffix = cid[2:].strip()
        parts = []
        if suffix:
            if suffix[0].isalpha():
                parts.append(ord(suffix[0].upper()))
                rest = suffix[1:].lstrip(".").strip()
            else:
                rest = suffix
            parts.extend(_digits(rest.split(".")))
        return (1, 9000) + tuple(parts)
    return (0,) + tuple(_digits(cid.split(".")))


def _normalize_page_data(obj) -> dict | None:
    """统一页结构：顶层 list 包装为 clauses；补齐缺失键；过滤非 dict 元素。"""
    if isinstance(obj, list):
        obj = {"clauses": obj}
    if not isinstance(obj, dict):
        return None
    out: dict = {"page_label": str(obj.get("page_label", "") or "")}
    for k in ("clauses", "tables", "figures"):
        v = obj.get(k)
        out[k] = [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []
    for k, v in obj.items():
        if k not in out:
            out[k] = v
    return out


def _trim_dangling_tail(s: str) -> str:
    """去掉截断 JSON 的尾部半个元素（悬空 '"key":' / 尾逗号），便于补闭合括号后解析。"""
    s = s.rstrip()
    if s.endswith(":"):
        s = s[:-1].rstrip()
        if s.endswith('"'):          # 悬空 key（如 '"title"' 后无值）
            j = s.rfind('"', 0, len(s) - 1)
            if j > 0:
                s = s[:j]
    s = s.rstrip()
    if s.endswith(","):
        s = s[:-1].rstrip()
    return s


def _scan_json_candidates(text: str, start: int) -> list[tuple[str, str]]:
    """从 text[start]（应为 '{'）起状态机扫描，返回 [(候选JSON, mode)]。

    - 修复字符串内的裸换行/制表符（VLM 常输出未转义控制字符，是
      json.loads 失败的主要原因之一）；
    - 顶层对象完整闭合 → mode="ok"（忽略其后尾部杂质）；
    - 响应被截断 → 闭合未完成的字符串、去除悬空半元素、按栈逆序补
      闭合括号，mode="truncated"（保留已输出的完整块，不丢数据）。
    """
    buf: list[str] = []
    stack: list[str] = []
    in_string = False
    escape = False
    end_pos = -1
    for ch in text[start:]:
        if in_string:
            if escape:
                buf.append(ch); escape = False
            elif ch == "\\":
                buf.append(ch); escape = True
            elif ch == '"':
                buf.append(ch); in_string = False
            elif ch == "\n":
                buf.append("\\n")
            elif ch == "\r":
                pass
            elif ch == "\t":
                buf.append("\\t")
            else:
                buf.append(ch)
        else:
            if ch == '"':
                buf.append(ch); in_string = True
            elif ch in "{[":
                buf.append(ch); stack.append(ch)
            elif ch in "}]":
                if stack:
                    stack.pop()
                    buf.append(ch)
                    if not stack and end_pos < 0:
                        # 注意：buf 元素可能是多字符串（如 "\\n" 替换），
                        # end_pos 必须按字符数而非元素个数计算
                        end_pos = sum(map(len, buf))
                # 栈空时多余闭合符视为尾部杂质，忽略
            else:
                buf.append(ch)
    full = "".join(buf)
    results: list[tuple[str, str]] = []
    if end_pos > 0:
        results.append((full[:end_pos], "ok"))
    if stack or in_string or escape:          # 截断 → 修复候选
        s = full
        if escape and s.endswith("\\"):
            s = s[:-1]
        if in_string:
            s += '"'
        closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
        results.append((s + closers, "truncated"))
        t = _trim_dangling_tail(s)
        if t != s:
            results.append((t + closers, "truncated"))
        # 悬空 key：截断于 '"key"' 之后、冒号之前 → 去掉该引号 token 再试
        if s.endswith('"'):
            j = s.rfind('"', 0, len(s) - 1)
            if j > 0:
                t2 = _trim_dangling_tail(s[:j])
                if t2 and t2 != s:
                    results.append((t2 + closers, "truncated"))
    return results


def _salvage_clauses(text: str) -> dict | None:
    """最后兜底：regex 抽取损坏 JSON 中的 text/title 值，构造最小合法页结构，
    确保不因 JSON 语法损坏而整页丢失。"""
    def _unesc(s: str) -> str:
        try:
            return json.loads('"' + s + '"')
        except Exception:
            return s.replace("\\n", "\n").replace('\\"', '"')

    texts = re.findall(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    titles = re.findall(r'"title"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    clauses = []
    for i, raw in enumerate(texts):
        t = _unesc(raw).strip()
        if not t:
            continue
        clauses.append({
            "clause_id": "",
            "title": _unesc(titles[i]).strip() if i < len(titles) else "",
            "text": t,
            "block_type": "body",
        })
    if not clauses:
        return None
    pl = re.search(r'"page_label"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    return {
        "page_label": _unesc(pl.group(1)) if pl else "",
        "clauses": clauses, "tables": [], "figures": [],
    }


def _parse_vlm_json_ex(response: str) -> tuple[dict | None, str]:
    """多层容错解析 VLM 响应，返回 (page_data, mode)。

    mode："ok"=完整解析；"truncated"=响应被截断但已修复（尾部块可能缺失，
    调用方应升档 max_tokens 重试）；"salvaged"=JSON 严重损坏经 regex 抢救；
    ""=无法抢救。
    """
    text = response.strip()
    if "```" in text:                          # markdown 围栏（可能未闭合）
        text = re.sub(r'^\s*```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```\s*$', '', text)
        text = text.replace('```', '')
    # 1) 直接解析
    try:
        norm = _normalize_page_data(json.loads(text))
        if norm is not None:
            return norm, "ok"
    except json.JSONDecodeError:
        pass
    # 2) 定位首个 '{' → 状态机提取/截断修复
    start = text.find("{")
    if start >= 0:
        for cand, mode in _scan_json_candidates(text, start):
            try:
                obj = json.loads(cand)
            except json.JSONDecodeError:
                continue
            norm = _normalize_page_data(obj)
            if norm is not None:
                return norm, mode
    # 3) 兜底：regex 文本抢救
    salv = _salvage_clauses(text)
    if salv is not None:
        return salv, "salvaged"
    return None, ""


def _parse_vlm_json(response: str) -> dict | None:
    """从 VLM 响应中提取 JSON（兼容 markdown 围栏/裸控制字符/截断修复）"""
    data, _ = _parse_vlm_json_ex(response)
    return data


def _link_clauses_tables(
    clauses: dict[str, ClauseContent],
    tables:  dict[str, StructuredTable],
) -> None:
    """双向关联：条款. related_tables / 表格. clause_id"""
    for tid, table in tables.items():
        for cid, clause in clauses.items():
            if tid in clause.text or tid in clause.title:
                if tid not in clause.related_tables:
                    clause.related_tables.append(tid)
                if not table.clause_id:
                    table.clause_id = cid

    # 抽取交叉引用
    for clause in clauses.values():
        clause.cross_refs = list(set(XREF_RE.findall(clause.text)))


def _link_figures_clauses(
    clauses: dict[str, ClauseContent],
    figures: dict[str, FigureContent],
) -> None:
    """就近关联图片到条款：figure.clause_id ← 提及该图号的条款，否则同页/最近的前置条款。

    跳过内部块（_toc / _fallback_ / references）。
    """
    if not figures:
        return

    def _is_real_clause(cid: str) -> bool:
        return not cid.startswith("_") and cid != "references"

    # 1) 文本提及优先：条款正文/标题中出现图号
    for fid, fig in figures.items():
        if fig.clause_id:
            continue
        variants = {fid}
        if fig.caption:
            variants.add(fig.caption.split()[0])
        variants = {v for v in variants if v}
        for cid, clause in clauses.items():
            if not _is_real_clause(cid):
                continue
            hay = f"{clause.title}\n{clause.text}"
            if any(v in hay for v in variants):
                fig.clause_id = cid
                break

    # 2) 兜底：同页或最近的前置条款（按起始页码排序）
    ordered = sorted(
        ((cid, c) for cid, c in clauses.items() if _is_real_clause(cid)),
        key=lambda x: x[1].page_num,
    )
    for fid, fig in figures.items():
        if fig.clause_id:
            continue
        best = ""
        for cid, clause in ordered:
            if clause.page_num <= fig.page_num:
                best = cid
            else:
                break
        if not best and ordered:
            best = ordered[0][0]
        fig.clause_id = best

