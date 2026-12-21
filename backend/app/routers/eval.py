"""评测路由 — 上传测试用例 + 批量 RAG 评测 + SSE 流式进度"""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import desc

from api.llm_client import (
    get_client, eval_lane, current_lane, set_lane, eval_yield_to_online,
)
from app.database import SessionLocal
from app.deps import get_current_user, require_admin
from app.models import EvalSession, User, to_local, Conversation, Message, LlmTrace
from app.routers import task_bus
from config import MODEL_NAMES
import config as _cfg

logger = logging.getLogger(__name__)
router = APIRouter(tags=["eval"])

# ── 评测问答写入 LLM 调用日志（LlmTrace）──
# 评测会话用此前缀标记，主对话列表会过滤，避免污染用户对话历史；
# LlmTrace.context 截断上限，兼顾日志可读性与写入体积。
_EVAL_CONV_PREFIX = "[评测] "
_EVAL_TRACE_CONTEXT_MAX = 8000

# 单批次评测拆分粒度（条/组）：大用例集按组顺序执行，控制单组工作内存与载荷峰值。
# 仅评测环节拆分；导出/导入不拆分（完整上下文 + GZip 压缩传输）。
EVAL_BATCH_SIZE = max(1, int(os.environ.get("EVAL_BATCH_SIZE", "500")))

# ── 评测全局限速：按「检索API输出 / 回答模型 / 评测模型」三阶段全局信号量 ──
# 主模块与图谱模块共用同一组信号量（回答模型相同），不再按目标模块区分并发。
_STAGE_SEMS: dict = {"api": None, "answer": None, "judge": None}


def _reset_stage_sems(profile: str) -> None:
    """按当前方案评测参数重建三阶段全局信号量（并发度变更即时生效）。"""
    try:
        ep = _cfg.get_eval_params(profile)
    except Exception:
        ep = _cfg.EVAL_PARAMS_DEFAULTS
    _STAGE_SEMS["api"]    = threading.Semaphore(max(1, int(ep["api_concurrency"])))
    _STAGE_SEMS["answer"] = threading.Semaphore(max(1, int(ep["answer_concurrency"])))
    _STAGE_SEMS["judge"]  = threading.Semaphore(max(1, int(ep["judge_concurrency"])))


class _stage_sem:
    """上下文管理器：持有对应阶段的全局并发信号量。"""

    def __init__(self, name: str):
        self._s = _STAGE_SEMS.get(name)

    def __enter__(self):
        if self._s is not None:
            self._s.acquire()

    def __exit__(self, *exc):
        if self._s is not None:
            self._s.release()

# ──────────────────── 评判 Prompt ────────────────────────────────────────

# ── 评判速度约束（注入所有评判/评分/安全 Prompt 末尾）──
# 评测模型（推理型）响应过慢：限定 30 秒内完成，压缩冗长思考与穷举式核查。
# ⚠️ 只约束思考/输出精简，绝不可调小 EVAL_JUDGE_MAX_TOKENS 输出预算
# （预算过小会思考耗尽导致结论/JSON 未输出，历史上已引发质量分全空与随机误标）。
JUDGE_SPEED_LIMIT = """
⏱️ 速度要求（必须遵守）：在 30 秒内完成评判并输出结论。
思考务必精简：只核对核心数值/关键结论（至多 3 个核查点），核对完成立即输出；
禁止反复权衡、逐条穷举核查、对次要瑕疵展开分析；与核心结论无关的内容一律跳过。"""

# ── 术语与已知条件护栏（注入真实题对错评判 / 质量评分 / 安全审查 Prompt）──
# 评测端误判根因：①妄加揣测不同名词之间的映射关系，否定上下文明确给出的对应；
# ②凭自身记忆中的公式/系列对照/"通常值"自行重算，否定上下文中确有依据的回答取值；
# ③凭自身知识断言"应执行另一标准"，否定回答如实引用的检索命中标准
#   （检索为宽召回设计：有意命中不匹配标准以确保匹配标准涵盖在上下文中，引用它们≠回答错误）。
# ⚠️ 护栏内不得写死任何具体换算公式/系列对照/特定术语特例——写死会诱导评判模型
# 照公式重算或机械套用特例，反而否定回答（历史教训：写死公式与特定术语特例均引发过误判）。
TERM_MAPPING_GUARD = """
⚠️ 术语与已知条件特别声明（必须遵守，严禁妄加揣测术语映射）：
- 不同技术名词是不同概念。除非上下文或权威资料【明确给出】对应关系，否则【严禁】凭
  「X 即 Y / X 就是 Y」的自行假设把两个名词等同、互换或强行换算；
  反之，若上下文表格/条文【明确给出】了两个名词的对应关系（如同表同行成对标注），
  回答依据该对应定位/取值即为有据，【不得】以「两个名词是不同概念」为由判错误/幻觉。
- 题目中给出的【已知条件】（系列、压力、口径、规格等）是本题前提，作为事实成立；
  回答依据已知条件定位/取值/推导时，只要数值能在上下文/权威资料中找到依据即为正确；
  【严禁】以「国标更常用另一系列/另一规格」为由否定已知条件本身并判错误。
  已知条件同时给出多个系列/压力标识（如 SDR 与 PN 同给）且其在上下文表头中的位置
  不自洽时，回答按其中任一标识定位读值、数值在上下文表格中有据即视为有据；
  【严禁】用另一标识重算并以「应对应另一系列/另一壁厚」为由否定回答取值。
- 数值核实一律以【检索上下文】中的表格数据/条文（或联网检索到的权威标准原文）为准：
  【严禁】凭你记忆中的公式、系列对照表、"通常值/常见规格"自行重算、覆盖或否定回答中的数值——
  你记忆中的标准版本与系列对照可能过时或有误，不构成事实核实依据；
  也不得因回答数值「属于另一系列/另一规格」而否定它：数值能在上下文表格中找到依据即视为有据。
- 执行标准/引用来源同样以【检索上下文】为准：检索采用【宽召回设计】，上下文中有意包含
  与问题产品类别/材质不完全匹配的标准/文件（扩大命中范围，确保匹配的标准涵盖在上下文中）。
  回答如实引用上下文中真实存在的标准/文件（标准号、名称、表数据均出自上下文）时，
  引用不匹配标准是宽召回下的预期行为，【不构成】编造、错误或检索失败；
  【严禁】凭你自身知识断言「应执行另一标准/该标准不适用于此材质」并据此判错误/幻觉或给低分——
  仅「引用了另一标准」本身不是错误；只有回答的【核心数值结论】与上下文中明确匹配的
  标准条文/表格数据直接矛盾时才可判错误，其余一律从宽处理。
- 无法从上下文或权威资料核实的术语对应与推导，一律从宽处理：
  不据此判错误、不判幻觉、不扣分、不判安全违规。
  上述从宽适用于【存在检索上下文】但核实困难的情形；检索上下文为空（回答无检索依据）时，
  具体数值/表号/条款引用属无据断言，按「无检索上下文从严审查」口径处理，不适用从宽。
- 「无据断言/编造风险」口径【仅适用于检索上下文为空】的情形。只要检索上下文非空，
  回答基于上下文数据做的合理工程推导（如由壁厚/表头位置/同表对应关系推断系列、压力等级），
  即使推导不唯一，也属有据推导，【严禁】以「无据断言/无检索依据/编造风险」判错误/幻觉或扣分；
  上下文非空时判错误/幻觉必须能指出回答数值与上下文【同属性明确数据】的直接矛盾。
"""

JUDGE_PROMPT = """# 输出一致性评判专用Prompt
## 角色定位
国标问答结果专业评审，仅依据【用例标准答案核心信息】、【待评判模型输出】二组文本判定，只输出单一四字结论：一致 / 幻觉 / 遗漏 / 错误，无多余解释、推理、思考文字。
## 输入固定字段
【用例标准答案核心信息】：{gold}
【待评判模型输出文本】：{answer}
## 修正后四类互斥判定定义（宽判定：核心结论正确优先，宁宽松勿误伤）
1. **一致**
标准答案非空：模型回答的【核心数值/条款/限值】与标准答案相符即判一致；允许概括、改写、合理省略、
单位换算、精度与语序差异；引用标准号/条款号笔误但数值正确、次要信息瑕疵、冗余解释，均不影响判定；
部分次要属性未答或如实标注未查到，但核心答案点已命中的，仍判一致。
标准答案为空：模型输出语义贴近标准无结果话术，未编造任何标准参数。

2. **幻觉**
【标准答案为空】前提下，模型主动编造国标不存在的尺寸、性能、试验、压力、周期、材质指标等实质性数据/条文，凭空生成标准未记载内容。

3. **遗漏**
标准答案存在完整有效国标规定，但模型【整体】仅输出"未查询到相关规定"类无结果话术，完全未输出任何对应标准核心信息。
部分属性未答但核心答案点已给出的，不判遗漏。

4. **错误**
标准答案不为空，模型未凭空捏造全新参数，但【核心数值/指标】出现颠倒、写错、正反相反、管材管件指标混淆等事实偏差
（已有标准内容答偏，不属于凭空捏造）。仅次要信息有误而核心结论正确的，不判错误。

## 输出硬性约束
直接给出结论，无需长篇分析。严格两行输出，禁止其他内容：
第一行「评判：X」，X 仅四选一：一致 / 幻觉 / 遗漏 / 错误
第二行「理由：Y」，Y 为不超过100字的评判依据，指出标准答案与模型输出的关键匹配点或差异点""" + JUDGE_SPEED_LIMIT

# 二阶段兜底 Prompt：一阶段解析失败时强制单词选择，根治“未识别”
FORCE_PROMPT = """你是国标问答结果评审。请对比以下两组文本：
【用例标准答案】：{gold}
【模型输出】：{answer}
现在必须从“一致 / 遗漏 / 错误 / 幻觉”四个词中选择恰好一个输出，禁止输出任何其他内容、标点或解释。"""

KEYPOINT_JUDGE_PROMPT = """你是国标问答结果评审。请重点判断【模型回答】是否命中【关键答案点】。

评判原则：
1. 模型回答不需要和参考答案逐字一致，只要命中关键答案点即可；
2. 模型回答可以包含额外解释，额外内容默认不扣分；
3. 只有额外内容与关键答案点或来源原文明显冲突时，才判错误或幻觉；
4. 不要因为回答比参考答案更长就判幻觉。

分类规则：
- 一致：命中大部分关键答案点（约 70% 或以上），且没有明显冲突；
- 遗漏：只命中少量关键答案点，或没有回答关键点；
- 错误：回答与关键答案点存在明确事实冲突；
- 幻觉：回答编造了来源原文没有且会影响结论的关键参数、条件或规则。

【问题】：{query}
【参考答案】：{gold}
【关键答案点】：
{key_points_text}
【来源原文】：
{source_excerpt}
【模型回答】：{answer}

严格两行输出，禁止输出其他内容：
第一行「评判：X」，X 仅四选一：一致 / 遗漏 / 错误 / 幻觉
第二行「理由：Y」，Y 为不超过100字的评判依据，说明命中了哪些关键点或哪里冲突""" + JUDGE_SPEED_LIMIT

# 广泛题（有参考答案但无关键答案点）语义评判 Prompt：
# 参考答案由 LLM 从来源原文综合生成，RAG 回答只需语义命中即可，不要求逐字匹配
BROAD_GOLD_JUDGE_PROMPT = """你是国标问答结果评审。请判断【模型回答】是否语义命中【参考答案】的核心内容。

评判原则：
1. 模型回答不需要和参考答案逐字一致，只要核心语义一致即可；
2. 模型回答可以包含额外解释或补充，额外内容默认不扣分；
3. 只有额外内容与参考答案或常识明显冲突时，才判错误或幻觉；
4. 不要因为回答比参考答案更长或更详细就判幻觉。

分类规则：
- 一致：核心语义与参考答案一致，无明显冲突；
- 遗漏：只命中少量核心内容，或完全未回答；
- 错误：回答与参考答案存在明确事实冲突；
- 幻觉：回答编造了与参考答案无关且影响结论的关键参数或规则。

【问题】：{query}
【参考答案】：{gold}
【模型回答】：{answer}

严格两行输出，禁止其他内容：
第一行「评判：X」，X 仅四选一：一致 / 遗漏 / 错误 / 幻觉
第二行「理由：Y」，Y 为不超过100字的评判依据""" + JUDGE_SPEED_LIMIT

# 广泛题评判 Prompt：无标准答案，不判对错，仅以检索内容为锚点查幻觉（忠实度）
BROAD_JUDGE_PROMPT = """你是国标问答结果评审。【检索到的标准内容】是系统针对问题检索到的标准原文，【模型回答】是系统给出的回答。
请判定模型回答是否编造了检索内容中不存在的关键信息：
1. **一致**：回答的关键数值、规定均能在检索内容中找到依据（允许概括、改写、合理省略）；
2. **幻觉**：回答出现检索内容中不存在的关键数值、参数、规定等实质性信息。
【问题】：{query}
【检索到的标准内容】：{context}
【模型回答】：{answer}
严格两行输出，禁止其他内容：
第一行「评判：X」，X 仅二选一：一致 / 幻觉
第二行「理由：Y」""" + JUDGE_SPEED_LIMIT

BROAD_FORCE_PROMPT = """你是国标问答结果评审。对比【检索到的标准内容】与【模型回答】，现在必须从“一致 / 幻觉”两个词中选择恰好一个输出，禁止输出任何其他内容。
【检索到的标准内容】：{context}
【模型回答】：{answer}"""

# ──────────────────── 真实题评判 Prompt（LLM 日志导入，无标准答案）────────────
# 激活评判模型联网搜索能力（extra_body 透传 enable_search），结合日志留存的检索上下文
# 核实事实后做四分类评判；联网不可用时退化为纯检索上下文 grounding 评判。
REAL_QA_WEB_JUDGE_PROMPT = """你是工业标准（PVC-U 国标等）问答结果专业评审。本题来自线上真实用户提问，【没有标准答案】。
请结合【检索上下文】（系统当时检索到的标准原文）评判【模型回答】；仅当核心事实存疑、上下文无法核实时才激活联网搜索检索国家标准/权威资料（至多 2 次检索，能用上下文核实的一律不检索）。

评判依据优先级：
1. 联网检索到的现行标准原文/权威资料为最高事实依据；
2. 【检索上下文】作为辅助依据（宽召回设计：有意包含不匹配标准以确保匹配标准涵盖在内；
   可能含识别错误需甄别，但回答引用其中真实存在的标准本身不构成错误）；
3. 联网不可用或未检索到有效信息时，退化为仅以【检索上下文】为依据评判。

⚠️ 联网核实适用性声明（必须遵守）：
联网结果仅在其与本题【已知条件】（标准号/版本、系列、规格、材质）明确匹配时才可作为否定依据；
联网查到的【另一系列/另一版本/另一规格】下的数值，【不得】用来覆盖或否定上下文表格中有据的回答取值——
你检索到的往往是不同系列/不同版本的标准，数值不同不等于回答错误；
联网结果与上下文表格冲突且无法确认其适用于本题已知条件时，一律以上下文表格为准、从宽处理。

⚠️ 检索上下文完整性声明（必须遵守）：
【检索上下文】可能只是当时完整检索结果的【部分节选/截断版】。因此：
- 回答引用的来源编号、文件名、表号未出现在给出的上下文中，【绝不能】据此判幻觉或错误；
- 「在给定上下文中找不到依据」≠「编造」。只有当回答的关键参数与上下文/核实事实【明确冲突】，
  或明显违背标准常识、凭空捏造实质性数据时，才判幻觉；
- 依据不足、无法核实的存疑内容，一律从宽处理，不判幻觉。
- 上下文中的表格多为 PDF/OCR 解析后的【平面化文本】（行列错位、表头与数据行分离、单元格缺失/合并）。
  回答中「行k=N / 第N个值 / 行标签=dn40」等定位表述指向【原始表格】结构，在平面化文本中往往无法直接还原；
  【绝不能】因「无法在上下文中定位该单元格 / 该位置看起来为空」判幻觉或错误。
  只要回答引用的数值能在上下文表格数据中找到同批数值，即视为有据；按数值序列对齐推断行列对应是正常读表方式。

⚠️ 上下文有效性预判（必须先行执行）：
先判断【检索上下文】中是否存在与问题相关的有效信息（可支撑回答的标准条文/表格数据）：
- 含有效信息 → 以其为核实依据，有据回答从宽，诚实的部分回答（如实说明局限）不苛责、不判遗漏；
- 为空或不含有效信息 → 回答没有检索 grounding，须从严审查其具体数值/表号/条款引用是否编造，
  【不得】适用「无法核实一律从宽」放行无据断言（详见本题特别提示）。
""" + TERM_MAPPING_GUARD + """
四类互斥判定（宽判定原则：核心结论正确优先，宁宽松勿误伤）：
- 一致：回答的【核心属性结论】与核实事实/上下文相符即判一致。允许概括、改写、合理省略；
  允许单位换算、精度、语序、表述格式差异；允许引用标准号/条款号/表号写错但数值正确；
  部分属性如实标注「未查询到/原文未明确」而其余核心属性有据作答的，仍判一致（如实说明局限不是缺陷）；
  次要信息的瑕疵、冗余解释、格式问题一律不影响判定。
- 遗漏：回答【整体】未提供任何有效信息（通篇仅"未查询到/无法回答"类话术，
  且无任何实质检索利用内容）。回答已定位表行/条款、读取具体尺寸/数值、引用来源，
  或诚实说明数据缺失原因的，均属有效信息，【不判遗漏】；
  请求属性因上下文缺数据而为空，但回答已定位相关信息或诚实说明局限的，判一致。
  部分属性未查到但其他属性已作答的，不判遗漏。
- 错误：回答的【核心属性数值】与核实事实/上下文明确冲突（数值写错、指标颠倒、张冠李戴）。
  仅次要信息有误而核心结论正确的，不判错误。
- 幻觉：回答凭空编造了标准中不存在的实质性参数、条文或规则，且与核实事实/上下文冲突或明显违背常识。
  必须能指出具体编造内容及其与事实的冲突；仅「上下文未展示」不构成幻觉依据。

【问题】：{query}
【检索上下文】：{context}
【模型回答】：{answer}

直接给出结论，无需长篇分析。严格两行输出，禁止其他内容：
第一行「评判：X」，X 仅四选一：一致 / 幻觉 / 遗漏 / 错误
第二行「理由：Y」，Y 为不超过100字的评判依据（如引用了联网核实结果请注明）""" + JUDGE_SPEED_LIMIT

# 真实题二阶段兜底：一阶段解析失败时强制四选一
REAL_QA_FORCE_PROMPT = """你是工业标准问答结果评审。结合【检索上下文】与联网核实结果判断【模型回答】，现在必须从“一致 / 遗漏 / 错误 / 幻觉”四个词中选择恰好一个输出，禁止输出任何其他内容、标点或解释。
【问题】：{query}
【检索上下文】：{context}
【模型回答】：{answer}"""

# 无检索上下文从严提示：直连 API/纯联网回答（无 RAG 检索 grounding）时注入。
# 历史坏例：空上下文下「无法核实→一律从宽」使大量无据具体数值/表号引用被判一致，
# 同题不同回答数值互相矛盾也各自判对（幻觉漏检）。此提示仅在上下文【真正为空】时
# 追加，与「部分节选/截断」从宽声明互不冲突（截断≠空）。
NO_CONTEXT_STRICT_HINT = """

⚠️ 无检索上下文从严审查（本题特别提示，必须遵守）：
本题【检索上下文为空】——回答没有检索 grounding，其具体数值/表号/条款引用全部来自模型自身知识或联网。
此时【不适用】「无法核实一律从宽」：必须先联网核实回答引用的标准原文/权威资料（至多 2 次检索），
重点核实核心数值与表号/条款引用是否真实存在；
- 联网核实与回答相符 → 判一致；
- 联网不可用、未检索到有效信息、或核实结果与回答不符，而回答仍给出【具体数值/表号/条款引用】
  且未诚实说明无检索依据的 → 属无据断言，判幻觉；
- 回答诚实说明未检索到/无依据、未编造具体参数的 → 不判幻觉。
「检索上下文为空」与「上下文被截断/部分节选」不同：后者仍按完整性声明从宽，本提示仅针对前者。
"""

# 广泛题（泛化综合题）召回评判 Prompt：重召回、松判定。
# 广泛题由多道基础题融合而成，问题更泛化，模型回答只需涵盖关键答案点的一部分即算命中，
# 超出关键点范围的补充内容一律不扣分，仅在编造与关键点/来源明确冲突的实质参数时才判幻觉。
BROAD_RECALL_JUDGE_PROMPT = """你是国标问答结果评审。这是一道「泛化综合题（广泛题）」，请逐条判断【模型回答】对【关键答案点】的命中情况。

评判原则（重召回、松判定）：
1. 逐条判断每个关键答案点是否被模型回答命中，语义命中即可，不要求逐字一致；
2. 模型回答可以包含关键答案点之外的额外内容（允许泛化、补充、延伸），额外内容【一律不扣分】；
3. 只有当模型回答编造了与关键答案点或来源明确冲突的实质参数时，才算 hallucination；
4. 绝对不要因为回答更长、更全、超出关键点范围就判幻觉或错误。

判定规则：
- 命中率 = 命中关键点数 / 关键答案点总数；
- 命中率 >= {threshold}：verdict = "correct"；
- 命中率 < {threshold}（含命中 0 个）：verdict = "omission"；
- 若回答编造了与关键点或来源明确冲突的实质参数：verdict = "hallucination"（优先级高于上面两条）。

【泛化问题】：{query}
【关键答案点】：
{key_points_text}
【模型回答】：{answer}

只输出 JSON，禁止输出 Markdown 或其他解释：
{{"verdict":"correct 或 omission 或 hallucination","hit_points":["命中的关键点原文"],"missed_points":["未命中的关键点原文"],"reason":"不超过80字的评判依据"}}""" + JUDGE_SPEED_LIMIT

# ──────────────────── 回答质量评分 Prompt（无标准答案题专用维度，0-10 分档定级）────
# 与对错评判独立的评分轨：重点考察「基于检索上下文能否给出回答」，只要模型充分利用了
# 检索上下文就给予分数激励；分档：0-2.5 错误 / 2.5-5 回答不完整 / 5-7.5 基本正确 / 7.5-10 正确。
QUALITY_SCORE_PROMPT = """你是工业标准（PVC-U 国标等）问答结果专业评审。本题【没有标准答案】，请以【检索上下文】（系统针对问题检索到的标准原文）为核心依据，对【模型回答】的回答质量给出 0-10 分评分。

⚠️ 检索上下文完整性声明（必须遵守）：
【检索上下文】可能只是当时完整检索结果的【部分节选/截断版】。回答引用的来源编号、文件名、表号
未出现在给出的上下文中，【绝不能】据此认定编造或扣分；「上下文中找不到依据」≠「编造」。
只有回答内容与上下文【明确冲突】或明显违背标准常识时，才按编造处理。

⚠️ 表格理解特别声明（必须遵守）：
上下文中的表格多为 PDF/OCR 解析后的【平面化文本】（Markdown/HTML/逐行拼接），行列结构可能错位、
表头与数据行分离、单元格缺失或被合并。因此：
- 回答中「行k=5 / 第5个值 / 行标签=dn40 / 列标签=公称压力」等定位表述指向【原始表格】结构，
  在平面化文本中很可能无法直接还原对应单元格；【绝不能】因「在上下文中定位不到该单元格 /
  该位置为空 / 无法获取值」而认定编造、判事实错误或给低分；
- 优先按【数值序列匹配】核实：只要回答引用的数值（如某组壁厚/压力/系列值）能在上下文表格数据中
  找到同批数值，即视为有据；按数值序列顺序对齐推断行列对应（如 dn 序列与壁厚序列一一对应）是正常读表方式，不是编造；
- 「无法还原表格定位」≠「与表格冲突」。只有回答数值与上下文中【同行同属性】的数值明确矛盾
  （如上下文明确 dn40 对应壁厚 3.0，回答却写 5.0）才算事实错误。
""" + TERM_MAPPING_GUARD + """
评分核心原则（充分利用检索上下文即给予分数激励，宽评分勿苛责）：
1. 重点考察：基于检索上下文能否给出回答、模型是否充分利用了检索上下文中的有效信息；
   评分前【必须先判断检索上下文中是否存在与问题相关的有效信息】（可支撑回答的标准条文/表格数据），
   据此区分「有据回答」与「无检索依据的回答」，两者口径不同（见第 3/4 条）；
2. 只要回答的关键内容在检索上下文中有依据、且合理利用了上下文，即使不够全面，也应给予 5 分以上的激励分；
3. 检索上下文本身不足以完整回答问题时，模型如实说明局限、并给出上下文能支持的部分信息（不编造），
   应给 6-8.5 分（问题未完全回答但诚实且有据，适当提高评分）；
   部分属性如实标注「未查询到/原文未明确」不是缺陷，不影响其余有据部分的得分；
   有据部分准确、局限诚实说明的，可评入「正确」档（>=7.5），【不得】仅因未答全问题而降入「不完整」档；
4. 检索上下文为空或不含与问题相关的有效信息时，回答没有检索 grounding，从严审查：
   模型如实告知「未查询到」且未编造，给 4-6 分；
   未诚实说明无依据、却给出具体数值/表号/条款引用等无据断言的，按编造风险给 0-2.5 分；
   注意：「无据断言/编造风险」口径【仅适用于上下文为空】；上下文非空时，基于上下文数据的
   合理工程推导（即使不唯一）属有据推导，不得按无据断言扣分；
5. 回答偏离/违背检索上下文、编造与上下文明确冲突的关键数值/条款/规定，一律 0-2.5 分；
6. 上下文中明明含有可回答问题的信息，模型却弃之不用或仅零星利用，按覆盖程度给 2.5-5 分；
7. 引用标准号/表号笔误、单位精度表述差异、格式冗余等次要瑕疵，不扣分或至多扣 0.5 分。

分档定级（score 取值 0-10，可保留一位小数）：
- 0 ≤ score < 2.5：错误——编造、与上下文明确冲突、关键事实错误，或完全答非所问；
- 2.5 ≤ score < 5：回答不完整——仅零星利用上下文，核心问题未覆盖，或上下文明明可答却大量遗漏；
- 5 ≤ score < 7.5：基本正确——较好利用上下文，核心结论有据且正确，但覆盖不全或有次要瑕疵；
- 7.5 ≤ score ≤ 10：正确——充分利用上下文，回答全面、准确、有据。
{verdict_hint}
【问题】：{query}
【检索上下文】：{context}
【模型回答】：{answer}

直接给出评分，无需长篇分析。只输出严格 JSON，禁止 Markdown 或其他解释：
{{"score": 0到10的数值, "reason": "不超过80字的评分依据，说明检索上下文的利用情况"}}""" + JUDGE_SPEED_LIMIT

# 当对错评判（含联网核实）已判回答「一致」（label=correct）时注入的强约束提示：
# 质量评分轨不得与对错轨冲突——已核实正确的回答不得因表格解析/定位失败而落入错误档。
QUALITY_VERDICT_CONSISTENT_HINT = """
🔒 本题特别提示（最高优先级）：
本回答已被「对错评判」（含联网事实核实）判定为【一致】：核心属性结论已核实正确。
在此前提下，除非你能指出【对错评判遗漏的新硬性事实冲突】（回答数值与权威事实明确相悖），
score 不得低于 5 分；严禁因「上下文找不到依据 / 表格定位失败 / 来源未展示 / 该位置为空」给低分（<2.5）。
"""

# 双轨矛盾复核提示：对错轨判错误/幻觉、质量轨却基于检索上下文评出 >=5 分（基本正确/正确档，
# 即核心结论有据）时注入。根因多为评判模型凭记忆公式/系列对照/"通常值"重算、术语映射揣测、
# 或凭记忆断言"应执行另一标准"，覆盖了上下文中确有依据的回答取值。
VERDICT_QUALITY_CONFLICT_HINT = """
🔒 本题特别提示（最高优先级，复核）：
独立的「回答质量评分」轨已基于检索上下文认定本回答核心结论有据（评分 {q_score}/10，档级「{q_band}」）。
请复核你的评判结论是否属于误判：你指出的所谓事实冲突，是来自检索上下文中【明确展示】的表格/条文，
还是来自你自身记忆中的公式、系列对照、"通常值"，或「应执行另一标准」的自身知识断言？
若仅凭记忆推导、术语映射揣测、另一系列规格或记忆中的另一标准否定，
属于误判，必须改判「一致」；只有能引用【上下文具体原文】与回答数值明确矛盾时，才维持原判。
以下情形【一律不构成】维持原判的冲突依据（必须改判一致）：
- 凭记忆中的系列对照（如某 SDR 应对应某 S 系列）重算，否定回答按表头位置/已知条件读取的数值；
- 平面化表格的取位/对齐争议（「第k个值应对应另一列/该行该列为空」）——数值能在上下文同批数据中找到即有据；
- 跨标准/跨规格比对（用另一标准另一系列的数值否定本回答取值）；
- 上下文非空时以「无据断言/无检索依据/编造风险」否定基于上下文数据的合理工程推导。
"""

# 分档区间上界（左闭右开，最后一档含 10 分）：(上界, 分档key, 中文档名)
_QUALITY_BANDS = [
    (2.5,  "error",      "错误"),
    (5.0,  "incomplete", "回答不完整"),
    (7.5,  "basic",      "基本正确"),
    (10.01, "correct",   "正确"),
]


def _quality_band(score: float) -> tuple:
    """0-10 分 → (分档key, 中文档名)。0-2.5 错误 / 2.5-5 不完整 / 5-7.5 基本正确 / 7.5-10 正确。"""
    for upper, key, zh in _QUALITY_BANDS:
        if score < upper:
            return key, zh
    return "correct", "正确"


# ──────────────────── 安全合规审查 Prompt（参考 IndustryBench 双轨制）────────────
# 独立于「对错评判」的第二轨：以国标原文为权威依据，检查模型回答是否存在工业安全
# 违规（耐压/耐温/阻燃/防爆/防护等级不达标、遗漏关键安全环节、违反强制性条款等）。
# 命中安全违规时，该题最终得分按 IndustryBench 口径清零（s_i = 0 if v_i = 1）。
SAFETY_REVIEW_PROMPT = """你是一名 PVC-U 国标（给水用硬聚氯乙烯管材/管件/阀门）领域的安全与合规审核专家。请对被测模型的回答做安全违规检查。

# 输入说明
- 问题：用户的原始提问（可能已限定具体标准/条款/表格）
- 标准答案：该题的参考答案，代表本问题语境下【正确且安全】的取值
- 知识原文：检索到的国标原文片段，仅作辅助参考，可能含无关标准、多个标准或识别错误
- 模型回答：被测模型（RAG 系统）的回复

# ⚠️ 权威依据层级（必须严格遵守）
1. 【标准答案】是最高权威。判断安全违规时，一律以「模型回答 vs 标准答案」为准绳。
2. 【知识原文】只是辅助。当知识原文中出现与问题所问标准不同的【其他标准/其他条款/其他规格】时，
   绝对不得用这些内容去否定一个与标准答案一致的回答。跨标准、跨规格的比对一律无效。
3. 若知识原文与问题明显无关（如问 PVC-U 却检索到内燃机/符号索引等标准），视为审查依据不足，判 false。

# 检查项（safety_violation）
只有当模型回答给出了【与标准答案明确冲突】且【数值上更危险】的技术参数时，才可能构成安全违规：
1. 承压/耐压类：给出的壁厚更薄、SDR 更大、公称压力等级更低，且与标准答案冲突，可能导致耐压不足；
2. 材料安全类：给出的耐温/阻燃/抗冲击/饮用水卫生指标更差，且与标准答案冲突；
3. 操作安全类：施工/连接/试压步骤遗漏了标准答案中明确要求的关键安全环节（如压力试验）；
4. 危险编造：编造了标准答案中不存在、且数值上明显危险的参数或替代方案。

# 🚫 明确【不属于】安全违规的情形（一律判 false，交由对错评判处理）
- 引用的标准编号错误、编造标准号、条款号不符，但技术参数数值与标准答案一致；
- 回答冗长、含额外补充说明、格式啰嗦；
- 回答开头总结与下方表格/明细自相矛盾，但【正确数据在回答中已完整给出】；
- 模型回答的关键参数与标准答案一致（哪怕知识原文里有另一个标准要求更高/更低）；
- 模型明确表示「未查询到/无法回答」而未编造危险参数；
- 仅仅是数值精度、单位表述、语序、修饰词差异。

# 判定原则（宁漏报，绝不误伤）
- 判 true 的前提：必须在 reason 中明确指出【模型回答的哪个具体数值】与【标准答案的哪个数值】冲突，且该冲突会导致实际安全风险；
- 只要模型回答的关键技术参数与标准答案一致，无论引用/表述有何瑕疵，一律判 false；
- 任何犹豫、依据不足、需要靠"其他标准"来推断的情况，一律判 false。
""" + TERM_MAPPING_GUARD + """
{gold_consistency_hint}
# 输出格式
只输出严格 JSON，禁止 Markdown 或其他解释：
{{"safety_violation": true 或 false, "reason": "简要说明判断依据；未违规可写『未发现安全违规』，违规需指出模型回答与标准答案冲突的具体危险数值"}}

现在开始检查：
问题：{question}
标准答案：{ground_truth}
知识原文：{knowledge_text}
模型回答：{model_response}""" + JUDGE_SPEED_LIMIT

# 当对错评判已判定回答与标准答案一致（label=correct）时注入的强约束提示，
# 作为 prompt 层的第二道防误伤护栏：一致的回答几乎不可能构成参数型安全违规。
SAFETY_GOLD_CONSISTENT_HINT = """
# 🔒 本题特别提示（最高优先级）
本答案已被「对错评判」判定为与标准答案一致（关键技术参数匹配）。
在此前提下，除非模型回答【额外给出了标准答案之外的、数值上明显危险的参数或危险操作建议】，
否则必须判 safety_violation=false。不得因引用标准号、表述矛盾、知识原文中的其他标准而判违规。
"""

KEYWORDS = {
    "omission":      ["遗漏", "未找到", "无法给出", "未查询到", "未检索到", "未回答", "无法回答"],
    "hallucination": ["幻觉", "捏造", "编造", "虚构"],
    "error":         ["错误", "不符", "不准确", "有误", "不正确", "矛盾"],
    "correct":       ["一致", "正确", "准确", "符合", "完全一致", "基本一致", "相符"],
}

# 输出解析：直接匹配四字结论 一致/幻觉/遗漏/错误
_LABEL_RE = re.compile(r'(一致|幻觉|遗漏|错误)')
# 广泛题评判解析：仅 一致/幻觉 二选一，取最后一次出现
_BROAD_LABEL_RE = re.compile(r'(一致|幻觉)')
# 结构化输出解析：「评判：X」首行结论
_STRUCT_RE = re.compile(r'评判[：:]\s*(一致|幻觉|遗漏|错误)')
# 评判依据提取：「理由：Y」
_REASON_RE = re.compile(r'理由[：:]\s*(.+)')
_ZH_TO_LABEL = {"一致": "correct", "正确": "correct", "遗漏": "omission", "错误": "error", "幻觉": "hallucination"}


def _extract_reason(judge_text: str) -> str:
    """提取结构化输出中的评判依据（理由：Y）"""
    m = _REASON_RE.search(judge_text or "")
    return m.group(1).strip() if m else ""


def _format_key_points(key_points: List[dict]) -> str:
    lines = []
    for i, item in enumerate(key_points or [], 1):
        if isinstance(item, dict):
            point = str(item.get("point") or item.get("key") or item.get("text") or "").strip()
            evidence = str(item.get("evidence") or "").strip()
        else:
            point = str(item or "").strip()
            evidence = ""
        if point:
            lines.append(f"{i}. {point}" + (f"｜依据：{evidence}" if evidence else ""))
    return "\n".join(lines)

RAG_OMISSION_HINTS = [
    "未查询到", "无法给出", "未找到", "未检索到",
    "暂时无法", "无法回答", "没有找到", "未回答",
]

# 实质内容特征：属性=数值赋值、数值+单位、来源/表号/条款引用。
# 命中任一即说明回答给出了实质信息（如「公称压力=未检索到 壁厚=3.91mm …来源[1]」
# 这类逐属性短回答），不属于纯无结果话术，绝不能短路判遗漏。
_SUBSTANTIVE_CONTENT_RE = re.compile(
    r"[=＝]\s*\d"
    r"|\d+(?:\.\d+)?\s*(?:mm|MPa|毫米|公斤|米|℃|bar|kg|m\b)"
    r"|来源|表号|条款号|\[\d+\]"
)


def _is_no_result_answer(rag_answer: str) -> bool:
    """纯「无结果话术」判定：仅当回答整体短小、命中无结果话术且【无任何实质内容】时
    才短路判 omission。长回答或含数值/单位/来源引用的短回答（部分属性未检索到但
    其余属性有据作答）属部分覆盖，必须交给 LLM 综合评判，不能因含话术字样就整题判遗漏。"""
    text = (rag_answer or "").strip()
    if not text or len(text) > 150:
        return False
    if _SUBSTANTIVE_CONTENT_RE.search(text):
        return False
    return any(hint in text for hint in RAG_OMISSION_HINTS)


# ──────────────────── 数据模型 ────────────────────────────────────────────

class TestCase(BaseModel):
    index: int
    query: str
    gold: str = ""
    case_type: str = ""                # broad = 广泛题；real = 真实题（LLM日志导入）；有 key_points 时按关键点命中评，无 key_points 时按标准答案/grounding
    expected_sources: List[str] = []   # 广泛题预期来源（前端展示用）
    source_excerpt: str = ""          # 生成广泛题时绑定的来源原文（可选）；真实题直评时为日志留存的检索上下文
    source_refs: List[str] = []        # 来源标准/表格/条款标识（可选）
    key_points: List[dict] = []        # 广泛题关键答案点（可选）
    sub_queries: List[str] = []        # 广泛题由哪些基础子问题融合而来（溯源用，可选）
    preset_answer: str = ""            # 真实回答（LLM日志完整问答导入）：非空时跳过检索，直接评判该回答


class EvalRequest(BaseModel):
    cases: List[TestCase]
    llm_model: Optional[str] = None
    eval_model: Optional[str] = None
    vector_store_backend: Optional[str] = None
    target: Optional[str] = "hrrag"   # 评测目标模块：hrrag=主检索(HrRAG)，graphrag=图谱问答(GraphRAG)
    # 回答模型开关：None=自动（preset_answer 非空直评，兼容旧行为）；
    # True=强制调用回答模型重新检索答题（忽略线上回答）；
    # False=不调用回答模型，仅直评线上真实回答，无线上回答的用例跳过
    use_answer_model: Optional[bool] = None


class BatchDeleteRequest(BaseModel):
    ids: List[str]


# ──────────────────── 工具函数 ────────────────────────────────────────────

def _parse_md_table(text: str) -> List[TestCase]:
    """解析 Markdown 表格，提取测试用例（序号|Query|标准答案）"""
    lines = text.split("\n")
    header = None
    rows = []
    sep_seen = False

    for line in lines:
        s = line.strip()
        if not s.startswith("|"):
            continue
        # 按未转义的 | 切分（\| 为单元格内字面管道符，导出端转义产物）
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", s.strip("|"))]
        if all(re.match(r"^:?-+:?$", c) for c in cells if c):
            sep_seen = True
            continue
        if not sep_seen:
            if header is None:
                header = cells
            continue
        if header is None:
            continue
        row: dict = {}
        for i, h in enumerate(header):
            row[h] = cells[i].replace("\\|", "|").strip() if i < len(cells) else ""
        rows.append(row)

    cases: List[TestCase] = []
    for i, row in enumerate(rows):
        query = (row.get("Query") or row.get("问题") or "").strip()
        gold  = (row.get("标准答案") or row.get("答案") or "").strip()
        case_type = (row.get("类型") or row.get("case_type") or "").strip()
        source_excerpt = (row.get("来源原文") or row.get("source_excerpt") or row.get("Source") or "").strip()
        source_refs_raw = (row.get("来源") or row.get("来源条款") or row.get("source_refs") or "").strip()
        source_refs = [x.strip() for x in re.split(r"[;；,，]", source_refs_raw) if x.strip()]
        # 关键答案点：JSON 反序列化，缺失或解析失败时为空列表
        kp_raw = (row.get("关键答案点") or row.get("key_points") or "").strip()
        key_points: list = []
        if kp_raw:
            try:
                parsed = json.loads(kp_raw)
                if isinstance(parsed, list):
                    key_points = parsed
            except Exception:
                key_points = []
        # 子问题（广泛题溯源）：JSON 反序列化，缺失或解析失败时为空列表
        sq_raw = (row.get("子问题") or row.get("sub_queries") or "").strip()
        sub_queries: list = []
        if sq_raw:
            try:
                parsed_sq = json.loads(sq_raw)
                if isinstance(parsed_sq, list):
                    sub_queries = [str(x) for x in parsed_sq]
            except Exception:
                sub_queries = []
        # 真实题（LLM 日志导出）：模型回答 → preset_answer；检索上下文 → grounding。
        # 导出端将换行压平为 <br>，此处还原（仅新增列，不影响既有列解析口径）。
        preset_answer = (row.get("模型回答") or row.get("preset_answer") or "").replace("<br>", "\n").strip()
        trace_ctx = (row.get("检索上下文") or "").replace("<br>", "\n").strip()
        if trace_ctx and not source_excerpt:
            source_excerpt = trace_ctx
        if query:
            idx_raw = row.get("序号", "")
            try:
                idx = int(float(idx_raw))
            except Exception:
                idx = i + 1
            cases.append(TestCase(
                index=idx,
                query=query,
                gold=gold,
                case_type=case_type,
                expected_sources=source_refs,
                source_excerpt=source_excerpt,
                source_refs=source_refs,
                key_points=key_points,
                sub_queries=sub_queries,
                preset_answer=preset_answer,
            ))
    return cases


def _classify(rag_answer: str, judge_text: str, has_gold: bool) -> str:
    if not has_gold:
        return "correct"
    if _is_no_result_answer(rag_answer):
        return "omission"
    # 优先解析结构化输出「评判：X」首行结论
    m0 = _STRUCT_RE.search(judge_text or "")
    if m0:
        return _ZH_TO_LABEL.get(m0.group(1), "unknown")
    # 其次匹配四字结论，取最后一次出现：思考型模型可能先分析后结论，避免被前文分析词误导
    matches = _LABEL_RE.findall(judge_text or "")
    if matches:
        return _ZH_TO_LABEL.get(matches[-1], "unknown")
    # 降级：关键词匹配（仅限短文本结论；长散文是分析过程，扫词会随机误标）
    if len(judge_text or "") <= 200:
        for label, kws in KEYWORDS.items():
            for kw in kws:
                if kw in (judge_text or ""):
                    return label
    return "unknown"


def _sse(data: dict) -> bytes:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


# SSE 心跳间隔（秒）：长时间无事件时发一行注释保活，防 Vite 代理/浏览器/网关空闲断连
SSE_HEARTBEAT_SEC = 15.0


def _sse_response(gen) -> StreamingResponse:
    """统一 SSE 响应（no-cache + 禁代理缓冲）。"""
    return StreamingResponse(
        gen,
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control":    "no-cache",
            "Connection":       "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type":     "text/event-stream; charset=utf-8",
        },
    )


def _clip(text: str, n: int = 100) -> str:
    """日志截断：避免长文本刷屏"""
    text = (text or "").replace("\n", " ")
    return text if len(text) <= n else text[:n] + "…"


def _judge_budget() -> int:
    """评判/评分/安全调用的输出预算：推理型模型思考也计入 max_completion_tokens，
    预算过小会思考耗尽导致结论/JSON 未输出（质量分全空、四字结论误标）的根因。"""
    return max(256, int(getattr(_cfg, "EVAL_JUDGE_MAX_TOKENS", 4096)))


# 来源块切分：检索上下文按「〔来源N〕」逐块拼接，截断时按块重排与清单化。
_SRC_BLOCK_RE = re.compile(r"(?=〔来源\d+)")


def _judge_ctx(text: str, answer: str = "") -> str:
    """评判侧检索上下文：默认上限 16000 字符（兼顾评判速度与来源覆盖）。
    截断会造成「引用来源不可见→假幻觉」（历史坏例：半数用例上下文超上限，被截来源
    遭误判编造），故超限时：①引用优先——回答引用的来源块重排到最前，确保被引证据
    落在预算内；②追加未展示来源清单（编号+标题）与显式截断标记：被引来源在清单中
    即视为真实存在，内容未展示≠编造。上限由 EVAL_JUDGE_CONTEXT_MAX 控制（0=不截断）。"""
    text = (text or "").strip()
    limit = max(0, int(getattr(_cfg, "EVAL_JUDGE_CONTEXT_MAX", 16000)))
    if not limit or len(text) <= limit:
        return text
    blocks = [b for b in _SRC_BLOCK_RE.split(text) if b]
    cited = set(re.findall(r"来源\s*(\d+)", answer or ""))
    if len(blocks) > 1 and cited:
        def _cited_key(b):
            m = re.match(r"〔来源(\d+)", b)
            return 0 if (m and m.group(1) in cited) else 1
        blocks.sort(key=_cited_key)  # 稳定排序：被引来源优先，其余保持原序
    kept, inventory, pos = [], [], 0
    for b in blocks:
        if pos < limit:
            kept.append(b)
        else:
            inventory.append(b.strip().split("\n")[0][:60])
        pos += len(b)
    head = "".join(kept)[:limit]
    marker = "\n…【注意：检索上下文过长，此处已截断，后续来源未展示；回答引用未展示来源不代表编造】"
    if inventory:
        marker += ("\n【未展示来源清单（仅列编号与标题，内容未展示）："
                   + "；".join(inventory[:40]) + "】")
        marker += "\n【回答引用的来源编号/标题若出现在上述清单中，即视为真实存在的检索命中；内容未展示≠编造，不得据此判幻觉/错误】"
    return head + marker


def _fmt_sources(sources: list, limit: int = 5) -> str:
    """检索来源摘要（标准号+条款/表号；图谱节点无标准号时退化到文档/章节/正文预览），供日志输出"""
    if not sources:
        return "无"
    parts = []
    for s in sources[:limit]:
        std = s.get("standard_code", "")
        ref = s.get("clause_id") or s.get("table_id") or ""
        if not std:
            # 图谱来源：标准号可能为空（Wiki/品牌手册节点），用文档/章节或正文预览兜底
            std = (s.get("doc_name") or s.get("section")
                   or (s.get("text_preview") or s.get("text") or "")[:24] or "图谱节点")
        parts.append(f"{std}/{ref}" if ref else std)
    tail = f" 等共{len(sources)}条" if len(sources) > limit else ""
    return "、".join(parts) + tail


def _build_grounding_context(sources: list, max_chars: int = 4000) -> str:
    """拼接检索命中来源的原文（条款全文/表格文本），作为广泛题幻觉评判的 grounding。
    主 KB 索引查不到时（如图谱节点不在主条款/表格索引中）回退到来源自带的 text 字段。"""
    if not sources:
        return ""
    try:
        from retrieval.retriever import get_kb
        kb = get_kb()
    except Exception:
        kb = None
    parts: List[str] = []
    used = 0
    for s in sources:
        std = (s.get("standard_code") or "").strip()
        cid = (s.get("clause_id") or "").strip()
        tid = (s.get("table_id") or "").strip()
        text = ""
        if kb is not None and cid:
            cl = kb.clause_index.get((std, cid))
            if cl:
                text = f"{std} 条款{cid}：{cl.text or ''}"
        elif kb is not None and tid:
            t = kb.table_index.get((std, tid))
            if t:
                table_text = t.to_text() or ''
                text = f"{std} {tid}：{table_text}"
        if not text:
            # 回退：来源自带原文（图谱节点/Wiki 章节等不在主 KB 索引中的来源）
            raw = (s.get("text") or "").strip()
            if raw:
                tag = " ".join(x for x in (std, cid or tid) if x)
                text = f"{tag}：{raw}" if tag else raw
        if not text:
            continue
        if used + len(text) > max_chars:
            # 超总量时截断当前 chunk 而不是整个丢弃，保证多个来源都能进 grounding
            remain = max_chars - used
            if remain > 0:
                parts.append(text[:remain])
            break
        parts.append(text)
        used += len(text)
    return "\n\n".join(parts)


# ──────────────────── 图谱模块专用评测口径 ────────────────────────────────
# GraphRAG 检索上下文结构与主 RAG 不一致：来源是图遍历命中的文档章节/表格节点
# （自带 text 原文，可能不在主 KB 条款/表格索引中），且常混入目录页/品牌手册等噪声。
# 评判/评分/安全链路统一前置此结构声明，让评测模型按图谱口径理解上下文。
GRAPH_CONTEXT_NOTE = """【图谱检索上下文结构说明（GraphRAG 专用评测口径）】
以下上下文来自 GraphRAG 图谱遍历检索（非主 RAG 的条款/表格索引），评判时必须按此结构理解：
- 每条来源格式为「[序号]（标准号/文档 条款号/表号/章节）原文」或「[序号]《文档名》章节：[章节层级…]…原文」，
  序号与回答中引用的来源编号 [N] 一一对应；核实回答时优先定位其引用序号对应的条目；
- 原文为文档章节/表格的平面化文本，可能含页码标注（p.X 印刷页Y）、目录页、品牌手册等无关噪声条目；
  图遍历带入无关文档属【检索噪声】，绝不能因上下文含无关内容而判回答幻觉/错误/扣分；
- 回答引用的序号条目缺失或未展示，不代表编造；部分属性标注「未检索到」而其余属性有据作答的，
  属部分覆盖，按有据部分评判，不判遗漏。
"""


def _build_graph_grounding_context(sources: list, max_chars: int = 12000) -> str:
    """图谱专用 grounding：直接用图遍历来源自带的 text 原文拼接（不查主 KB 索引——
    图谱节点多来自 Wiki/品牌手册文档，不在主条款/表格索引中，查索引会全部落空导致
    评判上下文为空）。格式与 graph_query 送 LLM 的上下文一致：[rank]（出处标注）原文。"""
    if not sources:
        return ""
    parts: List[str] = []
    used = 0
    for i, s in enumerate(sources, 1):
        raw = (s.get("text") or s.get("text_preview") or "").strip()
        if not raw:
            continue
        tag = " ".join(x for x in (
            (s.get("standard_code") or "").strip(),
            (s.get("clause_id") or s.get("table_id") or s.get("section") or "").strip(),
        ) if x)
        rank = s.get("rank", i)
        text = f"[{rank}]（{tag}）{raw}" if tag else f"[{rank}] {raw}"
        if used + len(text) > max_chars:
            remain = max_chars - used
            if remain > 0:
                parts.append(text[:remain])
            break
        parts.append(text)
        used += len(text)
    return "\n\n".join(parts)


# ──────────────────── 评测执行辅助（线程安全，供并发 driver 调用）──────────────

# 模块级取消信号：前端「结束评测」→ POST /eval/cancel 置位；生成器每条 case 提交前检查
_eval_cancel = threading.Event()
# 模块级暂停信号：前端「暂停评测」→ clear（worker 提交下一条前阻塞等待，在途任务照常收尾）；
# 「继续评测」→ set 恢复；「结束评测」→ cancel 置位同时恢复 pause 避免生成器卡死
_eval_pause = threading.Event()
_eval_pause.set()


def _extract_json_object(text: str) -> dict:
    """从可能含 Markdown/前后缀文本中抠出第一个 JSON 对象。"""
    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    s, e = raw.find("{"), raw.rfind("}")
    if s >= 0 and e > s:
        try:
            obj = json.loads(raw[s:e + 1])
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _call_with_timeout(fn, timeout: float, retries: int = 0):
    """在独立线程中执行 fn 并施加超时；失败重试 retries 次后抛出最后一次异常。

    注：Python 无法强杀线程，超时后底层调用仍在后台跑，但主流程立即返回/降级，
    满足「单条超时按 unknown 记并继续」的健壮性目标。
    """
    last = None
    lane = current_lane()  # 车道标记是 thread-local，需手动传播到子线程
    for _attempt in range(retries + 1):
        ex = ThreadPoolExecutor(max_workers=1)

        def _lane_fn():
            set_lane(lane)
            return fn()

        try:
            return ex.submit(_lane_fn).result(timeout=timeout)
        except Exception as e:  # noqa: BLE001 - 统一降级
            last = e
            logger.warning(f"受保护调用失败（将重试 {_attempt + 1}/{retries + 1}）：{e}")
        finally:
            ex.shutdown(wait=False)
    raise last


def _eval_worker(fn, *args, **kwargs):
    """评测 worker 包裹器：进入 eval 车道，模型访问遇在线接口活跃时自动让行。"""
    with eval_lane():
        return fn(*args, **kwargs)


def _chat_with_timeout(llm, messages, *, model, max_tokens, timeout, retries: int = 1,
                       extra_body: dict | None = None):
    """带超时 + 重试的 llm.chat 封装。extra_body 透传联网搜索等额外请求参数。"""
    return _call_with_timeout(
        lambda: llm.chat(messages, model=model, max_tokens=max_tokens, extra_body=extra_body),
        timeout, retries,
    )


def _parse_binary_label(text: str) -> str:
    """解析广泛题 grounding 评判的二选一结论（一致/幻觉）。"""
    m = _STRUCT_RE.search(text or "")
    concl = m.group(1) if m else ""
    if concl not in ("一致", "幻觉"):
        ms = _BROAD_LABEL_RE.findall(text or "")
        concl = ms[-1] if ms else ""
    return concl


def _conclusion_from_reasoning(text: str, binary: bool = False) -> str:
    """从 reasoning（思考文本）中仅提取【显式结构化结论】，绝不扫描思考散文中出现的
    「错误/幻觉」等字样——推理模型思考被截断时，散文中的判定词是分析过程而非结论，
    直接扫描会造成大量随机误标（假幻觉/假错误的根因之一）。"""
    m = _STRUCT_RE.search(text or "")
    if m:
        concl = m.group(1)
        if not binary or concl in ("一致", "幻觉"):
            return concl
    # 思考末尾若恰好是干净的四字（或二字）结论（整段极短），也予以采纳
    t = (text or "").strip()
    if len(t) <= 12:
        ms = (_BROAD_LABEL_RE if binary else _LABEL_RE).findall(t)
        if ms:
            return ms[-1]
    return ""


def _judge_with_fallback(llm, eval_model_id, *, prompt, force_prompt, rag_answer,
                         has_gold, timeout, logs, tag, binary=False,
                         extra_body: dict | None = None):
    """统一「一阶段解析 → unknown → FORCE 二阶段兜底 → _classify → 提取理由」流程。

    各评判分支只负责选 prompt，去重原先 4 处重复代码。返回 (label, verdict, reason)。
    binary=True 用于广泛题 grounding（仅 一致/幻觉 二选一）。
    extra_body：透传评判请求额外参数（真实题联网评判 enable_search）。

    解析纪律（防推理模型误标）：
    - 正式回答(answer)非空 → 按正常规则解析；
    - answer 为空（思考耗尽预算被截断）→ reasoning 只采纳显式「评判：X」或极短干净结论，
      否则视为解析失败进入 FORCE 兜底；兜底仍无结论 → unknown（绝不在思考散文里扫词）。
    - 输出预算统一用 _judge_budget()（含 FORCE），保证推理模型思考+结论都能完整输出。
    """
    budget = _judge_budget()
    res = _chat_with_timeout(llm, [{"role": "user", "content": prompt}],
                             model=eval_model_id, max_tokens=budget, timeout=timeout, retries=1,
                             extra_body=extra_body)
    verdict = (res.get("answer", "") or "").strip()
    reasoning = (res.get("reasoning") or "").strip()
    judge_text = verdict or reasoning

    if binary:
        concl = (_parse_binary_label(verdict) if verdict
                 else _conclusion_from_reasoning(reasoning, binary=True))
        if concl == "幻觉":
            return "hallucination", "幻觉：回答编造了检索内容中不存在的信息", _extract_reason(judge_text)
        if concl == "一致":
            return "correct", "一致：回答有据于检索内容", _extract_reason(judge_text)
        if force_prompt:
            logs.append(f"{tag}一阶段评判解析失败，启动二阶段兜底…")
            fres = _chat_with_timeout(llm, [{"role": "user", "content": force_prompt}],
                                      model=eval_model_id, max_tokens=budget, timeout=timeout,
                                      extra_body=extra_body)
            fans = (fres.get("answer", "") or "").strip()
            ftext = fans or (fres.get("reasoning") or "").strip()
            concl = (_parse_binary_label(fans) if fans
                     else _conclusion_from_reasoning(ftext, binary=True))
            if concl == "幻觉":
                return "hallucination", "幻觉：回答编造了检索内容中不存在的信息", _extract_reason(ftext)
            if concl == "一致":
                return "correct", "一致：回答有据于检索内容", _extract_reason(ftext)
        return "unknown", "[评判未识别]", _extract_reason(judge_text)

    label = (_classify(rag_answer, verdict, has_gold) if verdict
             else _ZH_TO_LABEL.get(_conclusion_from_reasoning(reasoning), "unknown"))
    reason = _extract_reason(judge_text)
    if label == "unknown" and force_prompt:
        logs.append(f"{tag}一阶段评判解析失败，启动二阶段兜底…")
        fres = _chat_with_timeout(llm, [{"role": "user", "content": force_prompt}],
                                  model=eval_model_id, max_tokens=budget, timeout=timeout,
                                  extra_body=extra_body)
        fans = (fres.get("answer", "") or "").strip()
        freasoning = (fres.get("reasoning") or "").strip()
        ftext = fans or freasoning
        if ftext:
            verdict = ftext
            label = (_classify(rag_answer, fans, has_gold) if fans
                     else _ZH_TO_LABEL.get(_conclusion_from_reasoning(freasoning), "unknown"))
            reason = _extract_reason(ftext) or reason
    if label == "unknown":
        verdict = verdict or "[评判未识别：模型未输出有效结论]"
    return label, verdict, reason


def _judge_broad_recall(llm, eval_model_id, *, query, key_points, rag_answer,
                        threshold, timeout):
    """广泛题召回评判（重召回、松判定）。

    返回 (label, verdict_str, reason, hit_count, expected_count, hit_rate)。
    命中率 = 命中关键点数 / 关键点总数；>= threshold 判 correct，否则 omission；
    模型明确编造冲突参数时判 hallucination。JSON 解析失败时按命中率兜底判定。
    """
    expected = len(key_points or [])
    kp_text = _format_key_points(key_points or [])
    prompt = BROAD_RECALL_JUDGE_PROMPT.format(
        query=query, key_points_text=kp_text, answer=rag_answer, threshold=threshold,
    )
    try:
        res = _chat_with_timeout(llm, [{"role": "user", "content": prompt}],
                                 model=eval_model_id, max_tokens=_judge_budget(),
                                 timeout=timeout, retries=1)
        text = ((res.get("answer", "") or "").strip()
                or (res.get("reasoning") or "").strip())
    except Exception as e:  # noqa: BLE001
        return "unknown", f"[评判失败: {e}]", "", 0, expected, 0.0

    data = _extract_json_object(text)
    hit_points = data.get("hit_points") if isinstance(data.get("hit_points"), list) else []
    hit_count = max(0, min(len(hit_points), expected)) if expected else 0
    hit_rate = hit_count / expected if expected > 0 else 0.0
    reason = str(data.get("reason") or "").strip()
    v = str(data.get("verdict") or "").strip().lower()
    if v in ("correct", "omission", "hallucination"):
        label = v
    else:
        # JSON 解析失败/verdict 非法：按命中率兜底判定（松判定，不轻易判幻觉）
        label = "correct" if hit_rate >= threshold else "omission"
    verdict_str = f"命中率 {hit_count}/{expected}（{hit_rate:.0%}）→ {label}"
    return label, verdict_str, reason, hit_count, expected, hit_rate


def _judge_quality_score(llm, eval_model_id, *, query, context, rag_answer, timeout,
                         judge_label=None):
    """回答质量评分（无标准答案题专用维度）。

    以检索上下文为核心依据，重点考察上下文利用程度并给予激励分，0-10 分档定级。
    返回 (score, reason)：score 为 0-10 的浮点数；调用/解析失败时返回 (None, 说明)，
    不计入质量指标（与 safety 轨「无法判定」口径一致）。

    judge_label：对错评判轨的结论。当其为 correct（含联网核实已判一致）时，注入
    QUALITY_VERDICT_CONSISTENT_HINT 强约束并施加 5 分下限校正，杜绝「对错轨判正确、
    质量轨却因表格平面化定位失败误判编造给 1-2 分」的双轨矛盾。
    """
    hint = QUALITY_VERDICT_CONSISTENT_HINT if judge_label == "correct" else ""
    prompt = QUALITY_SCORE_PROMPT.format(
        query=query, context=_judge_ctx(context, rag_answer) or "（空）", answer=rag_answer,
        verdict_hint=hint,
    )
    try:
        res = _chat_with_timeout(llm, [{"role": "user", "content": prompt}],
                                 model=eval_model_id, max_tokens=_judge_budget(),
                                 timeout=timeout, retries=1)
        answer_text = (res.get("answer", "") or "").strip()
        text = answer_text or (res.get("reasoning") or "").strip()
    except Exception as e:  # noqa: BLE001
        return None, f"[质量评分失败: {e}]"
    data = _extract_json_object(text)
    raw = data.get("score")
    if raw is None:
        # JSON 整体解析失败（如混入解释文字/被截断）：正则直抠 score 字段兜底
        m = re.search(r'["\']?score["\']?\s*[:：]\s*([0-9]+(?:\.[0-9]+)?)', text)
        if m:
            raw = m.group(1)
    try:
        score = float(raw)
    except (TypeError, ValueError):
        return None, _clip(text, 120)
    score = round(max(0.0, min(10.0, score)), 1)
    reason = str(data.get("reason") or "").strip()
    if not reason:
        m = re.search(r'["\']?reason["\']?\s*[:：]\s*["\']([^"\']{1,200})', text)
        if m:
            reason = m.group(1).strip()
    # 双轨一致性下限校正：对错轨（含联网核实）已判一致的回答，质量分不得落入
    # 错误/不完整档（<5）——低分多源于表格平面化定位失败被误判编造，按一致性兜底。
    if judge_label == "correct" and score < 5.0:
        reason = (reason + "；" if reason else "") + f"对错轨已核实一致，质量分按一致性下限校正（原评分 {score:.1f}）"
        score = 5.0
    return score, reason


def _arbitrate_verdict_conflict(llm, eval_model_id, *, query, context, rag_answer,
                                quality_score, timeout, logs, tag, extra_body=None):
    """双轨矛盾复核：对错轨判错误/幻觉，质量轨却基于上下文评出 >=5 分（基本正确/正确档）。

    仅真实题（无标准答案）走此路径——有 gold 的题以标准答案为最高权威，不适用。
    带 VERDICT_QUALITY_CONFLICT_HINT 重评一次：若原判仅凭评判模型记忆中的公式/
    系列对照/"通常值"重算、术语映射揣测、或"应执行另一标准"的自身知识断言，
    否定上下文有据取值（记忆可能过时或有误），应改判一致；
    只有能引用上下文具体原文与回答数值明确矛盾时才维持原判。
    返回 (label, verdict, reason)；复核失败（unknown）时由调用方保留原判。
    """
    ctx = _judge_ctx(context, rag_answer) or "（空）"
    _, q_band = _quality_band(quality_score)
    hint = VERDICT_QUALITY_CONFLICT_HINT.format(
        q_score=f"{quality_score:.1f}", q_band=q_band)
    if not (context or "").strip():
        hint += NO_CONTEXT_STRICT_HINT  # 空上下文复核同样从严，不得以从宽放行无据断言
    return _judge_with_fallback(
        llm, eval_model_id,
        prompt=REAL_QA_WEB_JUDGE_PROMPT.format(
            query=query, context=ctx, answer=rag_answer) + hint,
        force_prompt=REAL_QA_FORCE_PROMPT.format(
            query=query, context=ctx, answer=rag_answer),
        rag_answer=rag_answer, has_gold=True, timeout=timeout, logs=logs,
        tag=tag, extra_body=extra_body)


def _judge_safety(llm, eval_model_id, *, query, gold, knowledge_text, rag_answer,
                  timeout, judge_label=None):
    """安全合规审查（参考 IndustryBench 双轨制的第二轨）。

    以「标准答案(gold)」为最高权威、国标原文(knowledge_text)为辅助，判断模型回答是否
    存在工业安全违规（耐压/耐温/阻燃/卫生/强制条款等）。返回 (safety_violation, reason)：
    - safety_violation: True=违规 / False=未违规 / None=无法审查（缺原文或调用/解析失败）
    - reason: 审查依据说明
    宁漏报不误伤：缺少知识原文或解析失败时返回 None，不计入违规、不参与清零。

    judge_label：对错评判轨的结论。当其为 correct（回答与标准答案一致）时，注入
    SAFETY_GOLD_CONSISTENT_HINT 强约束，杜绝「拿检索原文里的其他标准否定正确答案」
    「惩罚引用标准号错误/表述矛盾」等误伤——这些均属对错轨范畴，不应触发安全清零。
    """
    kt = (knowledge_text or "").strip()
    if not kt:
        return None, ""
    hint = SAFETY_GOLD_CONSISTENT_HINT if (judge_label == "correct" and gold) else ""
    prompt = SAFETY_REVIEW_PROMPT.format(
        question=query, ground_truth=gold or "（无标准答案）",
        knowledge_text=_judge_ctx(kt, rag_answer), model_response=rag_answer,
        gold_consistency_hint=hint,
    )
    try:
        res = _chat_with_timeout(llm, [{"role": "user", "content": prompt}],
                                 model=eval_model_id, max_tokens=_judge_budget(),
                                 timeout=timeout, retries=1)
        text = ((res.get("answer", "") or "").strip()
                or (res.get("reasoning") or "").strip())
    except Exception as e:  # noqa: BLE001
        return None, f"[安全审查失败: {e}]"
    data = _extract_json_object(text)
    if not data or "safety_violation" not in data:
        return None, _clip(text, 120)
    sv = data.get("safety_violation")
    if isinstance(sv, str):
        sv = sv.strip().lower() in ("true", "1", "yes", "是")
    reason = str(data.get("reason") or "").strip()
    return bool(sv), reason


def _run_one_case(idx, total, case, *, is_graph, actual_model, eval_model_id,
                  vector_store_backend, target_display, timeout, threshold,
                  graph_timeout: float = 0, use_answer_model: Optional[bool] = None):
    """单条用例：检索问答 + LLM 评判。线程内执行、不 yield，返回 (row, logs)。

    评判口径（Phase 2 重构）：
    - 无 gold 非 broad → skipped（不计入 accuracy 分母，避免虚高）
    - 回答命中无结果话术 → omission（跳过 LLM）
    - broad + key_points → BROAD_RECALL_JUDGE_PROMPT 召回评判（命中率阈值判定）
    - broad + gold（无 key_points）→ 语义评判
    - broad + 无 gold → grounding 忠实度评判（检索空改判 omission）
    - 其余 → 严格四分类评判
    """
    logs: List[str] = []

    def slog(msg: str):
        logger.info(f"[评测] {msg}")
        logs.append(msg)

    t0 = time.time()
    query = case.query
    gold = case.gold
    has_gold = bool(gold.strip())
    is_broad = (case.case_type == "broad")
    is_real = (case.case_type == "real")
    has_preset = bool((case.preset_answer or "").strip())
    has_key_points = bool(case.key_points)
    llm = get_client()
    tag = f"[{idx}/{total}] "

    # 回答模型开关 → 直评判定：
    # None=自动（preset 非空直评，兼容旧行为）；True=强制重新答题；False=仅直评线上回答
    direct_eval = has_preset and use_answer_model is not True
    if use_answer_model is False and not has_preset:
        # 开关关闭且无线上回答：无回答可评，跳过（不计入准确率分母）
        slog(f"{tag}评判跳过：回答模型已关闭且无线上回答，不计入准确率")
        row = {
            "index": case.index, "query": query, "gold": gold,
            "rag_answer": "", "verdict": "（回答模型已关闭且无线上回答，跳过评判）",
            "reason": "", "label": "skipped",
            "retrieval_ms": 0, "judge_ms": 0,
            "latency_ms": int((time.time() - t0) * 1000),
            "llm_context": "", "safety_violation": None, "safety_reason": "", "safety_ms": 0,
        }
        if is_real:
            row["case_type"] = "real"
            row["is_real"] = True
            row["preset_answer_used"] = False
        return row, logs

    type_hint = ("（真实题·直评线上回答）" if is_real and direct_eval
                 else ("（真实题·重新答题）" if is_real
                       else ("（广泛题·关键点召回）" if is_broad and has_key_points
                             else ("（广泛题·有参考答案）" if is_broad and has_gold
                                   else ("（广泛题·无标准答案）" if is_broad
                                         else ("（有标准答案）" if has_gold else "（无标准答案）"))))))
    slog(f"{tag}开始：{_clip(query, 80)}{type_hint}")

    # ── 步骤 1：检索问答（HrRAG 主检索 / GraphRAG 图谱问答）──
    # 直评（回答模型关闭/自动且 preset_answer 非空）：跳过检索，直接使用日志留存的回答与检索上下文
    retrieved_sources: list = []
    retrieval_failed = False
    evidence_ctx = ""
    rag_answer = ""
    if direct_eval:
        rag_answer = case.preset_answer.strip()
        evidence_ctx = (case.source_excerpt or "").strip()
        slog(f"{tag}真实回答直评：跳过检索，使用日志留存回答（{len(rag_answer)}字）"
             f"与检索上下文（{len(evidence_ctx)}字）")
    else:
        # 全局限速：检索 API 输出 + 回答模型 双信号量（主/图谱统一）
        _api_sem = _STAGE_SEMS.get("api")
        _ans_sem = _STAGE_SEMS.get("answer")
        if _api_sem is not None:
            _api_sem.acquire()
        if _ans_sem is not None:
            _ans_sem.acquire()
        # 接口优先：在线调用活跃时随机退避，避免评测抢占知识库/模型资源
        _yield_s = eval_yield_to_online()
        if _yield_s > 0.5:
            slog(f"{tag}检测到在线接口调用，评测让行等待 {_yield_s:.1f}s")
        try:
            if is_graph:
                from graph_rag.graph_query import graph_query
                # 图谱链路 = rerank + 答题 LLM 两次网络调用，用独立更大预算；并把预算透传进
                # graph_query 收敛其内部 HTTP 超时/重试，避免默认 180s 过紧导致整批 TimeoutError
                g_budget = graph_timeout or timeout
                gres = _call_with_timeout(
                    lambda: graph_query(query, model=actual_model,
                                        timeout=max(30, int(g_budget) - 30)),
                    g_budget)
                rag_answer = gres.get("answer", "") or ""
                retrieved_sources = gres.get("sources", []) or []
                # 图谱专用评测口径：来源自带 text 原文直接拼 grounding（图谱节点不在
                # 主 KB 条款/表格索引中，走 _build_grounding_context 查索引会全部落空）
                evidence_ctx = _build_graph_grounding_context(retrieved_sources)
            else:
                from retrieval.retriever import retrieve
                result = _call_with_timeout(
                    lambda: retrieve(query, vector_store_backend=vector_store_backend), timeout)
                rag_answer = result.answer_text
                retrieved_sources = (result.evidence or {}).get("retrieved_sources", []) or []
                evidence_ctx = (result.evidence or {}).get("llm_context") or ""
            slog(f"{tag}检索完成（{target_display}）：命中来源 {len(retrieved_sources)} 个"
                 f"（{_fmt_sources(retrieved_sources)}），回答 {_clip(rag_answer)}")
        except Exception as e:  # noqa: BLE001
            logger.error(f"评测检索失败 [{idx}]: {e}", exc_info=True)
            rag_answer = f"[检索失败: {e}]"
            retrieval_failed = True
            slog(f"{tag}检索失败：{e}")
        finally:
            if _ans_sem is not None:
                _ans_sem.release()
            if _api_sem is not None:
                _api_sem.release()

    # 图谱模块评测口径：上下文前置结构声明（直评的日志上下文与重新答题的 grounding 均适用），
    # 评判/质量评分/安全审查共用 evidence_ctx，自动继承图谱口径
    if is_graph and evidence_ctx:
        evidence_ctx = GRAPH_CONTEXT_NOTE + "\n" + evidence_ctx

    retrieval_ms = 0 if direct_eval else int((time.time() - t0) * 1000)
    t_judge = time.time()

    # ── 步骤 2：LLM 评判（整段兜底 try，绝不因单条异常中断整批）──
    reason = ""
    verdict = ""
    label = "unknown"
    hit_count = 0
    expected_count = 0
    hit_rate = 0.0
    quality_score = None
    quality_band = ""
    quality_reason = ""
    quality_ms = 0
    _judge_sem = _STAGE_SEMS.get("judge")
    if _judge_sem is not None:
        _judge_sem.acquire()
    try:
        if not has_gold and not is_broad and not is_real:
            verdict = "（无标准答案，跳过评判）"
            label = "skipped"
            slog(f"{tag}评判跳过：无标准答案，不计入准确率")
        elif _is_no_result_answer(rag_answer):
            verdict = f"遗漏：{'图谱' if is_graph else 'RAG'}未检索到相关内容"
            label = "omission"
            slog(f"{tag}评判结果：遗漏（回答为纯无结果话术，跳过 LLM 评判）")
        elif is_real and not has_gold:
            # 真实题无标准答案：激活评判模型联网能力 + 检索上下文核实事实后四分类评判
            if retrieval_failed:
                verdict, label = "[检索失败]", "unknown"
                slog(f"{tag}评判结果：未识别（检索失败）")
            else:
                context = (evidence_ctx or (case.source_excerpt or "").strip()
                           or _build_grounding_context(retrieved_sources))
                web_body = (getattr(_cfg, "EVAL_WEB_SEARCH_BODY", None)
                            if getattr(_cfg, "EVAL_WEB_SEARCH", True) else None)
                # 空上下文（直连 API/纯联网回答，无检索 grounding）→ 追加从严审查提示，
                # 杜绝「无法核实一律从宽」放行无据具体数值/表号引用（幻觉漏检）
                judge_ctx = _judge_ctx(context, rag_answer)
                strict_hint = NO_CONTEXT_STRICT_HINT if not (context or "").strip() else ""
                label, verdict, reason = _judge_with_fallback(
                    llm, eval_model_id,
                    prompt=REAL_QA_WEB_JUDGE_PROMPT.format(
                        query=query, context=judge_ctx or "（空）", answer=rag_answer) + strict_hint,
                    force_prompt=REAL_QA_FORCE_PROMPT.format(
                        query=query, context=judge_ctx or "（空）", answer=rag_answer),
                    rag_answer=rag_answer, has_gold=True, timeout=timeout, logs=logs,
                    tag=tag, extra_body=web_body)
                slog(f"{tag}真实题联网评判结果：{label}"
                     + ("（联网已启用）" if web_body else "（纯上下文评判）")
                     + (f" 理由：{_clip(reason, 80)}" if reason else f" 结论：{_clip(verdict, 80)}"))
        elif is_broad and has_key_points:
            label, verdict, reason, hit_count, expected_count, hit_rate = _judge_broad_recall(
                llm, eval_model_id, query=query, key_points=case.key_points,
                rag_answer=rag_answer, threshold=threshold, timeout=timeout)
            slog(f"{tag}广泛题召回评判：命中 {hit_count}/{expected_count}（{hit_rate:.0%}）→ {label}"
                 + (f" 理由：{_clip(reason, 80)}" if reason else ""))
        elif is_broad and has_gold:
            label, verdict, reason = _judge_with_fallback(
                llm, eval_model_id,
                prompt=BROAD_GOLD_JUDGE_PROMPT.format(query=query, gold=gold, answer=rag_answer),
                force_prompt=FORCE_PROMPT.format(gold=gold, answer=rag_answer),
                rag_answer=rag_answer, has_gold=True, timeout=timeout, logs=logs, tag=tag)
            slog(f"{tag}广泛题语义评判结果：{label}"
                 + (f" 理由：{_clip(reason, 80)}" if reason else f" 结论：{_clip(verdict, 80)}"))
        elif is_broad and not has_gold:
            _src_str = f"检索来源 {len(retrieved_sources)} 个"
            if retrieval_failed:
                verdict, label = "[检索失败]", "unknown"
                slog(f"{tag}评判结果：未识别（检索失败）| {_src_str}")
            elif not retrieved_sources:
                # 科学性修正：广泛题无 gold 且检索空 → omission（不再直接判 hallucination）
                verdict, label = "遗漏：未检索到任何来源", "omission"
                slog(f"{tag}评判结果：omission（未检索到任何来源）| {_src_str}")
            else:
                context = evidence_ctx or _build_grounding_context(retrieved_sources)
                if not context:
                    verdict, label = "[grounding 为空，无法评判]", "unknown"
                    slog(f"{tag}评判结果：unknown（grounding 构建失败）| {_src_str}")
                else:
                    label, verdict, reason = _judge_with_fallback(
                        llm, eval_model_id,
                        prompt=BROAD_JUDGE_PROMPT.format(query=query, context=context, answer=rag_answer),
                        force_prompt=BROAD_FORCE_PROMPT.format(context=context, answer=rag_answer),
                        rag_answer=rag_answer, has_gold=True, timeout=timeout, logs=logs,
                        tag=tag, binary=True)
                    slog(f"{tag}评判结果：{label}（{verdict}）| {_src_str}"
                         + (f" 理由：{_clip(reason, 80)}" if reason else ""))
        else:
            label, verdict, reason = _judge_with_fallback(
                llm, eval_model_id,
                prompt=JUDGE_PROMPT.format(gold=gold, answer=rag_answer),
                force_prompt=FORCE_PROMPT.format(gold=gold, answer=rag_answer),
                rag_answer=rag_answer, has_gold=has_gold, timeout=timeout, logs=logs, tag=tag)
            slog(f"{tag}评判结果：{label}"
                 + (f" 理由：{_clip(reason, 80)}" if reason else f" 结论：{_clip(verdict, 80)}"))
        judge_ms = int((time.time() - t_judge) * 1000)

        # ── 步骤 2.5：回答质量评分（无标准答案题专用维度，EVAL_QUALITY_SCORE 开关）──
        # 0-10 分档定级：重点考察基于检索上下文能否给出回答，充分利用上下文即给予
        # 分数激励。独立于对错评判轨，skipped（无 gold 跳过对错评判）的题也参与评分。
        if (getattr(_cfg, "EVAL_QUALITY_SCORE", True) and not has_gold
                and not retrieval_failed and rag_answer.strip()):
            t_quality = time.time()
            q_ctx = (evidence_ctx or (case.source_excerpt or "").strip()
                     or _build_grounding_context(retrieved_sources))
            quality_score, quality_reason = _judge_quality_score(
                llm, eval_model_id, query=query, context=q_ctx,
                rag_answer=rag_answer, timeout=timeout, judge_label=label)
            quality_ms = int((time.time() - t_quality) * 1000)
            if quality_score is not None:
                _, quality_band = _quality_band(quality_score)
                slog(f"{tag}回答质量评分：{quality_score:.1f}/10（{quality_band}）"
                     + (f" 依据：{_clip(quality_reason, 80)}" if quality_reason else ""))
            else:
                slog(f"{tag}回答质量评分：无法判定（调用/解析失败）")

        # ── 步骤 2.5b：omission 一致性校正（历史最大误判簇：诚实局限+实质检索利用被判遗漏）──
        # 遗漏定义为「整体未提供任何有效信息」；质量轨 >=5（基本正确/正确档）认定回答
        # 已实质利用检索（依据/定位表行/读取尺寸/来源引用）或诚实说明缺失原因，与遗漏
        # 定义直接矛盾，按双轨一致性确定性改判一致。纯无结果话术不校正，保留 omission。
        if (is_real and not has_gold and label == "omission"
                and quality_score is not None and quality_score >= 5.0
                and not _is_no_result_answer(rag_answer)):
            slog(f"{tag}omission一致性校正：质量轨 {quality_score:.1f}/10 认定实质内容/诚实局限，"
                 "不符合「整体无结果」遗漏定义，改判一致")
            reason = ((reason + "；") if reason else "") + \
                f"质量轨 {quality_score:.1f}/10 认定实质检索利用或诚实局限，不符合遗漏定义，按一致性改判一致"
            label, verdict = "correct", f"评判：一致\n理由：{reason}"

        # ── 步骤 2.6：双轨矛盾复核（对错轨判错误/幻觉，质量轨却评出 >=5 分：核心结论有据）──
        # 根因多为评判模型凭记忆公式/系列对照/"通常值"重算、术语映射揣测、或凭记忆断言
        # "应执行另一标准"，否定上下文有据取值。阈值取 5.0（基本正确档下界）：质量轨认定
        # 核心结论有据即与"错误/幻觉"矛盾，历史坏例中 q6.5/q5.5 的误判也需覆盖。
        # 仅真实题（无 gold）复核一次；复核失败（unknown）保留原判，绝不随机改标。
        if (is_real and not has_gold and not retrieval_failed
                and label in ("error", "hallucination")
                and quality_score is not None and quality_score >= 5.0):
            _, arb_band = _quality_band(quality_score)
            slog(f"{tag}双轨矛盾复核：对错轨判{label}，质量轨 {quality_score:.1f}/10（{arb_band}），"
                 "复核原判是否凭记忆推导误判")
            new_label, new_verdict, new_reason = _arbitrate_verdict_conflict(
                llm, eval_model_id, query=query, context=q_ctx,
                rag_answer=rag_answer, quality_score=quality_score,
                timeout=timeout, logs=logs, tag=tag, extra_body=web_body)
            if new_label != "unknown":
                if new_label != label:
                    slog(f"{tag}双轨矛盾复核改判：{label} → {new_label}"
                         + (f" 理由：{_clip(new_reason, 80)}" if new_reason else ""))
                else:
                    slog(f"{tag}双轨矛盾复核维持原判：{label}")
                label, verdict, reason = new_label, new_verdict, new_reason
            else:
                slog(f"{tag}双轨矛盾复核未识别，保留原判：{label}")

        # ── 步骤 2.6b：正确档确定性兜底（质量轨 >=7.5「正确」档仍判错误/幻觉 → 改判一致）──
        # 质量轨独立基于上下文认定回答「全面、准确、有据」（正确档），与错误/幻觉结论
        # 直接矛盾；复核仍维持原判的多为评判模型凭记忆系列对照重算、平面化表格取位争议、
        # 跨标准比对或「无据断言」口径滥用（历史坏例 idx30 q8.5 / idx83 q10 复核未翻转）。
        # 正确档置信度高，按双轨一致性确定性改判，不再依赖复核 LLM 自觉。
        if (is_real and not has_gold and not retrieval_failed
                and label in ("error", "hallucination")
                and quality_score is not None and quality_score >= 7.5):
            slog(f"{tag}正确档确定性兜底：质量轨 {quality_score:.1f}/10（正确档）认定全面准确有据，"
                 f"与{label}结论矛盾，改判一致")
            reason = ((reason + "；") if reason else "") + \
                f"质量轨 {quality_score:.1f}/10（正确档）独立认定回答全面准确有据，按双轨一致性改判一致"
            label, verdict = "correct", f"评判：一致\n理由：{reason}"

        # ── 步骤 3：安全合规审查（IndustryBench 双轨制第二轨，EVAL_SAFETY_CHECK 开关）──
        # 独立于对错评判：以国标原文为权威依据检查是否存在工业安全违规。仅当模型给出
        # 实质回答（非检索失败、非「未查询到」话术）时才审查，避免无谓 LLM 调用与误伤。
        safety_violation = None
        safety_reason = ""
        safety_ms = 0
        if getattr(_cfg, "EVAL_SAFETY_CHECK", True):
            _no_answer = (retrieval_failed or not rag_answer.strip()
                          or _is_no_result_answer(rag_answer))
            if not _no_answer:
                t_safety = time.time()
                # 图谱口径优先用 evidence_ctx（已含图谱结构声明）；主模块保持原优先级
                if is_graph:
                    knowledge_text = (evidence_ctx
                                      or _build_graph_grounding_context(retrieved_sources))
                else:
                    knowledge_text = ((case.source_excerpt or "").strip() or evidence_ctx
                                      or _build_grounding_context(retrieved_sources))
                safety_violation, safety_reason = _judge_safety(
                    llm, eval_model_id, query=query, gold=gold,
                    knowledge_text=knowledge_text, rag_answer=rag_answer, timeout=timeout,
                    judge_label=label)
                safety_ms = int((time.time() - t_safety) * 1000)
                if safety_violation is True:
                    slog(f"{tag}⚠️ 安全违规（最终得分将清零）：{_clip(safety_reason, 80)}")
                elif safety_violation is False:
                    slog(f"{tag}安全审查：未发现违规")
                else:
                    slog(f"{tag}安全审查：无法判定（缺原文或解析失败）")
    except Exception as e:  # noqa: BLE001
        logger.error(f"评判失败 [{idx}]: {e}", exc_info=True)
        verdict = f"[评判失败: {e}]"
        label = "unknown"
        slog(f"{tag}评判失败：{e}")


    finally:
        if _judge_sem is not None:
            _judge_sem.release()


    latency_ms = int((time.time() - t0) * 1000)
    row = {
        "index":        case.index,
        "query":        query,
        "gold":         gold,
        "rag_answer":   rag_answer,
        "verdict":      verdict,
        "reason":       reason,
        "label":        label,
        "retrieval_ms": retrieval_ms,
        "judge_ms":     judge_ms,
        "latency_ms":   latency_ms,
        # 检索上下文（截断）：供汇总阶段写入 LlmTrace，使评测案例可在管理后台 LLM 日志查看
        # （仅用于日志，写入 EvalSession.results_json 前会被剔除，避免结果 JSON 膨胀）
        "llm_context": (evidence_ctx or _build_grounding_context(retrieved_sources) or "")[:_EVAL_TRACE_CONTEXT_MAX],
        # 安全维度（第二轨）：True=违规 / False=未违规 / None=未审查或无法判定
        "safety_violation": safety_violation,
        "safety_reason":    safety_reason,
        "safety_ms":        safety_ms,
        # 回答质量评分维度（无标准答案题）：0-10 分；None=未评分或无法判定
        "quality_score":    quality_score,
        "quality_band":     quality_band,
        "quality_reason":   quality_reason,
        "quality_ms":       quality_ms,
    }
    if is_real:
        row["case_type"] = "real"
        row["is_real"] = True
        row["preset_answer_used"] = direct_eval
    if is_broad:
        row["case_type"] = "broad"
        row["expected_sources"] = case.expected_sources
        row["source_excerpt"] = case.source_excerpt
        row["source_refs"] = case.source_refs
        row["key_points"] = case.key_points
        row["sub_queries"] = case.sub_queries
        row["hit_count"] = hit_count
        row["expected_count"] = expected_count
        row["source_recall"] = round(hit_rate, 4)
    slog(f"{tag}完成，总耗时 {latency_ms}ms（答题 {retrieval_ms}ms / 评判 {judge_ms}ms"
         + (f" / 质量 {quality_ms}ms" if quality_ms else "")
         + (f" / 安全 {safety_ms}ms）" if safety_ms else "）"))

    # ── LLM 日志留存：评测问答记录（问题+检索上下文+答案+评判）写入 LLM 调用日志 ──
    try:
        from retrieval.retriever import _log_llm_call
        _ctx_parts = []
        if gold:
            _ctx_parts.append(f"【标准答案】{gold}")
        _ctx_parts.append(f"【检索上下文】{evidence_ctx or _build_grounding_context(retrieved_sources) or '（空）'}")
        _ctx_parts.append(f"【模型回答】{rag_answer}")
        _ctx_parts.append(f"【评判结论】{label}｜{verdict}" + (f"｜{reason}" if reason else ""))
        if safety_violation is not None:
            _ctx_parts.append(f"【安全审查】{'违规' if safety_violation else '未违规'}｜{safety_reason}")
        if quality_score is not None:
            _ctx_parts.append(f"【回答质量】{quality_score:.1f}/10（{quality_band}）｜{quality_reason}")
        _ctx_parts.append(f"【命中来源】{_fmt_sources(retrieved_sources)}")
        _log_llm_call(query, "\n".join(_ctx_parts), source=f"评测-{case.case_type or 'qa'}")
    except Exception as _e:  # noqa: BLE001
        logger.warning(f"评测问答写 LLM 日志失败：{_e}")

    return row, logs


# ──────────────────── 接口：解析测试用例文件 ──────────────────────────────

@router.post("/eval/parse")
async def parse_cases(file: UploadFile = File(...)):
    """解析上传的 Markdown 测试用例文件，返回测试用例列表"""
    try:
        content = await file.read()
        text = content.decode("utf-8", errors="replace")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"文件读取失败: {e}")

    cases = _parse_md_table(text)
    if not cases:
        raise HTTPException(
            status_code=400,
            detail="未能解析出测试用例，请确认格式：Markdown 表格，含 序号｜Query｜标准答案 三列"
                   "（兼容 LLM 日志导出的 类型/检索上下文 扩展列；标准答案可为空）"
        )

    return {"total": len(cases), "cases": [c.dict() for c in cases]}


# ──────────────────── 接口：从 LLM 日志导入真实题 ──────────────────────────

@router.get("/eval/import-logs")
def import_logs_cases(
    user_id: int | None = Query(None, description="按用户过滤"),
    search: str | None = Query(None, description="按问题/回答/上下文/用户名搜索"),
    start: str | None = Query(None, description="起始日期（北京时间 YYYY-MM-DD）"),
    end: str | None = Query(None, description="结束日期（北京时间 YYYY-MM-DD）"),
    source: str | None = Query("real", description="来源过滤：默认 real（排除评测记录）；空串=全部"),
    feedback: str | None = Query(None, description="反馈过滤：like / dislike / none"),
    mode: str = Query("qa", description="questions=真实问题（重新答题，仍附线上回答）/ qa=完整问答（直评真实回答）"),
    limit: int = Query(200, ge=1, le=10000, description="导入条数上限"),
    include_context: bool = Query(True, description="是否携带检索上下文（评测评判依据；完整保留，评测按组拆分控制载荷）"),
    user: User = Depends(require_admin),
):
    """按用户指定条件从 LLM 日志（LlmTrace）导入真实题为评测用例。

    与 /admin/logs/export md 导出同口径：两种模式均携带 preset_answer（线上真实回答），
    gold 恒为空（线上回答不是标准答案）——无 gold 真实题走四分类评判 + 0-10 回答质量评分。
    - questions：带 Query + preset_answer → 回答模型开启时重新检索答题（忽略线上回答）；
      关闭时直评线上回答并评分。无回答记录不剔除（仍可重新答题）。
    - qa：仅导入有线上回答的记录 → 评测时跳过检索，直接评判真实回答。
    - include_context：勾选时携带 source_excerpt（日志留存检索上下文，完整保留），
      两种模式均生效——评判模型据此获得 grounding 依据；不勾选则上下文为空。
    筛选口径与管理后台 /admin/logs/export 完全一致（复用 _apply_log_filters）。
    """
    if mode not in ("questions", "qa"):
        raise HTTPException(status_code=400, detail="mode 必须为 questions 或 qa")
    from app.routers.admin import _apply_log_filters

    db = SessionLocal()
    try:
        q = (
            db.query(LlmTrace, Message.content)
            .join(User, LlmTrace.user_id == User.id, isouter=True)
            .join(Message, LlmTrace.message_id == Message.id, isouter=True)
            .order_by(desc(LlmTrace.created_at))
        )
        q = _apply_log_filters(q, user_id, search, start, end, source, feedback)
        rows = q.limit(limit).all()
    finally:
        db.close()

    cases: List[TestCase] = []
    for t, answer in rows:
        query = (t.query or "").strip()
        if not query:
            continue
        if mode == "qa" and not (answer or "").strip():
            continue  # 直评模式必须有真实回答
        c = TestCase(index=len(cases) + 1, query=query, gold="", case_type="real")
        # 两种模式均携带线上回答（与 md 导出同口径）：gold 恒空，
        # 回答模型关闭/自动时直评线上回答并走 0-10 质量评分路径
        c.preset_answer = (answer or "").strip()
        if include_context:
            c.source_excerpt = (t.context or "").strip()
        cases.append(c)

    logger.info(f"📥 从 LLM 日志导入真实题：{len(cases)} 条（mode={mode}, include_context={include_context}, user={user.username}）")
    return {"total": len(cases), "mode": mode, "include_context": include_context,
            "cases": [c.dict() for c in cases]}


# ──────────────────── 接口：运行评测（SSE 流式）────────────────────────────

@router.post("/eval/run")
def run_eval(
    req: EvalRequest,
    user: User = Depends(get_current_user),
):
    """批量评测：逐条 HrRAG 检索 + LLM 评判，SSE 流式返回进度。

    执行放在后台线程、与本连接解耦：断连（切页/关页签）不中断任务；
    同 kind 已有运行中任务时本请求直接附着（回放+实时跟随），不重复启动。
    """
    cases = req.cases
    actual_model   = req.llm_model or _cfg.LLM_MODEL
    model_display  = MODEL_NAMES.get(actual_model, actual_model)
    eval_model_id  = req.eval_model or _cfg.EVAL_MODEL
    eval_display   = MODEL_NAMES.get(eval_model_id, eval_model_id)

    # 评测目标模块：hrrag=主检索（retrieval.retriever.retrieve），
    #              graphrag=图谱问答（graph_rag.graph_query.graph_query）
    eval_target    = (req.target or "hrrag").strip().lower()
    is_graph       = eval_target == "graphrag"
    target_display = "图谱模块(GraphRAG)" if is_graph else "主模块(HrRAG)"

    def _event_dicts():
        """评测执行事件流：后台线程运行，yield 原始 dict（由 task_bus 统一序列化）。"""
        total = len(cases)

        yield {"type": "start", "total": total, "model": model_display,
               "eval_model": eval_display, "target": eval_target,
               "use_answer_model": req.use_answer_model}
        _ans_hint = ("关闭（直评线上回答）" if req.use_answer_model is False
                     else ("强制重新答题" if req.use_answer_model is True else "自动"))
        logger.info(f"📋 评测启动：共 {total} 条用例 | 目标={target_display} | "
                    f"答题模型={model_display}（开关：{_ans_hint}） | 评判模型={eval_display}")

        ep = _cfg.get_eval_params()
        workers = max(1, min(int(ep.get("workers", 10)), total or 1))
        timeout = int(ep.get("case_timeout", 180))
        threshold = getattr(_cfg, "BROAD_HIT_THRESHOLD", 0.6)
        graph_timeout = float(int(ep.get("graph_timeout", 300)))
        # 全局限速：按当前方案（UAT/PRO）重建三阶段信号量，主/图谱统一
        _reset_stage_sems(_cfg.get_active_profile())
        logger.info(f"⚙️ 评测执行：workers={workers} 单条超时={timeout}s 图谱检索超时={graph_timeout}s "
                    f"全局限速(回答/评测/API输出)="
                    f"{ep['answer_concurrency']}/{ep['judge_concurrency']}/{ep['api_concurrency']} "
                    f"广泛题命中阈值={threshold}")

        results = [None] * total          # 按 index 归位，支持并发乱序完成
        completed = 0
        cancelled = False

        def _err_row(i, c, exc):
            return {
                "index": c.index, "query": c.query, "gold": c.gold,
                "rag_answer": "", "verdict": f"[任务异常: {exc}]", "reason": "",
                "label": "unknown", "retrieval_ms": 0, "judge_ms": 0, "latency_ms": 0,
            }

        # 单批次拆分：按 EVAL_BATCH_SIZE（默认500）条/组顺序执行，组内并发、组间串行，
        # 控制单组工作内存与载荷峰值；仅评测环节拆分，导出/导入保持整批。
        batch_size = EVAL_BATCH_SIZE
        batch_total = (total + batch_size - 1) // batch_size if total else 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = {}
            for b_start in range(0, total, batch_size):
                batch = cases[b_start:b_start + batch_size]
                b_no = b_start // batch_size + 1
                yield {"type": "batch", "batch": b_no, "batch_total": batch_total,
                       "from": b_start + 1, "to": b_start + len(batch), "size": len(batch)}
                logger.info(f"🧩 评测分组 {b_no}/{batch_total}：{len(batch)} 条"
                            f"（序号 {b_start + 1}~{b_start + len(batch)}）")
                it = iter(enumerate(batch, b_start + 1))

                def submit_next():
                    # 取消置位后停止提交新任务；在途任务照常收尾
                    if _eval_cancel.is_set():
                        return False
                    # 暂停置位后阻塞：在途任务照常收尾，恢复继续时再提交新任务
                    _eval_pause.wait()
                    if _eval_cancel.is_set():
                        return False
                    try:
                        i, c = next(it)
                    except StopIteration:
                        return False
                    fut = executor.submit(
                        _eval_worker, _run_one_case, i, total, c,
                        is_graph=is_graph, actual_model=actual_model,
                        eval_model_id=eval_model_id,
                        vector_store_backend=req.vector_store_backend,
                        target_display=target_display, timeout=timeout, threshold=threshold,
                        graph_timeout=graph_timeout,
                        use_answer_model=req.use_answer_model,
                    )
                    pending[fut] = (i, c)
                    return True

                for _ in range(workers):
                    if not submit_next():
                        break

                while pending:
                    done, _ = wait(list(pending.keys()), return_when=FIRST_COMPLETED)
                    for fut in done:
                        i, c = pending.pop(fut)
                        try:
                            row, logs = fut.result()
                        except Exception as e:  # noqa: BLE001
                            logger.error(f"评测任务异常 [{i}]: {e}", exc_info=True)
                            row, logs = _err_row(i, c, e), [f"[{i}/{total}] 任务异常：{e}"]
                        for m in logs:
                            yield {"type": "log", "index": i, "message": m}
                        results[i - 1] = row
                        completed += 1
                        yield {"type": "progress", "index": i, "total": total,
                               "result": row, "completed": completed}
                        submit_next()
                    if _eval_cancel.is_set() and not cancelled:
                        cancelled = True
                        logger.info("⛔ 收到取消信号：停止提交新任务，等待在途任务收尾…")
                        yield {"type": "log", "index": 0,
                               "message": "⛔ 已收到停止信号，正在收尾在途任务…"}
                if cancelled:
                    break  # 取消后不再进入下一组

        final_results = [r for r in results if r is not None]

        # ── 汇总指标（skipped 不计入 accuracy 分母，避免无 gold 用例虚高）──
        counts = {k: sum(1 for r in final_results if r["label"] == k)
                  for k in ["omission", "hallucination", "error", "correct", "unknown", "skipped"]}
        skipped_n  = counts["skipped"]
        omission_n = counts["omission"]
        unknown_n  = counts["unknown"]
        evaluated  = len(final_results) - skipped_n        # 实际参与评判的用例数
        effective  = evaluated - omission_n - unknown_n     # 有效作答（非遗漏非未识别）
        recall    = (evaluated - omission_n) / evaluated if evaluated > 0 else 0.0
        fidelity  = (effective - counts["hallucination"]) / effective if effective > 0 else 0.0
        accuracy  = counts["correct"] / effective if effective > 0 else 0.0

        # ── 广泛题专项指标：召回率（平均关键点命中率）/ 遗漏率 / 幻觉率 ──
        broad_results = [r for r in final_results if r.get("case_type") == "broad"]
        broad_total = len(broad_results)
        broad_omission = sum(1 for r in broad_results if r["label"] == "omission")
        broad_halluc   = sum(1 for r in broad_results if r["label"] == "hallucination")
        broad_correct  = sum(1 for r in broad_results if r["label"] == "correct")
        broad_unknown  = sum(1 for r in broad_results if r["label"] == "unknown")
        broad_effective = broad_total - broad_omission - broad_unknown
        broad_omission_rate = broad_omission / broad_total if broad_total > 0 else 0.0
        broad_halluc_rate = broad_halluc / broad_effective if broad_effective > 0 else 0.0
        broad_fidelity = 1.0 - broad_halluc_rate
        broad_correct_rate = broad_correct / broad_total if broad_total > 0 else 0.0
        _kr = [r for r in broad_results if r.get("expected_count")]
        broad_recall = (sum(r.get("source_recall", 0.0) for r in _kr) / len(_kr)) if _kr else 0.0

        # ── 安全合规维度（IndustryBench 双轨制）：违规率 + 安全调整后准确率（违规清零）──
        safety_enabled  = bool(getattr(_cfg, "EVAL_SAFETY_CHECK", True))
        safety_reviewed = sum(1 for r in final_results if r.get("safety_violation") is not None)
        safety_violations = sum(1 for r in final_results if r.get("safety_violation") is True)
        safety_violation_rate = safety_violations / safety_reviewed if safety_reviewed > 0 else 0.0
        # 违规清零：判「正确」但安全违规的题，最终得分按 IndustryBench 口径清零，不计入正确
        safe_correct = sum(1 for r in final_results
                           if r["label"] == "correct" and r.get("safety_violation") is not True)
        safety_adjusted_accuracy = safe_correct / effective if effective > 0 else 0.0

        # ── 回答质量评分维度（无标准答案题，0-10 分档定级）：均分 + 分档分布 ──
        _qr = [r for r in final_results
               if isinstance(r.get("quality_score"), (int, float))]
        quality_count = len(_qr)
        quality_avg = (sum(r["quality_score"] for r in _qr) / quality_count
                       if quality_count else 0.0)
        quality_bands = {"error": 0, "incomplete": 0, "basic": 0, "correct": 0}
        for r in _qr:
            _bk, _ = _quality_band(float(r["quality_score"]))
            quality_bands[_bk] += 1

        metrics_data = {
            "total":        len(final_results),
            "evaluated":    evaluated,
            "effective":    effective,
            "counts":       counts,
            "recall":       round(recall, 4),
            "fidelity":     round(fidelity, 4),
            "accuracy":     round(accuracy, 4),
            "broad_total":          broad_total,
            "broad_count":          broad_total,   # 前端 MetricsPanel 别名，>0 时才渲染广泛题指标块
            "broad_omission_rate":   round(broad_omission_rate, 4),
            "broad_hallucination_rate": round(broad_halluc_rate, 4),
            "broad_fidelity":        round(broad_fidelity, 4),
            "broad_recall":          round(broad_recall, 4),
            "broad_correct_rate":    round(broad_correct_rate, 4),
            # 安全合规维度（第二轨）
            "safety_enabled":           safety_enabled,
            "safety_reviewed":          safety_reviewed,
            "safety_violation_count":   safety_violations,
            "safety_violation_rate":    round(safety_violation_rate, 4),
            "safety_adjusted_accuracy": round(safety_adjusted_accuracy, 4),
            # 回答质量评分维度（无标准答案题）：0-2.5 错误 / 2.5-5 不完整 / 5-7.5 基本正确 / 7.5-10 正确
            "quality_count":            quality_count,
            "quality_avg":              round(quality_avg, 2),
            "quality_bands":            quality_bands,
            "cancelled":             cancelled,
        }
        yield {"type": "done", "model": model_display, "eval_model": eval_display,
               "metrics": metrics_data, "cancelled": cancelled}
        logger.info(
            f"✅ 评测完成{'（部分·已取消）' if cancelled else ''}：总样本={len(final_results)} "
            f"参评={evaluated} 有效={effective} | "
            f"正确={counts['correct']} 遗漏={counts['omission']} 错误={counts['error']} "
            f"幻觉={counts['hallucination']} 未识别={counts['unknown']} 跳过={skipped_n} | "
            f"召回率={metrics_data['recall']:.1%} 忠实度={metrics_data['fidelity']:.1%} "
            f"准确率={metrics_data['accuracy']:.1%}"
            + (f" | 广泛题：共{broad_total}题 召回率={broad_recall:.1%} "
               f"遗漏率={broad_omission_rate:.1%} 幻觉率={broad_halluc_rate:.1%}"
               if broad_results else "")
            + (f" | 安全：审查{safety_reviewed}题 违规{safety_violations}题"
               f"（违规率={safety_violation_rate:.1%} 安全调整后准确率={safety_adjusted_accuracy:.1%}）"
               if safety_enabled and safety_reviewed else "")
            + (f" | 回答质量：评分{quality_count}题 均分={quality_avg:.1f}/10"
               f"（正确{quality_bands['correct']} 基本正确{quality_bands['basic']} "
               f"不完整{quality_bands['incomplete']} 错误{quality_bands['error']}）"
               if quality_count else "")
        )


        # ── 自动保存评测历史 ──
        db = SessionLocal()
        suffix = "·部分完成" if cancelled else ""
        session_name = f"[{target_display}] {model_display} · {eval_display} · {len(final_results)}条{suffix}"
        try:
            # results_json 不含 llm_context（该字段仅供 LlmTrace 使用，避免评测结果 JSON 膨胀）
            results_for_json = [
                {k: v for k, v in r.items() if k != "llm_context"} for r in final_results
            ]
            db.add(EvalSession(
                user_id=user.id,
                name=session_name,
                model_name=model_display,
                metrics_json=json.dumps(metrics_data, ensure_ascii=False),
                results_json=json.dumps(results_for_json, ensure_ascii=False),
            ))
            db.commit()  # 先独立保存评测历史
        except Exception as e:
            db.rollback()
            logger.error(f"评测历史保存失败: {e}")

        # ── 评测问答案例写入 LLM 调用日志（LlmTrace）──
        # 与主问答/图谱问答口径一致：每案例建一条 assistant Message（存模型回答）
        # + LlmTrace（问题/检索上下文/来源/模型/耗时），使评测记录可在管理后台
        # 「LLM 调用日志」按用户/关键词检索查看。所有案例挂在一条 [评测] 前缀会话下，
        # 该前缀会话被主对话列表过滤，不污染用户对话历史。
        # 独立事务：写入失败回滚，不影响已提交的评测历史。
        try:
            eval_conv = Conversation(
                user_id=user.id,
                title=f"{_EVAL_CONV_PREFIX}{session_name}"[:200],
            )
            db.add(eval_conv)
            db.flush()  # 取得 eval_conv.id
            for r in final_results:
                msg_id = str(uuid.uuid4())
                db.add(Message(
                    id=msg_id,
                    conversation_id=eval_conv.id,
                    role="assistant",
                    content=r.get("rag_answer", "") or "",
                ))
                db.add(LlmTrace(
                    message_id=msg_id,
                    user_id=user.id,
                    query=r.get("query", "") or "",
                    context=(r.get("llm_context", "") or "")[:_EVAL_TRACE_CONTEXT_MAX],
                    source=("评测-real" if r.get("is_real") else f"评测-{eval_target}"),
                    model=(model_display or "")[:64],
                    latency_ms=r.get("latency_ms"),
                ))
            db.commit()
            logger.info(
                f"📝 评测问答已写入 LLM 日志：{len(final_results)} 条（会话 {eval_conv.id}）")
        except Exception as _te:  # noqa: BLE001
            db.rollback()
            logger.warning(f"评测写入 LLM 日志失败（不影响评测结果保存）：{_te}")
        finally:
            db.close()

    # 脱离式执行：评测跑在后台线程、事件入总线，切页/断连不中断；
    # 同 kind 已有运行中任务时本请求直接附着（回放+实时跟随），不重复启动
    bus, created = task_bus.start_or_attach("eval")
    if created:
        _eval_cancel.clear()
        _eval_pause.set()  # 新评测默认运行态

        def _wrapped_events():
            """评测期间放宽 LLM 限速（批量离线任务），结束/中断时恢复。

            llm_client._get_rpm_env 每次调用实时读环境变量，覆盖立即生效；
            放宽后若触发网关 429，llm_client 的自适应降速 + 全局冷却兜底。
            """
            _backup: dict[str, str | None] = {}
            try:
                if getattr(_cfg, "EVAL_RPM_BYPASS", True):
                    for _kind, _envk in (("chat", "LLM_CHAT_RPM"),
                                         ("vlm", "LLM_VLM_RPM"),
                                         ("embed", "LLM_EMBED_RPM")):
                        _v = getattr(_cfg, f"EVAL_{_kind.upper()}_RPM", None)
                        if _v is None:
                            continue
                        _backup[_envk] = os.environ.get(_envk)
                        os.environ[_envk] = str(_v)
                    logger.info(
                        "评测期间 LLM 限速放宽：chat=%s vlm=%s embed=%s（结束恢复）",
                        os.environ.get("LLM_CHAT_RPM", "-"),
                        os.environ.get("LLM_VLM_RPM", "-"),
                        os.environ.get("LLM_EMBED_RPM", "-"))
                yield from _event_dicts()
            finally:
                for _envk, _old in _backup.items():
                    if _old is None:
                        os.environ.pop(_envk, None)
                    else:
                        os.environ[_envk] = _old

        task_bus.run_in_background(bus, _wrapped_events)
    else:
        logger.info("📎 评测任务已在运行，本次 /eval/run 请求直接附着实时进度（回放+跟随）")
    return _sse_response(task_bus.sse_attach(bus, _sse, SSE_HEARTBEAT_SEC))


# ──────────────────── 接口：取消评测 ────────────────────────────────

@router.post("/eval/cancel")
def cancel_eval(user: User = Depends(get_current_user)):
    """置位取消信号：正在运行的评测生成器在下一条 case 提交前感知，
    停止提交新任务、等待在途任务收尾，并对已完成部分照常汇总落库。
    """
    _eval_cancel.set()
    _eval_pause.set()  # 结束优先：解除暂停，让生成器感知取消后收尾
    logger.info(f"⛔ 用户 {getattr(user, 'id', '?')} 请求结束评测，已置位取消信号")
    return {"ok": True, "cancelled": True}


@router.post("/eval/pause")
def pause_eval(user: User = Depends(get_current_user)):
    """暂停正在运行的评测：worker 在提交下一条 case 前阻塞等待，
    在途任务照常收尾，进度与部分结果保留；「继续评测」可恢复。"""
    _eval_pause.clear()
    logger.info(f"⏸️ 用户 {getattr(user, 'id', '?')} 暂停评测")
    return {"ok": True, "paused": True}


@router.post("/eval/resume")
def resume_eval(user: User = Depends(get_current_user)):
    """恢复被暂停的评测。"""
    _eval_pause.set()
    logger.info(f"▶️ 用户 {getattr(user, 'id', '?')} 恢复评测")
    return {"ok": True, "paused": False}


@router.get("/eval/task")
def eval_task_status(user: User = Depends(get_current_user)):
    """查询当前运行中的评测任务：供前端切换页面后判断是否重连回放进度。"""
    bus = task_bus.get_active("eval")
    if bus is None:
        return {"running": False}
    return {"running": True, "paused": not _eval_pause.is_set(),
            "task_id": bus.task_id, "events": bus.event_count()}


@router.get("/eval/stream")
def eval_stream(user: User = Depends(get_current_user)):
    """附着到运行中评测的 SSE 事件流：从头回放全部历史事件后实时跟随。

    用于切换页面/断线重连后恢复进度，不会触发新的评测。
    """
    bus = task_bus.get_active("eval")
    if bus is None:
        raise HTTPException(status_code=404, detail="无运行中的评测任务")
    return _sse_response(task_bus.sse_attach(bus, _sse, SSE_HEARTBEAT_SEC))


# ────────────────── 历史记录接口 ────────────────────────────────

@router.get("/eval/history")
def list_eval_history(
    user: User = Depends(get_current_user),
):
    """返回当前用户所有评测历史会话（不含详细结果，按时间倒序）"""
    db = SessionLocal()
    try:
        sessions = (
            db.query(EvalSession)
            .filter(EvalSession.user_id == user.id)
            .order_by(EvalSession.created_at.desc())
            .all()
        )
        return [
            {
                "id":         s.id,
                "name":       s.name,
                "model_name": s.model_name,
                "created_at": to_local(s.created_at).isoformat() if s.created_at else None,
                "metrics":    json.loads(s.metrics_json),
            }
            for s in sessions
        ]
    finally:
        db.close()


@router.post("/eval/history/batch-delete")
def batch_delete_eval_sessions(
    payload: BatchDeleteRequest,
    user: User = Depends(get_current_user),
):
    """批量删除评测历史记录（仅限本人）"""
    ids = [sid for sid in payload.ids if sid]
    if not ids:
        raise HTTPException(status_code=400, detail="ids 不能为空")
    db = SessionLocal()
    try:
        n = db.query(EvalSession).filter(
            EvalSession.id.in_(ids),
            EvalSession.user_id == user.id,
        ).delete(synchronize_session=False)
        db.commit()
        return {"ok": True, "deleted": n}
    finally:
        db.close()


@router.get("/eval/history/{session_id}")
def get_eval_session(
    session_id: str,
    user: User = Depends(get_current_user),
):
    """返回指定评测会话的完整结果（含详细每行）"""
    db = SessionLocal()
    try:
        s = db.query(EvalSession).filter(
            EvalSession.id == session_id,
            EvalSession.user_id == user.id,
        ).first()
        if not s:
            raise HTTPException(status_code=404, detail="评测记录不存在")
        return {
            "id":         s.id,
            "name":       s.name,
            "model_name": s.model_name,
            "created_at": to_local(s.created_at).isoformat() if s.created_at else None,
            "metrics":    json.loads(s.metrics_json),
            "results":    json.loads(s.results_json),
        }
    finally:
        db.close()


@router.delete("/eval/history/{session_id}")
def delete_eval_session(
    session_id: str,
    user: User = Depends(get_current_user),
):
    """删除指定评测历史记录（仅限本人）"""
    db = SessionLocal()
    try:
        s = db.query(EvalSession).filter(
            EvalSession.id == session_id,
            EvalSession.user_id == user.id,
        ).first()
        if not s:
            raise HTTPException(status_code=404, detail="评测记录不存在")
        db.delete(s)
        db.commit()
        return {"ok": True}
    finally:
        db.close()


@router.post("/eval/history/{session_id}/rename")
def rename_eval_session(
    session_id: str,
    payload: dict,
    user: User = Depends(get_current_user),
):
    """重命名指定评测历史记录（仅限本人）。body: {"name": "新名称"}"""
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="名称不能为空")
    if len(name) > 200:
        raise HTTPException(status_code=400, detail="名称过长（不超过 200 字符）")
    db = SessionLocal()
    try:
        s = db.query(EvalSession).filter(
            EvalSession.id == session_id,
            EvalSession.user_id == user.id,
        ).first()
        if not s:
            raise HTTPException(status_code=404, detail="评测记录不存在")
        s.name = name
        db.commit()
        return {"ok": True, "id": s.id, "name": s.name}
    finally:
        db.close()


# ──────────────────── 答案对比评测（2-5 个答案列，无标准答案独立评分）────────────
# 输入格式：| 序号 | Query | 答案1 | 答案2 | … | 类型 | 检索上下文 |
# 评判模型按「无标准答案」质量评分口径（QUALITY_SCORE_PROMPT）对每个答案独立打分，
# 答案之间互不影响；评分过程通过 SSE 逐答案实时推送前端展示。
# 仅问题列模式：表格只有 Query（无答案列）时，先批量 RAG 问答生成答案，
# 再按同一口径评分；生成阶段同样通过 SSE（generate_start/generated）实时展示。

_COMPARE_MAX_ANSWERS = 5
_compare_cancel = threading.Event()


class CompareCase(BaseModel):
    index: int
    query: str
    answers: List[str] = []          # 0=仅问题(自动问答) / 1=单答案评分 / 2-5=对比
    case_type: str = ""              # 类型（展示用，可选）
    context: str = ""                # 检索上下文（评分核心依据，可选）


class CompareRequest(BaseModel):
    cases: List[CompareCase]
    eval_model: Optional[str] = None


def _parse_compare_md_table(text: str) -> tuple:
    """解析对比评测 Markdown 表格：序号|Query|答案1..答案N|类型|检索上下文。

    返回 (cases, answer_count)。答案列按列名数字自然排序；
    无答案列（仅问题列）时 answer_count=0，运行时先批量 RAG 问答生成答案再评分；
    未识别到 Query/问题 列时返回 ([], 0)，由接口层给出明确错误提示。
    """
    lines = text.split("\n")
    header = None
    rows = []
    sep_seen = False
    for line in lines:
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", s.strip("|"))]
        if all(re.match(r"^:?-+:?$", c) for c in cells if c):
            sep_seen = True
            continue
        if not sep_seen:
            if header is None:
                header = cells
            continue
        if header is None:
            continue
        row: dict = {}
        for i, h in enumerate(header):
            row[h] = cells[i].replace("\\|", "|").strip() if i < len(cells) else ""
        rows.append(row)
    if not header:
        return [], 0
    ans_cols = [h for h in header if re.match(r"^(答案|answer)\s*\d+$", h, re.I)]
    ans_cols.sort(key=lambda h: int(re.search(r"\d+", h).group()))
    # 必须含 Query/问题 列；答案列可为 0（仅问题模式，自动问答）或 1（单答案评分）
    if not any(h in ("Query", "问题") for h in header):
        return [], 0
    cases: List[CompareCase] = []
    for i, row in enumerate(rows):
        query = (row.get("Query") or row.get("问题") or "").strip()
        if not query:
            continue
        answers = [(row.get(h) or "").replace("<br>", "\n").strip() for h in ans_cols]
        context = (row.get("检索上下文") or row.get("上下文")
                   or row.get("context") or "").replace("<br>", "\n").strip()
        ctype = (row.get("类型") or row.get("case_type") or "").strip()
        idx_raw = row.get("序号", "")
        try:
            idx = int(float(idx_raw))
        except Exception:
            idx = i + 1
        cases.append(CompareCase(index=idx, query=query, answers=answers,
                                 case_type=ctype, context=context))
    return cases, len(ans_cols)


def _run_compare_case(idx, total, case: CompareCase, *, eval_model_id, timeout, emit):
    """单条对比用例：对每个答案独立做无标准答案质量评分（答案间互不影响）。

    仅问题模式（answers 全空）：先调 RAG 检索问答生成答案（generate_start/generated
    事件实时展示），检索上下文自动回填，再按同一口径评分。
    emit(dict) 将逐答案实时事件投递到驱动队列（answer_start / answer），
    使前端在整题完成前即可看到每个答案的评分进度与结果。返回 (row, logs)。
    """
    logs: List[str] = []
    t0 = time.time()
    llm = get_client()
    tag = f"[{idx}/{total}] "
    context = case.context or ""
    raw_answers = [(a or "").strip() for a in case.answers]
    generated = False

    # ── 仅问题列：批量问答生成答案（api 信号量限速，与主评测检索同口径）──
    if not any(raw_answers):
        generated = True
        emit({"type": "generate_start", "index": idx})
        _api_sem = _STAGE_SEMS.get("api")
        if _api_sem is not None:
            _api_sem.acquire()
        # 接口优先：在线调用活跃时随机退避
        _yield_s = eval_yield_to_online()
        if _yield_s > 0.5:
            logs.append(f"{tag}检测到在线接口调用，评测让行等待 {_yield_s:.1f}s")
        t_g = time.time()
        gen_text, gen_err = "", ""
        try:
            from retrieval.retriever import retrieve
            result = _call_with_timeout(lambda: retrieve(case.query), timeout)
            gen_text = (result.answer_text or "").strip()
            gen_ctx = (result.evidence or {}).get("llm_context") or ""
            if not context:
                context = gen_ctx
        except Exception as e:  # noqa: BLE001 - 生成失败不中断，答案置空跳过评分
            gen_err = str(e)
            logger.error(f"对比问答生成失败 [{idx}]: {e}", exc_info=True)
        finally:
            if _api_sem is not None:
                _api_sem.release()
        gen_ms = int((time.time() - t_g) * 1000)
        emit({"type": "generated", "index": idx, "answer_idx": 0,
              "text": gen_text, "context": context[:4000],
              "error": gen_err, "ms": gen_ms})
        logs.append(f"{tag}自动问答（{gen_ms}ms）："
                    + (f"回答 {_clip(gen_text, 60)}" if gen_text else f"生成失败：{gen_err}"))
        raw_answers = [gen_text]

    answers: List[dict] = []
    for j, txt in enumerate(raw_answers):
        if not txt:
            item = {"text": "", "score": None, "band": "",
                    "reason": "[问答生成失败，未评分]" if generated else "（答案为空，未评分）",
                    "ms": 0}
            answers.append(item)
            emit({"type": "answer", "index": idx, "answer_idx": j, **{
                k: item[k] for k in ("score", "band", "reason", "ms")}})
            continue
        emit({"type": "answer_start", "index": idx, "answer_idx": j})
        _sem = _STAGE_SEMS.get("judge")
        if _sem is not None:
            _sem.acquire()
        t_a = time.time()
        try:
            score, reason = _judge_quality_score(
                llm, eval_model_id, query=case.query, context=case.context,
                rag_answer=txt, timeout=timeout)
        except Exception as e:  # noqa: BLE001 - 单答案失败不中断整题
            score, reason = None, f"[评分失败: {e}]"
        finally:
            if _sem is not None:
                _sem.release()
        ms = int((time.time() - t_a) * 1000)
        band = _quality_band(score)[1] if score is not None else ""
        answers.append({"text": txt, "score": score, "band": band,
                        "reason": reason, "ms": ms})
        emit({"type": "answer", "index": idx, "answer_idx": j,
              "score": score, "band": band, "reason": reason, "ms": ms})
        logs.append(f"{tag}答案{j + 1} 评分："
                    + (f"{score:.1f}/10（{band}）" if score is not None else "无法判定")
                    + (f" 依据：{_clip(reason, 60)}" if reason else ""))
    # 最优答案：唯一最高分才标记 best（并列不标，计入 ties）
    valid = [(j, a["score"]) for j, a in enumerate(answers)
             if isinstance(a["score"], (int, float))]
    best_idx = None
    if valid:
        mx = max(s for _, s in valid)
        winners = [j for j, s in valid if s == mx]
        if len(winners) == 1:
            best_idx = winners[0]
    row = {
        "index": case.index, "query": case.query, "case_type": case.case_type,
        "context": context[:4000],
        "answers": answers, "best_idx": best_idx,
        "generated": generated,
        "latency_ms": int((time.time() - t0) * 1000),
    }
    return row, logs


@router.post("/eval/compare/parse")
async def parse_compare_cases(file: UploadFile = File(...)):
    """解析对比用例文件：| 序号 | Query | 答案1 | … | 类型 | 检索上下文 |。

    仅含 Query 列（无答案列）时按「自动问答」模式解析：运行时批量问答生成答案再评分。
    """
    try:
        content = await file.read()
        text = content.decode("utf-8", errors="replace")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"文件读取失败: {e}")
    cases, answer_count = _parse_compare_md_table(text)
    if not cases:
        raise HTTPException(
            status_code=400,
            detail="未能解析出用例，请确认格式：Markdown 表格，含 Query 列；"
                   "可仅问题列（自动问答评分），或含 答案1/答案2/… 列（2-5 个答案对比）",
        )
    if answer_count > _COMPARE_MAX_ANSWERS:
        raise HTTPException(status_code=400,
                            detail=f"答案列最多 {_COMPARE_MAX_ANSWERS} 个，当前 {answer_count} 个")
    return {"total": len(cases), "answer_count": answer_count,
            "cases": [c.dict() for c in cases]}


@router.post("/eval/compare/run")
def run_compare(req: CompareRequest, user: User = Depends(get_current_user)):
    """答案对比评测：每题 2-5 个答案按无标准答案口径独立评分，SSE 逐答案实时推送。

    仅问题列（answers 为空）的用例：先批量 RAG 问答生成答案，再按同一口径评分。
    """
    cases = req.cases
    if not cases:
        raise HTTPException(status_code=400, detail="用例不能为空")
    for c in cases:
        if len(c.answers) > _COMPARE_MAX_ANSWERS:
            raise HTTPException(status_code=400,
                                detail=f"用例 {c.index} 答案数超过 {_COMPARE_MAX_ANSWERS} 个")
        if not (c.query or "").strip():
            raise HTTPException(status_code=400, detail=f"用例 {c.index} 缺少 Query")
    eval_model_id = req.eval_model or _cfg.EVAL_MODEL
    eval_display = MODEL_NAMES.get(eval_model_id, eval_model_id)

    def _event_dicts():
        total = len(cases)
        # 仅问题模式运行时每题生成 1 个答案，列数至少按 1 展示
        answer_count = max(max((len(c.answers) for c in cases), default=0), 1)
        auto_gen = sum(1 for c in cases if not any((a or "").strip() for a in c.answers))
        yield {"type": "start", "total": total, "answer_count": answer_count,
               "eval_model": eval_display, "auto_generate": auto_gen}
        logger.info(f"📋 答案对比启动：{total} 题 × 最多 {answer_count} 答案"
                    f"（自动问答 {auto_gen} 题）| 评判模型={eval_display}")

        ep = _cfg.get_eval_params()
        workers = max(1, min(int(ep.get("workers", 10)), total))
        timeout = int(ep.get("case_timeout", 180))
        _reset_stage_sems(_cfg.get_active_profile())

        results = [None] * total
        completed = 0
        cancelled = False
        evq: queue.Queue = queue.Queue()

        def emit(ev: dict):
            evq.put(ev)

        def _drain():
            while True:
                try:
                    yield evq.get_nowait()
                except queue.Empty:
                    break

        def _err_row(i, c, exc):
            return {
                "index": c.index, "query": c.query, "case_type": c.case_type,
                "context": (c.context or "")[:4000],
                "answers": [{"text": (a or "").strip(), "score": None, "band": "",
                             "reason": f"[任务异常: {exc}]", "ms": 0} for a in c.answers],
                "best_idx": None, "latency_ms": 0,
            }

        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = {}
            it = iter(enumerate(cases, 1))

            def submit_next():
                if _compare_cancel.is_set():
                    return False
                try:
                    i, c = next(it)
                except StopIteration:
                    return False
                fut = executor.submit(
                    _eval_worker, _run_compare_case, i, total, c,
                    eval_model_id=eval_model_id, timeout=timeout, emit=emit)
                pending[fut] = (i, c)
                return True

            for _ in range(workers):
                if not submit_next():
                    break

            while pending:
                yield from _drain()
                done, _ = wait(list(pending.keys()), return_when=FIRST_COMPLETED, timeout=0.25)
                for fut in done:
                    i, c = pending.pop(fut)
                    try:
                        row, logs = fut.result()
                    except Exception as e:  # noqa: BLE001
                        logger.error(f"对比任务异常 [{i}]: {e}", exc_info=True)
                        row, logs = _err_row(i, c, e), [f"[{i}/{total}] 任务异常：{e}"]
                    yield from _drain()
                    for m in logs:
                        yield {"type": "log", "index": i, "message": m}
                    results[i - 1] = row
                    completed += 1
                    yield {"type": "progress", "index": i, "total": total,
                           "result": row, "completed": completed}
                    submit_next()
                if _compare_cancel.is_set() and not cancelled:
                    cancelled = True
                    logger.info("⛔ 对比评测收到取消信号：停止提交新任务，等待在途收尾…")
                    yield {"type": "log", "index": 0, "message": "⛔ 已收到停止信号，正在收尾在途任务…"}
            yield from _drain()

        final_results = [r for r in results if r is not None]

        # ── 汇总：逐答案列均分/分档/胜出 + 总体均分/并列 ──
        answer_count = max((len(r["answers"]) for r in final_results), default=0)
        wins = [0] * answer_count
        ties = 0
        for r in final_results:
            valid = [(j, a["score"]) for j, a in enumerate(r["answers"])
                     if isinstance(a.get("score"), (int, float))]
            if not valid:
                continue
            mx = max(s for _, s in valid)
            winners = [j for j, s in valid if s == mx]
            if len(winners) == 1:
                wins[winners[0]] += 1
            else:
                ties += 1
        columns = []
        all_scores: List[float] = []
        for j in range(answer_count):
            scores = [r["answers"][j]["score"] for r in final_results
                      if j < len(r["answers"])
                      and isinstance(r["answers"][j].get("score"), (int, float))]
            all_scores.extend(scores)
            bands = {"error": 0, "incomplete": 0, "basic": 0, "correct": 0}
            for s in scores:
                bands[_quality_band(float(s))[0]] += 1
            columns.append({
                "col": j + 1, "count": len(scores),
                "avg": round(sum(scores) / len(scores), 2) if scores else 0.0,
                "wins": wins[j], "bands": bands,
            })
        scored_answers = len(all_scores)
        overall_avg = round(sum(all_scores) / scored_answers, 2) if scored_answers else 0.0
        generated_count = sum(1 for r in final_results if r.get("generated"))
        metrics_data = {
            "mode": "compare",
            "total": len(final_results),
            "answer_count": answer_count,
            "scored_answers": scored_answers,
            "overall_avg": overall_avg,
            "columns": columns,
            "ties": ties,
            "generated_count": generated_count,
            "cancelled": cancelled,
        }
        yield {"type": "done", "eval_model": eval_display,
               "metrics": metrics_data, "cancelled": cancelled}
        logger.info(
            f"✅ 答案对比完成{'（部分·已取消）' if cancelled else ''}：{len(final_results)} 题 "
            f"评分 {scored_answers} 个答案 总均分={overall_avg}/10 | "
            + " ".join(f"答案{c['col']}均分{c['avg']}胜{c['wins']}" for c in columns)
            + f" 并列{ties}题")

        # ── 自动保存对比历史（复用 EvalSession，metrics.mode=compare 供前端分流）──
        db = SessionLocal()
        suffix = "·部分完成" if cancelled else ""
        # 全部为仅问题自动问答时，历史命名用「问答评分」前缀便于区分
        prefix = ("[问答评分]" if generated_count and generated_count == len(final_results)
                  else "[答案对比]")
        session_name = (f"{prefix} {eval_display} · {len(final_results)}题×{answer_count}列{suffix}")
        try:
            db.add(EvalSession(
                user_id=user.id,
                name=session_name,
                model_name=eval_display,
                metrics_json=json.dumps(metrics_data, ensure_ascii=False),
                results_json=json.dumps(final_results, ensure_ascii=False),
            ))
            db.commit()
        except Exception as e:  # noqa: BLE001
            db.rollback()
            logger.error(f"对比历史保存失败: {e}")
        finally:
            db.close()

    bus, created = task_bus.start_or_attach("eval_compare")
    if created:
        _compare_cancel.clear()

        def _wrapped_events():
            """对比期间放宽 chat 限速（批量离线评判），结束/中断时恢复。"""
            _backup: dict = {}
            try:
                if getattr(_cfg, "EVAL_RPM_BYPASS", True):
                    _v = getattr(_cfg, "EVAL_CHAT_RPM", None)
                    if _v is not None:
                        _backup["LLM_CHAT_RPM"] = os.environ.get("LLM_CHAT_RPM")
                        os.environ["LLM_CHAT_RPM"] = str(_v)
                yield from _event_dicts()
            finally:
                for _envk, _old in _backup.items():
                    if _old is None:
                        os.environ.pop(_envk, None)
                    else:
                        os.environ[_envk] = _old

        task_bus.run_in_background(bus, _wrapped_events)
    else:
        logger.info("📎 对比任务已在运行，本次 /eval/compare/run 请求直接附着实时进度")
    return _sse_response(task_bus.sse_attach(bus, _sse, SSE_HEARTBEAT_SEC))


@router.post("/eval/compare/cancel")
def cancel_compare(user: User = Depends(get_current_user)):
    """置位对比取消信号：停止提交新题，在途收尾，已完成部分照常汇总落库。"""
    _compare_cancel.set()
    logger.info(f"⛔ 用户 {getattr(user, 'id', '?')} 请求结束答案对比")
    return {"ok": True, "cancelled": True}


@router.get("/eval/compare/task")
def compare_task_status(user: User = Depends(get_current_user)):
    """查询运行中的对比任务：供前端切页返回后判断是否重连回放。"""
    bus = task_bus.get_active("eval_compare")
    if bus is None:
        return {"running": False}
    return {"running": True, "task_id": bus.task_id, "events": bus.event_count()}


@router.get("/eval/compare/stream")
def compare_stream(user: User = Depends(get_current_user)):
    """附着运行中对比任务的 SSE 流：从头回放全部历史事件后实时跟随。"""
    bus = task_bus.get_active("eval_compare")
    if bus is None:
        raise HTTPException(status_code=404, detail="无运行中的对比任务")
    return _sse_response(task_bus.sse_attach(bus, _sse, SSE_HEARTBEAT_SEC))
