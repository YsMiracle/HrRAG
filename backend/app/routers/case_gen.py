"""评测用例生成路由 — 从知识库抽样表格/条款，自动生成 QA 测试用例

表格题：纯数据提取（主键行 × 目标列 → 问句 + 单元格答案），零幻觉风险
条款题：LLM 照条款原文出题，答案严格摘录自原文
选项 with_std_tag：问题是否携带【标准编号】标号；关闭后启用跨标准去歧义
（同题撞号、同条件异值均丢弃），保证无标号时问题/答案依然唯一正确
选项 broad_mode：广泛题模式 — 按「品类×属性」抽样出无标准答案的广泛题，
仅记录 expected_sources（预期来源），用于后续来源召回率评测
输出格式与 /eval/parse 兼容的 Markdown 表格（序号｜Query｜标准答案）
"""
from __future__ import annotations

import json
import logging
import queue
import random
import re
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from api.llm_client import get_client
from app.database import SessionLocal
from app.deps import get_current_user
from app.models import GenSession, User, to_local
from app.routers import task_bus
import config as _cfg

logger = logging.getLogger(__name__)
router = APIRouter(tags=["eval"])

BROAD_GEN_PARALLEL_WORKERS = max(1, min(int(getattr(_cfg, "BROAD_GEN_PARALLEL_WORKERS", 8)), 16))

# ──────────────────── 用例生成「数量补足」策略参数 ────────────────────────────
# 目标：设定表格 T / 条款 C / 广泛 B 条时，实际产出「合格」题数尽量达标——质检丢弃
# 的题由候选池持续补足；广泛题不足时追加基础题扩充融合池；表格/条款设为 0 也不影响
# 广泛题生成（内部自动生成基础题供融合，但不计入对外基础题数）。
TABLE_CANDIDATE_CAP = 5000   # 表格题候选池上限（实际受表格 buckets 组合数限制，纯规则不调 LLM）
POOL_PER_BROAD      = 3      # 每道广泛题预备的同组基础题数（含融合失败/质检丢弃余量）
MAX_BROAD_ROUNDS    = 6      # 广泛题不足时「追加基础题→再融合」的最大迭代轮数
REFILL_STEP         = 12     # 每轮追加的基础题合格目标数

# SSE 心跳间隔（秒）：无标号 + 广泛题场景下，基础题补足阶段需海量 LLM 出题/质检，
# 期间可能长时间无事件产出；主生成器每 SSE_HEARTBEAT_SEC 秒发送一次注释行保活，
# 防止 Vite 代理/浏览器/网关因连接空闲超时断开而报 network error。
SSE_HEARTBEAT_SEC   = 15.0

# ──────────────────── 条款出题 Prompt ─────────────────────────────────────

CLAUSE_QA_PROMPT = """你是 PVC-U 国标问答测试用例出题专家。下面是一段国标条款原文：
【{std_code} 条款 {clause_id}】{title}
{text}

请根据这段原文出 1 道问答题，要求：
1. 问题必须能仅凭这段原文回答；
2. 问题要像真实用户的自然提问，只需用【{std_code}】带出标准语境，
   例如「【{std_code}】对……有什么要求？」；禁止出现条款号、表号、页码等位置信息；
3. 答案必须从原文摘取核心内容（可精简改写），禁止添加原文没有的任何信息；
4. 严格两行输出，禁止输出其他内容：
问题：X
答案：Y"""

# JSON 版条款出题（few-shot）：结构化输出提高解析成功率，替代「严格两行」格式
CLAUSE_QA_PROMPT_JSON = """你是 PVC-U 国标问答测试用例出题专家。下面是一段国标条款原文：
【{std_code} 条款 {clause_id}】{title}
{text}

请根据这段原文出 1 道问答题，要求：
1. 问题必须能仅凭这段原文回答；
2. 问题要像真实用户的自然提问，只需用【{std_code}】带出标准语境，
   例如「【{std_code}】对……有什么要求？」；禁止出现条款号、表号、页码等位置信息；
3. 答案必须从原文摘取核心内容（可精简改写），禁止添加原文没有的任何信息；
4. 只输出一个 JSON 对象，禁止输出任何其他文字或 markdown。

示例：
【GB/T 10002.1-2023 条款 6.5】外观
管材内外壁应光滑、平整，无气泡、裂口、脱皮和明显的痕纹。
输出：{{"question":"【GB/T 10002.1-2023】对管材外观有什么要求？","answer":"管材内外壁应光滑、平整，无气泡、裂口、脱皮和明显的痕纹。"}}"""

# JSON 版无标号出题（few-shot）：问题/答案均不得携带标准编号等文档标识
CLAUSE_QA_PROMPT_NOTAG_JSON = """你是 PVC-U 国标问答测试用例出题专家。下面是一段国标条款原文：
【{std_code} 条款 {clause_id}】{title}
{text}

请根据这段原文出 1 道问答题，要求：
1. 问题必须能仅凭这段原文回答；
2. 问题要像真实用户带着业务场景的完整提问，**必须包含足够的信息量**：
   - 产品对象语境（产品名称/品类 + 对象 + 属性，如「给水用硬聚氯乙烯（PVC-U）管材的……」「PVC-U 给水管材的……」）；
   - 条件/场景/适用范围（如试验条件、规格、使用场景）与期望回答的细节；
   - 问题可用 1~2 个短句（可带从句）展开，长度以 40~80 字为宜，禁止只问一个干巴巴的短语（如「外观有什么要求？」）；
   问题中禁止出现任何标准编号、标准名称（如 GB/T××××），也禁止出现条款号、表号、页码等位置信息；
3. 答案必须从原文摘取核心内容（可精简改写），禁止添加原文没有的任何信息，答案中也不得出现标准编号；
4. 只输出一个 JSON 对象，禁止输出任何其他文字或 markdown。

示例 1（对象+属性，信息量足）：
【GB/T 10002.1-2023 条款 6.5】外观
管材内外壁应光滑、平整，无气泡、裂口、脱皮和明显的痕纹。
输出：{{"question":"对给水用硬聚氯乙烯（PVC-U）管材的外观质量，标准提出了哪些具体要求？管材内外壁应满足怎样的表面状态？","answer":"管材内外壁应光滑、平整，无气泡、裂口、脱皮和明显的痕纹。"}}

示例 2（产品+试验条件，多条件信息）：
【GB/T 10002.1-2023 条款 7.5】落锤冲击试验
管材应按表 9 的规定进行落锤冲击试验，落锤质量与冲击高度应符合表 9 的规定。
输出：{{"question":"PVC-U 给水管材进行落锤冲击试验时，对试验方法本身以及落锤质量、冲击高度这些关键参数分别有什么要求？","answer":"管材应按表 9 的规定进行落锤冲击试验，落锤质量与冲击高度应符合表 9 的规定。"}}"""

# 无标号出题：问题/答案均不得携带标准编号等文档标识，用主题语境描述
CLAUSE_QA_PROMPT_NOTAG = """你是 PVC-U 国标问答测试用例出题专家。下面是一段国标条款原文：
【{std_code} 条款 {clause_id}】{title}
{text}

请根据这段原文出 1 道问答题，要求：
1. 问题必须能仅凭这段原文回答；
2. 问题要像真实用户带着业务场景的完整提问，**必须包含足够的信息量**：
   - 完整的产品对象语境（产品名称/品类 + 对象 + 属性/条件，如「给水用硬聚氯乙烯（PVC-U）管材的落锤冲击试验……」
     「PVC-U 给水管材的公称壁厚……」「PVC-U 管材的外观……」），使领域专家即使看不到标准编号，
     也能仅凭问题中的产品与属性描述定位到该标准对应内容；
   - 条件/场景/适用范围与期望回答的细节；问题可用 1~2 个短句（可带从句）展开，长度以 40~80 字为宜，
     禁止只问一个干巴巴的短语（如「外观有什么要求？」）；
   问题中禁止出现任何标准编号、标准名称（如 GB/T××××），也禁止出现条款号、表号、页码等位置信息；
3. 答案必须从原文摘取核心内容（可精简改写），禁止添加原文没有的任何信息，答案中也不得出现标准编号；
4. 严格两行输出，禁止输出其他内容：
问题：X
答案：Y"""

# 残留标准编号检测（无标号模式下问题/答案出现 GB 类编号即判为坏题）
_STD_CODE_RE = re.compile(r'(?i)GB\s*/?\s*T?\s*\d')
# 增强版：同时匹配 GB/T、GBT、GB_T、GB T、GB／T 等无标号模式残留变体
# （下划线/全角斜杠/无分隔符均可能来自 kb 编号规范化，旧正则漏检 GB_T_xxx）
_STD_CODE_NOTAG_RE = re.compile(r'(?i)GB[\s_／/]*T?[\s_／/]*\d')


def _has_std_code(*texts) -> bool:
    """判断任意文本是否残留标准编号（斜杠/下划线/无分隔符变体全覆盖）。"""
    for t in texts:
        if not t:
            continue
        if _STD_CODE_RE.search(t) or _STD_CODE_NOTAG_RE.search(t):
            return True
    return False
_CJK_RE = re.compile(r'[一-鿿]')
# 从 source/query 文本中提取标准号（用于广泛题融合前的粗分组）
_STD_IN_TEXT = re.compile(r'(GB\s*/?\s*T?\s*\d+(?:\.\d+)?(?:\s*[-—]\s*\d{4})?)', re.I)


def _product_context(kb, std_code: str) -> str:
    """从知识库提取「产品对象语境」词（用于无标号问题，让领域专家不看标准编号也能定位）。

    优先级：标准标题（如「给水用硬聚氯乙烯（PVC-U）管材」）→ 品类叶子（如「PVC-U 管材」）。
    提取失败返回空串（调用方回退旧模板，不阻断出题）。
    """
    try:
        docs = getattr(kb, "documents", None)
        if docs:
            d = docs.get(std_code or "")
            if d:
                t = (getattr(d, "title", "") or "").strip()
                # 仅接受含中文的标题；被污染成编号（如 GB_T_39584-2020）的 title 视为无效
                if t and _CJK_RE.search(t):
                    return t
        cat_index = getattr(kb, "category_index", None)
        if cat_index:
            for cat, codes in cat_index.items():
                if codes and std_code in codes:
                    leaf = str(cat).split("/")[-1].strip()
                    if leaf:
                        return leaf
    except Exception:  # noqa: BLE001
        pass
    return ""


def _product_context_map(kb, buckets: dict) -> dict:
    """对表格桶集合做一次性 std_code → 产品语境缓存，避免每题重复查 kb。"""
    cache: dict = {}
    for b in buckets.values():
        sc = b.get("std_code") or ""
        if sc not in cache:
            cache[sc] = _product_context(kb, sc)
    return cache

# ──────────────────── 广泛题出题 Prompt（纯粹生成综合提问）─────────────────────

BROAD_Q_PROMPT = """你是 PVC-U 国标问答测试用例出题专家。真实用户想全面了解「{category}」的「{attr}」，请出一道广泛题。

已知知识库中关于该主题包含以下维度的信息（仅供你构思问题范围）：
{hints_text}

出题要求：
1. 问题必须以品类为主语（包含「{category}」或其核心词），模拟真实用户的综合提问；
2. 问题中【绝对禁止】出现任何标准编号（如GB/T）、标准名称、条款号、表号、页码等位置信息；
3. 问题必须需要综合多处内容才能完整回答（如涵盖不同条件/范围下的数值或要求）；
4. 严格一行输出，禁止输出其他内容：
问题：X"""

BROAD_ANSWER_PROMPT = """你是 PVC-U 国标问答测试用例答案整理专家。请只根据【来源原文】和【问题】，生成这道广泛题的参考答案和关键答案点。

【问题】：{query}
【来源原文】：
{source_excerpt}

要求：
1. 关键答案点必须来自来源原文，不能补充外部知识；
2. 关键答案点是后续评测的命中点，不要求覆盖问题可能涉及的全部内容；
3. 至少给出 1 个关键答案点，最多 6 个；
4. 每个关键答案点必须带一段来源原文依据；
5. 参考答案可以是对关键答案点的自然语言概括，不要写标准编号、表号、条款号；
6. 只输出 JSON，不要输出 Markdown。

输出格式：
{{"reference_answer":"一句综合参考答案","key_points":[{{"point":"关键答案点1","evidence":"来源原文中的依据片段"}},{{"point":"关键答案点2","evidence":"来源原文中的依据片段"}}]}}"""

BROAD_ANSWERABILITY_CHECK_PROMPT = """你是评测用例质检员。请只检查【关键答案点】是否被【来源原文】支持。

重要原则：这里不是判断整个广泛题是否能被来源完整回答，只判断关键答案点是否可靠。宁可错杀，不要放过；判断犹豫时倾向于不通过，因为入库的坏关键点会污染后续评测。

通过标准：
- 至少有 1 个关键答案点；
- 每个关键答案点都能在来源原文中找到明确依据；
- 关键答案点不是模型自己编出来的。

【来源原文】：
{source_excerpt}

【关键答案点】：
{key_points_text}

严格三行输出，禁止输出其他内容：
判断：通过/不通过
理由：一句话说明原因
不支持的关键点：如果没有写“无”"""

BROAD_SUPPORT_CHECK_PROMPT = """你是评测用例质检员。请判断【问题】是否能自然引出【关键答案点】。

重要原则：这不是判断答案是否完整，也不是判断来源是否完整；只判断用户看到这个问题后，是否应该回答这些关键点。宁可错杀，不要放过；判断犹豫时倾向于不通过。

通过标准：
- 问题主题和关键答案点属于同一件事；
- 问题能自然引出大部分关键答案点；
- 问题不能明显问偏。

【问题】：{query}

【关键答案点】：
{key_points_text}

严格两行输出，禁止输出其他内容：
判断：通过/不通过
理由：一句话说明原因"""

BROAD_DANGLING_CHECK_PROMPT = """你是评测用例质检员。请只检查【问题】是否存在明显悬空指代。

只在问题包含以下这类脱离上下文无法理解的表达时判不通过：
“该产品”“该标准”“上述标准”“这种情况”“这款”“该试验”“上述要求”“以上内容”等。

不要因为问题包含专业名词、英文列名、参数名或标准术语就判不通过。

【问题】：{query}

严格两行输出，禁止输出其他内容：
判断：通过/不通过
理由：一句话说明原因"""

# 广泛题融合质检「合并版」：把原「融合涵盖」+「悬空指代」两次独立 LLM 调用合并为
# 单次多任务 prompt，广泛题每题 LLM 质检由 2 次降至 1 次（提速核心之一）。
BROAD_COMBINED_CHECK_PROMPT = """你是评测用例质检员。请对下面这道由多道基础题融合而成的「广泛题」同时完成两项检查。

【检查一·融合涵盖】判断【问题】是否能自然引出【关键答案点】。
- 这不是判断答案/来源是否完整，只判断用户看到该问题后是否应该回答这些关键点；
- 通过标准：问题主题与关键答案点属于同一件事、能自然引出大部分关键点、没有明显问偏；
- 无标号可定位：问题应包含足够的产品对象语境（如「PVC-U 给水管材的……」），使领域专家不依赖标准编号
  也能确定问题所属产品与属性；问题过于泛化、无法定位具体产品/属性的判不通过；
- 宁可错杀，不要放过；犹豫时倾向不通过。

【检查二·悬空指代】判断【问题】是否存在明显悬空指代。
- 仅当问题含「该产品/该标准/上述标准/这种情况/这款/该试验/上述要求/以上内容」等脱离上下文无法理解的表达时判不通过；
- 不要因为问题包含专业名词、英文列名、参数名或标准术语就判不通过。

【问题】：{query}

【关键答案点】：
{key_points_text}

严格四行输出，禁止输出其他内容：
涵盖判断：通过/不通过
涵盖理由：一句话说明原因
指代判断：通过/不通过
指代理由：一句话说明原因"""

# 广泛题融合质检不通过时，只改写「问题」（不动参考答案/关键点）后再复检，减少直接丢弃
BROAD_Q_REPAIR_PROMPT = """你是评测用例修复专家。下面这道由多道基础题融合而成的「广泛题」未通过质检，请只改写【问题】，使其满足：
1. 自包含、无「该产品/上述/这些/该试验」等悬空指代，脱离子题也能独立理解；
2. 能自然引出下列【关键答案点】，问题主题与关键点一致、不问偏；
3. 禁止出现任何标准编号（如 GB/T××××）、标准名称、条款号、表号、页码等位置信息，要像真实用户的综合提问；
   问题必须包含**产品对象语境**（产品名称/品类 + 对象 + 属性，如「PVC-U 给水管材的……」），使专家不看标准编号也能定位；
4. 保持「广泛题」的综合泛化性，不要退化成只问单一数值。
不要修改参考答案与关键答案点。若本质无法修复，只输出一行：无法修复

【原问题】：{query}
【关键答案点】：
{key_points_text}
【质检不通过原因】：{reason}

严格一行输出，禁止输出其他内容：
问题：X"""

# ──────────────────── 广泛题融合 Prompt（由同组基础题合并而成）─────────────────
# 摒弃「品类×属性凭空造题」：广泛题改为把若干道已通过质检的同主题基础题（表格/条款）
# 融为一体 —— 问题泛化、答案合并、关键点取自各子题答案，作为后续召回评测的命中点。
BROAD_MERGE_PROMPT = """你是 PVC-U 国标问答测试用例融合专家。下面是若干道「同主题的基础问答题」，请把它们在语义上融为一体，产出一道泛化性更强、需要综合多处信息才能完整回答的「广泛题」。

【子问题与子答案】：
{sub_qa}

融合要求：
1. 广泛题必须自然涵盖上述子问题的主题，允许比单个子问题更宽泛（例如把「某规格的 A 值」「另一规格的 A 值」融合为「不同规格下的 A 值分别是多少」）；
2. 问题中【绝对禁止】出现任何标准编号（如 GB/T××××）、标准名称、条款号、表号、页码等位置信息，要像真实用户的综合提问；
   问题必须包含**产品对象语境**（产品名称/品类 + 对象 + 属性，如「PVC-U 给水管材不同公称外径下的壁厚……」
   「PVC-U 管材的……」），使领域专家不看标准编号也能定位到具体产品与属性，不得因缺少产品对象而无法定位；
3. 问题不得含「该产品/上述/这些」等悬空指代，必须自包含、脱离子题也能独立理解；
   问题信息量要足：除产品对象语境外，还应涵盖条件/规格范围/场景等细节，可用 1~2 个短句展开，
   避免只问一个干巴巴的短语；
4. reference_answer 由上述子答案综合合并而成，只能使用子答案里已有的信息，禁止补充子答案之外的任何内容；
5. key_points 从各子答案中提炼，作为后续召回评测的命中点，每个点必须是子答案里确实出现过的实质信息，至少 1 个、最多 6 个；
6. 只输出 JSON，不要输出 Markdown 或其他解释。

输出格式：
{{"question":"融合后的广泛问题","reference_answer":"合并后的综合参考答案","key_points":[{{"point":"关键点1","evidence":"对应子答案中的依据"}},{{"point":"关键点2","evidence":"对应子答案中的依据"}}]}}"""

# ── 无标号基础题质检 Prompt（with_std_tag=False）：额外检查「专家无编号可独立回答」──
# 无标号问题质量低的核心修复：问题去掉标准编号后，若缺少产品对象语境，领域专家
# 无法定位到具体产品/属性/标准，必须判不通过或修复补全语境。
BASIC_CASE_CHECK_PROMPT_NOTAG = """你是评测用例质检员。下面是一道**不携带标准编号**、从国标知识库自动生成的问答题，请判断它是否是一道「清晰、无歧义、可评测、可独立回答」的好题。

【问题】：{query}
【标准答案】：{gold}
【来源】：{source}

请依次检查（任一不满足即判不通过）：
1. 问题清晰无歧义：只存在唯一确定的解读，不会因缺少必要限定条件而指向多个不同答案；
2. 问题自包含：不依赖上下文，无「该产品/上述/这项/本条」等悬空指代，脱离原文也能看懂在问什么；
3. 答案可由问题确定：标准答案确实回答了该问题，问题与答案主题一致、不答非所问；
4. 表述通顺：问题像真实用户的自然提问，不是列名/符号机械拼接导致的病句；
5. **领域专家可独立回答（重点）**：题目已去掉标准编号，领域专家在不查看标准编号/标准名称的情况下，
   仅凭问题中包含的产品名称/品类/对象与属性条件（如「PVC-U 给水管材的……」），能否定位到具体产品与属性并作答？
   问题过于泛化（如「A 为 B 时，C 是多少？」缺少产品对象语境、无法确定问的是哪个产品/哪份标准）即判不通过。

严格两行输出，禁止输出其他内容：
判断：通过/不通过
理由：一句话说明原因"""

BASIC_CASE_CHECK_PROMPT_NOTAG_RELAXED = """你是评测用例质检员。下面是一道**不携带标准编号**、从国标知识库自动生成的问答题，请判断它是否是一道「清晰、无歧义、可评测、可独立回答」的好题。

【问题】：{query}
【标准答案】：{gold}
【来源】：{source}

请依次检查，**仅当存在明确、实质的问题时才判不通过**（轻微表述瑕疵、书面化措辞、包含专业术语/列名均不构成不通过理由）：
1. 问题清晰无歧义：不存在导致多个不同答案的明显歧义；
2. 问题自包含：不存在「该产品/上述/这项/本条」等悬空指代导致脱离原文无法理解；
3. 答案可由问题确定：标准答案确实回答了该问题，问题与答案主题一致；
4. 表述基本通顺：不是列名/符号机械拼接导致的明显病句；
5. **领域专家可独立回答**：仅当问题明显缺少产品对象语境（如完全没有产品名称/品类/对象描述，
   连「PVC-U 管材」「给水管材」这类产品词都没有，无法确定问的是哪个产品/哪份标准）时才判不通过。

严格两行输出，禁止输出其他内容：
判断：通过/不通过
理由：一句话说明原因"""

# 宽松版基础题质检（QA_CHECK_STRICT=False 时使用）：仅明确实质问题才判不通过，
# 不因表述书面化/含专业术语等轻微瑕疵误杀，降低假丢弃率
BASIC_CASE_CHECK_PROMPT_RELAXED = """你是评测用例质检员。下面是一道从国标知识库自动生成的问答题，请判断它是否是一道「清晰、无歧义、可评测」的好题。

【问题】：{query}
【标准答案】：{gold}
【来源】：{source}

请依次检查，**仅当存在明确、实质的问题时才判不通过**（轻微表述瑕疵、书面化措辞、包含专业术语/列名均不构成不通过理由）：
1. 问题清晰无歧义：不存在导致多个不同答案的明显歧义；
2. 问题自包含：不存在「该产品/上述/这项/本条」等悬空指代导致脱离原文无法理解；
3. 答案可由问题确定：标准答案确实回答了该问题，问题与答案主题一致；
4. 表述基本通顺：不是列名/符号机械拼接导致的明显病句。

严格两行输出，禁止输出其他内容：
判断：通过/不通过
理由：一句话说明原因"""

# ──────────────────── 基础题（表格/条款）歧义质检 Prompt ──────────────────────
# 表格题由规则拼模板、条款题由 LLM 照原文出，二者都可能出现歧义/病句/答非所问，
# 入库前统一过一道「可答性 + 歧义」质检，坏题丢弃，避免污染后续评测与广泛题融合。
BASIC_CASE_CHECK_PROMPT = """你是评测用例质检员。下面是一道从国标知识库自动生成的问答题，请判断它是否是一道「清晰、无歧义、可评测」的好题。

【问题】：{query}
【标准答案】：{gold}
【来源】：{source}

请依次检查（任一不满足即判不通过）：
1. 问题清晰无歧义：只存在唯一确定的解读，不会因缺少必要限定条件而指向多个不同答案；
2. 问题自包含：不依赖上下文，无「该产品/上述/这项/本条」等悬空指代，脱离原文也能看懂在问什么；
3. 答案可由问题确定：标准答案确实回答了该问题，问题与答案主题一致、不答非所问；
4. 表述通顺：问题像真实用户的自然提问，不是列名/符号机械拼接导致的病句。

严格两行输出，禁止输出其他内容：
判断：通过/不通过
理由：一句话说明原因"""

# 宽松版广泛题合并质检（QA_CHECK_STRICT=False 时使用）：取消「宁可错杀」倾向
BROAD_COMBINED_CHECK_PROMPT_RELAXED = """你是评测用例质检员。请对下面这道由多道基础题融合而成的「广泛题」同时完成两项检查。

【检查一·融合涵盖】判断【问题】是否能自然引出【关键答案点】。
- 这不是判断答案/来源是否完整，只判断用户看到该问题后是否应该回答这些关键点；
- 通过标准：问题主题与关键答案点属于同一件事、能自然引出大部分关键点、没有明显问偏；
- 仅当问题明显缺少产品对象语境（完全没有产品名称/品类/对象描述，无法定位到具体产品/属性）时才判不通过；
- **仅当存在明确实质问题时才判不通过**，轻微表述瑕疵不判不通过。

【检查二·悬空指代】判断【问题】是否存在明显悬空指代。
- 仅当问题含「该产品/该标准/上述标准/这种情况/这款/该试验/上述要求/以上内容」等脱离上下文无法理解的表达时判不通过；
- 不要因为问题包含专业名词、英文列名、参数名或标准术语就判不通过。

【问题】：{query}

【关键答案点】：
{key_points_text}

严格四行输出，禁止输出其他内容：
涵盖判断：通过/不通过
涵盖理由：一句话说明原因
指代判断：通过/不通过
指代理由：一句话说明原因"""

# ──────────────────── 基础题「修复」Prompt ──────────────────────────────────
# 质检不通过不再直接丢弃：把原题 + 不通过原因交给 LLM 尝试修复（补限定消歧义、消除悬空
# 指代、把列名机械拼接的病句改写为自然提问、无标号模式剥离标准编号），修复后再复检；
# 通过即入库，从而在同等候选量下大幅提高合格产出、减少浪费。
BASIC_CASE_REPAIR_PROMPT = """你是评测用例修复专家。下面这道从国标知识库自动生成的问答题未通过质检，请在【不改变答案实质内容】的前提下修复它，使其成为一道清晰、无歧义、自包含、表述自然、可评测的好题。

【原问题】：{query}
【原标准答案】：{gold}
【来源】：{source}
【质检不通过原因】：{reason}
{extra_rule}
修复要求：
1. 针对不通过原因逐项修复：补全必要的限定条件（如规格/条件/适用范围）以消除歧义；删除「该产品/上述/这项/本条」等悬空指代，使问题脱离原文也能独立理解；把列名或符号机械拼接导致的病句改写为像真实用户提出的自然问句；
2. 答案只能基于【来源】与【原标准答案】，可精简或规范化表述，但禁止新增来源之外的任何信息，也不得改变数值/结论；
3. 问题与答案主题必须一致，答案确实回答了修复后的问题；
4. 若该题本质无法修复（如答案缺失、数据本身自相矛盾），只输出一行：无法修复

严格两行输出，禁止输出其他内容：
问题：X
答案：Y"""

# 无标号模式修复附加规则：问题/答案均不得残留标准编号等文档标识；必须补全产品对象语境
_BASIC_REPAIR_NOTAG_RULE = (
    "5. 【重要】修复后的问题与答案中都禁止出现任何标准编号（如 GB/T××××）、标准名称、"
    "条款号、表号、页码等位置信息；需用主题领域与对象（如「PVC-U 管材的……」）描述语境。\n"
    "6. 【重要】必须为问题补全「产品对象语境」（产品名称/品类 + 对象 + 属性/条件，"
    "如「给水用硬聚氯乙烯（PVC-U）管材的落锤冲击试验……」「PVC-U 给水管材的公称壁厚……」），"
    "使领域专家不看标准编号也能仅凭问题定位到具体产品/属性并回答；问题缺少产品语境导致无法定位即视为修复失败。"
)

_Q_RE = re.compile(r'问题[：:]\s*(.+)')
_A_RE = re.compile(r'答案[：:]\s*(.+)')

# 表格空值（跳过无意义的单元格）
_EMPTY_VALUES = {"", "-", "—", "–", "/", "N/A", "NA", "无"}


def _table_meta(std_code: str, key_col: str, key_val: str, col: str, cond: str) -> dict:
    """表格题结构化元信息（供表格题规则化融合广泛题使用）。"""
    return {"std_code": std_code, "key_col": key_col, "key_val": key_val,
            "col": col, "cond": cond or ""}


# ──────────────────── 数据模型 ────────────────────────────────────────────

class GenCasesRequest(BaseModel):
    table_count:  int = 20    # 表格题数量（0-50）
    clause_count: int = 20    # 条款题数量（0-50）
    with_std_tag: bool = True  # 问题是否携带【标准编号】标号
    broad_mode:   bool = False  # 已废弃：广泛题不再独立成模式，保留仅为兼容旧前端
    broad_count:  int = 0     # 追加的广泛题数量（0-50，由同组基础题融合而成）
    custom_requirement: str = ""  # 用户自定义出题要求（追加到条款题 Prompt 末尾）


# ──────────────────── 工具函数 ────────────────────────────────────────────

def _sse(data: dict) -> bytes:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def _sse_response(gen) -> StreamingResponse:
    """统一 SSE 响应（no-cache + 禁代理缓冲）。"""
    return StreamingResponse(
        gen,
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control":     "no-cache",
            "Connection":        "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type":      "text/event-stream; charset=utf-8",
        },
    )


def _sample_round_robin(groups: dict, count: int, rng: random.Random) -> list:
    """按分组轮询抽样，保证标准覆盖面均匀"""
    picked: list = []
    queues = {}
    keys = list(groups.keys())
    rng.shuffle(keys)
    for k in keys:
        q = list(groups[k])
        rng.shuffle(q)
        queues[k] = q
    while len(picked) < count:
        progressed = False
        for k in keys:
            if len(picked) >= count:
                break
            q = queues.get(k)
            if q:
                picked.append(q.pop())
                progressed = True
        if not progressed:
            break
    return picked


def _is_meaningful_gold(val: str) -> bool:
    """答案质检：数值/含数字优先，纯短文本（如「标准」）无评测价值"""
    v = val.strip()
    if len(v) < 1 or len(v) > 200:
        return False
    return any(ch.isdigit() for ch in v)


def _is_meaningful_col(name: str) -> bool:
    """列名质检：纯数字/单字母列名（如「5」）拼入问句不通顺，跳过"""
    n = name.strip()
    if not n:
        return False
    return not re.fullmatch(r'[0-9A-Za-z]{1,2}', n)


def _clean_table_title(title: str) -> str:
    """去掉表标题开头的「表1」「表 2.1」等编号前缀，返回（语义标题, 表号前缀）"""
    t = (title or '').strip()
    m = re.match(r'^(表\s*\d+(?:\.\d+)?)[ 　:：]*(.*)$', t)
    if m:
        return m.group(2).strip(), m.group(1)
    return t, ''


def _build_broad_source(kb, routes: set, max_routes: int = 5, max_chars: int = 6000) -> tuple[str, List[str]]:
    """把广泛题涉及的多个来源拼成一段原文，并返回来源标签。"""
    parts: List[str] = []
    refs: List[str] = []
    used = 0
    for std, table_id in sorted(routes)[:max_routes]:
        text = ""
        ref = f"{std} {table_id}".strip()
        table = kb.table_index.get((std, table_id)) if table_id else None
        if table:
            text = table.to_text() or ""
        if not text:
            continue
        chunk = f"【{ref}】\n{text}"
        if used + len(chunk) > max_chars:
            remain = max_chars - used
            if remain > 200:
                parts.append(chunk[:remain])
                refs.append(ref)
            break
        parts.append(chunk)
        refs.append(ref)
        used += len(chunk)
    return "\n\n".join(parts), refs


def _split_source_refs(text: str) -> List[str]:
    return [x.strip() for x in re.split(r"[;；,，]", text or "") if x.strip()]


_CHECK_RE = re.compile(r"判断[：:]\s*(通过|不通过)")
_CHECK_REASON_RE = re.compile(r"理由[：:]\s*(.+)")
_CHECK_EVIDENCE_RE = re.compile(r"不支持的关键点[：:]\s*(.+)")

# 自然语言兜底：正则匹配不到"判断："时，从文本中提取正负信号
_NEGATIVE_SIGNALS = re.compile(
    r"不支持|不通过|无法找到|没有依据|不可靠|不匹配|悬空|"
    r"明显冲突|存在.*问题|格式.*错误|解析.*失败|无法解析|错误"
)
_POSITIVE_SIGNALS = re.compile(
    r"通过|可靠|有依据|都能找到|匹配|没问题|无冲突|无悬空|全部.*支持"
)


def _parse_quality_check(text: str) -> dict:
    """解析质检模型输出。解析失败（信号冲突/无信号）时 passed=None，
    由调用方用非模型评分 _score_basic_case 兜底，避免格式问题导致的假丢弃。"""
    raw = (text or "").strip()
    m = _CHECK_RE.search(raw)
    reason_m = _CHECK_REASON_RE.search(raw)
    evidence_m = _CHECK_EVIDENCE_RE.search(raw)

    if m:
        # 标准三行格式
        passed = m.group(1) == "通过"
        reason = reason_m.group(1).strip() if reason_m else ""
    else:
        # 兜底：从自然语言里提取正负信号；信号冲突/无信号时交给规则评分兜底
        neg = bool(_NEGATIVE_SIGNALS.search(raw))
        pos = bool(_POSITIVE_SIGNALS.search(raw))
        if pos and not neg:
            passed = True
            reason = ""
        elif neg and not pos:
            passed = False
            reason = f"质检输出无标准判断行，按负面信号处理：{raw[:120]}"
        else:
            passed = None
            reason = f"质检输出无法解析判断，转规则评分兜底：{raw[:120]}"

    evidence = evidence_m.group(1).strip() if evidence_m else ""
    return {"passed": passed, "reason": reason, "evidence": evidence, "raw": raw}


def _extract_json_object(text: str) -> dict:
    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except Exception:
            return {}
    return {}


def _normalise_key_points(items) -> List[dict]:
    out: List[dict] = []
    if not isinstance(items, list):
        return out
    seen = set()
    for item in items:
        if isinstance(item, dict):
            point = str(item.get("point") or item.get("key") or item.get("text") or "").strip()
            evidence = str(item.get("evidence") or item.get("source") or "").strip()
        else:
            point = str(item or "").strip()
            evidence = ""
        if not point or point in seen:
            continue
        seen.add(point)
        out.append({"point": point, "evidence": evidence})
        if len(out) >= 6:
            break
    return out


def _parse_broad_answer(text: str) -> tuple[str, List[dict]]:
    data = _extract_json_object(text)
    if data:
        gold = str(data.get("reference_answer") or data.get("answer") or data.get("gold") or "").strip()
        key_points = _normalise_key_points(data.get("key_points"))
        return gold, key_points
    am = _A_RE.search(text or "")
    return (am.group(1).strip() if am else (text or "").strip()), []


def _format_key_points(key_points: List[dict]) -> str:
    lines = []
    for i, item in enumerate(key_points, 1):
        point = str(item.get("point") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        lines.append(f"{i}. {point}" + (f"｜依据：{evidence}" if evidence else ""))
    return "\n".join(lines)


def _relax_dangling_check(check: dict) -> dict:
    if check.get("passed"):
        return check
    raw = str(check.get("raw") or "")
    if raw and any(x in raw for x in ["没有悬空", "无悬空", "不存在悬空", "没有明显悬空", "可以理解"]):
        check["passed"] = True
        check["reason"] = "未发现明显悬空指代"
    return check


def _try_repair_broad_question(query: str, key_points_text: str, reason: str, llm) -> str | None:
    """广泛题融合质检不通过时，只改写「问题」（不动参考答案/关键点）。返回修复后的问题；
    模型判「无法修复」/输出过短/残留标准编号/调用异常时返回 None。"""
    prompt = BROAD_Q_REPAIR_PROMPT.format(
        query=query, key_points_text=key_points_text, reason=reason,
    )
    try:
        res = llm.chat(
            [{"role": "user", "content": prompt}],
            model=getattr(_cfg, "EVAL_MODEL", _cfg.LLM_MODEL),
            max_tokens=256,
        )
        text = (res.get("answer", "").strip()
                or (res.get("reasoning") or "").strip())
    except Exception as e:  # noqa: BLE001
        logger.warning(f"广泛题问题修复调用失败：{e}")
        return None
    if not text or "无法修复" in text.split("\n")[0]:
        return None
    qm = _Q_RE.search(text)
    new_q = (qm.group(1).strip() if qm else text.strip())
    if len(new_q) < 8 or _has_std_code(new_q):
        return None
    return new_q


def _run_broad_quality_check(llm, name: str, prompt: str, max_tokens: int = 512) -> dict:
    """运行单道广泛题质检；异常或解析失败均视为不通过。"""
    try:
        res = llm.chat(
            [{"role": "user", "content": prompt}],
            model=getattr(_cfg, "EVAL_MODEL", _cfg.LLM_MODEL),
            max_tokens=max_tokens,
        )
        text = (res.get("answer", "").strip()
                or (res.get("reasoning") or "").strip())
        out = _parse_quality_check(text)
    except Exception as e:
        out = {"passed": False, "reason": f"质检调用失败：{e}", "evidence": "", "raw": ""}
    out["name"] = name
    return out


# 合并质检输出解析（涵盖判断/涵盖理由/指代判断/指代理由 四行）
_COVER_VERDICT_RE = re.compile(r"涵盖判断[:：]\s*(通过|不通过)")
_COVER_REASON_RE  = re.compile(r"涵盖理由[:：]\s*(.+)")
_DANGLE_VERDICT_RE = re.compile(r"指代判断[:：]\s*(通过|不通过)")
_DANGLE_REASON_RE  = re.compile(r"指代理由[:：]\s*(.+)")


def _run_broad_combined_check(llm, query: str, key_points_text: str) -> tuple[dict, dict]:
    """单次 LLM 调用完成「融合涵盖 + 悬空指代」两项质检，返回 (support, dangling)。

    广泛题每题质检由 2 次 LLM 调用降至 1 次（提速）。解析失败时按不通过处理，
    并从自然语言兜底提取正负信号，行为与拆分版一致。
    """
    qa_prompt = (BROAD_COMBINED_CHECK_PROMPT if getattr(_cfg, "QA_CHECK_STRICT", True)
                 else BROAD_COMBINED_CHECK_PROMPT_RELAXED)
    prompt = qa_prompt.format(query=query, key_points_text=key_points_text)
    try:
        res = llm.chat(
            [{"role": "user", "content": prompt}],
            model=getattr(_cfg, "EVAL_MODEL", _cfg.LLM_MODEL),
            max_tokens=384,
        )
        text = (res.get("answer", "").strip()
                or (res.get("reasoning") or "").strip())
    except Exception as e:  # noqa: BLE001
        text = ""
        logger.warning(f"广泛题合并质检调用失败：{e}")

    raw = (text or "").strip()

    def _parse(verdict_re, reason_re, name: str) -> dict:
        vm = verdict_re.search(raw)
        rm = reason_re.search(raw)
        if vm:
            passed = vm.group(1) == "通过"
            reason = rm.group(1).strip() if rm else ""
        else:
            # 兜底：无标准判断行时按负面信号处理（与 _parse_quality_check 口径一致）
            neg = bool(_NEGATIVE_SIGNALS.search(raw))
            pos = bool(_POSITIVE_SIGNALS.search(raw))
            passed = bool(pos and not neg)
            reason = "" if passed else f"{name}输出无标准判断行：{raw[:80]}"
        return {"passed": passed, "reason": reason, "evidence": "", "raw": raw, "name": name}

    support = _parse(_COVER_VERDICT_RE, _COVER_REASON_RE, "融合涵盖")
    dangling = _relax_dangling_check(_parse(_DANGLE_VERDICT_RE, _DANGLE_REASON_RE, "悬空指代"))
    return support, dangling


def _rule_prefilter(case: dict, with_std_tag: bool = True) -> tuple[bool, str]:
    """基础题规则预筛：快速过滤明显坑题，节省 LLM 质检额度。返回 (是否通过, 原因)。

    无标号模式额外检查标准编号残留（含下划线/无分隔符变体），带编号即判坏题。
    """
    q = (case.get("query") or "").strip()
    g = (case.get("gold") or "").strip()
    if len(q) < 5:
        return False, "问题过短"
    if len(q) > 200:
        return False, "问题过长"
    if not g:
        return False, "答案为空"
    if q == g:
        return False, "问题与答案雷同"
    if re.search(r"(该产品|该标准|上述|以上内容|这项|该款|本条)", q):
        return False, "问题含悬空指代"
    if not with_std_tag and _has_std_code(q, g):
        return False, "无标号模式残留标准编号"
    return True, ""


def _score_basic_case(case: dict, with_std_tag: bool = True) -> float:
    """非模型启发式质量评分（0~100），用于「修复+复检仍不通过」时的保底回收排序。

    仅使用规则信号，绝不调用 LLM。分数越高代表该候选题越值得保留：问题表述完整、
    答案具体可评测、来源齐全、标号模式一致者得分高；含悬空指代、问答雷同、无标号
    模式残留标准编号者得分低（回收时排在最后）。
    """
    q = (case.get("query") or "").strip()
    g = (case.get("gold") or "").strip()
    src = (case.get("source") or "").strip()
    score = 50.0  # 基准分

    # 问题长度：过短/过长扣分，适中加分
    qlen = len(q)
    if qlen < 5:
        score -= 40
    elif qlen < 8:
        score -= 15
    elif qlen <= 120:
        score += 12
    elif qlen > 200:
        score -= 30
    else:
        score -= 5

    # 答案：存在、具体（含数值）、简洁者更可评测
    if not g:
        score -= 50
    else:
        score += 10
        if re.search(r"\d", g):
            score += 8            # 含具体数值 → 客观可判
        if len(g) <= 60:
            score += 4            # 基础题答案宜简洁明确
        else:
            score -= 3

    # 问答雷同 → 无区分度
    if q and q == g:
        score -= 40

    # 悬空指代
    if re.search(r"(该产品|该标准|上述|以上内容|这项|该款|本条)", q):
        score -= 25

    # 问题几乎照抄答案（字符集高度重叠且答案较长）
    if q and g and len(g) > 4:
        overlap = len(set(q) & set(g)) / max(1, len(set(g)))
        if overlap > 0.9:
            score -= 10

    # 来源齐全
    if src:
        score += 8

    # 标号模式一致性（含下划线/无分隔符变体）
    has_std = _has_std_code(q, g)
    if with_std_tag and has_std:
        score += 6
    if (not with_std_tag) and has_std:
        score -= 35               # 无标号模式残留标准编号，严重扣分（最后才回收）

    # 以疑问形式提出（更像自然提问）
    if q.endswith("？") or q.endswith("?") or re.search(r"(是多少|什么|哪些|如何|为何|要求|规定)", q):
        score += 6

    return max(0.0, min(100.0, score))


def _llm_check_basic_case(llm, case: dict, with_std_tag: bool = True) -> dict:
    """对单道基础题做 LLM 可答性/歧义质检；异常或解析失败均视为不通过。

    无标号模式（with_std_tag=False）使用 NOTAG 质检：额外检查「领域专家不看标准编号
    仅凭问题产品语境能否定位回答」——这是无标号问题质量低的核心修复维度。
    """
    strict = getattr(_cfg, "QA_CHECK_STRICT", True)
    if with_std_tag:
        qa_prompt = BASIC_CASE_CHECK_PROMPT if strict else BASIC_CASE_CHECK_PROMPT_RELAXED
    else:
        qa_prompt = (BASIC_CASE_CHECK_PROMPT_NOTAG if strict
                     else BASIC_CASE_CHECK_PROMPT_NOTAG_RELAXED)
    prompt = qa_prompt.format(
        query=case.get("query", ""),
        gold=case.get("gold", ""),
        source=case.get("source", ""),
    )
    return _run_broad_quality_check(llm, "基础题质检", prompt, max_tokens=256)


def _fail_case(case: dict, reason: str, checks: dict | None = None) -> dict:
    """把一道题标记为丢弃（带原因与质检详情），返回副本不改原题。"""
    d = dict(case)
    d["discarded"] = True
    d["discard_reason"] = reason
    d["quality_checks"] = checks or {}
    return d


def _try_repair_basic(case: dict, reason: str, llm, with_std_tag: bool) -> dict | None:
    """尝试修复一道质检不通过的基础题：把原题 + 不通过原因交给 LLM 改写问题（必要时规范
    答案表述），返回修复后的候选题；模型判「无法修复」/输出不合规/调用异常时返回 None。

    修复不改答案实质内容；无标号模式额外要求剥离标准编号，修复后仍残留编号即视为失败。
    """
    gold = (case.get("gold") or "").strip()
    if not gold:
        return None  # 答案缺失，无从修复
    extra_rule = "" if with_std_tag else _BASIC_REPAIR_NOTAG_RULE
    prompt = BASIC_CASE_REPAIR_PROMPT.format(
        query=case.get("query", ""),
        gold=gold,
        source=case.get("source", ""),
        reason=reason,
        extra_rule=extra_rule,
    )
    try:
        res = llm.chat(
            [{"role": "user", "content": prompt}],
            model=getattr(_cfg, "EVAL_MODEL", _cfg.LLM_MODEL),
            max_tokens=512,
        )
        text = (res.get("answer", "").strip()
                or (res.get("reasoning") or "").strip())
    except Exception as e:  # noqa: BLE001
        logger.warning(f"基础题修复调用失败：{e}")
        return None
    if not text or "无法修复" in text.split("\n")[0]:
        return None
    qm = _Q_RE.search(text)
    am = _A_RE.search(text)
    new_q = qm.group(1).strip() if qm else ""
    new_g = am.group(1).strip() if am else ""
    if len(new_q) < 5 or not new_g:
        return None
    if not with_std_tag and _has_std_code(new_q, new_g):
        return None  # 无标号模式修复后仍残留标准编号
    repaired = dict(case)
    repaired["query"] = new_q
    repaired["gold"] = new_g
    repaired["repaired"] = True
    return repaired


def _recheck_basic(case: dict, llm, with_std_tag: bool = True) -> tuple[bool, str, dict | None]:
    """对（可能是修复后的）基础题复检：返回 (是否通过, 不通过原因, 质检详情)。

    LLM 质检输出无法解析（passed=None）时用非模型评分兜底，与 _check_one_basic 口径一致。"""
    ok, why = _rule_prefilter(case, with_std_tag)
    if not ok:
        return False, f"规则预筛不通过：{why}", None
    if not getattr(_cfg, "BASIC_CASE_LLM_CHECK", True):
        return True, "", None
    res = _llm_check_basic_case(llm, case, with_std_tag)
    passed = res.get("passed")
    if passed is True:
        return True, "", {"basic_check": res}
    if passed is None:
        score = _score_basic_case(case, with_std_tag)
        if score >= float(getattr(_cfg, "QA_AMBIGUOUS_FALLBACK_SCORE", 60)):
            return True, "", {"basic_check": res, "fallback_score": round(score, 1)}
        return False, f"LLM 质检无法解析且评分不足：{res.get('reason', '')}", {"basic_check": res}
    return False, f"LLM 质检不通过：{res.get('reason', '')}", {"basic_check": res}


def _repair_or_fail(case: dict, reason: str, llm, with_std_tag: bool,
                    checks: dict | None) -> dict:
    """质检不通过后的处理：若开启修复（BASIC_CASE_REPAIR）则尝试「修复 → 复检」最多
    MAX_BASIC_REPAIR 轮，任一轮复检通过即返回修复题（repaired=True）；否则返回原失败副本。"""
    if not getattr(_cfg, "BASIC_CASE_REPAIR", True):
        return _fail_case(case, reason, checks)
    attempts = max(0, min(int(getattr(_cfg, "MAX_BASIC_REPAIR", 1)), 3))
    if attempts <= 0:
        return _fail_case(case, reason, checks)

    cur = case
    cur_reason = reason
    merged_checks = dict(checks or {})
    for i in range(attempts):
        fixed = _try_repair_basic(cur, cur_reason, llm, with_std_tag)
        if not fixed:
            break
        ok2, why2, chk2 = _recheck_basic(fixed, llm, with_std_tag)
        if chk2:
            merged_checks[f"repaired_check_{i + 1}"] = chk2.get("basic_check")
        if ok2:
            fixed["quality_checks"] = merged_checks
            logger.info(f"基础题修复成功（第 {i + 1} 次）：{reason} → 已通过")
            return fixed
        cur = fixed           # 下一轮基于已修复版本继续尝试
        cur_reason = why2
    return _fail_case(case, f"{reason}（已尝试修复仍未通过）", merged_checks or checks)


def _check_one_basic(case: dict, llm, with_std_tag: bool = True) -> dict:
    """单条基础题质检：规则预筛 +（开关开启时）LLM 可答性/歧义质检；不通过时先尝试 LLM
    修复再复检（BASIC_CASE_REPAIR 控制），修复成功即返回修复题（repaired=True），仍不通过
    才返回带 discarded=True + discard_reason 的副本。"""
    ok, why = _rule_prefilter(case, with_std_tag)
    if not ok:
        return _repair_or_fail(case, f"规则预筛不通过：{why}", llm, with_std_tag, None)
    # 表格题纯规则生成（无悬空指代、歧义已在 _gen_table_cases 处理）：规则预筛通过即合格。
    # 仅限有标号模式；无标号表格题必须走 LLM 质检（NOTAG prompt 第 5 条：专家不看编号
    # 仅凭产品语境能否定位回答），否则带编号/无语境的坏题会绕过质检直接入库。
    if (case.get("case_type") == "table"
            and with_std_tag and getattr(_cfg, "TABLE_RULE_ONLY_CHECK", True)):
        return case
    # 无标号表格题规则化质检（提速核心）：规则预筛已查编号残留；产品对象语境由生成模板
    # 注入（prod_ctx 非空 = 问题含产品名称/品类，专家不看编号也能定位），直接合格跳过 LLM；
    # 仅当产品语境提取失败（prod_ctx 为空，回退旧模板）才走 LLM 质检兜底。
    if (case.get("case_type") == "table" and not with_std_tag
            and getattr(_cfg, "NOTAG_TABLE_CTX_CHECK", True)
            and (case.get("prod_ctx") or "").strip()):
        return case
    if not getattr(_cfg, "BASIC_CASE_LLM_CHECK", True):
        return case
    res = _llm_check_basic_case(llm, case, with_std_tag)
    passed = res.get("passed")
    if passed is True:
        return case
    if passed is None:
        # 质检输出无法解析：非模型评分兜底，高分视为通过（消除格式问题假丢弃）
        score = _score_basic_case(case, with_std_tag)
        if score >= float(getattr(_cfg, "QA_AMBIGUOUS_FALLBACK_SCORE", 60)):
            logger.info(f"基础题质检输出无法解析，规则评分 {score:.0f} 兜底通过：{case.get('query', '')[:40]}")
            return case
        return _repair_or_fail(case, f"LLM 质检无法解析且评分不足：{res.get('reason', '')}", llm,
                               with_std_tag, {"basic_check": res})
    return _repair_or_fail(case, f"LLM 质检不通过：{res.get('reason', '')}", llm,
                           with_std_tag, {"basic_check": res})


def _qualify_stream(cand_iter, llm, target: int, with_std_tag: bool = True):
    """_qualify_until 的生成器版：从候选迭代器惰性拉取、小批量并发质检，累积合格题直到
    达到 target 或候选枯竭，并**实时** yield 中间事件，避免长时间静默导致 SSE 连接空闲
    超时（前端 network error）。

    采用「拉一批 → 并发质检 → 未达标续拉」策略：既用并发加速质检，又能在达标后立即
    停止拉取新候选，避免对全量候选做昂贵的 LLM 出题/质检。这是「数量补足」的核心——
    质检丢弃的题由候选池持续回填，直到凑够 target 道合格题或候选枯竭。

    yield 的事件均为 dict：
    - {"ev": "discarded", "case": d}：每质检丢弃一题立即产出（供上层推送 discard 事件，
      使无标号模式的高丢弃过程对前端可见，同时充当天然心跳）
    - {"ev": "salvaged", "orig": d}：保底回收一题时产出（orig 为先前 discarded 的同一对象，
      供上层把它从丢弃列表移除；回收题本身已并入 done 的 qualified）
    - {"ev": "done", "qualified": [...], "exhausted": bool}：结束时产出聚合结果
      （qualified 因批量粒度可能略超 target，超出部分供融合池复用；exhausted 表示候选
      是否已枯竭，True 表示无法再补足）

    保底回收（BASIC_CASE_SALVAGE）：修复+复检仍不通过的候选题不再全部丢弃，而是用非模型
    评分 _score_basic_case 排序缓存；当候选枯竭/未达 target，或保留率低于「每 SALVAGE_KEEP_RATIO
    条至少留 1 条」下限时，按评分从高到低回收，优先补齐到 target，显著降低有效丢弃率。
    """
    if target <= 0:
        yield {"ev": "done", "qualified": [], "exhausted": False}
        return
    workers = max(1, min(getattr(_cfg, "QUALIFY_PARALLEL_WORKERS", 8), 16))
    salvage_on = getattr(_cfg, "BASIC_CASE_SALVAGE", True)
    keep_ratio = max(1, int(getattr(_cfg, "SALVAGE_KEEP_RATIO", 10)))
    qualified: List[dict] = []
    salvage_pool: List[tuple] = []   # (score, seq, discarded_case)
    generated = 0
    seq = 0
    exhausted = False
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while len(qualified) < target:
            need = target - len(qualified)
            batch = []
            for _ in range(min(workers, max(1, need))):
                try:
                    batch.append(next(cand_iter))
                except StopIteration:
                    exhausted = True
                    break
            if not batch:
                break
            for fut in [ex.submit(_check_one_basic, c, llm, with_std_tag) for c in batch]:
                try:
                    item = fut.result()
                except Exception as e:  # noqa: BLE001
                    logger.error(f"基础题质检失败：{e}", exc_info=True)
                    continue
                generated += 1
                if item.get("discarded"):
                    if salvage_on:
                        seq += 1
                        salvage_pool.append((_score_basic_case(item, with_std_tag), seq, item))
                    yield {"ev": "discarded", "case": item}
                else:
                    qualified.append(item)

    # ── 保底回收：择优补齐到 target，且不低于「每 keep_ratio 条至少留 1 条」的下限 ──
    if salvage_on and salvage_pool:
        floor_keep = -(-generated // keep_ratio)      # ceil(generated / keep_ratio)
        want = max(target, floor_keep)
        if len(qualified) < want:
            salvage_pool.sort(key=lambda x: (-x[0], x[1]))   # 分数降序，同分按先来先回收
            need_salvage = min(want - len(qualified), len(salvage_pool))
            for sc, _s, orig in salvage_pool[:need_salvage]:
                sv = dict(orig)
                sv["discarded"] = False
                sv.pop("discard_reason", None)
                sv["salvaged"] = True
                sv["salvage_score"] = round(sc, 1)
                sv["salvage_note"] = orig.get("discard_reason", "")
                qualified.append(sv)
                yield {"ev": "salvaged", "orig": orig}
            if need_salvage > 0:
                logger.info(
                    f"保底回收 {need_salvage} 道（非模型评分择优）："
                    f"合格={len(qualified)} 生成={generated} 下限={floor_keep} 目标={target}")
    yield {"ev": "done", "qualified": qualified, "exhausted": exhausted}


def _build_discarded_broad_case(query: str, gold: str, source_excerpt: str,
                                source_refs: List[str], category: str, attribute: str,
                                checks: dict, discard_reason: str,
                                key_points: List[dict] | None = None) -> dict:
    return {
        "case_type": "broad",
        "query": query,
        "gold": gold,
        "source": "；".join(source_refs),
        "source_refs": source_refs,
        "source_excerpt": source_excerpt,
        "expected_sources": source_refs,
        "key_points": key_points or [],
        "category": category,
        "attribute": attribute,
        "discarded": True,
        "discard_reason": discard_reason,
        "quality_checks": checks,
    }


def _gen_table_cases(kb, count: int, rng: random.Random,
                     with_std_tag: bool = True, std_filter: set = None) -> List[dict]:
    """表格题：从结构化表格中抽取「主键行 × 目标列」生成查表问答

    同一标准内同一「主键列/主键值/目标列」在不同条件（不同表）下存在不同数值时，出两条：
    - 【精准题】问题含完整限定条件（表标题），答案为单一数值
    - 【模糊题】问题省略限定条件，答案列举所有符合条件的值，格式「条件A为X，条件B为Y」
    std_filter 非空时只抽取指定标准的表格（来自用户自定义出题要求中的标准清单）。
    """
    buckets: dict = {}  # (std, key_col, key_val, col) → 各条件下的取值
    for (std_code, tid), t in kb.table_index.items():
        if std_filter and _normalize_std_code(std_code) not in std_filter:
            continue
        if len(t.rows) < 2 or len(t.columns) < 2:
            continue
        key_col = next((c for c in t.columns if c.is_key), t.columns[0])
        condition, tno = _clean_table_title(t.title)
        for row in t.rows:
            key_val = str(row.get(key_col.name, "")).strip()
            if key_val in _EMPTY_VALUES:
                continue
            for c in t.columns:
                if c.name == key_col.name or not _is_meaningful_col(c.name):
                    continue
                val = str(row.get(c.name, "")).strip()
                if val in _EMPTY_VALUES or not _is_meaningful_gold(val):
                    continue
                key = (std_code, key_col.name, key_val, c.name)
                b = buckets.setdefault(key, {
                    "std_code": std_code, "key_col": key_col.name, "key_val": key_val,
                    "col": c.name, "unit": c.unit, "entries": [],
                })
                if (condition, val, tid) not in b["entries"]:
                    b["entries"].append((condition, val, tid))

    # 条件冲突处理：同条件名对应多个不同值时
    #   - 值来自不同表 → 条件前缀补表号区分
    #   - 值来自同一张表（原文也无法区分）→ 题目本身歧义，丢弃整个桶
    valid_buckets = {}
    for key, b in buckets.items():
        by_cond: dict = {}
        for cond, v, tid in b["entries"]:
            by_cond.setdefault(cond, []).append((v, tid))
        bad = False
        new_entries = []
        for cond, pairs in by_cond.items():
            vals = {v for v, _t in pairs}
            if len(vals) > 1:
                tids = {tid for _v, tid in pairs}
                if len(tids) <= 1 or not cond:
                    bad = True  # 同表内同条件不同值，无法构造有效限定
                    break
                for v, tid in pairs:
                    new_entries.append((f"{tid} {cond}" if tid else cond, v))
            else:
                new_entries.append((cond, pairs[0][0]))
        if not bad:
            b["entries"] = new_entries
            valid_buckets[key] = b
    buckets = valid_buckets

    if not with_std_tag:
        # 无标号模式：跨标准按（主键列/主键值/目标列）+ 产品对象语境合并去歧义，
        # 保证问题不撞题、答案唯一正确且带产品语境；无法区分的取值直接丢弃
        return _gen_table_cases_notag(buckets, count, rng, kb)

    # 按标准分组轮询抽样，保证覆盖面；每个桶展开为 1~2 题，直到凑满目标数量
    groups: dict = {}
    for b in buckets.values():
        groups.setdefault(b["std_code"], []).append(b)

    cases: List[dict] = []
    for b in _sample_round_robin(groups, len(buckets), rng):
        if len(cases) >= count:
            break
        std_code, unit = b["std_code"], b["unit"]

        def _with_unit(v):
            return v if unit in v else f"{v} {unit}".strip()

        # 同值条件合并：唯一值只剩一个 → 视为答案唯一
        uniq: dict = {}
        for cond, v in b["entries"]:
            uniq.setdefault(v, []).append(cond)

        if len(uniq) == 1:
            # 答案唯一：出一条精准题，问题带限定条件
            val = next(iter(uniq))
            cond = uniq[val][0]
            query = f"【{std_code}】的{cond}中，{b['key_col']}为 {b['key_val']} 时，{b['col']}是多少？" \
                if cond else f"【{std_code}】中，{b['key_col']}为 {b['key_val']} 时，{b['col']}是多少？"
            cases.append({
                "case_type": "table",
                "query":     query,
                "gold":      _with_unit(val),
                "source":    f"{std_code} {cond}".strip(),
                "table_meta": _table_meta(std_code, b["key_col"], b["key_val"], b["col"], cond),
            })
            continue

        # 多条件不同值：出一条精准题 + 一条模糊题
        items = list(uniq.items())  # [(val, [cond, ...]), ...]
        if len(cases) < count:
            p_val, p_conds = rng.choice(items)
            p_cond = p_conds[0]
            p_query = f"【{std_code}】的{p_cond}中，{b['key_col']}为 {b['key_val']} 时，{b['col']}是多少？" \
                if p_cond else f"【{std_code}】中，{b['key_col']}为 {b['key_val']} 时，{b['col']}是多少？"
            cases.append({
                "case_type": "table",
                "query":     p_query,
                "gold":      _with_unit(p_val),
                "source":    f"{std_code} {p_cond}".strip(),
                "table_meta": _table_meta(std_code, b["key_col"], b["key_val"], b["col"], p_cond),
            })
        if len(cases) < count:
            parts = [f"{'、'.join(conds)}为 {_with_unit(val)}" for val, conds in items]
            f_query = f"【{std_code}】中，{b['key_col']}为 {b['key_val']} 时，{b['col']}是多少？"
            cases.append({
                "case_type": "table",
                "query":     f_query,
                "gold":      "，".join(parts),
                "source":    f"{std_code} 多条件合并（{len(items)} 个取值）",
                "table_meta": _table_meta(std_code, b["key_col"], b["key_val"], b["col"], ""),
            })
    return cases


def _gen_table_cases_notag(buckets: dict, count: int, rng: random.Random, kb=None) -> List[dict]:
    """无标号表格题：跨标准合并同签名桶，确保去掉标准编号后问题不歧义

    - 分组键 = (产品对象语境, 主键列, 主键值, 目标列)：**不同产品对象的标准不合并**，
      并给问题注入产品语境（如「给水用硬聚氯乙烯（PVC-U）管材中，公称外径为 63 时，壁厚是多少？」），
      使领域专家不看标准编号也能定位回答——无标号表格题质量低的核心修复。
    - 同组内同条件出现不同取值 → 无法区分 → 丢弃
    - 取值唯一 → 细致题（可带表条件）；多取值且条件可区分 → 广泛题（列举全部取值）
    - 无 kb 或产品语境提取失败时回退旧模板（不带前缀），不阻断出题
    """
    prod_map = _product_context_map(kb, buckets) if kb is not None else {}
    gbuckets: dict = {}
    for b in buckets.values():
        sc = b.get("std_code") or ""
        prod = prod_map.get(sc, "")
        gk = (prod, b["key_col"], b["key_val"], b["col"])
        g = gbuckets.setdefault(gk, {
            "prod": prod, "key_col": b["key_col"], "key_val": b["key_val"],
            "col": b["col"], "unit": b["unit"], "entries": [],
        })
        for cond, v in b["entries"]:
            if (cond, v) not in g["entries"]:
                g["entries"].append((cond, v))

    cases: List[dict] = []
    pool = list(gbuckets.values())
    rng.shuffle(pool)
    for g in pool:
        if len(cases) >= count:
            break

        # 无标号表格题必须带产品语境：无语境的问题无法定位文档（评测实证产生
        # 「上传文档中，……」不可检索题，两个模块均遗漏），直接丢弃不产出。
        prod = g["prod"]
        if not prod:
            continue

        # 同条件不同取值 → 无标号无法区分，丢弃保证正确性
        by_cond: dict = {}
        for cond, v in g["entries"]:
            by_cond.setdefault(cond, set()).add(v)
        if any(len(vs) > 1 for vs in by_cond.values()):
            continue

        unit = g["unit"]

        def _with_unit(v):
            return v if unit in v else f"{v} {unit}".strip()

        def _q(cond: str) -> str:
            # 产品语境 + 条件 + 主键值 + 目标列，专家不看标准编号也能定位
            if prod and cond:
                return f"{prod}中，{cond}下，{g['key_col']}为 {g['key_val']} 时，{g['col']}是多少？"
            if prod:
                return f"{prod}中，{g['key_col']}为 {g['key_val']} 时，{g['col']}是多少？"
            return f"{g['key_col']}为 {g['key_val']} 时，{g['col']}是多少？"

        uniq: dict = {}
        for cond, v in g["entries"]:
            uniq.setdefault(v, []).append(cond)

        if len(uniq) != 1:
            # 多取值：gold 需列举全部取值，模型无法保证穷举（评测实证此类题被判
            # error/omission 高发——如「项目=锌」跨 10 表）。无标号模式下无法用表
            # 号限定，直接丢弃，只产出取值全局唯一的精准题。
            continue

        # 取值全局唯一 → 细致题
        val = next(iter(uniq))
        cond = uniq[val][0]
        cases.append({
            "case_type": "table",
            "query":     _q(cond),
            "gold":      _with_unit(val),
            "source":    f"{prod} {g['key_col']}={g['key_val']} 取值全库唯一".strip(),
            "table_meta": _table_meta("", g["key_col"], g["key_val"], g["col"], cond),
            "prod_ctx":  prod,
        })
    return cases


def _normalize_std_code(s: str) -> str:
    """标准号归一化：去全部空白与连接号差异，跨格式比对（GB/T 2148-1991 == GB/T2148—1991）"""
    s = (s or "").strip().upper()
    s = re.sub(r"[\s\-—–~]", "", s)
    return s


def _extract_std_filters(text: str) -> set:
    """从用户自定义出题要求中提取标准号集合（归一化）。
    匹配形如 GB/T 2148-1991、GB 96-1985、GB/T 39138.2-2020、GB/Z xxx 等。
    用户提示词里给出「针对以下文档出题」清单时，仅对这些标准抽样出题。"""
    out = set()
    for m in re.finditer(r"(GB/T|GB/Z|GBZ|GB)\s*(\d+(?:\.\d+)?)\s*[-—–~]\s*(\d{4})",
                         text or "", flags=re.I):
        prefix, num, year = m.group(1).upper(), m.group(2), m.group(3)
        out.add(_normalize_std_code(f"{prefix}{num}-{year}"))
    return out


def _clause_groups(kb, rng: random.Random, std_filter: set = None) -> dict:
    """条款候选池：按标准分组，过滤过短/过长条款；std_filter 非空时只保留指定标准"""
    groups: dict = {}
    for (std_code, _cid), cl in kb.clause_index.items():
        if std_filter and _normalize_std_code(std_code) not in std_filter:
            continue
        text = (cl.text or "").strip()
        if 40 <= len(text) <= 600:
            groups.setdefault(std_code, []).append(cl)
    return groups


def _to_markdown(cases: List[dict]) -> str:
    """生成与 /eval/parse 兼容的 Markdown 测试用例文件"""
    lines = [
        "# 自动生成的评测用例",
        "",
        "| 序号 | 类型 | Query | 标准答案 | 来源 | 来源原文 | 关键答案点 | 子问题 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, c in enumerate(cases, 1):
        # Markdown 表格单元格不能含换行/竖线
        q = c["query"].replace("\n", " ").replace("|", "｜")
        g = (c.get("gold") or "").replace("\n", " ").replace("|", "｜")
        typ = c.get("case_type") or ""
        source = c.get("source") or "；".join(c.get("source_refs") or [])
        source = source.replace("\n", " ").replace("|", "｜")
        source_excerpt = (c.get("source_excerpt") or "").replace("\n", " ").replace("|", "｜")
        kp = c.get("key_points") or []
        kp_json = (json.dumps(kp, ensure_ascii=False) if kp else "").replace("\n", " ").replace("|", "｜")
        sq = c.get("sub_queries") or []
        sq_json = (json.dumps(sq, ensure_ascii=False) if sq else "").replace("\n", " ").replace("|", "｜")
        lines.append(f"| {i} | {typ} | {q} | {g} | {source} | {source_excerpt} | {kp_json} | {sq_json} |")
    return "\n".join(lines) + "\n"


def _clause_candidate_stream(kb, llm, rng: random.Random, with_std_tag: bool,
                            custom_requirement: str = "", std_filter: set = None):
    """条款题候选流（惰性）：round-robin 遍历全部合格条款候选，批量并发出题、逐条 yield。

    出题由串行改为 CLAUSE_GEN_PARALLEL_WORKERS 并发（保持惰性：并发窗口内完成一个
    yield 一个并补一个新任务，消费方达标即停止拉取），显著缩短条款题生成等待。
    不预先截断数量，由消费方（_qualify_stream）按「目标合格数」决定拉取多少；每条候选
    已做基础格式校验（问答非空、答案含数字或足够长、无标号模式残留编号即弃），
    再交由上层歧义质检。
    """
    clause_prompt = (CLAUSE_QA_PROMPT_JSON if with_std_tag else CLAUSE_QA_PROMPT_NOTAG_JSON)
    groups = _clause_groups(kb, rng, std_filter=std_filter)
    total_clauses = sum(len(v) for v in groups.values())
    if total_clauses <= 0:
        return
    samples = _sample_round_robin(groups, total_clauses, rng)
    workers = max(1, min(int(getattr(_cfg, "CLAUSE_GEN_PARALLEL_WORKERS", 8)), 16))

    def _gen_one(cl):
        try:
            user_content = clause_prompt.format(
                std_code=cl.standard_code,
                clause_id=cl.clause_id,
                title=cl.title or "",
                text=(cl.text or "").strip(),
            )
            # 用户自定义出题要求追加到 Prompt 末尾（如"问题要贴近现场使用场景"）
            if custom_requirement.strip():
                user_content += f"\n\n【用户补充出题要求，请严格遵循】{custom_requirement.strip()}"
            res = llm.chat(
                [{"role": "user", "content": user_content}],
                model=_cfg.LLM_MODEL, max_tokens=512,
            )
            # 思考型模型 content 可能为空，降级解析 reasoning
            text = (res.get("answer", "").strip()
                    or (res.get("reasoning") or "").strip())
            data = _extract_json_object(text)
            query = str(data.get("question") or data.get("query") or "").strip()
            gold  = str(data.get("answer") or data.get("gold") or "").strip()
            if not query or not gold:
                # 兼容旧「问题：X / 答案：Y」两行格式
                qm = _Q_RE.search(text)
                am = _A_RE.search(text)
                query = qm.group(1).strip() if qm else ""
                gold  = am.group(1).strip() if am else ""
        except Exception as e:  # noqa: BLE001
            logger.error(f"条款出题失败 [{cl.standard_code}/{cl.clause_id}]: {e}")
            return None

        # 基础格式校验：问题/答案均非空；答案含数字或足够长（纯文字规定也有效），过滤坏题
        gold_ok = (any(ch.isdigit() for ch in gold) or len(gold) >= 15)
        if len(query) < 5 or len(gold) < 5 or query == gold or not gold_ok:
            return None
        # 无标号模式：问题/答案残留标准编号即判坏题（模型未遵守禁令）
        if not with_std_tag and _has_std_code(query, gold):
            return None

        return {
            "case_type": "clause",
            "query":     query,
            "gold":      gold,
            "source":    f"{cl.standard_code} 条款{cl.clause_id} {cl.title or ''}".strip(),
            # 无标号模式注入产品语境（供广泛题融合按语境分组，避免空组跨标准乱融合）
            "prod_ctx":  _product_context(kb, cl.standard_code) if not with_std_tag else "",
        }

    it = iter(samples)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending = set()
        for _ in range(workers):
            try:
                pending.add(ex.submit(_gen_one, next(it)))
            except StopIteration:
                break
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    item = fut.result()
                except Exception as e:  # noqa: BLE001
                    logger.error(f"条款并发出题异常：{e}")
                    item = None
                try:
                    pending.add(ex.submit(_gen_one, next(it)))
                except StopIteration:
                    pass
                if item:
                    yield item


def _group_key(case: dict, with_std_tag: bool = True) -> tuple:
    """基础题粗分组键：(标准号, 类型标签)。

    - 表格题：类型标签 = "table"（同标准表格题即可融合，不再按目标列名细分）
    - 条款题：类型标签 = "clause"
    标准号从 source/query 文本正则提取；无标号模式表格题无标准号时按空串归组。

    无标号模式（with_std_tag=False）：标准号不存在，按「产品对象语境 × 目标列」归组，
    避免互不相关的标准被并入同一空标准组后 LLM 乱融合出跨文档多跳题（评测实证：
    此类题检索不可达，两个模块均全漏）。表格题取 prod_ctx/table_meta.col；
    条款题取 prod_ctx（无语境时归空组，宁缺毋滥）。
    """
    if not with_std_tag:
        prod = (case.get("prod_ctx") or "").strip()
        if case.get("case_type") == "table":
            meta = case.get("table_meta") or {}
            col = (meta.get("col") or "").strip()
            return (prod, f"table:{col}")
        return (prod, "clause")
    src = (case.get("source") or "").strip()
    q = (case.get("query") or "").strip()
    m = _STD_IN_TEXT.search(src) or _STD_IN_TEXT.search(q)
    std = re.sub(r"\s+", "", m.group(1)).upper() if m else ""
    if case.get("case_type") == "table":
        # 放宽：同标准表格题即可融合（不再按脆弱的目标列名正则细分，避免分组过散
        # 导致可融合组极少、广泛题严重不足）
        return (std, "table")
    return (std, "clause")


def _group_basic_cases(basic_cases: List[dict], with_std_tag: bool = True) -> dict:
    """把已通过质检的基础题归组（表格题 + 条款题可同组融合），仅保留组内 >=2 道题的分组。

    有标号模式：按「标准号」跨类型归组，最大化融合材料供给（旧实现按
    (标准号, 目标列名) 细分导致分组过散，已放宽）。
    无标号模式：按「产品语境 × 目标列」归组（见 _group_key），禁止跨标准乱融合——
    评测实证跨文档多跳题两个模块均全漏（broad 9/9 omission），宁少勿滥。
    """
    groups: dict = {}
    for c in basic_cases:
        key, _type_label = _group_key(c, with_std_tag=with_std_tag)
        groups.setdefault(key, []).append(c)
    return {k: v for k, v in groups.items() if len(v) >= 2}


def _build_rule_broad(std: str, key_col: str, col: str, items: List[dict]) -> dict | None:
    """表格题规则化融合广泛题：不调 LLM。由规则融合通道传入已分组（同标准、
    同(主键列, 目标列)）的表格题列表（items 主键值互异）。

    输出：模板化广泛题 dict（query 泛化为跨主键值列举、gold 逐值列举、key_points 来自
    各子题答案与来源），或 None（主键值不区分 → 融合无信息增益）。
    """
    kvs = [str(c["table_meta"]["key_val"]) for c in items]
    if len(set(kvs)) < 2:
        return None
    if len(kvs) > 4:
        query = (f"【{std}】中，不同{key_col}（如 {'、'.join(kvs[:3])} 等）"
                 f"对应的{col}分别是多少？")
    else:
        query = f"【{std}】中，{key_col}分别为 {'、'.join(kvs)} 时，{col}分别是多少？"
    gold = "；".join(f"{kvs[i]}时为{items[i]['gold']}" for i in range(len(items)))
    key_points = [
        {"point": f"{kvs[i]}时{col}为{items[i]['gold']}", "evidence": items[i]["source"]}
        for i in range(len(items))
    ]
    refs = list(dict.fromkeys(c["source"] for c in items))
    return {
        "case_type":      "broad",
        "query":          query,
        "gold":           gold,
        "key_points":     key_points,
        "source":         "；".join(refs),
        "source_refs":    refs,
        "source_excerpt": "",
        "expected_sources": refs,
        "sub_queries":    [c["query"] for c in items],
        "rule_merged":    True,
        "discarded":      False,
        "quality_checks": {"rule_merge": "表格题规则化融合（无 LLM 出题/质检）"},
    }


def _gen_broad_from_basic(basic_cases: List[dict], kb, llm, need: int,
                          rng: random.Random, used_subs: set | None = None,
                          allow_reuse: bool = False, with_std_tag: bool = True):
    """广泛题：由同组基础题（表格/条款）LLM 融合而成，替代旧的「品类×属性凭空造题」。

    流程：结构化粗分组 → 每组切成 2~6 道子题的 chunk → LLM 融合（问题泛化 / 答案合并 /
    关键点提炼）→ 融合质检（涵盖子问题 + 无悬空指代）。候选题之间并行处理。

    need：本轮至多需产出的广泛题数（用于控制单轮 chunk 上限，多留 2 倍余量应对融合丢弃）。
    used_subs：跨轮累积的「已用作子题」的基础题 query 集合，用于迭代补足时避免同一道基础
    题被重复融合、产出雷同广泛题；每道子题最多参与一次融合。
    """
    if used_subs is None:
        used_subs = set()

    # ── 规则融合通道（有标号模式）：直接扫描 kb.table_index，按「同标准同(主键列,目标列)」
    #    聚合不同主键值（如 dn20/dn25/dn32 的壁厚），用模板直接融合为广泛题
    #    （不调 LLM 出题/质检），优先满足 need ──
    if with_std_tag:
        table_index = getattr(kb, "table_index", None)
        if table_index:
            rule_buckets: dict = {}  # (std, key_col, col) -> {key_val: (val, unit)|(None,unit)(歧义)}
            for (_std, _tid), _t in table_index.items():
                if len(getattr(_t, "rows", [])) < 2 or len(getattr(_t, "columns", [])) < 2:
                    continue
                _kc = next((c for c in _t.columns if c.is_key), _t.columns[0])
                for _row in _t.rows:
                    _kv = str(_row.get(_kc.name, "")).strip()
                    if _kv in _EMPTY_VALUES:
                        continue
                    for _c in _t.columns:
                        if _c.name == _kc.name or not _is_meaningful_col(_c.name):
                            continue
                        _val = str(_row.get(_c.name, "")).strip()
                        if _val in _EMPTY_VALUES or not _is_meaningful_gold(_val):
                            continue
                        _u = str(_c.unit) if getattr(_c, "unit", None) else ""
                        _key = (str(_std), _kc.name, _c.name)
                        _m = rule_buckets.setdefault(_key, {})
                        if _kv not in _m:
                            _m[_kv] = (_val, _u)
                        elif _m[_kv][0] != _val:
                            _m[_kv] = (None, _u)  # 同主键值跨表/跨条件不同值 → 标记歧义剔除
            rule_pool = []
            for (_std, _kc, _col), _kvmap in rule_buckets.items():
                _clean = {k2: v2 for k2, v2 in _kvmap.items() if v2[0] is not None}
                if len(_clean) >= 2:
                    rule_pool.append((_std, _kc, _col, _clean))
            rng.shuffle(rule_pool)
            rule_made = 0
            for _std, _kc, _col, _kvmap in rule_pool:
                if rule_made >= need:
                    break
                _items = []
                for _kv_s, (_val, _u) in _kvmap.items():
                    _gold = _val if (_u and _u in _val) else (f"{_val} {_u}".strip() if _u else _val)
                    _items.append({
                        "case_type":  "table",
                        "query":      f"【{_std}】中{_kc}为{_kv_s}时，{_col}是多少？",
                        "gold":       _gold,
                        "source":     str(_std),
                        "table_meta": _table_meta(_std, _kc, _kv_s, _col, ""),
                    })
                merged = _build_rule_broad(_std, _kc, _col, _items)
                if merged:
                    rule_made += 1
                    logger.info(f"表格题规则融合产出广泛题：{merged['query'][:60]}")
                    yield merged
            need -= rule_made
            if need <= 0:
                return
            logger.info(f"广泛题规则融合产出 {rule_made} 道，剩余 {need} 道走 LLM 融合")

    groups = _group_basic_cases(basic_cases, with_std_tag=with_std_tag)
    if not groups:
        logger.warning("广泛题融合跳过：无 >=2 道题的同组基础题（子题池不足或分组过散）")
        return

    # 每组排除已用子题后，切成若干「2~6 道子题」的融合 chunk
    def _build_chunks(exclude_used: bool) -> List[List[dict]]:
        _chunks: List[List[dict]] = []
        _keys = list(groups.keys())
        rng.shuffle(_keys)
        for k in _keys:
            if exclude_used:
                items = [c for c in groups[k] if (c.get("query") or "") not in used_subs]
            else:
                items = list(groups[k])
            if len(items) < 2:
                continue
            rng.shuffle(items)
            for i in range(0, len(items) - 1, 6):
                sub = items[i:i + 6]
                if len(sub) >= 2:
                    _chunks.append(sub)
        rng.shuffle(_chunks)
        # 多留余量应对融合质检丢弃，本轮最多取 need*2 个 chunk
        return _chunks[:max(need * 2, need)]

    chunks = _build_chunks(exclude_used=not allow_reuse)
    # 材料枯竭：排除已用子题后 chunk 不足以覆盖本轮需求时，允许复用已用子题，
    # 避免因子题单次消耗殆尽而过早停止产出（广泛题不足的关键修复之一）。
    if len(chunks) < need and not allow_reuse:
        reuse_chunks = _build_chunks(exclude_used=False)
        if len(reuse_chunks) > len(chunks):
            logger.info(f"广泛题融合材料不足（{len(chunks)}<{need}），允许复用已用子题 → {len(reuse_chunks)} 个 chunk")
            chunks = reuse_chunks
    if not chunks:
        logger.warning("广泛题融合跳过：无可切出 >=2 道子题的 chunk（子题池不足或分组过散）")
        return
    # 标记本轮 chunk 的子题为已用（无论融合成败，避免下轮重试同样输入产出雷同题）
    for sub in chunks:
        for c in sub:
            used_subs.add(c.get("query") or "")

    def process(sub_cases: List[dict]):
        local_llm = get_client()
        sub_qa = "\n".join(
            f"{j}. 问题：{c.get('query', '')}\n   答案：{c.get('gold', '')}"
            for j, c in enumerate(sub_cases, 1)
        )
        sub_queries = [c.get("query", "") for c in sub_cases]
        # 来源标签并集（各子题 source），作为 expected_sources / source_refs
        refs: List[str] = []
        for c in sub_cases:
            s = (c.get("source") or "").strip()
            if s and s not in refs:
                refs.append(s)
        label = refs[0] if refs else ""

        try:
            res = local_llm.chat(
                [{"role": "user", "content": BROAD_MERGE_PROMPT.format(sub_qa=sub_qa)}],
                model=_cfg.LLM_MODEL, max_tokens=1024,
            )
            text = (res.get("answer", "").strip()
                    or (res.get("reasoning") or "").strip())
        except Exception as e:
            logger.error(f"广泛题融合调用失败：{e}")
            return None

        data = _extract_json_object(text)
        query = str(data.get("question") or data.get("query") or "").strip()
        gold = str(data.get("reference_answer") or data.get("answer") or data.get("gold") or "").strip()
        key_points = _normalise_key_points(data.get("key_points"))

        if len(query) < 8 or len(gold) < 10 or not key_points:
            return None
        if _has_std_code(query, gold):
            return None

        key_points_text = _format_key_points(key_points)
        # 融合质检（合并版）：单次 LLM 调用同时判「融合涵盖 + 悬空指代」，广泛题每题
        # 质检由 2 次降至 1 次；不通过时先尝试改写问题一次再复检（BASIC_CASE_REPAIR 控制），
        # 修复成功即入库，避免「只丢弃不修复」浪费已融合的候选题。
        repair_broad = getattr(_cfg, "BASIC_CASE_REPAIR", True)
        max_attempts = 2 if repair_broad else 1
        repaired_q = False
        checks: dict = {}
        for attempt in range(max_attempts):
            sup, dang = _run_broad_combined_check(local_llm, query, key_points_text)
            checks = {"question_keypoint_match": sup, "dangling_reference": dang}
            fail_reason = ""
            if not sup.get("passed"):
                fail_reason = f"融合涵盖不通过：{sup.get('reason', '')}"
            elif not dang.get("passed"):
                fail_reason = f"悬空指代不通过：{dang.get('reason', '')}"
            if not fail_reason:
                break  # 两项质检均通过
            fixed = (_try_repair_broad_question(query, key_points_text, fail_reason, local_llm)
                     if attempt == 0 else None)
            if fixed:
                query, repaired_q = fixed, True
                continue
            return _build_discarded_broad_case(
                query, gold, "", refs, label, "", checks, fail_reason, key_points)
        if repaired_q:
            checks["repaired"] = True

        return {
            "case_type": "broad",
            "query":     query,
            "gold":      gold,
            "key_points": key_points,
            "source":    "；".join(refs),
            "source_refs": refs,
            "source_excerpt": "",
            "expected_sources": refs,
            "sub_queries": sub_queries,
            "discarded": False,
            "repaired":  repaired_q,
            "quality_checks": checks,
        }


    workers = min(BROAD_GEN_PARALLEL_WORKERS, max(1, len(chunks)))
    logger.info(f"广泛题融合并行启动：候选chunk={len(chunks)} 并发={workers}")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = set()
        it = iter(chunks)
        for _ in range(workers):
            try:
                pending.add(executor.submit(process, next(it)))
            except StopIteration:
                break
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    item = fut.result()
                except Exception as e:
                    logger.error(f"广泛题融合候选处理失败：{e}", exc_info=True)
                    item = None
                try:
                    pending.add(executor.submit(process, next(it)))
                except StopIteration:
                    pass
                if item:
                    yield item


# ──────────────────── 接口：生成评测用例（SSE 流式）──────────────────────

@router.post("/eval/generate-cases")
def generate_cases(
    req: GenCasesRequest,
    user: User = Depends(get_current_user),
):
    """从知识库抽样生成 QA 用例：表格题（数据提取）+ 条款题（LLM 出题），二者统一过
    规则预筛 + LLM 歧义质检；当 broad_count>0 时，额外把同组基础题融合成广泛题（有标准
    答案、关键点、子问题溯源）。广泛题不再是独立模式，而是「基础题 + 追加整合的广泛题」。"""
    table_count  = max(0, min(int(req.table_count), 50))
    clause_count = max(0, min(int(req.clause_count), 50))
    with_std_tag = bool(req.with_std_tag)
    broad_count  = max(0, min(int(req.broad_count), 50))
    custom_requirement = (req.custom_requirement or "").strip()[:500]
    # 从自定义要求中提取标准号清单（如「针对 GB/T 2148-1991 出题」），
    # 命中则把表格题/条款题的抽样范围限定到这些标准；未命中则全库抽样 + Prompt 文字追加
    std_filter = _extract_std_filters(custom_requirement)

    def _event_dicts():
        """生成用例的事件流：产出 dict（由 event_stream 统一序列化 + 心跳保活）。

        所有阻塞式补足（LLM 出题/质检/融合）都在后台线程执行本生成器，主 SSE 生成器
        在队列长时间为空时发送心跳注释行，避免连接空闲超时被断开（前端 network error）。
        """
        from retrieval.retriever import get_kb

        llm = get_client()
        rng = random.Random()
        try:
            kb = get_kb()
        except Exception as e:
            yield {"type": "error", "message": f"知识库加载失败：{e}"}
            return

        T, C, B = table_count, clause_count, broad_count
        total = T + C + B
        yield {"type": "start", "total": total}

        # 自定义要求中的标准清单：校验知识库命中情况，未命中明确告警（避免默默全库乱出）
        if std_filter:
            kb_std = {_normalize_std_code(sc) for (sc, _c) in kb.clause_index.keys()}
            kb_std |= {_normalize_std_code(sc) for (sc, _t) in kb.table_index.keys()}
            missing = sorted(std_filter - kb_std)
            if missing:
                yield {"type": "warning",
                       "message": f"提示词中 {len(missing)} 个标准未在知识库找到，将仅对其余命中标准出题：{', '.join(missing)}"}
            else:
                yield {"type": "status",
                       "message": f"已按提示词限定到 {len(std_filter)} 个标准出题"}

        cases: List[dict] = []
        discarded_cases: List[dict] = []
        basic_pool: List[dict] = []      # 融合池：对外基础题 + 额外预备题
        idx = 0

        def _disc_evt(d: dict) -> dict:
            discarded_cases.append(d)
            return {"type": "discard", "discarded": len(discarded_cases),
                    "reason": d.get("discard_reason", ""), "case": d}

        def _prog_evt(c: dict) -> dict:
            nonlocal idx
            idx += 1
            cases.append(c)
            return {"type": "progress", "index": idx, "total": total, "case": c}

        def _drain(stream, out: list):
            """消费 _qualify_stream：实时 yield discard 事件（前端可见 + 天然心跳），
            结束时把聚合结果写入 out=[qualified, exhausted]。

            保底回收（salvaged）事件：该题先前已作为 discard 推送并计入 discarded_cases，
            现被评分回收为合格题（已并入 qualified，稍后由 _prog_evt 输出），故需从
            discarded_cases 中按对象身份移除，避免最终 done 事件里重复计数。"""
            for e in stream:
                if e["ev"] == "discarded":
                    yield _disc_evt(e["case"])
                elif e["ev"] == "salvaged":
                    orig = e.get("orig")
                    for i, d in enumerate(discarded_cases):
                        if d is orig:
                            discarded_cases.pop(i)
                            break
                else:  # done
                    out[0] = e["qualified"]
                    out[1] = e["exhausted"]

        # 融合池额外预备量：每道广泛题约需 POOL_PER_BROAD 道同组基础题（含融合失败/质检
        # 丢弃余量）。额外题优先由「表格题」承担——表格题纯规则产出、不调 LLM 出题，快且
        # 稳定；表格候选枯竭再由条款题补缺口。
        pool_extra = B * POOL_PER_BROAD if B > 0 else 0

        # 候选池：表格题纯规则一次性产出（大上限，不调 LLM）；条款题惰性逐条 LLM 出题。
        # 二者均由 _qualify_stream 按「目标合格数」惰性消费，质检丢弃的题持续回填补足。
        table_iter = iter(_gen_table_cases(kb, TABLE_CANDIDATE_CAP, rng,
                                           with_std_tag=with_std_tag,
                                           std_filter=std_filter))
        clause_iter = _clause_candidate_stream(kb, llm, rng, with_std_tag,
                                              custom_requirement=custom_requirement,
                                              std_filter=std_filter)

        # ── 阶段 1：基础题补足（对外 T 表格 + C 条款）+ 融合池额外预备 ──
        # 融合池额外预备优先由表格题承担（纯规则、不调 LLM 出题，快且稳定）；
        # 表格候选枯竭导致预备不足时，缺口再转由条款题承担。
        yield {"type": "status", "stage": "正在抽取并质检表格题（含广泛题融合池预备）…"}
        table_out: list = [[], False]
        for ev in _drain(_qualify_stream(table_iter, llm, T + pool_extra, with_std_tag), table_out):
            yield ev
        table_qual, table_exh = table_out

        # 表格题未能补足融合池额外预备时，缺口转由条款题承担
        pool_short = max(0, (T + pool_extra) - len(table_qual))
        yield {"type": "status",
               "stage": "正在逐条出题并质检条款题（含广泛题融合池预备，可能耗时较久）…"}
        clause_out: list = [[], False]
        for ev in _drain(_qualify_stream(clause_iter, llm, C + pool_short, with_std_tag), clause_out):
            yield ev
        clause_qual, clause_exh = clause_out

        # 融合池 = 全部合格基础题（对外 T+C 条 + 额外预备题）
        basic_pool = table_qual + clause_qual

        # 对外基础题：表格前 T 条、条款前 C 条（其余合格题仅进融合池，不计入对外基础题数；
        # 当 T=C=0 而 B>0 时，合格题全部作为融合子题，不产出对外基础题）
        for c in table_qual[:T]:
            yield _prog_evt(c)
        for c in clause_qual[:C]:
            yield _prog_evt(c)

        # ── 阶段 2：广泛题融合 + 迭代补足（不足则追加基础题扩充融合池再融合）──
        if B > 0:
            yield {"type": "status", "stage": "正在融合同组基础题生成广泛题…"}
            used_subs: set = set()
            broad_made = 0
            rounds = 0
            while broad_made < B and rounds < MAX_BROAD_ROUNDS:
                rounds += 1
                need = B - broad_made
                # 第 2 轮起融合材料大概率已消耗，显式允许复用已用子题，避免过早枯竭停产
                for case in _gen_broad_from_basic(basic_pool, kb, llm, need, rng, used_subs,
                                                  allow_reuse=(rounds >= 2),
                                                  with_std_tag=with_std_tag):
                    if case.get("discarded"):
                        logger.info(f"广泛题融合丢弃：{case.get('discard_reason', '')}")
                        yield _disc_evt(case)
                        continue
                    if broad_made >= B:
                        break
                    broad_made += 1
                    yield _prog_evt(case)
                if broad_made >= B:
                    break
                # 不足：追加基础题扩充融合池（表格优先——纯规则不调 LLM，快且稳定；
                # 表格追加不足目标再用条款题补缺口），候选枯竭则停止
                if clause_exh and table_exh:
                    logger.info("广泛题补足停止：表格/条款候选均已枯竭")
                    break
                yield {"type": "status", "stage": "广泛题不足，正在追加基础题扩充融合池…"}
                add_t_out: list = [[], False]
                for ev in _drain(_qualify_stream(table_iter, llm, REFILL_STEP, with_std_tag), add_t_out):
                    yield ev
                add_t, table_exh = add_t_out
                add_c: List[dict] = []
                c_need = max(0, REFILL_STEP - len(add_t))
                if c_need > 0 and not clause_exh:
                    add_c_out: list = [[], False]
                    for ev in _drain(_qualify_stream(clause_iter, llm, c_need, with_std_tag), add_c_out):
                        yield ev
                    add_c, clause_exh = add_c_out
                if not add_c and not add_t:
                    logger.info("广泛题补足停止：追加基础题无新增合格题")
                    break
                basic_pool += add_t + add_c
            if broad_made < B:
                logger.warning(f"广泛题实际产出 {broad_made}/{B}（融合池或候选不足）")

        yield {
            "type":     "done",
            "total":    len(cases),
            "cases":    cases,
            "discarded_count": len(discarded_cases),
            "discarded_cases": discarded_cases,
            "markdown": _to_markdown(cases),
        }

        # ── 自动保存生成历史（失败不影响本次返回）──
        try:
            b_cnt = sum(1 for c in cases if c.get("case_type") == "broad")
            t_cnt = sum(1 for c in cases if c.get("case_type") == "table")
            c_cnt = len(cases) - t_cnt - b_cnt
            tag_label = "" if with_std_tag else "·无标号"
            segs = []
            if t_cnt:
                segs.append(f"表格题 {t_cnt}")
            if c_cnt:
                segs.append(f"条款题 {c_cnt}")
            if b_cnt:
                segs.append(f"广泛题 {b_cnt}")
            name = f"{' + '.join(segs) if segs else '空'} · 共 {len(cases)} 条{tag_label}"
            db = SessionLocal()
            payload = {"cases": cases, "discarded_cases": discarded_cases}
            db.add(GenSession(
                user_id=user.id,
                name=name,
                results_json=json.dumps(payload, ensure_ascii=False),
            ))
            db.commit()
            db.close()
        except Exception as e:
            logger.error(f"保存生成历史失败: {e}")

    # 脱离式执行：生成跑在后台线程、事件入总线，切页/断连不中断；
    # 同 kind 已有运行中任务时本请求直接附着（回放+实时跟随），不重复启动
    bus, created = task_bus.start_or_attach("gen")
    if created:
        task_bus.run_in_background(bus, _event_dicts)
    else:
        logger.info("📎 用例生成任务已在运行，本次请求直接附着实时进度（回放+跟随）")
    return _sse_response(task_bus.sse_attach(bus, _sse, SSE_HEARTBEAT_SEC))


# ──────────────────── 接口：生成历史 ───────────────────────────────────────────────────

@router.get("/eval/generate/task")
def gen_task_status(user: User = Depends(get_current_user)):
    """查询当前运行中的用例生成任务：供前端切换页面后判断是否重连回放进度。"""
    bus = task_bus.get_active("gen")
    if bus is None:
        return {"running": False}
    return {"running": True, "task_id": bus.task_id, "events": bus.event_count()}


@router.get("/eval/generate/stream")
def gen_stream(user: User = Depends(get_current_user)):
    """附着到运行中用例生成的 SSE 事件流：从头回放全部历史事件后实时跟随。"""
    bus = task_bus.get_active("gen")
    if bus is None:
        raise HTTPException(status_code=404, detail="无运行中的用例生成任务")
    return _sse_response(task_bus.sse_attach(bus, _sse, SSE_HEARTBEAT_SEC))


@router.get("/eval/generate/history")
def list_gen_history(
    user: User = Depends(get_current_user),
):
    """返回当前用户所有用例生成历史（不含详细结果，按时间倒序）"""
    db = SessionLocal()
    try:
        sessions = (
            db.query(GenSession)
            .filter(GenSession.user_id == user.id)
            .order_by(GenSession.created_at.desc())
            .all()
        )
        out = []
        for s in sessions:
            raw = json.loads(s.results_json)
            cases = raw.get("cases", []) if isinstance(raw, dict) else raw
            discarded_cases = raw.get("discarded_cases", []) if isinstance(raw, dict) else []
            t_cnt = sum(1 for c in cases if c.get("case_type") == "table")
            b_cnt = sum(1 for c in cases if c.get("case_type") == "broad")
            out.append({
                "id":           s.id,
                "name":         s.name,
                "created_at":   to_local(s.created_at).isoformat() if s.created_at else None,
                "total":        len(cases),
                "table_count":  t_cnt,
                "clause_count": len(cases) - t_cnt - b_cnt,
                "broad_count":  b_cnt,
                "discarded_count": len(discarded_cases),
            })
        return out
    finally:
        db.close()


@router.get("/eval/generate/history/{session_id}")
def get_gen_session(
    session_id: str,
    user: User = Depends(get_current_user),
):
    """返回指定生成记录完整内容（用例列表 + Markdown，供预览/下载/导入评测）"""
    db = SessionLocal()
    try:
        s = db.query(GenSession).filter(
            GenSession.id == session_id,
            GenSession.user_id == user.id,
        ).first()
        if not s:
            raise HTTPException(status_code=404, detail="生成记录不存在")
        raw = json.loads(s.results_json)
        cases = raw.get("cases", []) if isinstance(raw, dict) else raw
        discarded_cases = raw.get("discarded_cases", []) if isinstance(raw, dict) else []
        t_cnt = sum(1 for c in cases if c.get("case_type") == "table")
        b_cnt = sum(1 for c in cases if c.get("case_type") == "broad")
        return {
            "id":           s.id,
            "name":         s.name,
            "created_at":   to_local(s.created_at).isoformat() if s.created_at else None,
            "total":        len(cases),
            "table_count":  t_cnt,
            "clause_count": len(cases) - t_cnt - b_cnt,
            "broad_count":  b_cnt,
            "discarded_count": len(discarded_cases),
            "discarded_cases": discarded_cases,
            "cases":        cases,
            "markdown":     _to_markdown(cases),
        }
    finally:
        db.close()


@router.delete("/eval/generate/history/{session_id}")
def delete_gen_session(
    session_id: str,
    user: User = Depends(get_current_user),
):
    """删除指定用例生成记录（仅限本人）"""
    db = SessionLocal()
    try:
        s = db.query(GenSession).filter(
            GenSession.id == session_id,
            GenSession.user_id == user.id,
        ).first()
        if not s:
            raise HTTPException(status_code=404, detail="生成记录不存在")
        db.delete(s)
        db.commit()
        return {"ok": True}
    finally:
        db.close()


@router.post("/eval/generate/history/batch-delete")
def batch_delete_gen_sessions(
    payload: dict,
    user: User = Depends(get_current_user),
):
    """批量删除用例生成记录（仅限本人）"""
    ids = payload.get("ids") or []
    if not isinstance(ids, list) or not ids:
        raise HTTPException(status_code=400, detail="ids 不能为空")
    db = SessionLocal()
    try:
        n = db.query(GenSession).filter(
            GenSession.id.in_(ids),
            GenSession.user_id == user.id,
        ).delete(synchronize_session=False)
        db.commit()
        return {"ok": True, "deleted": n}
    finally:
        db.close()


@router.post("/eval/generate/history/{session_id}/rename")
def rename_gen_session(
    session_id: str,
    payload: dict,
    user: User = Depends(get_current_user),
):
    """重命名指定用例生成记录（仅限本人）。body: {"name": "新名称"}"""
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="名称不能为空")
    if len(name) > 200:
        raise HTTPException(status_code=400, detail="名称过长（不超过 200 字符）")
    db = SessionLocal()
    try:
        s = db.query(GenSession).filter(
            GenSession.id == session_id,
            GenSession.user_id == user.id,
        ).first()
        if not s:
            raise HTTPException(status_code=404, detail="生成记录不存在")
        s.name = name
        db.commit()
        return {"ok": True, "id": s.id, "name": s.name}
    finally:
        db.close()
