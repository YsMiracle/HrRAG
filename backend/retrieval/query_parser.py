"""
Query 理解层：实体识别 + 意图分类
对应 Hierarchical_Retrieval_设计方案.md 第 7.2 节

从用户 Query 中提取：standard_code / clause_id / table_id / dn / series / pn / attr / category
"""
from __future__ import annotations

import json
import re
import logging
from functools import lru_cache

from config import (
    QUERY_LLM_MAX_TOKENS,
    QUERY_LLM_TIMEOUT,
    QUERY_USE_LLM_FALLBACK,
)
import config as _cfg

logger = logging.getLogger(__name__)

# ────────────────── 正则模式 ─────────────────────────────────────────────

# 标准号（"GB/T 10002.1-2023" / "GB/T10002.1" / "JB/T 6640-2007" / "YB/T ..."）
# 支持常见国标/行标前缀（GB、GJB、JB、YB、QC、HG …），并保留前缀与 /T 区分，
# 避免旧正则仅认 GB/T 导致 JB/T 等标准号被漏提取（进而被文件过滤排除、其表格无法召回）。
STD_CODE_RE = re.compile(
    r'(?<![A-Za-z])'
    r'(GJB|GB|JB|YB|QC|HG|SB|DL|SY|QJ|WJ|CB|EJ|HB|MH|NY|SL|TB|WS|YC|ZB|QB|JG|CJ|BB|GH|HS|DB)'
    r'\s*(/?\s*T)?\s*'
    r'(\d{2,5}(?:\.\d+)?(?:-\d{2,4})?)',
    re.IGNORECASE,
)

# 条款号（"4.3" / "9.4.4" / "第4.3条" / "条款4.3"）
CLAUSE_ID_RE = re.compile(
    r'(?:第|条款?)?\s*(\d+(?:\.\d+)+)\s*(?:条|款)?(?!\d)'
)

# 表号（"表1" / "表 11" / "表十一" / "表IV"）
TABLE_ID_RE = re.compile(r'表\s*(\d+|[一二三四五六七八九十百零〇]+|[IVXLCDM]+)', re.IGNORECASE)

# 章节号（"第6章" / "第3部分" → 提取章节号）
CHAPTER_RE = re.compile(r'第\s*(\d+)\s*章')
PART_RE = re.compile(r'第\s*(\d+)\s*部分')

# 结构化字段（"标准文件：X、Y；四级类目：深沟球轴承；属性：密封防尘形式"）
# 用于识别「标签：值」形式的批量检索 query，值以下一个分隔符（；;）或串尾为界。
STRUCT_FIELD_RE = re.compile(
    r'(标准文件|标准号|四级类目|三级类目|二级类目|一级类目|类目|品类|属性|牌号|规格)\s*[:：]\s*([^；;]+)'
)
# 类目标签集合（映射到 category）
_CATEGORY_LABELS = {"四级类目", "三级类目", "二级类目", "一级类目", "类目", "品类"}
# 标准号分隔符（顿号/逗号/分号/空白）
_STD_SPLIT_RE = re.compile(r'[、,，;；/\s]+')


def _normalize_table_number(text: str) -> str:
    """将表号中的中文/罗马数字转为阿拉伯数字字符串"""
    text = text.strip()
    if text.isdigit():
        return text

    # 罗马数字
    upper = text.upper()
    roman_map = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    if upper and all(c in roman_map for c in upper):
        total, prev = 0, 0
        for c in reversed(upper):
            val = roman_map[c]
            total += -val if val < prev else val
            prev = val
        return str(total)

    # 中文数字（支持 一 ~ 九十九）
    cn_map = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
              '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
    if '十' in text:
        parts = text.split('十')
        left = parts[0].strip()
        right = parts[1].strip() if len(parts) > 1 else ''
        tens = cn_map.get(left, 1) if left else 1
        ones = cn_map.get(right, 0) if right else 0
        return str(tens * 10 + ones)
    # 纯中文数字
    result = 0
    for c in text:
        if c in cn_map:
            result = result * 10 + cn_map[c]
    return str(result) if result else text

# 公称外径 dn（"dn110" / "dn=110" / "外径110" / "110mm"）
DN_RE = re.compile(
    r'(?:dn|外径|公称外径)\s*[=:＝]?\s*(\d{2,4})\s*(?:mm)?',
    re.IGNORECASE,
)

# 系列（"S4" / "S5" / "S6.3" / "SDR9" / "SDR11"）
SERIES_RE = re.compile(
    r'(?:S|SDR)\s*(\d+(?:\.\d+)?)',
    re.IGNORECASE,
)

# 公称压力 PN（"PN2.5" / "PN=1.6" / "压力1.6MPa" / "1.6MPa"）
PN_RE = re.compile(
    r'(?:PN|压力|公称压力)\s*[=:＝]?\s*(\d+(?:\.\d+)?)\s*(?:MPa)?',
    re.IGNORECASE,
)

# 字母数字标识符（英文属性名 / 数据元标识符 / 参数符号 / 规格代号）
# 匹配「含字母且含数字」或「含下划线」的 token，如 WINDP48 / H0153A0000 / UN03000007 / C_is / M27。
# 纯数字（标准号年份、条款号）与纯字母（普通英文词）不匹配，避免噪声。
IDENTIFIER_RE = re.compile(
    r'[A-Za-z][A-Za-z0-9]*[0-9][A-Za-z0-9_]*'   # 字母开头且含数字
    r'|[A-Za-z0-9]+_[A-Za-z0-9_]+'               # 含下划线的标识符
)

# 属性关键词（壁厚 / 不圆度 / 落锤 / 环应力 / 温度 / 标志 / 检验等）
ATTR_KEYWORDS = [
    # 壁厚类（长词优先，避免"压力"先匹配"公称压力"中的子串）
    "公称壁厚", "最小壁厚", "壁厚", "en",
    # 外径类
    "公称外径", "平均外径", "外径", "dn",
    # 内径类
    "公称内径", "平均内径", "内径",
    # 不圆度类
    "不圆度", "椭圆度", "圆度",
    # 落锤冲击类
    "落锤冲击", "落锤质量", "落锤", "冲击试验", "冲锤质量",
    # 液压类
    "环应力", "液压试验", "静液压强度", "耐压", "静液压",
    # 物理性能类
    "维卡软化温度", "软化温度", "纵向回缩率", "回缩率", "密度",
    "拉伸屈服应力", "拉伸", "屈服",
    "断裂伸长率", "伸长率",
    "二氯甲烷浸渍", "扁平试验",
    # 接合类
    "接合长度", "承口深度", "插入深度", "承口", "接口",
    # 弯曲类
    "弯曲度", "弯曲",
    # 环刚度类
    "环刚度",
    # 标志/包装类
    "标志", "包装", "运输", "贮存",
    # 检验类
    "出厂检验", "型式检验", "检验规则", "抽检",
    # 温度类（长词优先）
    "试验温度", "使用温度", "适用温度", "水温", "温度",
    # 压力类（长词优先："公称压力"必须在"压力"之前）
    "公称压力", "试验压力", "工作压力", "压力折减系数", "温度折减系数", "压力", "PN",
    # 材料类
    "材料", "助剂", "铅盐", "稳定剂", "树脂",
    # 外观类
    "外观", "颜色", "尺寸",
    # 连接类
    "连接方式", "橡胶圈", "粘接", "热熔",
    # 尺寸比类（长词优先）
    "标准尺寸比", "SDR",
    # 适用范围类
    "适用范围", "适用", "范围",
    # 紧固件尺寸参数（必须在产品类型之前，避免"螺母的对边宽度"匹配到"螺母"）
    "对边宽度", "承载宽度", "截面宽度", "截面厚度",
    # 紧固件类
    "螺纹规格", "螺栓孔直径", "螺距", "螺纹", "螺栓", "螺母",
    "性能等级", "机械性能", "洛氏硬度", "维氏硬度", "硬度",
    "公称尺寸", "尺寸公差", "公差",
    # 紧固件产品类型（作为属性关键词，用于跨语言检索）
    "弹簧垫圈", "锁紧垫圈", "弹簧垫", "齿形垫圈", "内齿垫圈", "外齿垫圈",
    "平垫圈", "平垫", "垫圈", "垫片",
    # 技术要求类
    "技术要求", "技术指标", "要求",
    # 管系列类
    "管系列",
]

# 品类关键词
# 注意：Dict 保持插入顺序，Python 3.7+ 保证遍历顺序 = 插入顺序。
# 长词/特定词必须放在短词/泛义词之前，否则 "CPVC管材" 会被 "管材" 先匹配。
CATEGORY_KEYWORDS = {
    # ── 紧固件细分（必须在通用"紧固件"之前）──
    # 弹簧/锁紧/齿形垫圈 → 紧固件平垫标准（ASME B18.21.1 等英文标准的品类）
    "弹簧垫圈": "紧固件平垫标准",
    "锁紧垫圈": "紧固件平垫标准",
    "弹簧垫": "紧固件平垫标准",
    "齿形垫圈": "紧固件平垫标准",
    "内齿垫圈": "紧固件平垫标准",
    "外齿垫圈": "紧固件平垫标准",
    "平垫圈": "紧固件平垫标准",
    "平垫": "紧固件平垫标准",
    "垫圈": "紧固件平垫标准",
    "垫片": "紧固件平垫标准",
    "螺栓": "紧固件标准_六角螺栓",
    "螺柱": "紧固件标准_六角螺栓",
    "螺母": "紧固件标准_六角螺栓",
    "紧固件": "紧固件标准_六角螺栓",

    # ── CPVC 配件（必须在 "CPVC" 之前，否则 "CPVC弯头" 被 "CPVC" 先匹配）──
    "CPVC弯头": "CPVC其他配件",
    "CPVC三通": "CPVC其他配件",
    "CPVC法兰": "CPVC其他配件",
    "CPVC阀门": "CPVC其他配件",
    "CPVC配件": "CPVC其他配件",
    "CPVC管件": "CPVC其他配件",
    "CPVC管材": "CPVC管材",
    "CPVC管": "CPVC管材",
    "CPVC": "CPVC管材",

    # ── UPVC（必须在 "管材"/"管" 之前）──
    "UPVC管材": "UPVC管材",
    "UPVC管": "UPVC管材",
    "UPVC接头": "UPVC接头",
    "UPVC管件": "UPVC接头",
    "UPVC配件": "UPVC其他配件",
    "UPVC": "UPVC管材",

    # ── PVC 穿线系列（"穿线管接头"/"电工管接头" 必须在 "穿线管"/"电工管" 之前）──
    "穿线管接头": "PVC穿线管接头",
    "穿线管件": "PVC穿线管接头",
    "电工管接头": "PVC穿线管接头",
    "电工套管接头": "PVC穿线管接头",
    "穿线管": "PVC穿线管材",
    "电工套管": "PVC穿线管材",
    "电工管": "PVC穿线管材",

    # ── PVC 排水系列（"排水弯头" 等必须在 "排水管" 之前）──
    "排水弯头": "PVC排水管接头",
    "排水三通": "PVC排水管接头",
    "排水直通": "PVC排水管接头",
    "排水管接头": "PVC排水管接头",
    "排水管件": "PVC排水管接头",
    "排水其他配件": "PVC排水其它配件",
    "排水其它配件": "PVC排水其它配件",
    "排水配件": "PVC排水其它配件",
    "排水管": "PVC排水管",

    # ── PVC 给水系列（"给水弯头" 等必须在 "给水管" 之前）──
    "给水管接头": "PVC给水管接头",
    "给水管件": "PVC给水管接头",
    "给水弯头": "PVC给水管接头",
    "给水三通": "PVC给水管接头",
    "给水配件": "PVC给水其他配件",
    "给水阀门": "PVC给水其他配件",
    "给水管": "PVC给水管",

    # ── PVC-U / PVC 通用变体（必须在 "管材" 之前）──
    "PVC-U管材": "PVC给水管",
    "PVC-U管": "PVC给水管",
    "PVC-U给水管": "PVC给水管",
    "PVC-U排水管": "PVC排水管",
    "PVC-U 管材": "PVC给水管",
    "PVC-U 管": "PVC给水管",
    "PVC管材": "PVC给水管",
    "PVC管": "PVC给水管",
    "管材": "PVC给水管",

    # ── 通用管件（放在细分之后）──
    "三通": "PVC给水管接头",
    "弯头": "PVC给水管接头",
    "直通": "PVC给水管接头",
    "异径": "PVC给水管接头",
    "承口": "PVC给水管接头",
    "管件": "PVC给水管接头",
    "管接头": "PVC给水管接头",

    # ── 阀门 ──
    "阀门": "PVC给水其他配件",
}

# 意图分类
INTENT_TABLE  = ["壁厚", "外径", "不圆度", "落锤", "环应力", "压力", "温度",
                 "接合长度", "承口深度", "冲锤", "试验参数"]
INTENT_CLAUSE = ["是否", "允许", "禁止", "必须", "应该", "可以", "不允许",
                 "标志", "检验", "规定", "要求"]
INTENT_REASON = ["为什么", "如何", "怎么", "原因", "区别", "比较", "计算"]


# ────────────────── 关键词 → 条款/表格 推断规则 ───────────────────────────
# 当 Query 没有显式给出 clause_id / table_id 时，通过领域关键词推断检索范围
KEYWORD_INFERENCE_RULES: list[dict] = [
    # PVC-U 管材 — GB/T 10002.1-2023
    {"keywords": ["壁厚", "公称壁厚", "wall thickness", "en"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.3.2"], "tables": ["表1", "表2", "表3"], "attr": "壁厚"},
    {"keywords": ["外径", "公称外径", "平均外径"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.3.3"], "tables": ["表4"], "attr": "外径"},
    {"keywords": ["不圆度", "椭圆度", "圆度"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.3.3"], "tables": ["表4"], "attr": "不圆度"},
    {"keywords": ["长度"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.3.4"], "tables": [], "attr": "长度"},
    {"keywords": ["接合长度", "承口深度", "承口", "接口", "插入深度"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.3.5", "6.3.6"], "tables": ["表5"], "attr": "承口"},
    {"keywords": ["弯曲度"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.3.7"], "tables": ["表6"], "attr": "弯曲度"},
    {"keywords": ["落锤冲击", "落锤", "冲击试验", "冲锤质量"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["8.10", "8.10.2", "9.5"], "tables": ["表11"], "attr": "落锤冲击"},
    {"keywords": ["静液压", "环应力", "液压试验", "耐压"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.5", "6.6", "8.9"], "tables": ["表8", "表9"], "attr": "静液压"},
    {"keywords": ["密度", "维卡软化温度", "软化温度", "纵向回缩率", "回缩率",
                   "拉伸屈服应力", "拉伸", "断裂伸长率", "伸长率", "透光率"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.4"], "tables": ["表7"], "attr": "物理性能"},
    {"keywords": ["密封", "密封性", "密封试验"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["7.1", "8.14"], "tables": ["表10", "表12"], "attr": "密封"},
    {"keywords": ["出厂检验"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["9.3"], "tables": [], "attr": "出厂检验"},
    {"keywords": ["型式检验"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["9.4"], "tables": [], "attr": "型式检验"},
    {"keywords": ["规范性引用文件", "规范性引用", "引用文件"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["2"], "tables": [], "attr": "规范性引用文件"},
    {"keywords": ["判定规则", "不合格", "复检", "合格批"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["9.5"], "tables": [], "attr": "判定规则"},
    {"keywords": ["标志"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["10.1"], "tables": [], "attr": "标志"},
    {"keywords": ["运输"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["10.2"], "tables": [], "attr": "运输"},
    {"keywords": ["贮存"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["10.3"], "tables": [], "attr": "贮存"},
    {"keywords": ["原料", "材料", "助剂", "铅盐", "稳定剂", "树脂"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["4"], "tables": [], "attr": "材料"},
    {"keywords": ["外观", "颜色"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["6.1", "6.2"], "tables": [], "attr": "外观"},
    # 适用范围/水温 → 条款 1（范围）
    {"keywords": ["适用范围", "范围", "适用", "水温", "使用温度", "适用温度", "管道系统"],
     "category": "PVC-U 管材", "standard_code": "GB/T 10002.1-2023",
     "clauses": ["1"], "tables": [], "attr": "适用范围"},

    # PVC-U 管件 — GB/T 10002.2-2023
    {"keywords": ["接合长度", "承口深度", "承口", "socket"],
     "category": "PVC-U 管件", "standard_code": "GB/T 10002.2-2023",
     "clauses": ["6.3.1"], "tables": ["表2"], "attr": "接合长度"},
    {"keywords": ["压力试验", "密封试验"],
     "category": "PVC-U 管件", "standard_code": "GB/T 10002.2-2023",
     "clauses": ["7.2"], "tables": ["表3"], "attr": "压力试验"},
    {"keywords": ["规范性引用文件", "规范性引用", "引用文件"],
     "category": "PVC-U 管件", "standard_code": "GB/T 10002.2-2023",
     "clauses": ["2"], "tables": [], "attr": "规范性引用文件"},
]


# ────────────────── 惰性加载映射表（L1-6）────────────────────────────────

_std_category_map: dict[str, str] | None = None
_attr_alias_map: dict[str, str] | None = None


def _load_std_category_map() -> dict[str, str]:
    """从 standards_registry.json 加载标准号→品类映射（替代硬编码 3 个标准）"""
    global _std_category_map
    if _std_category_map is not None:
        return _std_category_map
    _std_category_map = {}
    try:
        from config import get_registry_file
        registry_file = get_registry_file()
        if registry_file.exists():
            data = json.loads(registry_file.read_text(encoding="utf-8"))
            for entry in data.get("entries", []):
                code = entry.get("standard_code", "")
                cat = entry.get("category", "")
                if code and cat:
                    _std_category_map[code] = cat
            logger.info(f"加载标准→品类映射：{len(_std_category_map)} 条 ← {registry_file}")
    except Exception as e:
        logger.warning(f"加载标准注册表失败: {e}")
    return _std_category_map


def _load_attr_alias_map() -> dict[str, str]:
    """从 attribute_routes.json 聚合属性别名→规范属性映射"""
    global _attr_alias_map
    if _attr_alias_map is not None:
        return _attr_alias_map
    _attr_alias_map = {}
    try:
        from config import ROUTES_FILE
        if ROUTES_FILE.exists():
            routes = json.loads(ROUTES_FILE.read_text(encoding="utf-8"))
            for r in routes:
                aliases = r.get("attr_aliases", [])
                target = r.get("target_column", "")
                for alias in aliases:
                    if alias and target:
                        _attr_alias_map[alias] = target
                        _attr_alias_map[alias.lower()] = target
            logger.info(f"加载属性别名映射：{len(_attr_alias_map)} 条 ← {ROUTES_FILE}")
    except Exception as e:
        logger.warning(f"加载属性路由失败: {e}")
    return _attr_alias_map


def _normalize_attr(attr: str) -> str:
    """归一化属性名：通过别名映射表将别名转为规范属性名"""
    if not attr:
        return attr
    alias_map = _load_attr_alias_map()
    return alias_map.get(attr) or alias_map.get(attr.lower()) or attr


# ────────────────── 主入口 ────────────────────────────────────────────────

def _parse_structured_fields(query: str, entities: dict) -> None:
    """解析「标签：值」结构化检索 query。

    典型形式：
      标准文件：GB/T 276-2013、GB/T 4604.1-2006；四级类目：深沟球轴承；属性：密封防尘形式
    命中的字段直接写入 entities，优先级高于后续基于关键词表的猜测，
    因此调用方需保证本函数在关键词猜测之前执行，且猜测逻辑用 `if not entities.get(...)` 兜底。
    """
    for m in STRUCT_FIELD_RE.finditer(query):
        label = m.group(1)
        value = m.group(2).strip().strip('、,，;； \t')
        if not value:
            continue
        if label in _CATEGORY_LABELS:
            entities["category"] = value
        elif label == "属性":
            entities["attr"] = value
        elif label == "牌号":
            entities.setdefault("grade", value)
        elif label == "规格":
            entities.setdefault("spec", value)
        # 标准文件 / 标准号：由 STD_CODE_RE 统一提取全部标准号，此处跳过


def parse_query(query: str, use_llm: bool = False) -> dict:
    """
    从 Query 中提取实体，返回 dict：
    {
        "standard_code": "GB/T 10002.1-2023" | None,
        "clause_id":     "4.3" | None,
        "table_id":      "表1" | None,
        "dn":            "110" | None,
        "series":        "S4" | None,
        "pn":            "2.5" | None,
        "attr":          "壁厚" | None,
        "category":      "PVC-U 管材" | None,
        "intent":        "table_lookup" | "clause_query" | "reasoning" | "general",
        "inferred_clauses": ["6.3.2", ...],
        "inferred_tables":  ["表2", ...],
    }

    Args:
        query: 用户原始问题
        use_llm: 是否启用 LLM 增强解析（默认关闭，避免额外延迟）
    """
    entities: dict = {}

    # 结构化字段优先解析（「四级类目：X；属性：Y」形式），优先级高于关键词猜测
    _parse_structured_fields(query, entities)

    # 标准号（支持一个 query 指定多个标准文件，如「标准文件：GB/T 276-2013、GB/T 307.1-2017」）
    std_codes: list[str] = []
    for _sm in STD_CODE_RE.finditer(query):
        _prefix = _sm.group(1).upper()
        _has_t = bool(_sm.group(2)) and 'T' in _sm.group(2).upper()
        _num = _sm.group(3)
        # GB 保持向后兼容（历史上统一产出 "GB/T xxx"）；其余前缀按是否显式带 /T 还原
        if _prefix in ("GB", "GJB") or _has_t:
            code = f"{_prefix}/T {_num}"
        else:
            code = f"{_prefix} {_num}"
        if code not in std_codes:
            std_codes.append(code)
    if std_codes:
        entities["standard_code"] = std_codes[0]   # 向后兼容：首个标准号
        entities["standard_codes"] = std_codes      # 全量标准号列表（多文件过滤用）
        entities["standard_code_inferred"] = False  # 用户在 Query 中显式给出

    # 表号（必须在条款号之前，避免 "表1" 被误识别为条款 1）
    m = TABLE_ID_RE.search(query)
    if m:
        entities["table_id"] = f"表{_normalize_table_number(m.group(1))}"

    # 章节号（"第6章" → clause_id="6", "第3部分" → clause_id="3"）
    if not entities.get("table_id"):
        m_chapter = CHAPTER_RE.search(query)
        if m_chapter:
            entities["clause_id"] = m_chapter.group(1)
        else:
            m_part = PART_RE.search(query)
            if m_part:
                entities["clause_id"] = m_part.group(1)
            else:
                # 条款号（"4.3" / "第4.3条"）
                m = CLAUSE_ID_RE.search(query)
                if m:
                    entities["clause_id"] = m.group(1)

    # 避免把标准号（如 10002.1 / 4604.1）误判为条款号：需比对全部标准号
    clause_id = entities.get("clause_id")
    if clause_id:
        _std_strs = list(entities.get("standard_codes") or [])
        if entities.get("standard_code"):
            _std_strs.append(entities["standard_code"])
        if any(clause_id in s for s in _std_strs):
            entities.pop("clause_id", None)

    # dn
    m = DN_RE.search(query)
    if m:
        entities["dn"] = m.group(1)

    # 系列（S4 / SDR9）
    m = SERIES_RE.search(query)
    if m:
        val = m.group(0).upper()
        entities["series"] = val

    # PN
    m = PN_RE.search(query)
    if m:
        entities["pn"] = m.group(1)

    # 字母数字标识符（WINDP48 / H0153A0000 / UN03000007 / C_is 等），作为强检索信号
    idents = []
    for _m in IDENTIFIER_RE.finditer(query):
        tok = _m.group(0)
        # 过滤标准号年份（如 10002）与过短 token；保留 3 字符以上含字母数字/下划线的标识符
        if len(tok) >= 3 and tok not in idents:
            idents.append(tok)
    if idents:
        entities["identifiers"] = idents[:6]

    # 属性关键词（取第一个匹配，长词优先）；结构化字段已给出 attr 时不覆盖
    if not entities.get("attr"):
        for kw in ATTR_KEYWORDS:
            if kw in query:
                entities["attr"] = kw
                break

    # 注意：不对 attr 做归一化（_normalize_attr 有损）
    # find_route 会同时匹配 attr_aliases 和 target_column

    # 品类（从 Query 或 standard_code 推断）；结构化字段已给出 category 时不覆盖
    if not entities.get("category"):
        for kw, cat in CATEGORY_KEYWORDS.items():
            if kw in query:
                entities["category"] = cat
                break
    # 根据标准号推断品类（从注册表全量加载，替代硬编码）
    if not entities.get("category"):
        std = entities.get("standard_code", "")
        if std:
            std_cat_map = _load_std_category_map()
            entities["category"] = std_cat_map.get(std, "")
            if not entities["category"]:
                # 兼容无年份的标准号（如 "GB/T 10002.1" 匹配 "GB/T 10002.1-2023"）
                for full_code, cat in std_cat_map.items():
                    if std in full_code or full_code in std:
                        entities["category"] = cat
                        break
    # 若有属性关键词但无品类，不设默认品类（避免误路由到错误标准）
    # 让 LLM fallback 或后续检索层自行处理

    # 意图分类
    entities["intent"] = classify_intent(query, entities)

    # 关键词 → 条款/表格 推断（Query 理解增强）
    _apply_keyword_mapping(query, entities)

    # 可选：LLM 增强解析
    should_fallback = (
        not use_llm
        and QUERY_USE_LLM_FALLBACK
        and _should_use_llm_fallback(query, entities)
    )
    if use_llm or should_fallback:
        try:
            llm_entities = _llm_parse_query_cached(query)
            entities = _merge_with_llm_entities(entities, llm_entities)
        except Exception as e:
            logger.warning(f"LLM 增强 Query 解析失败: {e}")

    # 最终清理：避免把标准号（如 10002.1 / 4604.1）误判为条款号：需比对全部标准号
    clause_id = entities.get("clause_id")
    if clause_id:
        _std_strs = list(entities.get("standard_codes") or [])
        if entities.get("standard_code"):
            _std_strs.append(entities["standard_code"])
        if any(clause_id in s for s in _std_strs):
            entities.pop("clause_id", None)

    entities["raw_query"] = query
    return entities


# ────────────────── 意图分类 ─────────────────────────────────────────────

def classify_intent(query: str, entities: dict) -> str:
    """
    意图分类：
    - table_lookup: 查表（有 dn 或明确属性关键词 + 表格相关词）
    - clause_query: 条款查询（是否/允许/禁止等）
    - reasoning:    复杂推理（为什么/如何/比较）
    - general:      通用问答
    """
    if entities.get("table_id"):
        return "table_lookup"
    if entities.get("dn") and entities.get("attr"):
        return "table_lookup"
    if any(kw in query for kw in INTENT_REASON):
        return "reasoning"
    if any(kw in query for kw in INTENT_CLAUSE):
        return "clause_query"
    if entities.get("attr"):
        return "table_lookup"
    return "general"


# ────────────────── 关键词推断 ─────────────────────────────────────────────

def _apply_keyword_mapping(query: str, entities: dict) -> None:
    """
    基于领域关键词推断 clause_id / table_id / standard_code / attr。
    仅在 Query 没有显式给出对应实体时进行填充，避免覆盖用户明确输入。
    """
    query_lower = query.lower()
    category = entities.get("category")

    inferred_clauses: set[str] = set(entities.get("inferred_clauses", []))
    inferred_tables: set[str] = set(entities.get("inferred_tables", []))

    for rule in KEYWORD_INFERENCE_RULES:
        rule_cat = rule.get("category")
        # 品类匹配：未识别品类时允许命中；已识别品类时要求一致
        if category and rule_cat and category != rule_cat:
            continue

        if not any(kw.lower() in query_lower for kw in rule["keywords"]):
            continue

        # 补充标准号（关键词推断注入，非用户显式给出）
        if not entities.get("standard_code"):
            _rule_std = rule.get("standard_code")
            if _rule_std:
                entities["standard_code"] = _rule_std
                # 标记推断来源：retriever 侧仅当该标准号真实存在于当前 KB
                # 才允许硬过滤，防止通用属性词（如“外径”“密封”）误推断
                # 出 PVC-U 标准号后，跨品类检索（如轴承）候选被清零
                entities["standard_code_inferred"] = True

        # 补充品类（若未识别）
        if not entities.get("category") and rule_cat:
            entities["category"] = rule_cat

        # 补充属性（若未识别，或当前属性是更宽泛的上位词）
        if not entities.get("attr"):
            entities["attr"] = rule.get("attr")

        # 累积推断的条款/表格
        for cid in rule.get("clauses", []):
            inferred_clauses.add(cid)
        for tid in rule.get("tables", []):
            inferred_tables.add(tid)

    entities["inferred_clauses"] = list(inferred_clauses)
    entities["inferred_tables"] = list(inferred_tables)


# ────────────────── LLM 增强解析 ───────────────────────────────────────────

def parse_query_enhanced(query: str) -> dict:
    """
    启用 LLM 增强的 Query 解析。
    适用于正则 + 关键词映射无法覆盖的复杂问法（如"第6章关于尺寸的要求"）。
    """
    return parse_query(query, use_llm=True)


def _should_use_llm_fallback(query: str, entities: dict) -> bool:
    """
    判断是否需要启用 LLM 兜底解析：
    - KEYWORD_INFERENCE_RULES 已命中（inferred_clauses/inferred_tables 非空）时跳过
    - 完全未识别到标准/品类
    - 无属性且意图为 general
    - Query 含复杂章节/附录表述
    """
    # 已命中关键词推断规则，正则+映射已充分解析，无需 LLM 兜底
    if entities.get("inferred_clauses") or entities.get("inferred_tables"):
        return False

    # 未识别标准号且未识别品类
    if not entities.get("standard_code") and not entities.get("category"):
        return True

    # 无属性且为通用意图
    if not entities.get("attr") and entities.get("intent") == "general":
        return True

    # 复杂章节/附录表述
    complex_patterns = [
        r"第\s*\d+\s*章",
        r"第\s*\d+(?:\.\d+)*\s*条",
        r"附录\s*[A-Z]",
        r"第\s*\d+\s*部分",
    ]
    for pat in complex_patterns:
        if re.search(pat, query):
            return True

    return False


@lru_cache(maxsize=128)
def _llm_parse_query_cached(query: str) -> dict:
    """带缓存的 LLM Query 解析（LRU，避免重复 Query 多次调用 LLM）。"""
    return _llm_parse_query(query)


def _llm_parse_query(query: str) -> dict:
    """调用 LLM 提取结构化实体，返回 dict（失败则返回空 dict）。"""
    from api.llm_client import get_fast_client

    llm = get_fast_client()
    prompt = f"""请从以下用户问题中提取国标问答相关的结构化实体，以 JSON 格式返回。

可提取的字段（无则使用空字符串/null）：
- standard_code: 标准号，如 "GB/T 10002.1-2023"
- clause_id: 条款号，如 "6.3.2"、"第6章"可提取 "6"
- table_id: 表号，如 "表2"
- dn: 公称外径数值，如 "110"
- series: 系列，如 "S4"、"SDR11"
- pn: 公称压力数值，如 "2.5"
- attr: 属性关键词，如 "壁厚"、"落锤冲击"
- category: 品类，如 "PVC-U 管材"、"PVC-U 管件"
- intent: 意图，可选 "table_lookup"、"clause_query"、"reasoning"、"general"
- table_title: 问题所指表格的主题/表名短语（无标准号时尤其重要），如 "城市天气预报数据模型"、"航材数据元属性描述表"、"公称外径和壁厚"；无则空字符串
- key_value: 定位表格行所用的主键/条件列取值，如标识符 "WINDP48"、"H0153A0000"、规格 "M27×2"、英文名、直径/批量范围等；无则空字符串
- inferred_clauses: 推断相关条款号列表
- inferred_tables: 推断相关表格号列表

仅返回 JSON，不要任何解释。

用户问题：{query}"""

    messages = [
        {"role": "system", "content": "你是国标文档实体提取助手，只输出合法 JSON。"},
        {"role": "user", "content": prompt},
    ]
    result = llm.chat(
        messages,
        model=_cfg.QUERY_LLM_MODEL,
        temperature=0.0,
        max_tokens=QUERY_LLM_MAX_TOKENS,
        timeout=QUERY_LLM_TIMEOUT,
        max_retries=1,  # 禁用指数退避重试，解析任务对重试不敏感
    )
    content = result.get("answer", "").strip()

    # 兼容 markdown 代码块
    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    if code_block:
        content = code_block.group(1)

    if not content:
        return {}

    try:
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return {}
        return parsed
    except json.JSONDecodeError as e:
        logger.warning(f"LLM 返回 JSON 解析失败: {e}\n内容: {content[:200]}")
        return {}


def _merge_with_llm_entities(regex_entities: dict, llm_entities: dict) -> dict:
    """合并正则提取与 LLM 提取结果；正则结果优先，LLM 补充空白字段。"""
    merged = dict(regex_entities)

    scalar_keys = [
        "standard_code", "clause_id", "table_id", "dn",
        "series", "pn", "attr", "category", "intent",
        "table_title", "key_value",
    ]
    for key in scalar_keys:
        if not merged.get(key) and llm_entities.get(key):
            merged[key] = llm_entities[key]

    # 列表字段取并集
    for key in ["inferred_clauses", "inferred_tables", "identifiers"]:
        regex_set = set(merged.get(key, []))
        llm_set = set(llm_entities.get(key, []) or [])
        merged[key] = sorted(regex_set | llm_set)

    # 清理空列表，避免下游误判
    for key in ["inferred_clauses", "inferred_tables", "identifiers"]:
        if not merged.get(key):
            merged.pop(key, None)

    return merged


# ── 多级缓存包装：query → entities（相同 query 不重复解析）──────────────
# 缓存 key 版本：entities 结构变更时递增，使旧缓存（TTL 24h）立即失效。
# v2：新增 standard_code_inferred 标记（推断标准号仅当存在于 KB 才硬过滤），
#     旧缓存无该字段会被误判为“显式标准号”而绕过防护。
_PARSE_CACHE_VERSION = 2


def parse_query_cached(query: str, use_llm: bool = False) -> dict:
    """带双层缓存的 parse_query

    parse_query 是纯函数（相同输入必相同输出），适合缓存。
    缓存命中时零延迟返回，未命中走原 parse_query 并回填 L1 LRU + L2 Redis。
    """
    import config as _cfg
    from infra.cache import _get_redis, _local_lru, _namespaced_key, stable_hash
    import pickle

    if not _cfg.CACHE_ENABLED:
        return parse_query(query, use_llm=use_llm)

    key = stable_hash({"query": query, "use_llm": use_llm, "v": _PARSE_CACHE_VERSION})
    local_key = f"parse_query:{key}"

    # L1
    cached_val = _local_lru.get(local_key)
    if cached_val is not None:
        return cached_val

    # L2
    r = _get_redis()
    if r is not None:
        try:
            raw = r.get(_namespaced_key("parse_query", key))
            if raw is not None:
                val = pickle.loads(raw)
                _local_lru.set(local_key, val)
                return val
        except Exception:
            pass

    # 未命中：执行原函数
    result = parse_query(query, use_llm=use_llm)
    _local_lru.set(local_key, result)
    if r is not None:
        try:
            r.setex(_namespaced_key("parse_query", key), _cfg.CACHE_TTL_PARSE_QUERY, pickle.dumps(result))
        except Exception:
            pass
    return result
