"""
属性路由规则管理（AttributeRouteIndex）
支持人工审核：从 JSON 文件加载，提供命令行审核工具
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .models import AttributeRoute

logger = logging.getLogger(__name__)

# ────────────────── 默认路由规则（PVC-U 场景，需人工审核）────────────────

DEFAULT_ROUTES: list[dict] = [
    # ── PVC-U 管材（GB/T 10002.1-2023）──────────────────────────────
    {
        "category":      "PVC-U 管材",
        "attr_aliases":  ["壁厚", "公称壁厚", "wallThickness", "en"],
        "standard_code": "GB/T 10002.1-2023",
        "table_id":      "表1",
        "condition_cols": ["公称外径 dn"],
        "target_column": "公称壁厚",
        "pre_transform": "pressure_to_sdr",
        "priority":      1,
    },
    {
        "category":      "PVC-U 管材",
        "attr_aliases":  ["外径", "公称外径", "dn", "nominalDiameter"],
        "standard_code": "GB/T 10002.1-2023",
        "table_id":      "表1",
        "condition_cols": [],
        "target_column": "公称外径 dn",
        "pre_transform": "",
        "priority":      2,
    },
    {
        "category":      "PVC-U 管材",
        "attr_aliases":  ["不圆度", "outOfRoundness", "椭圆度"],
        "standard_code": "GB/T 10002.1-2023",
        "table_id":      "表4",
        "condition_cols": ["公称外径 dn"],
        "target_column": "不圆度",
        "pre_transform": "",
        "priority":      1,
    },
    {
        "category":      "PVC-U 管材",
        "attr_aliases":  ["环应力", "液压试验", "hydrostaticStress"],
        "standard_code": "GB/T 10002.1-2023",
        "table_id":      "表8",
        "condition_cols": ["试验温度"],
        "target_column": "环应力",
        "pre_transform": "",
        "priority":      1,
    },
    {
        "category":      "PVC-U 管材",
        "attr_aliases":  ["落锤冲击", "落锤", "冲击试验", "dropWeight"],
        "standard_code": "GB/T 10002.1-2023",
        "table_id":      "表11",
        "condition_cols": ["公称外径 dn"],
        "target_column": "冲锤质量",
        "pre_transform": "",
        "priority":      1,
    },
    # ── PVC-U 管件（GB/T 10002.2-2023）──────────────────────────────
    {
        "category":      "PVC-U 管件",
        "attr_aliases":  ["接合长度", "承口深度", "socketDepth"],
        "standard_code": "GB/T 10002.2-2023",
        "table_id":      "表2",
        "condition_cols": ["公称外径 dn"],
        "target_column": "接合长度",
        "pre_transform": "",
        "priority":      1,
    },
    # ── PVC-U 阀门（GB/T 10002.3-2011）──────────────────────────────
    {
        "category":      "PVC-U 阀门",
        "attr_aliases":  ["压力试验", "密封试验", "pressureTest"],
        "standard_code": "GB/T 10002.3-2011",
        "table_id":      "表1",
        "condition_cols": ["公称外径 dn"],
        "target_column": "试验压力",
        "pre_transform": "",
        "priority":      1,
    },
]


# ────────────────── 加载/保存 ─────────────────────────────────────────────

def load_routes(path: Path) -> list[AttributeRoute]:
    """从 JSON 加载路由规则；文件不存在则用默认规则并提示人工审核"""
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        routes = [AttributeRoute(**r) for r in raw]
        logger.info(f"加载 {len(routes)} 条属性路由规则 ← {path}")
        return routes

    logger.warning(
        f"路由规则文件不存在（{path}），使用默认规则。\n"
        "请人工审核后保存至该文件！"
    )
    return [AttributeRoute(**r) for r in DEFAULT_ROUTES]


def save_routes(routes: list[AttributeRoute], path: Path) -> None:
    """将路由规则保存为 JSON（供人工审核）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [
        {
            "category":      r.category,
            "attr_aliases":  r.attr_aliases,
            "standard_code": r.standard_code,
            "table_id":      r.table_id,
            "condition_cols": r.condition_cols,
            "target_column": r.target_column,
            "pre_transform": r.pre_transform,
            "priority":      r.priority,
        }
        for r in routes
    ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"路由规则已保存 → {path}（{len(routes)} 条）")


# ────────────────── 路由查找 ─────────────────────────────────────────────

# ────────────────── 品类归一化映射表（L1-1）──────────────────────────────
# key = query_parser 输出的品类名（与 CATEGORY_KEYWORDS 的 value 一致）
# value = 路由表中可能出现的等价品类名集合
CATEGORY_NORMALIZATION_MAP: dict[str, set[str]] = {
    # PVC 给水系列
    "PVC给水管": {
        "PVC给水管", "PVC-U 管材", "PVC给水管材", "PVC-U给水管",
    },
    "PVC给水管接头": {
        "PVC给水管接头", "PVC-U 管件", "PVC给水管件", "PVC-U管件",
    },
    "PVC给水其他配件": {
        "PVC给水其他配件", "PVC-U 阀门", "PVC-U阀门", "PVC给水阀门",
    },
    # PVC 排水系列
    "PVC排水管": {
        "PVC排水管", "PVC-U 排水管", "PVC-U排水管",
    },
    "PVC排水管接头": {
        "PVC排水管接头", "PVC-U 排水管接头",
    },
    "PVC排水其它配件": {
        "PVC排水其它配件",
    },
    # PVC 穿线系列
    "PVC穿线管材": {
        "PVC穿线管材",
    },
    "PVC穿线管接头": {
        "PVC穿线管接头",
    },
    # CPVC 系列
    "CPVC管材": {
        "CPVC管材",
    },
    "CPVC其他配件": {
        "CPVC其他配件",
    },
    # UPVC 系列
    "UPVC管材": {
        "UPVC管材",
    },
    "UPVC接头": {
        "UPVC接头",
    },
    "UPVC其他配件": {
        "UPVC其他配件",
    },
    # 紧固件系列
    "紧固件标准_六角螺栓": {
        "紧固件标准_六角螺栓", "紧固件", "紧固件_六角螺栓", "紧固件_六角螺母",
    },
    "紧固件平垫标准": {
        "紧固件平垫标准",
    },
}

# 反向映射：路由表品类名 → 归一化品类名
_REVERSE_CATEGORY_MAP: dict[str, str] = {}
for _norm, _equivs in CATEGORY_NORMALIZATION_MAP.items():
    for _e in _equivs:
        _REVERSE_CATEGORY_MAP[_e] = _norm
    _REVERSE_CATEGORY_MAP[_norm] = _norm


def normalize_category(category: str) -> str:
    """将品类名归一化为标准写法"""
    return _REVERSE_CATEGORY_MAP.get(category, category)


def _expand_category(category: str) -> list[str]:
    """将品类名展开为所有等价写法，用于路由匹配"""
    if not category:
        return []
    equivalents = CATEGORY_NORMALIZATION_MAP.get(category)
    if equivalents:
        return [category] + list(equivalents)
    return [category]


# ────────────────── 路由查找 ─────────────────────────────────────────────

def find_route(
    routes: list[AttributeRoute],
    category: str,
    attr: str,
) -> AttributeRoute | None:
    """
    三级查找：精确匹配 → 属性别名 → 品类继承（暂不实现继承，预留接口）
    L1-1：品类归一化，展开为候选集合再匹配
    属性匹配：同时检查 attr_aliases 和 target_column
    """
    if not category or not attr:
        return None

    # 展开品类为候选集合
    categories = _expand_category(category)
    attr_lower = attr.lower()

    def _attr_matches(r: AttributeRoute) -> bool:
        """检查属性是否匹配：attr_aliases 精确匹配 或 target_column 双向包含匹配"""
        # 1. attr_aliases 精确匹配
        if any(a.lower() == attr_lower for a in r.attr_aliases):
            return True
        # 2. attr_aliases 包含匹配（处理 "技术要求" 匹配 "要求" 的情况）
        if any(attr_lower in a.lower() or a.lower() in attr_lower for a in r.attr_aliases if a):
            return True
        # 3. target_column 双向包含匹配
        if r.target_column:
            tc_lower = r.target_column.lower()
            if attr_lower in tc_lower or tc_lower in attr_lower:
                return True
        return False

    def _cat_matches(r: AttributeRoute, cats: list[str]) -> bool:
        """检查品类是否匹配（双向包含）"""
        r_cat_lower = r.category.lower()
        return any(
            c.lower() in r_cat_lower or r_cat_lower in c.lower()
            for c in cats
        )

    # 精确匹配（品类展开 + 属性匹配）
    exact = [r for r in routes if _cat_matches(r, categories) and _attr_matches(r)]
    if exact:
        return min(exact, key=lambda r: r.priority)

    # 品类模糊匹配（双向子串包含）
    fuzzy = [r for r in routes if _cat_matches(r, categories) and _attr_matches(r)]
    if fuzzy:
        return min(fuzzy, key=lambda r: r.priority)

    return None
