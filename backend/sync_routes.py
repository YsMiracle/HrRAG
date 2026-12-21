"""
属性路由规则同步脚本
读取 page_index.json 中的所有表格，自动生成/更新 attribute_routes.json
保留已有人工编辑的路由规则，仅对未覆盖的表格生成骨架规则。

用法：
  python sync_routes.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent))

from config import ROUTES_FILE, get_kb_json_path

# page_index.json 路径随 embedding 版本隔离，运行时求值：见 config.get_kb_json_path()。


def _iter_doc_datas_for_routes(kb_json_path: Path):
    """流式迭代 (std_code, doc_dict)，兼容分片化 store 与旧整库文件。

    只暴露 category + tables（title/columns）给路由推断，分片化时
    逐标准加载→处理→释放，不驻留全文（P0 分片化联动）。
    """
    from knowledge_base.page_index import _store_enabled
    if _store_enabled(kb_json_path):
        from knowledge_base.page_index_store import open_store
        store = open_store(kb_json_path)
        for code in sorted(store.doc_codes()):
            std = store.get_doc(code)
            if std is None:
                continue
            yield code, {
                "category": std.category or "",
                "tables": {
                    tid: {
                        "title": t.title or "",
                        "columns": [
                            {"name": c.name, "unit": c.unit or ""}
                            for c in t.columns
                        ],
                    }
                    for tid, t in std.tables.items()
                },
            }
        return
    if not kb_json_path.exists():
        return
    kb_data = json.loads(kb_json_path.read_text(encoding="utf-8"))
    for code in sorted(kb_data.get("documents", {}).keys()):
        yield code, kb_data["documents"][code]


# ────────────── 从表格标题推断属性别名 ──────────────────────────────────

# 常见属性关键词映射（中文 → 别名列表）
_KEYWORD_MAP: dict[str, list[str]] = {
    "壁厚":           ["壁厚", "公称壁厚", "wallThickness", "en"],
    "外径":           ["外径", "公称外径", "dn", "nominalDiameter"],
    "内径":           ["内径", "公称内径", "innerDiameter"],
    "不圆度":         ["不圆度", "outOfRoundness", "椭圆度"],
    "环应力":         ["环应力", "液压试验", "hydrostaticStress"],
    "落锤":           ["落锤冲击", "落锤", "冲击试验", "dropWeight"],
    "接合长度":       ["接合长度", "承口深度", "socketDepth"],
    "承口深度":       ["接合长度", "承口深度", "socketDepth"],
    "承口尺寸":       ["接合长度", "承口深度", "socketDepth"],
    "压力试验":       ["压力试验", "密封试验", "pressureTest"],
    "弯曲度":         ["弯曲度", "curvature"],
    "液压":           ["环应力", "液压试验", "hydrostaticStress"],
    "密度":           ["密度", "density"],
    "维卡软化":       ["维卡软化温度", "vicatSoftening"],
    "纵向回缩":       ["纵向回缩率", "longitudinalReversion"],
    "拉伸":           ["拉伸屈服应力", "tensileStress"],
    "断裂伸长":       ["断裂伸长率", "elongationAtBreak"],
    "环刚度":         ["环刚度", "ringStiffness"],
    "扁平":           ["扁平试验", "flatteningTest"],
    "坠落":           ["坠落试验", "dropTest"],
    "冲击":           ["冲击试验", "impactTest"],
    "温度折减":       ["温度折减系数", "temperatureDerating"],
    "折减系数":       ["温度折减系数", "temperatureDerating"],
    "抽样":           [],   # 抽样方案表不需要路由
    "批量":           [],
    "检验":           [],
    "尺寸分组":       [],
    "状态调节":       [],
    "系统适用性":     [],
    "材料":           [],   # 材料性能表一般不需要路由
    "性能":           [],
    "物理":           [],
    "力学":           [],
}

# 不需要生成路由的表标题关键词（排除列表）
_SKIP_TITLE_KEYWORDS = [
    "抽样", "批量", "检验项目", "尺寸分组", "状态调节时间",
    "系统适用性", "判定方法", "试样", "附录",
    "材料要求", "材料等级", "原材料",
    "坠落高度", "跌落高度",  # 这些是试验条件，不是查表目标
]

# 无效 target_column 判定模式
import unicodedata as _unicodedata

# 上标/下标字符集合（用于检测无效列名）
_SUPER_SUB_CHARS = set('ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾')
_SUPER_SUB_CHARS |= set('ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ')


def _is_valid_target_column(col_name: str) -> bool:
    """判断目标列名是否有效（L1-3：过滤纯数字/短符号/上标字符）"""
    name = col_name.strip()
    if not name:
        return False
    # 纯数字
    if name.replace('.', '').replace('-', '').replace(',', '').isdigit():
        return False
    # 短符号（≤32, ≥40 等）
    if len(name) <= 3 and any(c in '≤≥<>≈~±' for c in name):
        return False
    # 含上标/下标字符（如 "要求ᵃ"）
    if any(c in _SUPER_SUB_CHARS for c in name):
        return False
    # 纯单位（mm, MPa 等）
    if name.lower().strip() in ('mm', 'mpa', 'cm', 'kg', '℃', '°c', 'm', 'g'):
        return False
    # 过短且无中文
    if len(name) <= 2 and not any('\u4e00' <= c <= '\u9fff' for c in name):
        return False
    return True


# 标准→品类推断表（L1-3：新品类路由的 category 口径）
_STANDARD_CATEGORY_INFERENCE: dict[str, str] = {
    "GB/T 10002.1": "PVC给水管",
    "GB/T 10002.2": "PVC给水管接头",
    "GB/T 10002.3": "PVC给水阀门",
    "GB/T 5782": "紧固件_六角螺栓",
    "GB/T 5783": "紧固件_六角螺栓",
    "GB/T 6170": "紧固件_六角螺母",
    "GB/T 13663": "PE给水管",
    "GB/T 18742": "PPR管材",
    "CJ/T 218": "PVC给水其他配件",
}


def _extract_aliases_from_title(title: str, columns: list[dict] | None = None) -> list[str]:
    """从表格标题中提取属性别名（L1-3：优先取列名，避免用整个标题）"""
    aliases: list[str] = []

    # 尝试匹配已知关键词
    for keyword, alias_list in _KEYWORD_MAP.items():
        if keyword in title:
            aliases.extend(alias_list)

    # 去重保序
    seen: set[str] = set()
    unique: list[str] = []
    for a in aliases:
        if a not in seen:
            seen.add(a)
            unique.append(a)

    # 如果没匹配到关键词，尝试用列名做别名（L1-3 改进）
    if not unique and columns:
        for col in columns[1:]:  # 跳过第一列（通常是主键/序号）
            name = col.get("name", "").strip()
            if name and _is_valid_target_column(name):
                unique.append(name)
                break

    # 如果仍未获取别名，标记为空（不使用整个标题）
    return unique


def _should_skip_table(title: str) -> bool:
    """判断表格是否应该跳过（不需要生成路由）"""
    for kw in _SKIP_TITLE_KEYWORDS:
        if kw in title:
            return True
    return False


def _pick_condition_col(columns: list[dict]) -> list[str]:
    """选择条件列（通常是第一列，即主键列）"""
    if not columns:
        return []
    first = columns[0].get("name", "").strip()
    return [first] if first else []


def _pick_target_col(columns: list[dict], title: str) -> str:
    """选择目标列（L1-3：过滤无效列名）"""
    if len(columns) < 2:
        name = columns[0].get("name", "") if columns else ""
        return name if _is_valid_target_column(name) else ""

    # 优先选择名称中不含 "试验方法" / "偏差" / "允许" 的列
    skip_keywords = ["试验方法", "偏差", "允许", "备注", "序号", "项目"]
    for col in columns[1:]:
        name = col.get("name", "").strip()
        if name and _is_valid_target_column(name) and not any(kw in name for kw in skip_keywords):
            return name

    # 回退：用第二列（如果有效）
    fallback = columns[1].get("name", "")
    return fallback if _is_valid_target_column(fallback) else ""


# ────────────── 核心接口（供 build_kb.py 调用）────────────────────


def _infer_category(std_code: str, doc_category: str) -> str:
    """推断品类（L1-3：从标准号推断品类）"""
    if doc_category:
        return doc_category
    # 从标准号推断
    for prefix, cat in _STANDARD_CATEGORY_INFERENCE.items():
        if prefix in std_code:
            return cat
    return ""


def _is_valid_route(route: dict) -> bool:
    """判断路由是否有效（L1-3：过滤无效路由）"""
    target = route.get("target_column", "")
    aliases = route.get("attr_aliases", [])
    if not _is_valid_target_column(target):
        return False
    if not aliases:
        return False
    return True


def sync_routes_from_kb(kb_json_path: Path, routes_file: Path) -> tuple[int, int]:
    """读取 KB 中的表格，为未覆盖的表格生成骨架路由规则。
    L1-3：过滤无效路由、品类推断、别名优先取列名。
    返回 (new_count, total_routes)。
    """
    from knowledge_base.page_index import _store_enabled
    if not kb_json_path.exists() and not _store_enabled(kb_json_path):
        return 0, 0

    # 读取现有路由并清洗（L1-3：过滤无效 target_column）
    existing_routes: list[dict] = []
    removed_count = 0
    if routes_file.exists():
        raw_routes = json.loads(routes_file.read_text(encoding="utf-8"))
        for r in raw_routes:
            if _is_valid_route(r):
                existing_routes.append(r)
            else:
                removed_count += 1

    # 已覆盖的 (standard_code, table_id) 集合
    covered: set[tuple[str, str]] = set()
    for r in existing_routes:
        covered.add((r["standard_code"], r["table_id"]))

    # 遍历所有表格，生成骨架路由（分片化流式，逐标准加载→释放）
    new_routes: list[dict] = []
    for std_code, doc in _iter_doc_datas_for_routes(kb_json_path):
        category = _infer_category(std_code, doc.get("category", ""))
        tables = doc.get("tables", {})
        for tid, tbl in tables.items():
            title = tbl.get("title", "")
            columns = tbl.get("columns", [])
            if (std_code, tid) in covered:
                continue
            if not columns:
                continue
            if _should_skip_table(title):
                continue
            aliases = _extract_aliases_from_title(title, columns)
            if not aliases:
                continue
            condition_cols = _pick_condition_col(columns)
            target_column = _pick_target_col(columns, title)
            if not target_column:
                continue  # 跳过无法确定目标列的表格
            new_routes.append({
                "category":      category,
                "attr_aliases":  aliases,
                "standard_code": std_code,
                "table_id":      tid,
                "condition_cols": condition_cols,
                "target_column": target_column,
                "pre_transform": "",
                "priority":      1,
            })

    # 合并并保存
    merged = existing_routes + new_routes
    routes_file.parent.mkdir(parents=True, exist_ok=True)
    routes_file.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if removed_count > 0:
        print(f"  L1-3 路由清洗：移除 {removed_count} 条无效路由")
    return len(new_routes), len(merged)


def rebuild_routes_from_kb(kb_json_path: Path, routes_file: Path) -> tuple[int, int]:
    """完全重建路由规则（L1-3：清空旧路由，从 KB 重新生成）。

    1. 备份旧路由文件
    2. 清空自动生成路由，仅保留 DEFAULT_ROUTES
    3. 从 KB 全量重新生成
    """
    from knowledge_base.page_index import _store_enabled
    if not kb_json_path.exists() and not _store_enabled(kb_json_path):
        return 0, 0

    # 备份旧文件
    if routes_file.exists():
        backup_path = routes_file.with_suffix(".json.bak")
        backup_path.write_bytes(routes_file.read_bytes())
        print(f"  备份旧路由文件 -> {backup_path}")

    # 从 DEFAULT_ROUTES 加载人工路由
    from knowledge_base.attribute_route import DEFAULT_ROUTES
    base_routes = [dict(r) for r in DEFAULT_ROUTES]

    # 已覆盖的 (standard_code, table_id) 集合
    covered: set[tuple[str, str]] = set()
    for r in base_routes:
        covered.add((r["standard_code"], r["table_id"]))

    # 从 KB 全量生成（分片化流式，逐标准加载→释放）
    new_routes: list[dict] = []
    for std_code, doc in _iter_doc_datas_for_routes(kb_json_path):
        category = _infer_category(std_code, doc.get("category", ""))
        tables = doc.get("tables", {})
        for tid, tbl in tables.items():
            title = tbl.get("title", "")
            columns = tbl.get("columns", [])
            if (std_code, tid) in covered:
                continue
            if not columns:
                continue
            if _should_skip_table(title):
                continue
            aliases = _extract_aliases_from_title(title, columns)
            if not aliases:
                continue
            condition_cols = _pick_condition_col(columns)
            target_column = _pick_target_col(columns, title)
            if not target_column:
                continue
            new_routes.append({
                "category":      category,
                "attr_aliases":  aliases,
                "standard_code": std_code,
                "table_id":      tid,
                "condition_cols": condition_cols,
                "target_column": target_column,
                "pre_transform": "",
                "priority":      1,
            })

    # 合并并保存
    merged = base_routes + new_routes
    routes_file.parent.mkdir(parents=True, exist_ok=True)
    routes_file.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(new_routes), len(merged)


# ────────────── CLI 入口 ─────────────────────────────────────────────


def main() -> None:
    if not get_kb_json_path().exists():
        print(f"page_index.json 不存在：{get_kb_json_path()}")
        print("   请先运行 build_kb.py 构建知识库")
        sys.exit(1)

    # 命令行参数：--rebuild 完全重建路由
    do_rebuild = "--rebuild" in sys.argv

    # 读取 KB 统计信息
    kb_data = json.loads(get_kb_json_path().read_text(encoding="utf-8"))
    documents = kb_data.get("documents", {})
    total_tables = sum(len(doc.get("tables", {})) for doc in documents.values())

    existing_count = 0
    if ROUTES_FILE.exists():
        existing_count = len(json.loads(ROUTES_FILE.read_text(encoding="utf-8")))

    if do_rebuild:
        print("=== L1-3 路由重建模式 ===")
        new_count, total = rebuild_routes_from_kb(get_kb_json_path(), ROUTES_FILE)
        print(f"已加载 {len(documents)} 个标准，{total_tables} 个表格")
        print(f"旧路由：{existing_count} 条（已备份）")
        print(f"新生成：{new_count} 条")
        print(f"合并后（含人工路由）：{total} 条")
    else:
        new_count, total = sync_routes_from_kb(get_kb_json_path(), ROUTES_FILE)
        print(f"已加载 {len(documents)} 个标准，{total_tables} 个表格")
        print(f"已有路由：{existing_count} 条（保留有效）")
        print(f"新增骨架：{new_count} 条")
        print(f"合并后：{total} 条")

    print(f"\n已保存 -> {ROUTES_FILE}")
    if new_count > 0:
        print(f"请人工审核新增的骨架规则，特别是 attr_aliases 和 target_column 字段")


if __name__ == "__main__":
    main()
