"""
召回率评估框架：
- 评估 L1/L2 联合检索在 Top-k 中的命中率
- 支持按品类/层级统计，定位薄弱点
- 输出总召回率、各层级召回率、失败案例分析

用法：
  python evaluation/eval_recall.py
  python evaluation/eval_recall.py --test-set data/test_set.json --top-k 5
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.retriever import retrieve
from knowledge_base.page_index import load_kb
from knowledge_base.attribute_route import load_routes
from retrieval.query_parser import parse_query
from retrieval.layer1 import search_layer1
from retrieval.layer2 import search_layer2
from config import ROUTES_FILE, get_kb_json_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass
class TestCase:
    """单条评估用例"""
    query: str
    expected_standard: str = ""
    expected_clause:   str = ""
    expected_table:    str = ""
    category:          str = ""  # 用于按品类统计
    note:              str = ""


@dataclass
class EvalResult:
    """单条评估结果"""
    query: str
    hit:   bool
    top_candidates: list[dict] = field(default_factory=list)
    matched_standard: bool = False
    matched_clause:   bool = False
    matched_table:    bool = False
    l1_hit:           bool = False    # L1-7: L1 精确命中
    l1_source:        str = ""        # L1-7: 命中来源
    error: str = ""


# ────────────────── 默认评估集（20+ 条，覆盖 PVC-U 管材/管件/阀门）────────────────

DEFAULT_TEST_SET: list[dict] = [
    # PVC-U 管材（GB/T 10002.1-2023）
    {"query": "dn110 壁厚",                  "expected_standard": "GB/T 10002.1-2023", "expected_table": "表1",  "category": "PVC-U 管材"},
    {"query": "GB/T 10002.1 dn160 公称壁厚", "expected_standard": "GB/T 10002.1-2023", "expected_table": "表1",  "category": "PVC-U 管材"},
    {"query": "PVC-U 管材 公称外径 110",     "expected_standard": "GB/T 10002.1-2023", "expected_table": "表1",  "category": "PVC-U 管材"},
    {"query": "管材 不圆度 要求",            "expected_standard": "GB/T 10002.1-2023", "expected_table": "表4",  "category": "PVC-U 管材"},
    {"query": "PVC-U 管 长度 规定",          "expected_standard": "GB/T 10002.1-2023", "expected_clause": "6.3.4", "category": "PVC-U 管材"},
    {"query": "管材 弯曲度",                 "expected_standard": "GB/T 10002.1-2023", "expected_table": "表6",  "category": "PVC-U 管材"},
    {"query": "落锤冲击试验 质量",           "expected_standard": "GB/T 10002.1-2023", "expected_table": "表11", "category": "PVC-U 管材"},
    {"query": "静液压试验 环应力",          "expected_standard": "GB/T 10002.1-2023", "expected_table": "表8",  "category": "PVC-U 管材"},
    {"query": "10002.1 原料 要求",           "expected_standard": "GB/T 10002.1-2023", "expected_clause": "4",    "category": "PVC-U 管材"},
    {"query": "维卡软化温度",                "expected_standard": "GB/T 10002.1-2023", "expected_table": "表7",  "category": "PVC-U 管材"},
    {"query": "拉伸屈服应力",                "expected_standard": "GB/T 10002.1-2023", "expected_table": "表7",  "category": "PVC-U 管材"},
    {"query": "出厂检验 项目",               "expected_standard": "GB/T 10002.1-2023", "expected_clause": "9.3",  "category": "PVC-U 管材"},
    {"query": "型式检验 要求",               "expected_standard": "GB/T 10002.1-2023", "expected_clause": "9.4",  "category": "PVC-U 管材"},
    {"query": "管材 标志 运输 贮存",         "expected_standard": "GB/T 10002.1-2023", "expected_clause": "10",   "category": "PVC-U 管材"},

    # PVC-U 管件（GB/T 10002.2-2023）
    {"query": "dn110 管件 接合长度",         "expected_standard": "GB/T 10002.2-2023", "expected_table": "表2",  "category": "PVC-U 管件"},
    {"query": "管件 承口深度",               "expected_standard": "GB/T 10002.2-2023", "expected_table": "表2",  "category": "PVC-U 管件"},
    {"query": "10002.2 外观 要求",           "expected_standard": "GB/T 10002.2-2023", "expected_clause": "6.2",  "category": "PVC-U 管件"},

    # PVC-U 阀门（GB/T 10002.3-2011）
    {"query": "阀门 密封试验 压力",          "expected_standard": "GB/T 10002.3-2011", "expected_table": "表1",  "category": "PVC-U 阀门"},
    {"query": "10002.3 壳体试验",            "expected_standard": "GB/T 10002.3-2011", "expected_clause": "6.1",  "category": "PVC-U 阀门"},
    {"query": "阀门 尺寸 要求",              "expected_standard": "GB/T 10002.3-2011", "expected_table": "表1",  "category": "PVC-U 阀门"},
]


# ────────────────── 评估逻辑 ───────────────────────────────────────────────

def load_test_set(path: Path | None) -> list[TestCase]:
    """加载评估集；未指定时使用默认集"""
    if path is None or not path.exists():
        logger.info(f"使用默认评估集：{len(DEFAULT_TEST_SET)} 条")
        return [TestCase(**item) for item in DEFAULT_TEST_SET]

    data = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for item in data:
        cases.append(TestCase(**item))
    logger.info(f"加载评估集：{path}（{len(cases)} 条）")
    return cases


def _normalize_clause_id(cid: str) -> str:
    """归一化条款号，如 '6.3.2' -> '6.3.2'"""
    return cid.strip()


def _normalize_table_id(tid: str) -> str:
    """归一化表格号，如 '表 1' -> '表1'"""
    tid = tid.strip()
    import re
    m = re.match(r'^表\s+(.+)$', tid)
    if m:
        return f"表{m.group(1)}"
    return tid


def _candidate_matches(
    candidate: dict,
    case: TestCase,
) -> tuple[bool, bool, bool]:
    """判断候选是否匹配预期的标准/条款/表格"""
    meta = candidate.get("meta", {})
    std = meta.get("standard_code", "")
    clause = _normalize_clause_id(meta.get("clause_id", ""))
    table = _normalize_table_id(meta.get("table_id", ""))

    exp_std = case.expected_standard.strip()
    exp_clause = _normalize_clause_id(case.expected_clause)
    exp_table = _normalize_table_id(case.expected_table)

    std_ok = bool(exp_std and exp_std in std)
    # 条款前缀匹配：期望 6.3 可命中 6.3.2
    clause_ok = False
    if exp_clause and (clause == exp_clause or clause.startswith(exp_clause + ".")):
        clause_ok = True
    table_ok = bool(exp_table and exp_table == table)

    return std_ok, clause_ok, table_ok


def evaluate_case(
    case: TestCase,
    kb,
    top_k: int = 5,
) -> EvalResult:
    """评估单条用例"""
    try:
        entities = parse_query(case.query)
        hint = search_layer1(kb, entities)

        filter_meta = None
        if entities.get("standard_code"):
            filter_meta = {"standard_code": entities["standard_code"]}

        _, candidates = search_layer2(case.query, kb=kb, filter_meta=filter_meta, hint=hint)
        candidates = candidates[:top_k]

        result = EvalResult(
            query=case.query,
            hit=False,
            top_candidates=candidates,
            l1_hit=hint.has_exact_hit if hint else False,
            l1_source=hint.source if hint else "",
        )

        if not candidates:
            return result

        for c in candidates:
            std_ok, clause_ok, table_ok = _candidate_matches(c, case)
            result.matched_standard = result.matched_standard or std_ok
            result.matched_clause = result.matched_clause or clause_ok
            result.matched_table = result.matched_table or table_ok

        # 命中规则：标准号必须匹配，且条款或表格至少命中一个（如果预期有的话）
        std_required = bool(case.expected_standard)
        clause_or_table_required = bool(case.expected_clause or case.expected_table)

        if std_required and not result.matched_standard:
            result.hit = False
        elif clause_or_table_required and not (result.matched_clause or result.matched_table):
            result.hit = False
        else:
            result.hit = True

        return result

    except Exception as e:
        logger.warning(f"评估失败 [{case.query}]: {e}")
        return EvalResult(query=case.query, hit=False, error=str(e))


def evaluate_recall(test_set: list[TestCase], kb, top_k: int = 5) -> dict[str, Any]:
    """评估整体召回率"""
    results: list[EvalResult] = []
    for case in test_set:
        result = evaluate_case(case, kb, top_k=top_k)
        results.append(result)

    total = len(results)
    hits = sum(1 for r in results if r.hit)
    recall = hits / total if total else 0.0

    return {
        "total": total,
        "hits": hits,
        "recall": recall,
        "top_k": top_k,
        "results": results,
    }


def evaluate_per_category(results: list[EvalResult], test_set: list[TestCase]) -> dict[str, dict]:
    """按品类统计召回率"""
    stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "hits": 0})
    case_map = {case.query: case for case in test_set}

    for r in results:
        case = case_map.get(r.query)
        category = case.category if case else "未分类"
        stats[category]["total"] += 1
        if r.hit:
            stats[category]["hits"] += 1

    for cat, s in stats.items():
        s["recall"] = s["hits"] / s["total"] if s["total"] else 0.0

    return dict(stats)


def print_report(report: dict[str, Any], per_category: dict[str, dict]) -> None:
    """打印评估报告"""
    print("\n" + "=" * 70)
    print("  召回率评估报告")
    print("=" * 70)
    print(f"评估用例总数：{report['total']}")
    print(f"Top-{report['top_k']} 命中数：{report['hits']}")
    print(f"Top-{report['top_k']} 召回率：{report['recall']:.1%}")

    # L1-7：L1 精确命中率统计
    l1_hits = sum(1 for r in report["results"] if r.l1_hit)
    route_hits = sum(1 for r in report["results"] if "属性路由" in r.l1_source)
    total = report["total"]
    print(f"\nL1 精确命中率：{l1_hits}/{total} ({l1_hits/total:.1%})" if total else "")
    print(f"属性路由命中率：{route_hits}/{total} ({route_hits/total:.1%})" if total else "")

    # L1 命中来源分布
    l1_sources: dict[str, int] = {}
    for r in report["results"]:
        if r.l1_hit and r.l1_source:
            l1_sources[r.l1_source] = l1_sources.get(r.l1_source, 0) + 1
    if l1_sources:
        print("\nL1 命中来源分布：")
        print("-" * 70)
        for src, cnt in sorted(l1_sources.items(), key=lambda x: -x[1]):
            print(f"  {src:<50} {cnt:>4}")

    print("\n按品类统计：")
    print("-" * 70)
    print(f"{'品类':<20} {'总数':>8} {'命中':>8} {'召回率':>10}")
    print("-" * 70)
    for cat, s in sorted(per_category.items()):
        print(f"{cat:<20} {s['total']:>8} {s['hits']:>8} {s['recall']:>9.1%}")

    print("\n失败案例分析：")
    print("-" * 70)
    failures = [r for r in report["results"] if not r.hit]
    if not failures:
        print("无失败案例 🎉")
    else:
        for r in failures[:10]:
            case = next((c for c in test_set if c.query == r.query), None)
            print(f"  Query: {r.query}")
            if case:
                print(f"    预期：{case.expected_standard} {case.expected_clause or case.expected_table}")
            if r.error:
                print(f"    错误：{r.error}")
            else:
                top = r.top_candidates[:3] if r.top_candidates else []
                for i, c in enumerate(top, 1):
                    meta = c.get("meta", {})
                    print(f"    Top{i}: {meta.get('standard_code','?')} "
                          f"{meta.get('clause_id','') or meta.get('table_id','')}")
    print("=" * 70)


# ────────────────── 主入口 ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="评估 HrRAG 召回率")
    parser.add_argument("--test-set", type=str, default=None,
                        help="评估集 JSON 文件路径（默认使用内置集）")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Top-k 命中率（默认 5）")
    parser.add_argument("--kb-path", type=str, default=None,
                        help="page_index.json 路径（默认使用 config.KB_DIR）")
    args = parser.parse_args()

    kb_path = Path(args.kb_path) if args.kb_path else get_kb_json_path()
    if not kb_path.exists():
        logger.error(f"知识库不存在：{kb_path}，请先运行 build_kb.py")
        sys.exit(1)

    kb = load_kb(kb_path)
    kb.attribute_routes = load_routes(ROUTES_FILE)

    test_set_path = Path(args.test_set) if args.test_set else None
    test_set = load_test_set(test_set_path)

    report = evaluate_recall(test_set, kb, top_k=args.top_k)
    per_category = evaluate_per_category(report["results"], test_set)

    print_report(report, per_category)

    # 返回非零退出码表示召回率未达标（便于 CI）
    if report["recall"] < 0.90:
        logger.warning("召回率未达到 90% 目标")
        sys.exit(2)


if __name__ == "__main__":
    main()
