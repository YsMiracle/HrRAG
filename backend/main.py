"""
HrRAG — Hierarchical Retrieval RAG
CLI 交互入口：多轮对话 + 溯源证据链展示

用法：
  python main.py          # 正常对话模式
  python main.py --ping   # 测试 API 连通性
  python main.py --info   # 查看知识库统计信息
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# 设置时区为北京时间（UTC+8），确保日志时间与系统时间一致
# Windows 不支持 time.tzset()，因此使用 Formatter.converter 全局覆盖
import os
import time
os.environ.setdefault('TZ', 'Asia/Shanghai')
try:
    time.tzset()
except AttributeError:
    pass  # Windows 不支持 time.tzset()

# 强制日志时间使用北京时间（UTC+8），兼容所有平台
def _beijing_time_converter(timestamp):
    """将时间戳转换为北京时间（UTC+8）的 struct_time"""
    return time.gmtime(timestamp + 8 * 3600)
logging.Formatter.converter = staticmethod(_beijing_time_converter)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ────────────────── 命令参数 ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="HrRAG — PVC-U 国标知识问答系统")
    p.add_argument("--ping", action="store_true", help="测试三个 API 接口连通性")
    p.add_argument("--info", action="store_true", help="查看知识库统计信息")
    p.add_argument("--debug", action="store_true", help="开启 DEBUG 日志")
    return p.parse_args()


# ────────────────── 连通性测试 ─────────────────────────────────────────────

def cmd_ping():
    from api.llm_client import get_client
    from config import API_BASE, LLM_MODEL, EMBED_MODEL, RERANK_MODEL

    print(f"\nAPI Base : {API_BASE}")
    print(f"LLM Model: {LLM_MODEL}")
    print(f"Embed    : {EMBED_MODEL}")
    print(f"Rerank   : {RERANK_MODEL}")
    print("-" * 50)

    client = get_client()
    results = client.ping()
    for name, status in results.items():
        icon = "✓" if status.startswith("OK") else "✗"
        print(f"  [{icon}] {name:8s} → {status}")
    print()


# ────────────────── 知识库信息 ─────────────────────────────────────────────

def cmd_info():
    from retrieval.retriever import get_kb
    from kb_framework.registry import load_registry
    from config import VECTOR_DIR, get_registry_file, get_kb_json_path

    print(f"\nPageIndex JSON: {get_kb_json_path()}")
    print(f"Registry JSON : {get_registry_file()}")
    print(f"ChromaDB Dir  : {VECTOR_DIR}")
    print("-" * 50)

    # 注册表统计
    registry = load_registry(get_registry_file())
    print(f"  注册表标准数 : {len(registry.entries)}")
    tree = registry.list_hierarchy()
    if tree:
        print("  层级分布：")
        _print_hierarchy_tree(tree, indent=4)

    try:
        kb = get_kb()
        print(f"\n  已构建标准数 : {len(kb.documents)}")
        print(f"  条款总数     : {len(kb.clause_index)}")
        print(f"  表格总数     : {len(kb.table_index)}")
        print(f"  属性路由规则 : {len(kb.attribute_routes)}")
        print(f"  category_index: {len(kb.category_index)} 个层级")
        print(f"  keyword_index : {'延迟加载（尚未构建）' if kb.keyword_index is None else f'{len(kb.keyword_index)} 个关键词'}")
        print(f"  attr_route_index: {len(kb.attr_route_index)} 条自动路由")
        print()
        for code, std in kb.documents.items():
            print(f"  [{code}] {std.title}")
            print(f"    品类: {std.category or '未标注'} | 条款: {len(std.clauses)} | 表格: {len(std.tables)} | 页数: {std.page_count}")
        # 简单 RAG collection 统计（chroma / polar 由配置决定）
        try:
            from vector_store import get_vector_store
            from config import SIMPLE_RAG_COLLECTION
            main_store = get_vector_store(collection_name="pvc_u_clauses")
            simple_store = get_vector_store(collection_name=SIMPLE_RAG_COLLECTION)
            print(f"\n  主向量库    : {main_store.count()} 条")
            print(f"  简单RAG知识库: {simple_store.count()} 个 chunk")
        except Exception:
            print(f"\n  向量库统计: 未构建或读取失败")
    except FileNotFoundError as e:
        print(f"  ⚠️ {e}")
    print()


def _print_hierarchy_tree(tree: dict, indent: int = 0) -> None:
    """递归打印层级树"""
    prefix = " " * indent
    for name, subtree in tree.items():
        if name == "__standards":
            continue
        stds = subtree.get("__standards", [])
        std_info = f" ({len(stds)} 份标准)" if stds else ""
        print(f"{prefix}└─ {name}{std_info}")
        _print_hierarchy_tree(subtree, indent + 4)


# ────────────────── 证据链格式化 ──────────────────────────────────────────

def format_evidence(result) -> str:
    """将 RetrievalResult.evidence 格式化为可读文本"""
    ev = result.evidence
    if not ev:
        return ""

    lines = [f"\n  📎 命中层: {result.layer} | 置信度: {result.confidence:.2f}"]

    if ev.get("kb_source"):
        lines.append(f"  📚 来源  : {ev['kb_source']}")
    if ev.get("standard_code"):
        lines.append(f"  📄 标准号: {ev['standard_code']}")
    if ev.get("clause_id"):
        lines.append(f"  📌 条款号: {ev['clause_id']}")
    if ev.get("table_id"):
        lines.append(f"  📊 表格号: {ev['table_id']}")
    if ev.get("page_num"):
        lines.append(f"  📃 页码  : {ev['page_num']}")
    if ev.get("row_id"):
        lines.append(f"  🔑 行键  : {ev['row_id']}")
    if ev.get("target_column"):
        lines.append(f"  🎯 目标列: {ev['target_column']} = {ev.get('value','')}")
    if ev.get("hierarchy_path"):
        lines.append(f"  🗂  路径  : {ev['hierarchy_path']}")
    if ev.get("rerank_score"):
        lines.append(f"  ⭐ Rerank: {ev['rerank_score']:.3f}")
    if ev.get("top_results"):
        lines.append("  📋 Top-3 候选:")
        for i, r in enumerate(ev["top_results"], 1):
            lines.append(f"    [{i}] score={r['score']:.3f} | {r['text'][:60]}...")
    if ev.get("note"):
        lines.append(f"  ⚠️  备注  : {ev['note']}")

    return "\n".join(lines)


# ────────────────── 对话主循环 ─────────────────────────────────────────────

def chat_loop():
    from retrieval.retriever import retrieve, get_kb, _get_llm_log_file
    from kb_framework.registry import load_registry
    from config import get_registry_file

    # 预加载注册表与知识库
    registry = load_registry(get_registry_file())
    print(f"\n标准注册表: {len(registry.entries)}份标准")

    try:
        kb = get_kb()
        print(f"知识库已加载: {len(kb.documents)}份标准 / "
              f"{len(kb.clause_index)}条款 / {len(kb.table_index)}表格 / "
              f"{'延迟加载' if kb.keyword_index is None else f'{len(kb.keyword_index)}'}关键词")
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        print("请先运行: python build_kb.py --full-rebuild")
        return

    # 提前初始化日志文件路径，并在启动时告知用户
    log_file = _get_llm_log_file()
    print(f"LLM 调用日志: {log_file}")

    print("\n" + "=" * 60)
    print("  HrRAG — PVC-U 国标知识问答系统")
    print("  输入问题开始对话 | exit/quit 退出 | info 查看知识库")
    print("=" * 60)

    while True:
        try:
            query = input("\n🔍 问题 > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("再见！")
            break
        if query.lower() == "info":
            cmd_info()
            continue

        try:
            result = retrieve(query)
        except Exception as e:
            print(f"\n❌ 检索失败: {type(e).__name__}: {e}")
            print("请检查网络连接和模型服务配置后重试。")
            continue

        # 输出答案
        print(f"\n{'─' * 50}")
        print(f"💬 答案（{result.layer.upper()}，conf={result.confidence:.2f}）:")
        print(result.answer_text)
        print(format_evidence(result))
        print(f"{'─' * 50}")


# ────────────────── 入口 ─────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.ping:
        cmd_ping()
        return

    if args.info:
        cmd_info()
        return

    chat_loop()


if __name__ == "__main__":
    main()
