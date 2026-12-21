# -*- coding: utf-8 -*-
"""
page_index 分片化迁移脚本（P0）

把旧整库 page_index{_v4}.json（59MB/88MB）一次性拆分为：
    {root}/index.json          # 轻量索引（documents meta + attribute_routes）
    {root}/docs/{code}.json    # 每标准独立分片（原子写）

幂等设计：
- 分片目录已存在且 docs/ 非空 → 判定已迁移，跳过（防止重复拆分）
- 逐 code 校验：分片可 json.loads 且 standard_code 与 key 一致
- 迁移成功后旧文件更名为 .bak（可回滚：PAGE_INDEX_SHARDS=0 走旧路径）

用法：
    python scripts/migrate_page_index_shards.py [--version v3|v4] [--force]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as _cfg
from knowledge_base.page_index_store import KbStore, _default_root, _safe_name


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def migrate(kb_json_path: Path, force: bool = False) -> int:
    """执行迁移；返回拆分出的标准数。已迁移且非 force 时返回 0 并提示。"""
    if not kb_json_path.exists():
        print(f"[skip] 旧文件不存在: {kb_json_path}")
        return 0

    root = _default_root(kb_json_path)
    docs_dir = root / "docs"
    store = KbStore(root)

    if not force and store.doc_codes() and docs_dir.exists() and any(docs_dir.glob("*.json")):
        print(f"[skip] 分片目录已存在且非空（已迁移）: {root}")
        return 0

    print(f"加载旧文件: {kb_json_path}（{kb_json_path.stat().st_size/1024/1024:.1f} MB）...")
    t0 = time.monotonic()
    data = json.loads(kb_json_path.read_text(encoding="utf-8"))
    documents = data.get("documents", {})
    routes = data.get("attribute_routes", [])
    print(f"待拆分标准: {len(documents)} 份, 属性路由: {len(routes)} 条")

    docs_dir.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    n_bad = 0
    for code, doc in documents.items():
        fname = _safe_name(code) + ".json"
        path = docs_dir / fname
        try:
            _atomic_write_text(
                path,
                json.dumps(doc, ensure_ascii=False, separators=(",", ":")),
            )
            # 逐 code 校验：分片可解析且 standard_code 一致
            back = json.loads(path.read_text(encoding="utf-8"))
            if back.get("standard_code") != code:
                raise ValueError(f"standard_code 不一致: {back.get('standard_code')!r} != {code!r}")
            n_ok += 1
        except Exception as e:
            n_bad += 1
            print(f"  [FAIL] {code}: {e}")

    # 重建索引（从分片提取 meta）
    store.rewrite_index()
    # 写入 attribute_routes（旧文件 → 索引）
    store._index["attribute_routes"] = routes
    store.persist_index()

    elapsed = time.monotonic() - t0
    print(f"拆分完成: 成功 {n_ok}, 失败 {n_bad}, 耗时 {elapsed:.1f}s")
    print(f"分片目录: {root}")

    # 整体校验：materialize_full 与旧文件文档数一致
    try:
        kb = store.materialize_full()
        old_clauses = sum(len(d.get("clauses", {})) for d in documents.values())
        old_tables = sum(len(d.get("tables", {})) for d in documents.values())
        new_clauses = sum(len(s.clauses) for s in kb.documents.values())
        new_tables = sum(len(s.tables) for s in kb.documents.values())
        ok = (len(kb.documents) == len(documents)
              and new_clauses == old_clauses and new_tables == old_tables)
        print(f"整体校验: 文档 {len(kb.documents)}/{len(documents)} "
              f"条款 {new_clauses}/{old_clauses} 表格 {new_tables}/{old_tables} "
              f"→ {'PASS' if ok else 'FAIL'}")
        if not ok:
            print("[warn] 整体校验不一致，旧文件未改名（保留以便排查）")
            return n_ok
    except Exception as e:
        print(f"[warn] 整体校验异常（旧文件未改名）: {e}")
        return n_ok

    # 备份旧文件
    bak = kb_json_path.with_suffix(".json.bak")
    if not bak.exists():
        kb_json_path.rename(bak)
        print(f"旧文件已备份: {bak}")
    else:
        print(f"[warn] 备份已存在，跳过改名: {bak}")

    print("迁移完成（PAGE_INDEX_SHARDS=0 可回滚旧文件路径）")
    return n_ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="page_index 分片化迁移")
    ap.add_argument("--path", type=Path, default=None,
                    help="旧 page_index{_v4}.json 路径（默认取当前 profile 的 get_kb_json_path()）")
    ap.add_argument("--force", action="store_true", help="强制重新拆分")
    args = ap.parse_args()

    path = args.path or _cfg.get_kb_json_path()
    n = migrate(path, force=args.force)
    sys.exit(0 if n >= 0 else 1)
