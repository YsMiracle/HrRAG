# -*- coding: utf-8 -*-
"""
跨页压平表头表格定向改写工具（不全量重构知识库）

背景
----
VLM 旧提示词未约束多级表头，跨页表格（如 GB/T 10002.1-2023 表1）被压平成
「组标题+叶级列名」混排的超宽 columns（如 27 列），数据行按位置落入前 N 列
导致整体错位；续表页真值丢失。存量分片无法加载期恢复，需定向重解析。

策略（仅改写受影响的表，不动其余数据）
--------------------------------------
1. 扫描目标知识库分片（page_index_store），用 StructuredTable.is_flattened_header()
   检测压平多级表头表格，输出受影响清单（默认 dry-run，只读）。
2. --apply 时对每个受影响文档：
   a. 下载源 PDF（OSS 直读 → 签名 URL → 本地上传目录，复用 page_image_service）；
   b. 用增强版 VLM 提示词整文档重解析（parse_standard_pdf_vlm）；
   c. 仅替换受影响的表（新表仍压平/缺失时保留旧表），其余条款/图片不动；
   d. 原子写回分片 + 云端 KV 镜像（put_document）；
   e. 定向重嵌入：主向量库仅 upsert 受影响表的 table:{code}:{tid} 切块；
      SimpleRAG 库对该文档删除后重建 chunks（与 build_kb 增量口径一致）。

用法
----
  python fix_cross_page_tables.py                          # dry-run：扫描默认活跃库
  python fix_cross_page_tables.py --kb-id all_labels_pro   # dry-run：扫描 v2 库
  python fix_cross_page_tables.py --kb-id all_labels_pro --docs "GB/T 10002.1-2023"
  python fix_cross_page_tables.py --kb-id all_labels_pro --apply   # 实际改写

注意：--apply 会调用 VLM（整文档重解析）与 Embedding API，产生费用与耗时；
改写结果对在线服务生效需重启后端或触发知识库重载（分片 LRU/进程内 KB 缓存）。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

# 控制台 UTF-8：报告含下标字符（如 eₙ），Windows GBK 控制台直接 print 会 UnicodeEncodeError
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass


def _load_env_file(env_path: Path) -> int:
    """解析 .env 文件并注入 os.environ（不覆盖已有变量），与 server.py 同源。

    必须在导入 config 之前调用：config 在导入期即从 os.environ 读取
    PolarDB/OSS/Redis/LLM 凭证；缺失会导致 KV 降级 SQLite（拉不到远端分片）、
    OSS 下载失败、向量库无法连远端 pgvector。
    """
    if not env_path.exists():
        return 0
    count = 0
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v
            count += 1
    return count


# 自动加载 backend/.env（主配置）与 .env.local（本地覆盖，可选），
# 使本地进程能直连远端 PolarDB KV / OSS / pgvector 执行定向改写。
_ENV_LOADED = _load_env_file(Path(__file__).parent / ".env")
_ENV_LOADED += _load_env_file(Path(__file__).parent / ".env.local")


# ── 作用域定向：必须在导入 config 前设置 HRRAG_KB_SCOPE，
#    使 get_embed_version_suffix()/get_kb_json_path()/KV 前缀全部指向目标库 ──
def _setup_scope(kb_id: str, suffix_override: str | None = None) -> None:
    """定向到目标知识库。

    - suffix_override 显式给出时：直接 monkeypatch config.get_embed_version_suffix
      返回该后缀，绕过 kb_registry 解析（本地 dev 注册表可能无 v2 条目；
      _sfx()/get_kb_json_path()/KV 前缀/向量表默认后缀全部经此函数，一处生效全链路一致）。
    - 否则设置 HRRAG_KB_SCOPE，由 config.get_embed_version_suffix → suffix_of(kb_id)
      从注册表解析（生产环境标准路径）。
    """
    if suffix_override is not None:
        import config as _cfg
        _forced = suffix_override if suffix_override.startswith("_") or suffix_override == "" \
            else f"_{suffix_override}"
        _cfg.get_embed_version_suffix = lambda: _forced  # type: ignore[assignment]
    elif kb_id:
        os.environ["HRRAG_KB_SCOPE"] = kb_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fix_cross_page")


def _load_registry_map(suffix: str) -> dict[str, dict]:
    """加载目标库标准注册表：standard_code → entry（含 oss_key/oss_url）"""
    import config as _cfg
    reg_path = _cfg.DATA_DIR / f"standards_registry{suffix}.json"
    if not reg_path.exists():
        logger.warning(f"注册表不存在: {reg_path}")
        return {}
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        return {
            (e.get("standard_code") or "").strip(): e
            for e in data.get("entries", []) if e.get("standard_code")
        }
    except Exception as e:
        logger.warning(f"注册表解析失败 {reg_path}: {e}")
        return {}


def _scan(kb_id: str, doc_filter: set[str] | None, materialize: bool = False, all_tables: bool = False) -> tuple[list[dict], object, str]:
    """扫描分片库，返回 (受影响清单, store, suffix)。清单元素：
    {code, tid, title, page_num, ncols, data_width, dead_cols, nrows}

    本地无分片时（生产库分片仅在云端 KV）：
    - dry-run（materialize=False）：**只读**云端 KV 分片构建清单，绝不回写（merge_cloud_shards
      会经 put_document 触发 _mirror_doc_to_kv 回写并刷新 built_at，dry-run 不能有写操作）；
    - --apply（materialize=True）：调 merge_cloud_shards 物化到本地，供 _apply 读取/改写/写回。
    """
    import config as _cfg
    from knowledge_base.page_index_store import open_store

    suffix = _cfg.get_embed_version_suffix()
    kb_path = _cfg.get_kb_json_path()
    store = open_store(kb_path)
    logger.info(f"扫描知识库: kb_id={kb_id or '(活跃库)'} suffix={suffix!r} 分片根={store.root}")

    affected: list[dict] = []

    def _collect(code: str, std) -> None:
        for tid, table in (getattr(std, "tables", {}) or {}).items():
            if not table.columns or not table.rows:
                continue
            flat = table.is_flattened_header()
            if not (all_tables or flat):
                continue
            pop_max, dead, ncols = table._column_usage()
            affected.append({
                "code": code, "tid": tid, "title": table.title, "page_num": table.page_num,
                "ncols": ncols, "data_width": pop_max, "dead_cols": dead, "nrows": len(table.rows),
                "flattened": flat,
            })

    if store.doc_codes():
        # 本地已有分片：直接扫描本地
        for code in store.doc_codes():
            if doc_filter and code not in doc_filter:
                continue
            std = store.get_doc_nocache(code)
            if std is not None:
                _collect(code, std)
        return affected, store, suffix

    # 本地无分片 → 云端 KV 只读扫描
    from knowledge_base.page_index_store import _dict_to_std
    try:
        from app.kb_meta_kv import kv_load_prefix, get_kv_key_page_index_doc_prefix
        prefix = get_kv_key_page_index_doc_prefix()
        fragments = kv_load_prefix(prefix)
    except Exception as e:
        logger.warning(f"云端 KV 分片读取失败（检查 .env 的 PolarDB 配置/网络连通）: {e}")
        return affected, store, suffix

    logger.info(f"本地无分片，云端 KV 前缀 {prefix!r} 读到 {len(fragments)} 份分片（只读扫描）")
    for code, frag in fragments.items():
        if doc_filter and code not in doc_filter:
            continue
        doc = frag.get("doc") if isinstance(frag, dict) else None
        if not doc:
            continue
        try:
            _collect(code, _dict_to_std(doc))
        except Exception as e:
            logger.warning(f"  分片 {code} 解析失败（跳过）: {e}")

    if materialize:
        # --apply：物化云端分片到本地，供 _apply 的 get_doc_nocache/put_document 使用
        try:
            merged = store.merge_cloud_shards()
            logger.info(f"--apply 模式：已物化 {merged} 份云端分片到本地 store")
        except Exception as e:
            logger.warning(f"云端分片物化失败: {e}")
    return affected, store, suffix


def _report(affected: list[dict], reg_map: dict[str, dict], report_path: Path, all_tables: bool = False) -> None:
    """输出 dry-run 清单（控制台 + 报告文件）。

    all_tables 模式：含表文档/表格量巨大（可达上万），仅输出汇总统计 + 详列其中的压平表
    （高信号），不逐表罗列全部，避免报告文件爆炸。
    """
    lines: list[str] = []
    docs = sorted({a["code"] for a in affected})
    if all_tables:
        flat = [a for a in affected if a.get("flattened")]
        flat_docs = sorted({a["code"] for a in flat})
        lines.append(f"[全表模式] 含表文档数: {len(docs)}，表格总数: {len(affected)}；其中已检出压平表: {len(flat)}（涉及 {len(flat_docs)} 文档）")
        lines.append("说明: 全表模式将对每个含表文档整篇 VLM 重解析并替换其全部表格（带“新解析缺失/仍压平则保留旧表”的不劣化守卫）。")
        lines.append("")
        lines.append("---- 其中已检出的压平表（高信号，明细）----")
        detail = flat
    else:
        lines.append(f"受影响文档数: {len(docs)}，受影响表格数: {len(affected)}")
        lines.append("")
        detail = affected
    for a in detail:
        entry = reg_map.get(a["code"], {})
        src = entry.get("oss_key") or entry.get("file_path") or "(注册表无源)"
        lines.append(
            f"  [{a['code']}] {a['tid']}《{a['title']}》 p.{a['page_num']} "
            f"| 压平列数={a['ncols']} 数据宽度={a['data_width']} 死列={a.get('dead_cols', '?')} 行数={a['nrows']}"
        )
        lines.append(f"      源文件: {src}")

    text = "\n".join(lines)
    print("\n" + "=" * 78)
    print("跨页压平表头表格 dry-run 清单")
    print("=" * 78)
    print(text)
    print("=" * 78 + "\n")
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
        logger.info(f"清单已写入: {report_path}")
    except Exception as e:
        logger.warning(f"清单写入失败: {e}")


def _download_pdf(code: str, suffix: str) -> Path | None:
    """下载源 PDF 到临时文件（复用 page_image_service 三级回退）"""
    from knowledge_base.page_image_service import _download_source_pdf
    data = _download_source_pdf(code, kb_suffix=suffix)
    if not data:
        logger.error(f"  ✗ [{code}] 源 PDF 下载失败（OSS/URL/本地均未命中）")
        return None
    import uuid
    tmp = Path(tempfile.gettempdir()) / f"hrrag_fix_{uuid.uuid4().hex[:8]}.pdf"
    tmp.write_bytes(data)
    logger.info(f"  ✓ [{code}] 源 PDF 已下载: {tmp} ({len(data)/1024:.0f} KB)")
    return tmp


def _reembed_table_chunks(suffix: str, code: str, tables: list, source_file: str) -> int:
    """主向量库定向重嵌入：仅 upsert 受影响表的 table:{code}:{tid} 切块"""
    import config as _cfg
    from vector_store import get_vector_store
    from api.llm_client import get_client
    from infra.rate_limiter import get_embed_limiter

    store = get_vector_store(_cfg.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses", suffix=suffix)
    llm = get_client()
    ids = [f"table:{code}:{t.table_id}" for t in tables]
    texts = [t.to_text() for t in tables]
    metas = [{
        "type": "table",
        "standard_code": code,
        "table_id": t.table_id,
        "page_num": t.page_num,
        "page_label": t.page_label,
        "title": t.title,
        "file_name": source_file,
    } for t in tables]

    limiter = get_embed_limiter()
    batch_size = _cfg.EMBED_BATCH_SIZE
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        limiter.acquire()
        embeddings.extend(llm.embed(texts[i:i + batch_size]))
    store.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    logger.info(f"  ✓ [{code}] 主向量库已定向重嵌入 {len(ids)} 个表切块")
    return len(ids)


def _rebuild_simple_rag(suffix: str, std) -> int:
    """SimpleRAG 库：删除该文档全部 chunks 后按最新分片重建（build_kb 增量同口径）"""
    import config as _cfg
    from vector_store import get_vector_store
    from knowledge_base.simple_rag import _extract_fine_chunks
    from knowledge_base.models import PageIndexKB
    from api.llm_client import get_client
    from infra.rate_limiter import get_embed_limiter

    simple = get_vector_store(_cfg.VECTOR_STORE_BACKEND, collection_name=_cfg.SIMPLE_RAG_COLLECTION, suffix=suffix)
    code = std.standard_code
    try:
        existing = simple.get(where={"standard_code": code}, include=[])
        old_ids = existing.get("ids", [])
        if old_ids:
            simple.delete(ids=old_ids)
            logger.info(f"  [{code}] SimpleRAG 已删除旧 chunks: {len(old_ids)}")
    except Exception as e:
        logger.warning(f"  [{code}] SimpleRAG 删除失败: {e}")

    sub_kb = PageIndexKB(documents={code: std}, attribute_routes=[], clause_index={}, table_index={})
    fine = _extract_fine_chunks(sub_kb)
    if not fine:
        return 0
    ids = [f"simple:{code}:{idx}" for idx in range(len(fine))]
    texts = [t for _, t, _ in fine]
    metas = [m for _, _, m in fine]
    llm = get_client()
    limiter = get_embed_limiter()
    batch_size = _cfg.EMBED_BATCH_SIZE
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        limiter.acquire()
        embeddings.extend(llm.embed(texts[i:i + batch_size]))
    simple.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    logger.info(f"  ✓ [{code}] SimpleRAG 已重建 {len(texts)} 个 chunks")
    return len(texts)


def _table_corruption_reason(tab) -> str | None:
    """新解析表的损坏特征（VLM 重复列名变体造成的静默丢列/广播）：
    ① 列名重复（行字典同名覆盖已在上游丢过数据）；
    ② 同行值广播：≥3 个宽≥4 的数据行中过半行非主键非空值完全相同
      （_align_row 把单值广播回同名列的残留特征）。命中任一→拒写回新表。
    """
    names = [c.name for c in tab.columns]
    if len(names) != len(set(names)):
        return "列名重复"
    key_col = tab.columns[0].name if tab.columns else ""
    broad = data = 0
    for r in tab.rows:
        vals = [
            str(v).strip() for k, v in r.items()
            if k != key_col and str(v).strip() and str(v).strip() not in ("—", "-", "–")
        ]
        if len(vals) < 4:
            continue
        data += 1
        if len(set(vals)) == 1:
            broad += 1
    if data >= 3 and broad / data >= 0.5:
        return f"同行值广播({broad}/{data})"
    return None


def _apply(affected: list[dict], store, suffix: str, dpi: int, max_workers: int,
           limit: int | None = None) -> None:
    """实际改写：逐文档 重解析 → 替换目标表 → 写回分片 → 定向重嵌入。

    大规模破坏性生产写入的安全护栏：
    - 自动备份：改写前把原分片 JSON 复制到 data/kb/page_index{suffix}_shards_backup/，
      仅首次备份（保留最原始状态），可据此回滚生产；
    - 断点续跑：成功改写的文档 code 记入 data/fix_cross_page_progress{suffix}.txt，
      重跑时跳过已完成文档，支持数小时级任务中断后继续；
    - --limit：仅处理前 N 个未完成文档，用于分批灰度验证。
    """
    import shutil
    import config as _cfg
    from knowledge_base.vlm_parser import parse_standard_pdf_vlm

    # Embedding 模型对齐目标库（KB 注册表 embed_display → 接口点 ID）
    try:
        _cfg.apply_kb_embed_override()
        logger.info(f"Embedding 模型已对齐目标库: {_cfg.EMBED_MODEL}")
    except Exception as e:
        logger.warning(f"apply_kb_embed_override 失败（沿用当前 profile）: {e}")

    backup_dir = _cfg.DATA_DIR / "kb" / f"page_index{suffix}_shards_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    progress_path = _cfg.DATA_DIR / f"fix_cross_page_progress{suffix}.txt"
    skipped_path = _cfg.DATA_DIR / f"fix_cross_page_skipped{suffix}.txt"
    done: set[str] = set()
    if progress_path.exists():
        done = {ln.strip() for ln in progress_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        logger.info(f"断点续跑：已成功改写 {len(done)} 个文档，将跳过")
    skipped: set[str] = set()
    if skipped_path.exists():
        skipped = {ln.split("\t")[0].strip() for ln in skipped_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        logger.info(f"断点续跑：已跳过（源缺失/无法改写）{len(skipped)} 个文档，将不再重试")

    by_doc: dict[str, list[dict]] = {}
    for a in affected:
        by_doc.setdefault(a["code"], []).append(a)
    pending = [c for c in by_doc if c not in done and c not in skipped]
    if limit is not None:
        pending = pending[:limit]
    total = len(pending)
    logger.info(f"待改写文档数: {total}（--limit={limit}）")

    processed = 0
    for code in pending:
        items = by_doc[code]
        processed += 1
        logger.info(f"── [{processed}/{total}] 改写 [{code}]：{len(items)} 个目标表 ──")
        pdf_path = _download_pdf(code, suffix)
        if pdf_path is None:
            _mark_skipped(skipped_path, code, "源PDF下载失败")
            continue
        try:
            old_std = store.get_doc_nocache(code)
            if old_std is None:
                logger.error(f"  ✗ [{code}] 分片加载失败，跳过")
                _mark_skipped(skipped_path, code, "分片加载失败")
                continue
            # 自动备份原分片（仅首次，保留最原始生产状态，供回滚）
            try:
                src_shard = store._shard_path(code)
                if src_shard.exists():
                    bak = backup_dir / src_shard.name
                    if not bak.exists():
                        shutil.copy2(src_shard, bak)
            except Exception as e:
                logger.warning(f"  [{code}] 备份原分片失败（继续改写）: {e}")

            doc_kind = (getattr(old_std, "metadata", {}) or {}).get("doc_kind", "standard")
            new_std = parse_standard_pdf_vlm(
                pdf_path, code, old_std.title or code, old_std.category or "",
                dpi=dpi, max_workers=max_workers, doc_kind=doc_kind,
            )
            # 仅替换目标表；新表缺失或仍压平时保留旧表（best-effort 不劣化）
            replaced, kept = [], []
            for item in items:
                tid = item["tid"]
                new_tab = (new_std.tables or {}).get(tid)
                old_tab = (old_std.tables or {}).get(tid)
                if new_tab is None:
                    kept.append(f"{tid}(新解析缺失)")
                    continue
                if new_tab.is_flattened_header() and not new_tab.repair_flattened_header():
                    # 新表仅"压平"（平行表头组死列是其正常形态，提示词层序号对齐可答）
                    # 但旧表已损坏（重名塌缩/同行广播）时：压平优于损坏，仍替换
                    old_corrupt = _table_corruption_reason(old_tab) if old_tab is not None else None
                    if old_corrupt is None:
                        kept.append(f"{tid}(新解析仍压平)")
                        continue
                    logger.warning(
                        f"  [{code}] {tid} 新解析仍压平但旧表已损坏({old_corrupt})，压平优于损坏，仍替换")
                corrupt = _table_corruption_reason(new_tab)
                if corrupt:
                    kept.append(f"{tid}(守卫拒写:{corrupt})")
                    continue
                # 保留旧表已关联的页面图片引用（新解析未持久化图片时）
                if not new_tab.page_image_refs and old_tab is not None:
                    new_tab.page_image_refs = old_tab.page_image_refs
                old_std.tables[tid] = new_tab
                replaced.append(
                    f"{tid}: {item['ncols']}列×{item['nrows']}行 → "
                    f"{len(new_tab.columns)}列×{len(new_tab.rows)}行"
                )
            if not replaced:
                logger.warning(f"  ✗ [{code}] 无可替换表（{kept}），分片不改写")
                _mark_done(progress_path, code)
                continue
            # 表 ↔ 条款关联与行索引重建（替换后局部一致性）
            for tid in [r.split(":")[0] for r in replaced]:
                old_std.tables[tid].build_row_index()
            store.put_document(code, old_std, update_index=True)
            logger.info(f"  ✓ [{code}] 分片已写回（含 KV 镜像）。替换 {len(replaced)} 表；保留旧表: {kept or '无'}")
            # 定向重嵌入：主库仅替换表切块；SimpleRAG 该文档重建
            new_tables = [old_std.tables[r.split(":")[0]] for r in replaced]
            _reembed_table_chunks(suffix, code, new_tables, old_std.source_file or "")
            _rebuild_simple_rag(suffix, old_std)
            _mark_done(progress_path, code)
        except Exception as e:
            # 改写异常（PDF 损坏/解析失败/重嵌入失败等）也记入 skipped，
            # 否则 --limit 分批会反复卡在同一个失败文档上无法推进；
            # 全量运行亦需完整失败清单以便事后人工复核/重试。
            logger.exception(f"  ✗ [{code}] 改写失败: {e}")
            _mark_skipped(skipped_path, code, f"改写异常:{type(e).__name__}")
            skipped.add(code)
        finally:
            try:
                pdf_path.unlink()
            except Exception:
                pass
    logger.info(f"本轮改写完成（{processed}/{total}）。备份目录: {backup_dir}；进度文件: {progress_path}")
    logger.info("全部改写完成。在线服务生效需重启后端或触发知识库重载。")


def _mark_done(progress_path: Path, code: str) -> None:
    """把已完成文档 code 追加进进度文件（断点续跑用）。"""
    try:
        with progress_path.open("a", encoding="utf-8") as f:
            f.write(code + "\n")
    except Exception as e:
        logger.warning(f"进度写入失败 {code}: {e}")


def _mark_skipped(skipped_path: Path, code: str, reason: str) -> None:
    """把无法改写的文档 code + 原因追加进跳过文件，避免 --limit 分批反复卡在失败文档上。"""
    try:
        with skipped_path.open("a", encoding="utf-8") as f:
            f.write(f"{code}\t{reason}\n")
    except Exception as e:
        logger.warning(f"跳过记录写入失败 {code}: {e}")




def main() -> None:
    ap = argparse.ArgumentParser(description="跨页压平表头表格定向改写（默认 dry-run）")
    ap.add_argument("--kb-id", default="", help="目标知识库 ID（如 all_labels_pro）；空=当前活跃库")
    ap.add_argument("--suffix", default=None,
                    help="直接指定存储后缀（如 _all_labels_pro），绕过 kb_registry 解析；"
                         "本地 dev 注册表无 v2 条目时用此定向到已有分片数据")
    ap.add_argument("--docs", default="", help="仅处理指定标准编号（逗号分隔，部分匹配不支持）")
    ap.add_argument("--apply", action="store_true", help="实际执行改写（默认只输出 dry-run 清单）")
    ap.add_argument("--dpi", type=int, default=200, help="VLM 页面渲染分辨率")
    ap.add_argument("--max-workers", type=int, default=None, help="VLM 并发页数（默认读 config）")
    ap.add_argument("--all-table-docs", action="store_true",
                    help="全表模式：改写所有含表格的文档（整篇 VLM 重解析并替换其全部表格），"
                         "而非仅检出的压平表。用于覆盖检测漏判的缺陷，代价大、耗时长。")
    ap.add_argument("--limit", type=int, default=None,
                    help="仅处理前 N 个未完成文档（配合断点续跑做分批灰度）")
    args = ap.parse_args()

    _setup_scope(args.kb_id, args.suffix)

    import config as _cfg  # noqa: E402  必须在 HRRAG_KB_SCOPE 设置后导入
    logger.info(
        f".env 加载 {_ENV_LOADED} 个变量 | 活跃方案={_cfg.get_active_profile()} "
        f"| 向量后端={_cfg.VECTOR_STORE_BACKEND} | PolarDB={'已配置' if os.environ.get('POLARDB_HOST') else '未配置(将降级SQLite)'}"
    )
    doc_filter = {d.strip() for d in args.docs.split(",") if d.strip()} or None

    affected, store, suffix = _scan(args.kb_id, doc_filter, materialize=args.apply, all_tables=args.all_table_docs)
    reg_map = _load_registry_map(suffix)
    report_path = _cfg.DATA_DIR / f"fix_cross_page_report{suffix}.txt"
    _report(affected, reg_map, report_path, all_tables=args.all_table_docs)

    if not affected:
        logger.info("未检测到需改写的表格，无需改写。")
        return
    if not args.apply:
        logger.info("dry-run 结束（未做任何修改）。确认清单后加 --apply 执行定向改写。")
        return
    _apply(affected, store, suffix, args.dpi, args.max_workers, limit=args.limit)


if __name__ == "__main__":
    main()
