"""
知识库构建脚本
PDF/DOCX → 三级索引（PageIndex）→ 向量库（ChromaDB / PolarDB）+ Simple RAG 兜底库

══════════════════════════════════════════════════════════════════
 重要：API 配置方案（Profile）与向量库隔离
══════════════════════════════════════════════════════════════════
 系统支持 PRO / UAT 两套 API 配置方案（见 config.API_PROFILES）。
 不同 Profile 或不同 Embedding 模型，向量互不兼容。
 因此向量表/知识库结构/图谱/构建状态元数据按 Embedding「版本」物理隔离
 （UAT/PRO 同版本共用同一命名空间，命名只由 embedding 版本决定）：
   - v3（通用文本向量-v3）→ pvc_u_clauses / pvc_u_simple，page_index.json 等无后缀
   - v4（通用文本向量-v4）→ pvc_u_clauses_v4 / pvc_u_simple_v4，page_index_v4.json 等 _v4 后缀
 版本后缀统一由 config.get_embed_version_suffix() 提供，切换 embed 版本时全体模块随之切换。

 切换 Profile 后（admin 后台或 config.set_active_profile()）：
   1. 向量库集合自动路由到对应 Profile 的独立集合
   2. 若目标集合为空，系统自动触发重建
   3. 重建优先使用 --re-embed-only 模式（跳过 PDF 解析，秒级完成）
      仅在 page_index.json 不存在时才使用 --full-rebuild（需 VLM 解析）

 当前默认 Profile：uat
══════════════════════════════════════════════════════════════════

构建模式：
  python build_kb.py                        # 增量构建（默认）：仅处理新增/修改的文件，不删除已有标准
  python build_kb.py --full-rebuild         # 全量重建：先清除所有现有数据，再逐标准流式处理
  python build_kb.py --files a.pdf,b.pdf    # 指定文件：增量合并到已有知识库（不覆盖已有标准）
  python build_kb.py --prune                # 增量构建时允许删除不在扫描目录中的已建标准
  python build_kb.py --retry-failed         # 仅重试上次构建失败的标准
  python build_kb.py --delete "GB/T 10002.1-2023,QB/T 2480-2022"  # 删除已建标准，支持部分编号匹配
  python build_kb.py --re-embed-only        # 仅重新嵌入向量：跳过 PDF 解析，用现有 page_index.json 重建向量库

 注意：--re-embed-only 会使用当前 active profile 的 Embedding 模型。
       如需指定特定模型，使用 --embed-model 参数。

流式处理（每份标准独立执行 6 步 checkpoint）：
  解析 → 加入 KB → 保存 page_index.json → 写入主向量库 → 写入 Simple RAG → 更新 manifest
  若中途断网/异常，已成功处理的标准数据已完整落盘，重跑即可跳过。

可选参数：
  --vlm / --no-vlm      强制启用/禁用 VLM 视觉模型解析 PDF（默认由 config.BUILD_USE_VLM 控制）
  --embed-model ep_xxx  自定义 Embedding 模型接入点 ID（需与当前 Profile 的 API_BASE 匹配）
  --rerank-model ep_xxx 自定义 Rerank 模型接入点 ID
  --delete "..."        删除任意已建标准（KB、向量库、manifest、失败清单）
"""
from __future__ import annotations

import argparse
import logging
import sys
import types
from pathlib import Path

# ── Windows Python 3.14 _overlapped 兼容性补丁 ──────────────────────
if sys.platform == "win32":
    try:
        import _overlapped
    except (ImportError, OSError):
        _overlapped_mod = types.ModuleType('_overlapped')
        _overlapped_mod.OVERLAPPED = type('OVERLAPPED', (), {'offset': 0, 'hevt': None, 'internal': None})
        _overlapped_mod.OVERLAPPED_INHERIT = 0
        _overlapped_mod.OVERLAPPED_ALLOW_NONBLOCKING = 1
        _overlapped_mod.OVERLAPPED_IOCompletion = 2
        _overlapped_mod.OVERLAPPED_EVENT = 4
        sys.modules['_overlapped'] = _overlapped_mod

# Windows 下强制 stdout/stderr 使用 UTF-8 编码，防止中文和 Unicode 符号乱码
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 将项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).parent))

import config
from config import (
    STANDARDS_DIR, KB_DIR, ROUTES_FILE,
    get_kb_json_path, get_page_images_path,
    get_registry_file, get_manifest_file, get_failures_file,
    BUILD_USE_VLM, SIMPLE_RAG_COLLECTION,
)
from kb_framework.registry import sync_registry, scan_source_dir
from kb_framework.incremental import (
    load_manifest, save_manifest, detect_changes,
    apply_changes_to_kb, update_manifest,
    delete_standard_vectors, upsert_standard_vectors,
    load_build_failures, save_build_failures,
    record_build_failure, record_build_success,
    remove_standard,
    BuildManifest, build_record_for,
)
from vector_store import VectorStore, get_vector_store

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
    # 构建子进程的页级/段级进度日志必须走 stdout：父进程 _do_rebuild 只对
    # stdout 挂 progress_hook 回写前端导入进度（stderr 仅收集崩溃栈）。
    # 默认 basicConfig 走 stderr 会导致段级/页级进度前端永远看不到。
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# page_index.json 路径随 embedding 版本隔离，必须运行时求值（build_kb 会被 web 路由
# 在运行时导入调用，切版本后模块级常量会失效）：统一用 config.get_kb_json_path()。


def _validate_model_profile_consistency(embed_model: str | None = None, rerank_model: str | None = None) -> list[str]:
    """
    校验 CLI 指定的模型 ID 是否与当前 active profile 一致。
    返回警告消息列表（空列表表示无问题）。
    """
    import config as _cfg
    warnings = []
    active = _cfg.get_active_profile()
    profile_cfg = _cfg.get_active_profile_config()

    if embed_model:
        allowed = set(profile_cfg.values())
        if embed_model not in allowed:
            warnings.append(
                f"⚠ Embedding 模型 '{embed_model}' 不在当前 Profile '{active}' 的配置中。"
                f"当前 Profile 的 Embedding 模型为 '{profile_cfg.get('embed_model')}'。"
                f"请先在 admin 后台切换到正确的 Profile。"
            )

    if rerank_model:
        allowed = set(profile_cfg.values())
        if rerank_model not in allowed:
            warnings.append(
                f"⚠ Rerank 模型 '{rerank_model}' 不在当前 Profile '{active}' 的配置中。"
                f"当前 Profile 的 Rerank 模型为 '{profile_cfg.get('rerank_model')}'。"
                f"请先在 admin 后台切换到正确的 Profile。"
            )

    return warnings

# 项目根目录（build_kb.py 所在目录的父目录或自身）
PROJECT_ROOT = Path(__file__).resolve().parent


# ────────────────── 文件路径智能解析 ──────────────────────────────────────

# 文件列表缓存（避免重复扫描目录）
_file_listing_cache: dict[Path, list[Path]] = {}


def _get_cached_file_listing(directory: Path) -> list[Path]:
    """获取目录下所有文件列表（带缓存），仅扫描一次"""
    directory = directory.resolve()
    if directory not in _file_listing_cache:
        if directory.exists() and directory.is_dir():
            _file_listing_cache[directory] = [
                p for p in directory.rglob("*") if p.is_file()
            ]
        else:
            _file_listing_cache[directory] = []
    return _file_listing_cache[directory]


def _get_search_dirs() -> list[Path]:
    """获取默认搜索目录列表（按优先级排序）"""
    dirs = []

    # 1. config 中配置的标准源文件目录（默认 PROJECT_DIR / dataset）
    if STANDARDS_DIR.exists():
        dirs.append(STANDARDS_DIR.resolve())

    # 2. 项目根目录下的 dataset 子目录（兼容历史配置）
    dataset_dir = PROJECT_ROOT / "dataset"
    if dataset_dir.exists() and dataset_dir.resolve() not in dirs:
        dirs.append(dataset_dir.resolve())
        
    # 4. 项目根目录
    dirs.append(PROJECT_ROOT.resolve())
    
    # 5. 当前工作目录
    cwd = Path.cwd().resolve()
    if cwd not in dirs:
        dirs.append(cwd)
        
    return dirs


def _resolve_file_path(
    raw: str,
    search_dirs: list[Path] | None = None,
) -> Path | None:
    """
    智能解析文件路径，支持以下方式：
      1. 绝对路径：直接使用
      2. 相对路径：先相对当前目录，再相对各搜索目录
      3. 仅文件名：在所有搜索目录中递归查找
      4. 模糊匹配：用文件名关键词在搜索目录中模糊搜索

    Args:
        raw: 用户输入的原始路径字符串
        search_dirs: 搜索目录列表，为 None 时使用默认目录

    Returns:
        解析后的 Path 对象，未找到返回 None
    """
    raw = raw.strip().strip('"').strip("'")  # 去除首尾空白和引号
    if not raw:
        return None

    p = Path(raw)

    # ── 1. 尝试原始路径（绝对路径或相对当前目录）──
    if p.exists():
        return p.resolve()

    # ── 2. 尝试相对于各搜索目录 ──
    if search_dirs is None:
        search_dirs = _get_search_dirs()

    for base in search_dirs:
        candidate = base / raw
        if candidate.exists():
            return candidate.resolve()

    # ── 3. 递归搜索文件名（精确匹配）──
    filename = p.name
    for base in search_dirs:
        if not base.exists():
            continue
        all_files = _get_cached_file_listing(base)
        matches = [f for f in all_files if f.name == filename]
        if matches:
            if len(matches) > 1:
                logger.warning(
                    f"在 {base} 下找到 {len(matches)} 个同名文件 '{filename}'，"
                    f"使用第一个：\n  {matches[0]}"
                )
                for i, m in enumerate(matches[1:], 2):
                    logger.info(f"  备选 {i}：{m}")
            return matches[0].resolve()

    # ── 4. 模糊匹配（文件名包含关系）──
    import re

    KNOWN_EXTS = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt", ".txt", ".md"}
    suffix = p.suffix.lower()
    # 如果 raw 本身没有真实文件扩展名（例如用户输入 "10002.1-2023"），
    # Path.stem 会把 ".1-2023" 误当成扩展名，导致关键词只剩 "10002" 而匹配到错误文件。
    # 这种情况下使用完整 raw 作为查询词。
    if suffix and suffix not in KNOWN_EXTS:
        query_text = raw.lower().strip()
    else:
        query_text = p.stem.lower().strip()

    # 去掉常见分隔符，提取关键词
    keywords = re.split(r"[\s\-_]+", query_text)
    keywords = [kw for kw in keywords if len(kw) >= 2]  # 过滤太短的关键词

    if keywords:
        for base in search_dirs:
            if not base.exists():
                continue
            all_files = _get_cached_file_listing(base)
            # 文件名（小写）包含所有关键词的文件
            fuzzy_matches = []
            for f in all_files:
                fname_lower = f.name.lower()
                if all(kw in fname_lower for kw in keywords):
                    fuzzy_matches.append(f)

            if fuzzy_matches:
                # 多个候选时按匹配质量排序：命中关键词数多、字符串差异小者优先
                if len(fuzzy_matches) > 1:

                    def _match_score(f: Path) -> tuple:
                        fname = f.name.lower()
                        hits = sum(1 for kw in keywords if kw in fname)
                        # 计算查询词与文件 stem 的最长公共子串近似相似度
                        target = f.stem.lower()
                        dist = _levenshtein_distance(query_text, target)
                        # 文件 stem 以查询词开头可获额外加分
                        prefix_bonus = 1 if target.startswith(query_text) else 0
                        return (-hits, dist, -prefix_bonus)

                    fuzzy_matches.sort(key=_match_score)

                    logger.warning(
                        f"模糊匹配找到 {len(fuzzy_matches)} 个文件，使用第一个：\n  {fuzzy_matches[0]}"
                    )
                    for i, m in enumerate(fuzzy_matches[1:], 2):
                        logger.info(f"  备选 {i}：{m}")
                return fuzzy_matches[0].resolve()

    return None


def _levenshtein_distance(a: str, b: str) -> int:
    """计算两个字符串的编辑距离（用于模糊匹配排序）"""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    previous_row = list(range(len(b) + 1))
    for i, char_a in enumerate(a):
        current_row = [i + 1]
        for j, char_b in enumerate(b):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (char_a != char_b)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def _format_search_dirs(search_dirs: list[Path]) -> str:
    """格式化搜索目录列表为字符串"""
    return "\n  · ".join(str(d) for d in search_dirs)


# ────────────────── 交互式文件收集 ────────────────────────────────────────

def _collect_pdf_files_interactive() -> list[Path]:
    """交互式收集 PDF 文件路径，逐行输入，空行结束"""
    search_dirs = _get_search_dirs()

    print("\n" + "=" * 60)
    print("  知识库构建 — 请输入文档文件路径")
    print("  · 支持 .pdf 和 .docx 格式")
    print("  · 支持绝对路径、相对路径或仅文件名")
    print("  · 程序会自动在以下目录中递归搜索：")
    print(f"  · {_format_search_dirs(search_dirs)}")
    print("  · 每行一个路径，输入空行结束")
    print("=" * 60)

    paths: list[Path] = []
    while True:
        try:
            raw = input(f"  文件[{len(paths)+1}] > ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not raw:
            break

        resolved = _resolve_file_path(raw, search_dirs)
        if resolved:
            paths.append(resolved)
            print(f"    ✓ {resolved.name}（{resolved.stat().st_size // 1024} KB）")
            print(f"      路径：{resolved}")
        else:
            print(f"    ✗ 文件未找到：{raw}")
            print(f"      已在以下目录中搜索：")
            print(f"      {_format_search_dirs(search_dirs)}")

    return paths


def _infer_entry_from_filename(path: Path) -> dict:
    """从文件名推断 standard_code / title / category"""
    name = path.stem  # 不含扩展名
    import re
    # 剥除 OSS 暂存/上传文件名的毫秒时间戳前缀（≥10 位数字 + 分隔符）：否则下方通用
    # 回退分支会把前缀前 5 位数字误当标准号（1790074093848_JB_T_9010-2025 → GB/T 17900），
    # 与 knowledge_base._register_pdf 的剥前缀规则保持一致。
    name = re.sub(r'^\d{10,}[\s_\-]+', '', name).strip() or path.stem
    # 1. 优先匹配中国标准 /T 格式: "GB T 10002.1-2023", "CJ T 218-2010", "DL T 802.3-2007"
    #    分隔符容忍下划线/短横（OSS 暂存名把空格、斜杠替换为下划线或短横：
    #    JB_T_9010-2025 / HG-T_20592-2009）；T 后分隔不含短横，避免误伤 20592-2009 内部短横
    m = re.search(r'([A-Za-z]{1,3}\d{0,2})[\s_\-]*[Tt][\s_]+(\d{1,5}(?:\.\d+)?-\d{4})', name)
    if m:
        std_code = f"{m.group(1).upper()}/T {m.group(2)}"
    else:
        # 2. 通用标准号：从文件名开头匹配 ASCII 字母数字序列
        #    匹配 ASME B18.21.1-1999, ASTM F436-1985, BS EN 14399-6-2005, ISO 9001-2015 等
        m = re.match(r'([A-Za-z0-9.\-/ ]+)', name)
        if m:
            candidate = m.group(1).strip()
            if re.search(r'[A-Za-z]', candidate) and re.search(r'\d', candidate):
                candidate = re.sub(r'\s+[A-Za-z]$', '', candidate)
                std_code = re.sub(r'\s+', ' ', candidate)
            else:
                # 回退：仅匹配数字-年份，默认前缀 GB/T
                m = re.search(r'(\d{1,5}(?:\.\d+)?(?:-\d{4})?)', name)
                std_code = f"GB/T {m.group(1)}" if m else name
        else:
            # 3. 回退：仅匹配数字-年份，默认前缀 GB/T
            m = re.search(r'(\d{1,5}(?:\.\d+)?(?:-\d{4})?)', name)
            std_code = f"GB/T {m.group(1)}" if m else name
    title = name  # 默认用文件名
    category = ""
    if "10002.1" in name:
        category = "PVC-U 管材"
        title = "给水用硬聚氯乙烯（PVC-U）管材"
    elif "10002.2" in name:
        category = "PVC-U 管件"
        title = "给水用硬聚氯乙烯（PVC-U）管件"
    elif "10002.3" in name:
        category = "PVC-U 阀门"
        title = "给水用硬聚氯乙烯（PVC-U）阀门"
    return {
        "file_path":     path,
        "standard_code": std_code,
        "title":         title,
        "category":      category,
    }


def collect_pdf_entries(files: list[str] | None) -> list[dict]:
    """
    收集 PDF 条目：
      - files 不为空：从参数解析（支持智能路径搜索）
      - files 为空：交互式收集
    """
    if files:
        # 从 --files 参数解析（逗号分隔）
        search_dirs = _get_search_dirs()
        paths = []
        for f in files:
            resolved = _resolve_file_path(f, search_dirs)
            if resolved:
                paths.append(resolved)
                logger.info(f"  ✓ 已定位文件：{resolved.name}")
                logger.info(f"    完整路径：{resolved}")
            else:
                logger.warning(f"  ✗ 文件未找到：{f}")
                logger.warning(f"    已在以下目录中搜索：{_format_search_dirs(search_dirs)}")
    else:
        paths = _collect_pdf_files_interactive()

    if not paths:
        logger.error("未提供任何有效文件，退出。")
        logger.error(f"搜索目录：{_format_search_dirs(_get_search_dirs())}")
        sys.exit(1)

    entries = []
    for p in paths:
        entry = _infer_entry_from_filename(p)
        entries.append(entry)
        logger.info(
            f"  已加入：{p.name}\n"
            f"    standard_code = {entry['standard_code']}\n"
            f"    title         = {entry['title']}\n"
            f"    category      = {entry['category'] or '（未指定）'}"
        )

    return entries


# ────────────────── Step 1：解析文档 ─────────────────────────────────────

def _parse_one_file(
    file_path: Path,
    standard_code: str,
    title: str,
    category: str,
    use_vlm: bool = False,
    doc_kind: str = "standard",
):
    """按扩展名路由到对应解析器，返回 StructuredStandard

    doc_kind: "standard"（国标条款切块）| "brand_manual"（品牌手册专属 VLM
    prompt + 产品/章节聚合切块）。品牌手册强制走 VLM（调用方保证 use_vlm=True）。
    """
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        if use_vlm:
            from knowledge_base.vlm_parser import parse_standard_pdf_vlm
            logger.info(f"  使用 VLM 模式解析 PDF（doc_kind={doc_kind}）")
            std = parse_standard_pdf_vlm(
                file_path,
                standard_code=standard_code,
                title=title,
                category=category,
                doc_kind=doc_kind,
                cancel_check=_build_control_action,
            )
        else:
            from knowledge_base.pdf_parser import parse_standard_pdf
            std = parse_standard_pdf(
                file_path,
                standard_code=standard_code,
                title=title,
                category=category,
            )
    elif suffix == ".docx":
        from knowledge_base.docx_parser import parse_standard_docx
        std = parse_standard_docx(
            file_path,
            standard_code=standard_code,
            title=title,
            category=category,
        )
    else:
        raise ValueError(f"不支持的文件格式：{suffix}（支持 .pdf / .docx）")

    # 统一设置原始文件名（用于 chunk 标签和溯源）
    std.source_file = file_path.name
    return std


def parse_all_pdfs(entries: list[dict], use_vlm: bool = False, doc_kind: str = "standard"):
    """解析所有文档（PDF/DOCX），构建 PageIndexKB"""
    from knowledge_base.models import PageIndexKB

    kb = PageIndexKB()
    total = len(entries)
    logger.info(f"共 {total} 份文档待解析")

    for idx, entry in enumerate(entries, 1):
        file_path = entry["file_path"]
        logger.info(f"[{idx}/{total}] 解析文档：{file_path.name}（{file_path.suffix}）")

        std = _parse_one_file(
            file_path,
            standard_code=entry["standard_code"],
            title=entry["title"],
            category=entry["category"],
            use_vlm=use_vlm,
            doc_kind=doc_kind,
        )
        kb.add_standard(std)
        logger.info(
            f"  ✓ [{idx}/{total}] {entry['standard_code']}: "
            f"{len(std.clauses)} 条款 / {len(std.tables)} 表格"
        )

    return kb


# ────────────────── Step 2：构建向量库 ─────────────────────────────────────

def build_vector_store(
    kb,
    rebuild: bool = False,
    vector_store: VectorStore | None = None,
    batch_size: int = 100,
    batch_delay: float = 0.0,
) -> None:
    """将条款/表格文本嵌入到向量存储（ChromaDB / PolarDB）
    内置批次间延时和错误容错：某批失败时跳过（降级为随机向量），继续处理后续批次
    """
    import time
    from api.llm_client import get_client

    store = vector_store or get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")

    # rebuild 时先删除旧集合/表（避免维度变更冲突）
    if rebuild:
        try:
            store.reset()
            logger.info("已清空主向量库（rebuild 模式）")
        except Exception:
            pass  # 集合/表不存在时忽略

    llm = get_client()
    ids, texts, metadatas = [], [], []

    # 1. 条款段落
    for (std_code, cid), clause in kb.clause_index.items():
        std = kb.documents.get(std_code)
        file_name = std.source_file if std else ""
        text = clause.to_text()
        ids.append(f"clause:{std_code}:{cid}")
        texts.append(text)
        metadatas.append({
            "type":          "clause",
            "standard_code": std_code,
            "clause_id":     cid,
            "page_num":      clause.page_num,
            "page_label":    clause.page_label,
            "title":         clause.title,
            "file_name":     file_name,
        })

    # 2. 表格段落
    for (std_code, tid), table in kb.table_index.items():
        std = kb.documents.get(std_code)
        file_name = std.source_file if std else ""
        text = table.to_text()
        ids.append(f"table:{std_code}:{tid}")
        texts.append(text)
        metadatas.append({
            "type":          "table",
            "standard_code": std_code,
            "table_id":      tid,
            "page_num":      table.page_num,
            "page_label":    table.page_label,
            "title":         table.title,
            "file_name":     file_name,
        })

    # 3. 图片段落（VLM 生成的图注 + 内容描述）
    for (std_code, fid), figure in getattr(kb, "figure_index", {}).items():
        std = kb.documents.get(std_code)
        file_name = std.source_file if std else ""
        text = figure.to_text()
        ids.append(f"figure:{std_code}:{fid}")
        texts.append(text)
        metadatas.append({
            "type":          "figure",
            "standard_code": std_code,
            "figure_id":     fid,
            "clause_id":     getattr(figure, "clause_id", ""),
            "page_num":      getattr(figure, "page_num", 0),
            "page_label":    getattr(figure, "page_label", ""),
            "title":         getattr(figure, "caption", ""),
            "file_name":     file_name,
        })

    # 4. 标准摘要段落
    for std_code, std in kb.documents.items():
        text = std.to_text()
        ids.append(f"doc:{std_code}")
        texts.append(text)
        metadatas.append({
            "type":          "document",
            "standard_code": std_code,
            "title":         std.title,
            "file_name":     std.source_file,
        })

    if not texts:
        logger.warning("无可嵌入段落，跳过向量库构建")
        return

    logger.info(
        f"嵌入 {len(texts)} 个段落（"
        f"条款 {sum(1 for m in metadatas if m['type']=='clause')} / "
        f"表格 {sum(1 for m in metadatas if m['type']=='table')} / "
        f"图片 {sum(1 for m in metadatas if m['type']=='figure')} / "
        f"文档 {sum(1 for m in metadatas if m['type']=='document')}）"
    )

    # 并发调用 Embedding API（速率受控），然后按批次顺序 upsert（checkpoint）
    import config as _cfg
    import time as _time
    from concurrent.futures import ThreadPoolExecutor
    from infra.rate_limiter import get_embed_limiter

    eff_batch_size = batch_size or _cfg.EMBED_BATCH_SIZE
    max_workers = min(_cfg.EMBED_MAX_WORKERS, max(1, (len(texts) + eff_batch_size - 1) // eff_batch_size))
    limiter = get_embed_limiter()

    batches = []
    for i in range(0, len(texts), eff_batch_size):
        batches.append((i, texts[i:i + eff_batch_size], ids[i:i + eff_batch_size], metadatas[i:i + eff_batch_size]))

    logger.info(
        f"[Embedding 启动] batches={len(batches)}, workers={max_workers}, "
        f"batch_size={eff_batch_size}, rpm_limit={_cfg.EMBED_RPM_LIMIT}"
    )
    embed_start = _time.monotonic()

    embeddings_by_idx: dict[int, list] = {}

    def _embed_batch(idx: int, batch_texts: list[str]) -> None:
        limiter.acquire()
        try:
            embeddings_by_idx[idx] = llm.embed(batch_texts)
        except Exception as e:
            logger.error(f"  批次 {idx // eff_batch_size} 嵌入失败: {e}，随机向量降级")
            import random
            random.seed(42 + idx)
            embeddings_by_idx[idx] = [[random.random() for _ in range(1024)] for _ in batch_texts]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_embed_batch, idx, bt) for idx, bt, _, _ in batches]
        for f in futures:
            f.result()

    embed_elapsed = _time.monotonic() - embed_start
    logger.info(
        f"[Embedding 完成] {len(texts)} 条向量, "
        f"{len(batches)} 批并发, 耗时 {embed_elapsed:.1f}s"
    )

    # 按批次顺序 upsert（checkpoint，防止中途崩溃丢失进度）
    all_embeddings = []
    for idx, batch_texts, batch_ids, batch_metas in batches:
        vecs = embeddings_by_idx.get(idx, [])
        all_embeddings.extend(vecs)
        try:
            store.upsert(
                ids=batch_ids,
                embeddings=vecs,
                documents=batch_texts,
                metadatas=batch_metas,
            )
        except Exception as e:
            logger.warning(f"  批次 {idx // eff_batch_size} upsert 失败: {e}")

        completed = min(idx + eff_batch_size, len(texts))
        logger.info(
            f"  已嵌入 {completed}/{len(texts)}"
            f"（批次 {idx // eff_batch_size + 1}/{len(batches)}，workers={max_workers}）"
        )

    # 统计当前向量库
    try:
        total_count = store.count()
    except Exception:
        total_count = len(all_embeddings)
    logger.info(f"主向量库已构建（{total_count} 条）")


def update_vector_store_incrementally(
    kb,
    changed_standards: list,
    removed_codes: list[str],
    vector_store: VectorStore | None = None,
    simple_store: VectorStore | None = None,
) -> None:
    """
    增量更新主向量库：
    - 删除 removed 标准的向量
    - upsert 新增/修改标准的向量
    """
    from api.llm_client import get_client

    store = vector_store or get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
    simple = (simple_store or _companion_store()) if _simple_enabled() else None
    if removed_codes and simple is None:
        simple = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)

    llm = get_client()

    # 1. 删除
    for code in removed_codes:
        delete_standard_vectors(store, code)

    # 2. upsert 变更标准
    total_changed = len(changed_standards)
    for idx, std in enumerate(changed_standards, 1):
        logger.info(f"  [{idx}/{total_changed}] 向量化：{std.standard_code}")
        upsert_standard_vectors(store, llm, std)

    logger.info(
        f"主向量库增量更新完成：删除 {len(removed_codes)} 份，"
        f"upsert {len(changed_standards)} 份，当前共 {store.count()} 条"
    )

    # 3. 简单 RAG 兜底库：对变更标准删除后重建其 chunks
    if simple is not None:
        if _simple_enabled():
            _update_simple_rag_incrementally(simple, llm, kb, changed_standards, removed_codes)
        else:
            for code in removed_codes:
                simple.delete(where={"standard_code": code})


def _update_simple_rag_incrementally(simple_store: VectorStore, llm, kb, changed_standards, removed_codes):
    """增量更新简单 RAG collection / 表（先删除变更标准相关 chunks，再重新插入）"""
    from knowledge_base.simple_rag import _chunk_by_double_newline

    affected_codes = {std.standard_code for std in changed_standards} | set(removed_codes)

    # 查询并删除受影响标准的所有 chunks
    for code in affected_codes:
        try:
            existing = simple_store.get(where={"standard_code": code}, include=[])
            ids = existing.get("ids", [])
            if ids:
                simple_store.delete(ids=ids)
                logger.info(f"简单 RAG：已删除 {code} 的 {len(ids)} 个 chunks")
        except Exception as e:
            logger.warning(f"简单 RAG 删除 {code} 失败：{e}")

    # 重新插入变更标准的 chunks（使用 _extract_fine_chunks 确保 page_num/page_label 元数据完整）
    from knowledge_base.simple_rag import _extract_fine_chunks
    # 构建变更标准的子 KB（仅含变更标准，确保 chunk 编号与全量构建一致）
    sub_kb = type(kb)(documents={std.standard_code: std for std in changed_standards},
                       attribute_routes=[], clause_index={}, table_index={})
    fine_chunks = _extract_fine_chunks(sub_kb)
    ids, texts, metas = [], [], []
    for idx, (std_code, chunk_text, meta) in enumerate(fine_chunks):
        ids.append(f"simple:{std_code}:{idx}")
        texts.append(chunk_text)
        metas.append(meta)

    if not texts:
        return

    # 并发批量嵌入（速率受控）
    import config as _cfg
    from concurrent.futures import ThreadPoolExecutor
    from infra.rate_limiter import get_embed_limiter

    batch_size = _cfg.EMBED_BATCH_SIZE
    max_workers = min(_cfg.EMBED_MAX_WORKERS, max(1, (len(texts) + batch_size - 1) // batch_size))
    limiter = get_embed_limiter()

    batches = [(i, texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
    embeddings_by_idx: dict[int, list] = {}

    def _embed_batch(idx: int, batch_texts: list[str]) -> None:
        limiter.acquire()
        try:
            embeddings_by_idx[idx] = llm.embed(batch_texts)
        except Exception as e:
            logger.error(f"  简单 RAG 增量批次 {idx} 嵌入失败: {e}，随机向量降级")
            import random
            random.seed(200 + idx)
            embeddings_by_idx[idx] = [[random.random() for _ in range(1024)] for _ in batch_texts]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_embed_batch, idx, bt) for idx, bt in batches]
        for f in futures:
            f.result()

    embeddings = []
    for idx in sorted(embeddings_by_idx.keys()):
        embeddings.extend(embeddings_by_idx[idx])

    simple_store.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    logger.info(f"简单 RAG 增量更新完成：插入 {len(texts)} 个 chunks（{len(batches)} 批并发，workers={max_workers}）")


# ────────────────── 流式处理辅助函数 ──

def _delete_collection_safe(client, name: str) -> None:
    """安全删除 ChromaDB collection（不存在时静默忽略）"""
    try:
        client.delete_collection(name)
        logger.info(f"  已删除集合 {name}")
    except Exception:
        pass


_BUILD_SIMPLE_RAG = None


def _simple_enabled():
    from app.build_config import resolve_build_simple_rag
    return _BUILD_SIMPLE_RAG if _BUILD_SIMPLE_RAG is not None else resolve_build_simple_rag()


def _companion_store():
    if not _simple_enabled():
        return None
    return get_vector_store(config.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)


def _freeze_build_options(explicit=None):
    global _BUILD_SIMPLE_RAG
    from app.build_config import resolve_build_simple_rag
    from app.kb_registry import get_active_id
    _BUILD_SIMPLE_RAG = resolve_build_simple_rag(explicit)
    os.environ.setdefault("HRRAG_KB_SCOPE", get_active_id())
    logger.info("伴随构建 SimpleRAG: %s", _BUILD_SIMPLE_RAG)


def _submit_wiki_completion(std, record):
    try:
        from retrieval.wiki_jobs import submit_completion
        submit_completion(os.environ["HRRAG_KB_SCOPE"], std.standard_code, record.summary["wiki"]["source_hash"])
    except Exception as exc:
        logger.warning("主构建成功，Wiki 待补偿 %s: %s", std.standard_code,
                       getattr(exc, "reason", type(exc).__name__))


def _clear_all_data() -> None:
    """全量重建前清除所有现有数据（向量库 + page_index + manifest）"""
    # 1. 清空向量存储（ChromaDB / PolarDB）
    main_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
    simple_store = _companion_store()
    try:
        main_store.reset()
        logger.info("  已清空主向量库")
    except Exception as e:
        logger.warning(f"  清空主向量库失败：{e}")
    try:
        if simple_store is not None:
            simple_store.reset()
            logger.info("  已清空 Simple RAG 向量库")
    except Exception as e:
        logger.warning(f"  清空 Simple RAG 向量库失败：{e}")

    # 2. 删除 page_index.json 和 page_images.json（当前 embedding 版本）
    kb_path = get_kb_json_path()
    if kb_path.exists():
        kb_path.unlink()
        logger.info(f"  已删除 {kb_path.name}")
    page_images_path = get_page_images_path()
    if page_images_path.exists():
        page_images_path.unlink()
        logger.info(f"  已删除 {page_images_path.name}")

    # 3. 清空 manifest
    manifest = BuildManifest()
    save_manifest(manifest, get_manifest_file())
    logger.info("  已清空 build_manifest.json")

    # 4. （页面图片已改为 base64 data URI 内嵌，无需清理本地目录）


def _delete_standard_fully(
    standard_code: str,
    kb,
    manifest: BuildManifest,
    failures,
    main_store: VectorStore,
    simple_store: VectorStore,
) -> bool:
    """从所有持久化存储中彻底删除指定标准（KB、向量库、manifest、失败清单）"""
    logger.info(f"开始删除标准：{standard_code}")
    deleted = False

    # 1. 从 PageIndex 删除（分片化 store 或旧整库 KB）
    if hasattr(kb, "has_doc"):
        if kb.has_doc(standard_code):
            kb.remove_document(standard_code)
            deleted = True
    elif standard_code in kb.documents:
        remove_standard(kb, standard_code)
        deleted = True

    # 2. 从主向量库删除
    try:
        delete_standard_vectors(main_store, standard_code)
        logger.info(f"  已删除主向量库中 {standard_code} 的向量")
    except Exception as e:
        logger.warning(f"  删除主向量库 {standard_code} 失败：{e}")

    # 3. 从 Simple RAG 向量库删除
    try:
        if simple_store is None:
            simple_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)
        existing = simple_store.get(where={"standard_code": standard_code}, include=[])
        ids = existing.get("ids", [])
        if ids:
            simple_store.delete(ids=ids)
            logger.info(f"  已删除 Simple RAG 中 {standard_code} 的 {len(ids)} 个 chunks")
    except Exception as e:
        logger.warning(f"  删除 Simple RAG {standard_code} 失败：{e}")

    # 4. 从 manifest 删除
    if standard_code in manifest.records:
        del manifest.records[standard_code]
        logger.info(f"  已从 manifest 删除 {standard_code}")
        deleted = True

    # 5. 从失败清单删除
    if standard_code in failures.failures:
        del failures.failures[standard_code]
        logger.info(f"  已从失败清单删除 {standard_code}")

    # 6. 页面图片已改为 base64 data URI 内嵌，无需清理本地文件

    if not deleted:
        logger.warning(f"标准 {standard_code} 不存在于知识库或 manifest 中")
        return False
    return True


def _resolve_standard_code_for_delete(raw: str, kb) -> str | None:
    """将用户输入的部分标准号归一化为 KB 中的完整标准号，支持精确/前缀/数字编号匹配"""
    if not raw:
        return None

    _codes = kb.doc_codes() if hasattr(kb, "doc_codes") else list(kb.documents.keys())

    # 1. 精确匹配
    if raw in _codes:
        return raw

    # 2. 前缀匹配（忽略空格、GBT/GB-T 等变体）
    raw_norm = (
        raw.upper()
        .replace(" ", "")
        .replace("GBT", "GB/T")
        .replace("GB-T", "GB/T")
    )
    for code in _codes:
        code_norm = code.upper().replace(" ", "")
        if code_norm == raw_norm or code_norm.startswith(raw_norm + "-"):
            return code

    # 3. 数字编号兜底匹配
    import re
    m = re.search(r'(\d{4,5}(?:\.\d+)?)', raw)
    if m:
        num = m.group(1)
        for code in _codes:
            if num in code:
                return code

    return None


def _upsert_simple_rag_for_standard(simple_store: VectorStore, llm, std) -> None:
    """将单个标准的细粒度 chunks 写入 Simple RAG collection / 表"""
    if simple_store is None:
        return
    from knowledge_base.simple_rag import _extract_fine_chunks
    from knowledge_base.models import PageIndexKB

    # 先删除该标准的旧 chunks
    try:
        existing = simple_store.get(where={"standard_code": std.standard_code}, include=[])
        old_ids = existing.get("ids", [])
        if old_ids:
            simple_store.delete(ids=old_ids)
    except Exception:
        pass

    # 用临时 KB 提取细粒度 chunks
    temp_kb = PageIndexKB()
    temp_kb.add_standard(std)
    chunks = _extract_fine_chunks(temp_kb)

    if not chunks:
        return

    ids, texts, metas = [], [], []
    for idx, (std_code, text, meta) in enumerate(chunks):
        ids.append(f"simple:{std_code}:{idx}")
        texts.append(text)
        metas.append(meta)

    # 并发批量嵌入（速率受控）
    import config as _cfg
    from concurrent.futures import ThreadPoolExecutor
    from infra.rate_limiter import get_embed_limiter

    batch_size = _cfg.EMBED_BATCH_SIZE
    max_workers = min(_cfg.EMBED_MAX_WORKERS, max(1, (len(texts) + batch_size - 1) // batch_size))
    limiter = get_embed_limiter()

    batches = [(i, texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
    embeddings_by_idx: dict[int, list] = {}

    def _embed_batch(idx: int, batch_texts: list[str]) -> None:
        limiter.acquire()
        try:
            embeddings_by_idx[idx] = llm.embed(batch_texts)
        except Exception as e:
            logger.error(f"  Simple RAG 批次 {idx} 嵌入失败: {e}，随机向量降级")
            import random
            random.seed(100 + idx)
            embeddings_by_idx[idx] = [[random.random() for _ in range(1024)] for _ in batch_texts]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_embed_batch, idx, bt) for idx, bt in batches]
        for f in futures:
            f.result()

    embeddings = []
    for idx in sorted(embeddings_by_idx.keys()):
        embeddings.extend(embeddings_by_idx[idx])

    simple_store.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    logger.info(f"  ✓ Simple RAG: {std.standard_code} 写入 {len(texts)} 个 chunks（{len(batches)} 批并发，workers={max_workers}）")


def _build_control_action() -> str:
    """读取全量重构控制指令（run / pause / terminate）。

    控制文件路径由调用方（API 服务）通过环境变量 FULL_REBUILD_CONTROL 注入；
    未注入（如手动命令行构建）或读取失败时恒返回 "run"，保持向后兼容。
    """
    path = os.environ.get("FULL_REBUILD_CONTROL")
    if not path:
        return "run"
    try:
        with open(path, "r", encoding="utf-8") as f:
            val = f.read().strip().lower()
        return val if val in ("run", "pause", "terminate") else "run"
    except Exception:
        return "run"


def _wait_if_paused(idx: int, total: int) -> bool:
    """文档边界控制检查点。

    - pause：阻塞等待，直到恢复（run）或收到终止（terminate）。
    - terminate：返回 True，调用方应立即退出构建循环。
    - run：立即返回 False。

    在每份文档处理「之前」调用，与批量重新解析一致（暂停于文档边界生效）。
    """
    action = _build_control_action()
    if action == "terminate":
        return True
    if action == "pause":
        logger.info(f"⏸️  [{idx}/{total}] 全量重构已暂停，等待恢复…")
        while True:
            time.sleep(0.5)
            cur = _build_control_action()
            if cur == "terminate":
                logger.warning(f"⏹️  [{idx}/{total}] 暂停期间收到终止信号")
                return True
            if cur != "pause":
                logger.info(f"▶️  [{idx}/{total}] 全量重构已恢复")
                return False
    return False


def _parse_and_checkpoint(
    entry: dict,
    kb_or_store,
    use_vlm: bool,
    idx: int,
    total: int,
    failures,
    doc_kind: str = "standard",
):
    """
    主线程阶段：解析 PDF/DOCX → 落盘（分片化 store 或旧整库 KB）→ checkpoint
    返回 (std, success)。std 为 None 表示解析失败。
    解析完成后立即返回，不等待向量库写入，调用方可立即开始解析下一个文件。
    """
    std_code = entry["standard_code"]
    file_path = entry["file_path"]
    _is_store = hasattr(kb_or_store, "put_document")
    from knowledge_base.vlm_parser import BuildTerminatedError

    try:
        # 页面图片已改为 base64 data URI 内嵌，无需清理本地文件

        # 1. 解析
        import time as _time
        parse_start = _time.monotonic()
        logger.info(f"[{idx}/{total}] 解析开始：{file_path.name}（{file_path.suffix}）")
        std = _parse_one_file(
            file_path,
            standard_code=std_code,
            title=entry["title"],
            category=entry["category"],
            use_vlm=use_vlm,
            doc_kind=doc_kind,
        )
        parse_elapsed = _time.monotonic() - parse_start
        logger.info(
            f"  ✓ {std_code}: {len(std.clauses)} 条款 / {len(std.tables)} 表格, "
            f"解析耗时 {parse_elapsed:.1f}s"
        )

        # 2/3. 落盘 checkpoint
        #     分片化：只写本文档分片 + KV 镜像（不写 index.json，避免多进程竞争；
        #            构建结束由主进程统一 rewrite_index）。旧整库：add + 定向 KV 回写。
        if _is_store:
            kb_or_store.put_document(std_code, std, update_index=False)
            logger.info(f"  ✓ 分片已落盘（{std_code}）")
        else:
            kb_or_store.add_standard(std)
            from knowledge_base.page_index import save_kb
            save_kb(kb_or_store, get_kb_json_path(), sync_codes={std_code})
            logger.info(f"  ✓ page_index.json 已保存")

        # 4. 主动垃圾回收：释放本文件解析产生的临时对象（fitz 解析树、VLM 响应、
        #    base64 页图片等），避免多文件连续处理时内存渐进累积（OOM 根因之一）
        import gc
        collected = gc.collect()
        logger.info(f"  ✓ 垃圾回收完成（回收 {collected} 个对象）")

        # 解析成功：移除失败记录并立即保存
        record_build_success(failures, std_code)
        save_build_failures(failures, get_failures_file())
        return std, True

    except BuildTerminatedError as te:
        # 用户终止：不记 failed（非构建错误），向上抛出使子进程以非0码退出，
        # _do_rebuild 据 _rebuild_cancelled 判定为 cancelled（OSS 导入计 skipped）
        logger.warning(f"  ⏹️  [{idx}/{total}] {std_code} 构建被用户终止：{te}")
        raise
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        logger.error(f"  ✗ [{idx}/{total}] {std_code} 解析失败：{error_msg}", exc_info=True)
        record_build_failure(failures, std_code, error_msg, str(file_path))
        save_build_failures(failures, get_failures_file())
        if _is_store:
            if kb_or_store.has_doc(std_code):
                kb_or_store.remove_document(std_code, update_index=False)
        elif std_code in kb_or_store.documents:
            from kb_framework.incremental import remove_standard
            remove_standard(kb_or_store, std_code)
            try:
                from knowledge_base.page_index import save_kb
                # 失败移除后同样定向回写：本地文件已剔除该文档，KV 无需全量重写
                save_kb(kb_or_store, get_kb_json_path(), sync_codes={std_code})
            except Exception:
                pass
        import gc
        gc.collect()
        return None, False


def _register_built_file_to_registry(entry: dict, std) -> None:
    """模式 A（--files 指定文件构建）成功后回写主 registry，防止 page_index 与
    registry 漂移（前端文档列表看不到新构建的标准 -> “构建 N 个只显示 M 个”）。

    以应用库 KV 优先加载现有 registry（多端同步），standard_code 缺失时追加一条
    与主库上传注册（knowledge_base._register_pdf）字段对齐的条目，本地文件 + KV 双写；
    已存在则原样保留（不覆盖其状态/别名/OSS 字段）。失败仅告警，不阻断构建。
    """
    import json as _json
    import hashlib as _hashlib
    from datetime import datetime, timedelta, timezone

    std_code = entry.get("standard_code")
    if not std_code:
        return
    try:
        from app.kb_meta_kv import kv_load, kv_save, get_kv_key_registry
    except Exception:
        kv_load = kv_save = None
        def get_kv_key_registry() -> str:
            return f"standards_registry{config.get_embed_version_suffix()}"

    # KV 优先加载，降级本地文件（与主库 _load_meta_json 同口径）
    reg_data = None
    if kv_load is not None:
        try:
            reg_data = kv_load(get_kv_key_registry())
        except Exception:
            reg_data = None
    if not reg_data or not reg_data.get("entries"):
        if get_registry_file().exists():
            try:
                reg_data = _json.loads(get_registry_file().read_text(encoding="utf-8"))
            except Exception:
                reg_data = None
    if not reg_data:
        reg_data = {"version": "1.0", "entries": []}

    entries = reg_data.setdefault("entries", [])
    if any(e.get("standard_code") == std_code for e in entries):
        return  # 已注册，保留原条目（模式 B/C 由 sync_registry 维护）

    fp = entry.get("file_path")
    fp = Path(fp) if fp else None
    if fp is not None:
        try:
            rel = str(fp.relative_to(STANDARDS_DIR)).replace("\\", "/")
        except Exception:
            rel = str(fp).replace("\\", "/")
    else:
        rel = ""

    file_hash, file_size = "", 0
    if fp is not None and fp.exists():
        try:
            h = _hashlib.md5()
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            file_hash = h.hexdigest()
            file_size = fp.stat().st_size
        except Exception:
            pass

    now_bj = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    now_utc = datetime.now(timezone.utc).isoformat()
    # 文件类型标签：按构建目标库类别打标（与 _register_pdf 同口径，迁移时随文档保留）；
    # 自定义类别库继承库类别 id（解析分流仅识别 brand_manual，其余走标准条款切块）
    try:
        if _resolve_build_doc_kind() == "brand_manual":
            _doc_cat = "brand_manual"
        else:
            import os
            from app import kb_registry as _kbr
            _scope = (os.environ.get("HRRAG_KB_SCOPE") or "").strip()
            _doc_cat = _kbr.get_category(_scope or None) or "standard_files"
    except Exception:
        _doc_cat = "standard_files"
    entries.append({
        "file_path": rel,
        "standard_code": std_code,
        "oss_url": "",
        "oss_key": "",
        "title": entry.get("title") or (fp.stem if fp else std_code),
        "uploaded_at": now_bj,
        "level1": "上传文档",
        "level2": "",
        "level3": "",
        "level4": "",
        "category": entry.get("category") or "上传文档",
        "doc_category": _doc_cat,
        "file_hash": file_hash,
        "file_size": file_size,
        "status": "built",
        "last_built": now_utc,
        "error_msg": "",
        "aliases": [],
    })

    # 双写：本地文件 + 应用库 KV（失败仅告警，构建产物 page_index 已落盘）
    try:
        get_registry_file().parent.mkdir(parents=True, exist_ok=True)
        get_registry_file().write_text(
            _json.dumps(reg_data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning(f"[mode-A registry] 本地写入失败: {e}")
    if kv_save is not None:
        try:
            kv_save(get_kv_key_registry(), reg_data)
        except Exception as e:
            logger.warning(f"[mode-A registry] KV 写入失败（仅本地文件生效）: {e}")
    logger.info(f"  ✓ 已回写 registry：{std_code}（file={rel or '(未知)'}）")


def _sync_standard_to_stores(
    std,
    main_store: VectorStore,
    simple_store: VectorStore,
    llm,
    manifest,
    registry,
    idx: int,
    total: int,
    failures,
) -> bool:
    """
    后台线程阶段：写入主向量库 → 写入 Simple RAG → 更新 build_manifest.json
    与主线程的文件解析并行执行，互不阻塞。
    """
    std_code = std.standard_code
    if _build_control_action() == "terminate":
        return False
    try:
        # 4 & 5. 主向量库 + Simple RAG 并行写入
        from concurrent.futures import ThreadPoolExecutor

        def _write_main():
            upsert_standard_vectors(main_store, llm, std)
            return True

        def _write_simple():
            if simple_store is not None:
                _upsert_simple_rag_for_standard(simple_store, llm, std)
            return True

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_main = executor.submit(_write_main)
            f_simple = executor.submit(_write_simple)
            f_main.result()
            f_simple.result()

        logger.info(f"  ✓ [{idx}/{total}] {std_code} 主向量库已写入；SimpleRAG={simple_store is not None}")

        # 6. 更新 build_manifest.json（checkpoint）
        if _build_control_action() == "terminate":
            return False
        record = build_record_for(std)
        from retrieval.wiki_jobs import completion_intent
        record.summary["wiki"] = completion_intent(std)
        reg_entry = registry.by_standard_code(std_code)
        if reg_entry:
            record.file_hash = reg_entry.file_hash
        manifest.records[std_code] = record
        save_manifest(manifest, get_manifest_file())
        logger.info(f"  ✓ [{idx}/{total}] {std_code} manifest 已更新")

        # 同步成功：从失败清单移除并保存
        record_build_success(failures, std_code)
        save_build_failures(failures, get_failures_file())
        logger.info(f"  ── [{idx}/{total}] {std_code} 同步完成 ──")
        _submit_wiki_completion(std, record)
        return True

    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        logger.error(f"  ✗ [{idx}/{total}] {std_code} 同步失败：{error_msg}", exc_info=True)
        record_build_failure(failures, std_code, error_msg, std.source_file or "")
        save_build_failures(failures, get_failures_file())
        return False


# ────────────────── 主流程 ───────────────────────────────────────────────

def _resolve_build_doc_kind() -> str:
    """解析本次构建目标库的类别 → doc_kind。

    经 HRRAG_KB_SCOPE（构建子进程被定向到的目标库）或活跃库 →
    kb_registry.get_category；返回 "brand_manual" 或 "standard"。
    异常时降级为 "standard"（不影响既有国标构建链路）。
    """
    try:
        import os
        from app import kb_registry as _kbr
        kb_id = (os.environ.get("HRRAG_KB_SCOPE") or "").strip()
        category = _kbr.get_category(kb_id or None)
        return "brand_manual" if category == "brand_manual" else "standard"
    except Exception as e:
        logger.warning(f"[build] 解析目标库类别失败，按标准文件处理: {e}")
        return "standard"


def main(
    full_rebuild:  bool = False,
    incremental:   bool = True,
    files:         list[str] | None = None,
    embed_model:   str | None = None,
    rerank_model:  str | None = None,
    use_vlm:       bool | None = None,
    prune:         bool = False,
    retry_failed:  bool = False,
    delete:        list[str] | None = None,
    build_simple_rag: bool | None = None,
) -> None:
    _freeze_build_options(build_simple_rag)
    # ── Profile 一致性校验 ────────────────────────────────────────
    import config as _cfg
    active_profile = _cfg.get_active_profile()
    logger.info(f"当前 API Profile：{active_profile}")
    logger.info(f"  API Base：{_cfg.API_BASE}")
    logger.info(f"  Embedding：{_cfg.EMBED_MODEL}")
    logger.info(f"  Rerank：{_cfg.RERANK_MODEL}")
    logger.info(f"  VLM：{_cfg.VLM_MODEL}")
    logger.info(f"  LLM：{_cfg.LLM_MODEL}")

    # 校验 CLI 指定模型是否与 Profile 一致
    warnings = _validate_model_profile_consistency(embed_model, rerank_model)
    for w in warnings:
        logger.warning(w)
    if warnings:
        logger.warning("模型与 Profile 不匹配可能导致调用失败，建议先切换 Profile 再执行")

    # 覆盖模型配置（若有 CLI 参数）
    if embed_model:
        _cfg.EMBED_MODEL = embed_model
        logger.info(f"使用自定义 Embedding 模型：{embed_model}")
    if rerank_model:
        _cfg.RERANK_MODEL = rerank_model
        logger.info(f"使用自定义 Rerank 模型：{rerank_model}")

    # VLM 默认行为：CLI --vlm / --no-vlm 覆盖，否则读取 config.BUILD_USE_VLM
    if use_vlm is None:
        use_vlm = BUILD_USE_VLM
    if use_vlm:
        logger.info(f"PDF 解析模式：VLM（{_cfg.VLM_MODEL}，扫描版 PDF 首选）")
    else:
        logger.info(f"PDF 解析模式：pdfplumber 文本解析（仅适用于可搜索的文本版 PDF）")

    # 目标库类别 → doc_kind：品牌手册库强制 VLM + 专属切块规则，
    # 覆盖 CLI/config 的 use_vlm 设定（品牌手册多为纯图片扫描版，pdfplumber 不可用）。
    doc_kind = _resolve_build_doc_kind()
    if doc_kind == "brand_manual":
        if not use_vlm:
            logger.info("目标库为【品牌手册】类别，强制启用 VLM 解析模式")
            use_vlm = True
        logger.info("解析切块规则：品牌手册专属（逐字全量提取 + 产品/章节聚合 + 索引查找块）")
    else:
        logger.info("解析切块规则：国标条款切块（标准文件）")

    # 重置 API 客户端，使新模型配置生效
    from api.llm_client import reset_client
    reset_client()

    logger.info(f"Embedding 模型：{_cfg.EMBED_MODEL}")
    logger.info(f"Rerank   模型：{_cfg.RERANK_MODEL}")

    KB_DIR.mkdir(parents=True, exist_ok=True)

    # 加载失败清单（用于重试模式与记录本次结果）
    failures = load_build_failures(get_failures_file())
    if failures.failures:
        logger.info(f"当前失败清单：{len(failures.failures)} 份标准待重试")

    # ── 删除模式：优先处理 --delete，然后退出 ──
    if delete:
        from knowledge_base.page_index import load_kb, save_kb, _store_enabled
        from knowledge_base.page_index_store import open_store
        from knowledge_base.models import PageIndexKB

        if not get_kb_json_path().exists() and not _store_enabled():
            logger.error("知识库文件不存在，无法执行删除")
            sys.exit(1)

        if _store_enabled():
            kb_or_store: Any = open_store(get_kb_json_path())
        else:
            kb_or_store = load_kb(get_kb_json_path())
        manifest = load_manifest(get_manifest_file())
        main_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
        simple_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)

        logger.info("=" * 60)
        logger.info(f"删除模式：将删除 {len(delete)} 个指定标准")
        logger.info("=" * 60)

        success_codes: list[str] = []
        not_found: list[str] = []
        for raw in delete:
            resolved = _resolve_standard_code_for_delete(raw, kb_or_store)
            if not resolved:
                not_found.append(raw)
                logger.warning(f"无法识别标准：{raw}")
                continue
            logger.info(f"  {raw} → {resolved}")
            if _delete_standard_fully(resolved, kb_or_store, manifest, failures, main_store, simple_store):
                success_codes.append(resolved)

        # 保存所有变更（分片化：删除已由 _delete_standard_fully 落盘，统一重建索引）
        if hasattr(kb_or_store, "rewrite_index"):
            kb_or_store.rewrite_index()
        else:
            save_kb(kb_or_store, get_kb_json_path())
        save_manifest(manifest, get_manifest_file())
        save_build_failures(failures, get_failures_file())

        logger.info("=" * 60)
        logger.info(f"删除完成：成功 {len(success_codes)} 份，未找到 {len(not_found)} 份")
        if success_codes:
            logger.info(f"  已删除：{', '.join(success_codes)}")
        if not_found:
            logger.info(f"  未找到：{', '.join(not_found)}")
        logger.info("=" * 60)
        return

    # ── 模式 A：指定文件列表（流式增量合并到已有 KB）──
    if files:
        entries = collect_pdf_entries(files)

        # 主进程下发的权威标准号（见 _do_rebuild 的 HRRAG_FORCE_STD_CODE）：OSS 暂存
        # 文件名带时间戳前缀 + 下划线/短横分隔，_infer_entry_from_filename 可能误推断
        # （如把 1790074093848_JB_T_9010-2025 推成 GB/T 17900），单文件构建时以下发值
        # 为准，避免构建到错误标准号导致目标文档永远进不了知识库。
        _force_code = os.environ.get("HRRAG_FORCE_STD_CODE", "").strip()
        if _force_code and len(entries) == 1:
            _inferred = entries[0].get("standard_code", "")
            if _inferred != _force_code:
                logger.warning(
                    f"  ⚠️ 文件名推断标准号不可靠：{_inferred!r} → 采用主进程下发 {_force_code!r}")
            entries[0]["standard_code"] = _force_code
            _force_title = os.environ.get("HRRAG_FORCE_STD_TITLE", "").strip()
            if _force_title:
                entries[0]["title"] = _force_title

        # 重试模式：只处理失败清单中的标准
        if retry_failed:
            failed_codes = set(failures.failures.keys())
            entries = [e for e in entries if e["standard_code"] in failed_codes]
            if not entries:
                logger.info("失败清单中没有可重试的标准")
                return
            logger.info(f"重试模式：将处理 {len(entries)} 份失败标准")

        logger.info("=" * 60)
        logger.info("流式构建：逐标准处理（增量合并到已有知识库）")
        logger.info("=" * 60)

        from api.llm_client import get_client
        from knowledge_base.page_index_store import open_store, store_exists
        from knowledge_base.page_index import load_kb, _store_enabled
        from knowledge_base.models import PageIndexKB

        llm = get_client()
        main_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
        simple_store = _companion_store()

        # 分片化：打开轻量 store（不整库加载，构建进程内存 O(单标准)）；
        # 旧格式回退整库 KB
        if _store_enabled():
            kb_or_store = open_store(get_kb_json_path())
        else:
            kb_or_store = load_kb(get_kb_json_path()) if get_kb_json_path().exists() else PageIndexKB()
        manifest = load_manifest(get_manifest_file())

        # 构建临时 registry 用于查询 file_hash
        temp_registry = scan_source_dir(STANDARDS_DIR)

        from concurrent.futures import ThreadPoolExecutor
        import time as _time

        total = len(entries)
        sync_executor = ThreadPoolExecutor(max_workers=_cfg.SYNC_MAX_WORKERS)
        sync_futures = []
        build_start = _time.monotonic()
        logger.info(
            f"[指定文件构建启动] files={total}, sync_workers={_cfg.SYNC_MAX_WORKERS}, "
            f"vlm_workers={_cfg.VLM_MAX_WORKERS}, embed_workers={_cfg.EMBED_MAX_WORKERS}"
        )

        for idx, entry in enumerate(entries, 1):
            std, ok = _parse_and_checkpoint(entry, kb_or_store, use_vlm, idx, total, failures, doc_kind)
            if ok and std:
                # 模式 A 不经 sync_registry，需显式回写主 registry，避免前端列表缺失
                _register_built_file_to_registry(entry, std)
                future = sync_executor.submit(
                    _sync_standard_to_stores, std, main_store, simple_store, llm, manifest, temp_registry, idx, total, failures
                )
                sync_futures.append(future)

        logger.info(f"等待后台同步任务完成（并发 workers={_cfg.SYNC_MAX_WORKERS}）...")
        sync_executor.shutdown(wait=True)
        success_count = sum(1 for f in sync_futures if f.result())

        # 分片化：构建结束由主进程统一重建索引（原子写，避免子进程并发竞争）
        if hasattr(kb_or_store, "rewrite_index"):
            kb_or_store.rewrite_index()
            logger.info(f"  ✓ 分片索引已重建（{len(kb_or_store.doc_codes())} 份标准）")

        build_elapsed = _time.monotonic() - build_start
        _save_routes_template()
        logger.info("=" * 60)
        logger.info(
            f"✅ 指定文件构建完成：成功 {success_count}/{total} 份，"
            f"总耗时 {build_elapsed:.1f}s"
        )
        logger.info("=" * 60)
        return

    # ── 模式 B / C：基于注册表的全量或增量构建 ──
    logger.info("=" * 60)
    logger.info("Step 0 / 4：同步标准注册表")
    logger.info(f"标准源文件目录：{STANDARDS_DIR}")
    logger.info("=" * 60)
    registry = sync_registry(STANDARDS_DIR, get_registry_file())
    if not registry.entries:
        logger.error(f"未在 {STANDARDS_DIR} 找到任何标准文件，退出。")
        sys.exit(1)

    # 首次构建且无 --full-rebuild 时，按全量处理
    is_first_build = not get_kb_json_path().exists()
    if is_first_build:
        full_rebuild = True
        incremental = False
        logger.info("首次构建，自动切换为全量模式")
    elif full_rebuild:
        incremental = False

    if full_rebuild:
        # 清除现有数据
        logger.info("=" * 60)
        logger.info("Step 1 / 2：清除现有知识库数据")
        logger.info("=" * 60)
        _clear_all_data()

        # 流式处理每份标准
        logger.info("=" * 60)
        logger.info("Step 2 / 2：流式构建（逐标准处理）")
        logger.info("=" * 60)

        from api.llm_client import get_client
        from knowledge_base.models import PageIndexKB

        llm = get_client()
        main_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
        simple_store = _companion_store()
        kb = PageIndexKB()
        manifest = BuildManifest()

        entries = [
            {
                "file_path":     e.absolute_path,
                "standard_code": e.standard_code,
                "title":         e.title,
                "category":      e.category,
            }
            for e in registry.entries
        ]

        # 重试模式：只处理失败清单中的标准
        if retry_failed:
            failed_codes = set(failures.failures.keys())
            entries = [e for e in entries if e["standard_code"] in failed_codes]
            if not entries:
                logger.info("失败清单中没有可重试的标准")
                return
            logger.info(f"重试模式：将处理 {len(entries)} 份失败标准")

        from concurrent.futures import ThreadPoolExecutor
        import time as _time

        total = len(entries)
        sync_executor = ThreadPoolExecutor(max_workers=_cfg.SYNC_MAX_WORKERS)
        sync_futures = []
        build_start = _time.monotonic()
        logger.info(
            f"[全量构建启动] files={total}, sync_workers={_cfg.SYNC_MAX_WORKERS}, "
            f"vlm_workers={_cfg.VLM_MAX_WORKERS}, embed_workers={_cfg.EMBED_MAX_WORKERS}"
        )

        _full_rebuild_terminated = False
        for idx, entry in enumerate(entries, 1):
            # 文档边界控制检查点：暂停（阻塞等待）/ 终止（提前退出）
            if _wait_if_paused(idx, total):
                logger.warning(f"⏹️  全量重构被用户终止于 [{idx}/{total}]，停止处理后续标准")
                _full_rebuild_terminated = True
                break
            std, ok = _parse_and_checkpoint(entry, kb, use_vlm, idx, total, failures, doc_kind)
            if ok and std:
                future = sync_executor.submit(
                    _sync_standard_to_stores, std, main_store, simple_store, llm, manifest, registry, idx, total, failures
                )
                sync_futures.append(future)

        if _full_rebuild_terminated:
            # 终止：取消尚未开始的同步任务，等待已在执行的任务收尾后退出
            logger.info("等待已提交的同步任务收尾…")
            sync_executor.shutdown(wait=True, cancel_futures=True)
            logger.info("=" * 60)
            logger.info("⏹️ 全量重构已终止（部分标准可能未完成，可重新执行全量重构）")
            logger.info("=" * 60)
            return

        logger.info(f"等待后台同步任务完成（并发 workers={_cfg.SYNC_MAX_WORKERS}）...")
        sync_executor.shutdown(wait=True)
        success_count = sum(1 for f in sync_futures if f.result())

        build_elapsed = _time.monotonic() - build_start
        _save_routes_template()
        logger.info("=" * 60)
        logger.info(
            f"✅ 全量构建完成：成功 {success_count}/{total} 份标准，"
            f"总耗时 {build_elapsed:.1f}s"
        )
        logger.info("=" * 60)
        return

    # ── 模式 C：增量构建（默认，流式处理）──
    logger.info("=" * 60)
    logger.info("Step 1 / 3：加载已有 PageIndex 并检测变更")
    logger.info("=" * 60)
    from knowledge_base.page_index import load_kb, save_kb, _store_enabled
    from knowledge_base.page_index_store import open_store
    from knowledge_base.models import PageIndexKB

    if _store_enabled():
        kb = open_store(get_kb_json_path())
    else:
        kb = load_kb(get_kb_json_path()) if get_kb_json_path().exists() else PageIndexKB()
    manifest = load_manifest(get_manifest_file())
    changes = detect_changes(registry, manifest)

    # ── 安全防护：不自动删除已建标准 ──
    # 增量模式下，"removed" 表示在注册表中找不到但在 manifest 中存在的标准。
    # 这可能是因为目录配置变更或扫描范围不同，而非用户真正想删除。
    # 只有显式指定 --prune 时才执行删除。
    removed_codes: list[str] = []
    if changes.removed:
        if prune:
            logger.warning(
                f"⚠️  以下 {len(changes.removed)} 份标准将被删除（--prune 模式）：\n"
                f"    {', '.join(changes.removed)}"
            )
            removed_codes = changes.removed
        else:
            logger.warning(
                f"⚠️  检测到 {len(changes.removed)} 份标准不在当前扫描目录中，"
                f"已跳过（不删除）：\n"
                f"    {', '.join(changes.removed)}\n"
                f"    如需删除，请使用 --prune 参数显式指定。"
            )
            # 清空 removed 列表，防止后续自动删除
            changes.removed = []

    if not changes.added and not changes.modified and not removed_codes:
        logger.info("所有标准均未变更，无需增量构建。")
        logger.info("=" * 60)
        logger.info("✅ 知识库已是最新！")
        logger.info("=" * 60)
        return

    # 处理删除（如果 prune 模式）
    if removed_codes:
        from kb_framework.incremental import remove_standard

        main_col = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
        simple_col = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name=SIMPLE_RAG_COLLECTION)
        for code in removed_codes:
            if hasattr(kb, "remove_document"):
                kb.remove_document(code)  # 分片化：删分片 + KV + 索引
            else:
                remove_standard(kb, code)
            delete_standard_vectors(main_col, code)
            try:
                existing = simple_col.get(where={"standard_code": code}, include=[])
                ids = existing.get("ids", [])
                if ids:
                    simple_col.delete(ids=ids)
            except Exception:
                pass
            manifest.records.pop(code, None)
        if hasattr(kb, "rewrite_index"):
            kb.rewrite_index()
        else:
            save_kb(kb, get_kb_json_path())
        save_manifest(manifest, get_manifest_file())
        logger.info(f"已删除 {len(removed_codes)} 份标准")

    # 流式处理新增/修改的标准
    logger.info("=" * 60)
    logger.info("Step 2 / 3：流式解析变更标准")
    logger.info("=" * 60)

    from api.llm_client import get_client

    llm = get_client()
    main_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
    simple_store = _companion_store()

    entries = [
        {
            "file_path":     e.absolute_path,
            "standard_code": e.standard_code,
            "title":         e.title,
            "category":      e.category,
        }
        for e in changes.changed_entries
    ]

    # 重试模式：只处理失败清单中的标准
    if retry_failed:
        failed_codes = set(failures.failures.keys())
        entries = [e for e in entries if e["standard_code"] in failed_codes]
        if not entries:
            logger.info("失败清单中没有可重试的标准")
            return
        logger.info(f"重试模式：将处理 {len(entries)} 份失败标准")

    from concurrent.futures import ThreadPoolExecutor
    import time as _time

    total = len(entries)
    sync_executor = ThreadPoolExecutor(max_workers=_cfg.SYNC_MAX_WORKERS)
    sync_futures = []
    build_start = _time.monotonic()
    logger.info(
        f"[增量构建启动] files={total}, sync_workers={_cfg.SYNC_MAX_WORKERS}, "
        f"vlm_workers={_cfg.VLM_MAX_WORKERS}, embed_workers={_cfg.EMBED_MAX_WORKERS}"
    )

    for idx, entry in enumerate(entries, 1):
        std, ok = _parse_and_checkpoint(entry, kb, use_vlm, idx, total, failures, doc_kind)
        if ok and std:
            future = sync_executor.submit(
                _sync_standard_to_stores, std, main_store, simple_store, llm, manifest, registry, idx, total, failures
            )
            sync_futures.append(future)

    logger.info("等待后台同步任务完成...")
    sync_executor.shutdown(wait=True)
    success_count = sum(1 for f in sync_futures if f.result())

    # 分片化：增量结束统一重建索引（checkpoint 期子进程只写分片不写 index）
    if hasattr(kb, "rewrite_index"):
        kb.rewrite_index()
        logger.info(f"  ✓ 分片索引已重建（{len(kb.doc_codes())} 份标准）")

    total_elapsed = _time.monotonic() - build_start
    _save_routes_template()
    logger.info("=" * 60)
    logger.info(f"Step 3 / 3：增量构建完成")
    logger.info("=" * 60)
    logger.info(
        f"✅ 增量构建完成：成功 {success_count}/{total} 份，"
        f"删除 {len(removed_codes)} 份，总耗时 {total_elapsed:.1f}s"
    )
    logger.info("=" * 60)


def _save_routes_template() -> None:
    """同步属性路由规则：保留已有人工规则，为新增表格生成骨架规则。

    attribute_routes.json 是全版本共享的人工维护资产（不随 embedding 版本隔离）：
    仅 v3（版本后缀为空）构建时回写 routes；v4 构建只读不回写，避免 v4 自动生成的
    骨架规则污染共享路由表。
    """
    from sync_routes import sync_routes_from_kb
    if config.get_embed_version_suffix():
        logger.info("v4 构建：跳过属性路由回写（routes 为 v3 共享人工资产，只读不写）")
        return
    new_count, total = sync_routes_from_kb(get_kb_json_path(), ROUTES_FILE)
    if new_count > 0:
        logger.info(
            f"\n⚠️  属性路由已同步：新增 {new_count} 条骨架规则，共 {total} 条 → {ROUTES_FILE}\n"
            "   请人工审核新增规则的 attr_aliases 和 target_column 字段。"
        )
    else:
        logger.info(f"属性路由已是最新，无需更新（共 {total} 条）")


def re_embed_only(embed_model: str | None = None, build_simple_rag: bool | None = None) -> None:
    """
    仅重新嵌入向量：跳过 PDF 解析，直接用现有 page_index.json 重建向量库。
    适用于切换 API 配置方案（embedding 模型变更）时快速重建向量库，无需重新调用 VLM。
    """
    import config as _cfg
    from api.llm_client import reset_client, get_client
    from knowledge_base.page_index import load_kb
    from knowledge_base.simple_rag import build_simple_rag_from_kb
    _freeze_build_options(build_simple_rag)

    # ── Profile 一致性校验 ────────────────────────────────────────
    active_profile = _cfg.get_active_profile()
    logger.info(f"当前 API Profile：{active_profile}")
    logger.info(f"  API Base：{_cfg.API_BASE}")
    logger.info(f"  Embedding：{_cfg.EMBED_MODEL}")
    logger.info(f"  Rerank：{_cfg.RERANK_MODEL}")

    # 校验 CLI 指定模型是否与 Profile 一致
    warnings = _validate_model_profile_consistency(embed_model=embed_model)
    for w in warnings:
        logger.warning(w)
    if warnings:
        logger.warning("模型与 Profile 不匹配可能导致调用失败")

    # 覆盖 embedding 模型
    if embed_model:
        _cfg.EMBED_MODEL = embed_model
        logger.info(f"使用自定义 Embedding 模型：{embed_model}")
    else:
        logger.info(f"使用当前 Embedding 模型：{_cfg.EMBED_MODEL}")

    logger.info("=" * 60)
    logger.info("Re-Embed Only 模式：跳过 PDF 解析，仅重建向量库")
    logger.info("=" * 60)

    # 重置 API 客户端，使新模型配置生效
    reset_client()
    llm = get_client()

    # 1. 加载现有知识库（不再解析 PDF）
    if not get_kb_json_path().exists():
        logger.error(f"page_index.json 不存在：{get_kb_json_path()}")
        logger.error("请先运行 build_kb.py 构建知识库，或使用 --full-rebuild 全量重建")
        sys.exit(1)

    logger.info(f"加载现有知识库：{get_kb_json_path()}")
    kb = load_kb(get_kb_json_path())
    logger.info(f"知识库已加载：{len(kb.documents)} 份标准，"
                f"{len(kb.clause_index)} 条款，{len(kb.table_index)} 表格")

    if not kb.clause_index and not kb.table_index:
        logger.warning("知识库为空（无条款和表格），跳过向量嵌入")
        logger.info("提示：若 page_index.json 存在但为空，可能是之前的构建失败，建议使用 --full-rebuild")
        return

    # 2. 获取 profile 感知的向量存储
    main_store = get_vector_store(config.VECTOR_STORE_BACKEND, collection_name="pvc_u_clauses")
    simple_store = _companion_store()

    # 3. 清空当前 profile 的向量库集合（在并发构建前完成，避免竞争）
    try:
        main_store.reset()
        logger.info("已清空当前 profile 的主向量库")
    except Exception as e:
        logger.warning(f"清空主向量库失败：{e}")

    try:
        if simple_store is not None:
            simple_store.reset()
            logger.info("已清空当前 profile 的 Simple RAG 向量库")
    except Exception as e:
        logger.warning(f"清空 Simple RAG 向量库失败：{e}")

    # 4. 并发重建主向量库 + Simple RAG 兜底库
    logger.info("=" * 60)
    logger.info("并发重建：主向量库 + Simple RAG 兜底库")
    logger.info("=" * 60)

    import concurrent.futures

    def _build_main():
        build_vector_store(kb, rebuild=False, vector_store=main_store)
        return main_store.count()

    def _build_simple():
        if simple_store is None:
            return 0
        build_simple_rag_from_kb(kb, llm, rebuild=False, vector_store=simple_store)
        return simple_store.count()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_main = executor.submit(_build_main)
        future_simple = executor.submit(_build_simple)
        main_count = future_main.result()
        simple_count = future_simple.result()

    manifest = load_manifest(get_manifest_file())
    from retrieval.wiki_jobs import completion_intent
    for std in kb.documents.values():
        record = build_record_for(std)
        record.summary["wiki"] = completion_intent(std)
        manifest.records[std.standard_code] = record
    save_manifest(manifest, get_manifest_file())
    for std in kb.documents.values():
        _submit_wiki_completion(std, manifest.records[std.standard_code])

    logger.info("=" * 60)
    logger.info(f"✅ Re-Embed 完成！")
    logger.info(f"   Embedding 模型：{_cfg.EMBED_MODEL}")
    logger.info(f"   主向量库：{main_count} 条")
    logger.info(f"   Simple RAG：{simple_count} 条")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 Hierarchical RAG 知识库")
    parser.add_argument("--full-rebuild", action="store_true",
                        help="全量重建：扫描所有源文件并重建向量库")
    parser.add_argument("--rebuild",      action="store_true",
                        help="--full-rebuild 的别名，保持兼容")
    parser.add_argument("--re-embed-only", action="store_true",
                        help="仅重新嵌入向量：跳过 PDF 解析，用现有 page_index.json 重建向量库（切换 embedding 模型时使用）")
    parser.add_argument("--incremental",  action="store_true",
                        help="强制增量构建（默认行为）")
    parser.add_argument("--files",        type=str, default=None,
                        help="文件路径或文件名，逗号分隔（支持自动递归搜索）")
    parser.add_argument("--embed-model",  type=str, default=None,
                        help="自定义 Embedding 模型接入点 ID（覆盖 config.py）")
    parser.add_argument("--rerank-model", type=str, default=None,
                        help="自定义 Rerank 模型接入点 ID（覆盖 config.py）")
    parser.add_argument("--vlm",          action="store_true", default=None,
                        help="强制使用 VLM 视觉模型解析 PDF（默认行为，由 config.BUILD_USE_VLM 控制）")
    parser.add_argument("--no-vlm",       action="store_true",
                        help="禁用 VLM，退回 pdfplumber 文本解析（仅适用于文本版 PDF）")
    parser.add_argument("--prune",        action="store_true",
                        help="允许删除不在扫描目录中的已建标准（默认不删除，仅警告）")
    parser.add_argument("--retry-failed", action="store_true",
                        help="仅重试上次构建失败的标准（配合全量/增量模式使用）")
    parser.add_argument("--delete", type=str, default=None,
                        help="删除已建立的标准，逗号分隔（支持部分编号匹配，如 'GB/T 10002.1-2023,QB/T 2480-2022' 或 '10002.1'）")
    simple_options = parser.add_mutually_exclusive_group()
    simple_options.add_argument("--build-simple-rag", dest="build_simple_rag", action="store_true")
    simple_options.add_argument("--no-build-simple-rag", dest="build_simple_rag", action="store_false")
    parser.set_defaults(build_simple_rag=None)
    args = parser.parse_args()

    file_list = [f.strip() for f in args.files.split(",")] if args.files else None
    delete_list = [d.strip() for d in args.delete.split(",")] if args.delete else None

    # CLI --vlm / --no-vlm 覆盖 config.BUILD_USE_VLM
    if args.vlm:
        vlm_flag = True
    elif args.no_vlm:
        vlm_flag = False
    else:
        vlm_flag = None  # 交给 main() 内部读取 config

    # --re-embed-only 模式：跳过 PDF 解析，仅重建向量库
    if args.re_embed_only:
        re_embed_only(embed_model=args.embed_model, build_simple_rag=args.build_simple_rag)
        from retrieval.wiki_jobs import drain_completions
        drain_completions()
        sys.exit(0)

    main(
        full_rebuild=args.full_rebuild or args.rebuild,
        incremental=args.incremental,
        files=file_list,
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        use_vlm=vlm_flag,
        prune=args.prune,
        retry_failed=args.retry_failed,
        delete=delete_list,
        build_simple_rag=args.build_simple_rag,
    )
    from retrieval.wiki_jobs import drain_completions
    drain_completions()