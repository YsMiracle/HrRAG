"""
LLM 实体关系抽取模块
=====================
从 PageIndex 文档全文中抽取实体和关系，补充到知识图谱。
复用现有 api.llm_client，不引入额外依赖。

抽取策略（文件级）：
  - 以「文件（文档）」为抽取单位：整份文档的条款正文 + 相关表格 + 关联图片
    组装为连续素材，让 LLM 跨条款理解语义后统一抽取（不再逐条款孤立调用）
  - 文档素材超过 graph_llm_chunk_size 时按「大段」切分（段内保持条款完整），
    每段一次 LLM 调用；未超限的文档一次调用完成
  - 段内注入章节层级链（如 第6章 > 6.3 > 6.3.1），使 LLM 理解大小章节隶属语义
  - 实体/关系可附 clause 字段锚定到具体条款节点，缺省锚定到文档节点
  - 实体归一化：名称规范化去重（全半角/空格/大小写），标准号精确匹配
  - 关系类型：引用(ref)、包含(has)、属于(belongs_to)、隶属(part_of)、
    测试方法(test_method)、描述(describes)、相关(related)
  - 断点续建台账键为 "std::__seg{内容hash}"（内容寻址，分段参数变化不误跳）
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from graph_rag.kg_store import KnowledgeGraph
from graph_rag.config import (
    ENTITY_TYPES, MAX_ENTITIES_PER_CHUNK, MAX_RELATIONS_PER_CHUNK,
    CHUNK_SIZE, CHUNK_OVERLAP,
)

logger = logging.getLogger(__name__)

# ── 实体类型释义（注入 prompt，提升抽取准确性与类型判定一致性）──
_ENTITY_TYPE_DESC: dict[str, str] = {
    "标准编号": "标准文献编号，如 GB/T 10002.1-2023",
    "材料": "原材料/化合物，如 PVC-U、聚氯乙烯树脂",
    "产品": "产品品类，如管材、管件、阀门",
    "性能指标": "物理/力学/化学性能指标，如维卡软化温度、落锤冲击、液压性能",
    "测试方法": "检测/试验方法，如液压试验、拉伸屈服应力试验",
    "规格参数": "尺寸/压力等规格，如 dn110、PN10、SDR11",
    "工艺要求": "生产/加工工艺要求",
    "检测项目": "需检测的具体项目",
    "引用标准": "被本条款引用的其他标准",
    "组织机构": "标准归口/起草单位等机构",
    "品牌": "厂商/品牌名，如 联塑、伟星、GEORG FISCHER",
    "产品型号": "具体产品型号/订货号，如 S6、DN110-SDR11、型号 5300",
    "产品系列": "产品系列/家族名，如 iFIT 系列、ProGea 系列",
}

# ── 抽取 prompt（文件级：整份文档/文档大段为抽取单位）──
_EXTRACT_PROMPT = """你是一个工业产品技术文档（国家标准/品牌产品手册）的实体关系抽取专家。

现在以「整份文档」为单位抽取：下方文本是该文档的一个连续片段，包含多个条款，
每个条款以【条款 编号】开头并附章节层级链（小章节隶属于大章节，如 6.3.1 隶属 6.3；
品牌手册的产品块隶属于其产品系列/章节）。请通读整个片段、跨条款理解语义后统一抽取，
不要逐条孤立抽取。

## 文档背景
{doc_context}

## 实体类型（name 取自文本，type 从下列选择其一）
{entity_types}

## 关系类型
- ref: 引用关系（标准/条款引用其他标准）
- has: 包含关系（标准包含条款/表格；系列包含型号）
- belongs_to: 归属关系（实体属于某标准/品类/品牌）
- part_of: 层级隶属关系（小章节隶属大章节，如 6.3.1 part_of 6.3）
- test_method: 测试方法关系（性能指标对应的测试方法）
- describes: 描述关系（图/表描述某条款或某性能指标）
- related: 相关关系（其他关联）

## 抽取要求
1. 实体名称规范化：去除多余空格、统一全半角、使用文本中的标准术语；同一实体不要出现多种写法。
2. 只抽取文本中明确出现或直接隐含的实体/关系，不得臆造。
3. relations 的 source/target 必须是 entities 中出现过的 name。
4. 结合文档背景判定实体类型与适用范围：国家标准文档侧重性能指标/测试方法/规格参数；
   品牌产品手册侧重品牌/产品系列/产品型号/规格参数，并抽取「型号 belongs_to 系列」
   「型号 related 规格参数」等对应关系。
5. 表格内容（见正文中 [相关表格] 段）是重要的参数来源：抽取表中出现的材料牌号、
   型号、规格与性能取值对应的实体，并将性能指标与规格参数用 related/describes 关联。
6. 跨条款关系：性能指标与其测试方法、产品型号与其系列/规格等即使分布在不同条款，
   也应建立对应关系（这是文件级抽取相对逐条抽取的核心价值）。
7. 每个实体/关系尽量附 "clause" 字段：其主要出现的条款编号（如 "6.3.1"，取【条款】标记中的编号）；
   跨多个条款或无法确定时省略该字段。
8. 输出规模上限：entities 不超过 {max_entities} 个、relations 不超过 {max_relations} 条，
   优先保留最重要的实体与关系；description 一律不超过 15 个汉字，禁止长段描述。

## 输出格式（严格 JSON，不要其他文字）
{{
  "entities": [
    {{"name": "实体名称", "type": "实体类型", "description": "简短描述", "clause": "条款编号(可选)"}}
  ],
  "relations": [
    {{"source": "源实体", "target": "目标实体", "type": "关系类型", "description": "关系描述", "clause": "条款编号(可选)"}}
  ]
}}

## 文档片段（第 {seg_index}/{seg_total} 段）
文档: {standard_code}
{text}
"""

# ── 二次补抽 prompt（gleaning，默认关闭）──
_GLEAN_PROMPT = """你此前已从下述文档片段中抽取了实体和关系，请继续补充**遗漏**的实体和关系。
已抽取实体: {found_entities}

要求：只补充新的、上面未列出的实体/关系；遵循同样的实体类型与规范化要求；
若确无补充，返回空数组。输出格式（严格 JSON，不要其他文字）：
{{"entities": [...], "relations": [...]}}

## 文档背景
{doc_context}

## 文档片段（第 {seg_index}/{seg_total} 段）
文档: {standard_code}
{text}
"""


def _entity_types_text() -> str:
    """构建带释义的实体类型清单文本"""
    return "\n".join(
        f"- {t}: {_ENTITY_TYPE_DESC.get(t, '')}".rstrip(": ")
        for t in ENTITY_TYPES
    )


def _normalize_entity_name(name: str) -> str:
    """规范化实体名，用于同义实体合并去重。

    处理：全角→半角、压缩空白、去首尾标点、英文统一小写。
    例："ＰＶＣ－Ｕ " / "pvc-u" / "PVC-U" → 同一 key "pvc-u"。
    """
    if not name:
        return ""
    out = []
    for ch in str(name):
        code = ord(ch)
        if code == 0x3000:            # 全角空格
            code = 32
        elif 0xFF01 <= code <= 0xFF5E:  # 全角字符 → 半角
            code -= 0xFEE0
        out.append(chr(code))
    s = re.sub(r"\s+", " ", "".join(out)).strip()
    s = s.strip("，。、,.;；:：!！?？\"'“”‘’()（）[]【】")
    return s.casefold()


def _clause_ancestors(cid: str) -> list[str]:
    """从条款编号推导祖先编号链（不含自身）。如 "6.3.1" -> ["6", "6.3"]"""
    parts = [p for p in str(cid).split(".") if p != ""]
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def _build_hierarchy_context(std, cid: str, clause) -> str:
    """构建条款的章节层级链文本，供 LLM 理解大小章节隶属关系。

    优先使用 clause.ancestor_titles（构建期已确定性推导，含章标题），
    降级时按 clause_id 编号从 std.clauses 查父标题。
    例："第6章 力学性能 > 6.3 冲击性能 > 6.3.1 落锤冲击试验"
    """
    ancestors = getattr(clause, "ancestor_titles", None) or []
    segs: list[str] = []
    if ancestors:
        segs.extend(str(a).strip() for a in ancestors if str(a).strip())
    else:
        for anc in _clause_ancestors(cid):
            anc_clause = std.clauses.get(anc) if hasattr(std, "clauses") else None
            anc_title = getattr(anc_clause, "title", "") if anc_clause else ""
            segs.append(f"{anc} {anc_title}".strip())
    segs.append(f"{cid} {getattr(clause, 'title', '')}".strip())
    return " > ".join(s for s in segs if s)


def _doc_semantic_context(std, std_code: str) -> str:
    """构建文档级语义背景：标题 + 品类 + 文档类别（国标/品牌手册）。

    使 LLM 理解当前分块所属文档的业务语境（此前仅有条款级信息，
    品牌手册块被当作国标条款处理，语义抽取偏弱）。
    """
    title = getattr(std, "title", "") or ""
    category = getattr(std, "category", "") or ""
    meta = getattr(std, "metadata", {}) or {}
    doc_kind = str(meta.get("doc_kind", "") or "standard").strip().lower()
    kind_label = "品牌产品手册（侧重品牌/系列/型号/规格参数）" if doc_kind == "brand_manual" else "国家/行业技术标准（侧重性能指标/测试方法/规格要求）"
    lines = [f"文档编号: {std_code}"]
    if title:
        lines.append(f"文档标题: {title}")
    if category:
        lines.append(f"所属品类: {category}")
    lines.append(f"文档类别: {kind_label}")
    return "\n".join(lines)


def _assemble_clause_material(std, cid: str, clause) -> str:
    """组装单条条款的抽取素材：正文 + 相关表格（标题+内容摘要）+ 关联图片题注/描述。

    使图谱 LLM 抽取覆盖三类切块（条款/表格/图片），而非仅条款正文；
    表格注入内容摘要（列名+去重值+表注），材料牌号/型号/参数取值等
    语义实体不再因"只有表格标题"而丢失。
    figures 通过 getattr 兼容尚未构建图片切块的旧 KB。
    """
    from graph_rag.kg_builder import _table_content_summary

    parts: list[str] = [clause.text or ""]

    # 相关表格：标题 + 内容摘要（每表限 500 字、最多 4 表，控制素材总量）
    for tid in (getattr(clause, "related_tables", None) or [])[:4]:
        tbl = std.tables.get(tid) if hasattr(std, "tables") else None
        if tbl is None:
            continue
        t_title = getattr(tbl, "title", "") or ""
        try:
            summary = _table_content_summary(tbl, max_len=500)
        except Exception:
            summary = ""
        block = f"[相关表格 {tid}] {t_title}".rstrip()
        if summary:
            block += f"\n{summary}"
        parts.append(block)

    # 关联图片（题注 + 模型生成的描述）
    figures = getattr(std, "figures", {}) or {}
    for fid, fig in figures.items():
        if getattr(fig, "clause_id", "") == cid:
            cap = getattr(fig, "caption", "") or ""
            desc = getattr(fig, "description", "") or ""
            line = f"[图 {fid}] {cap} {desc}".strip()
            if line != f"[图 {fid}]":
                parts.append(line)

    return "\n".join(p for p in parts if p and p.strip())


def _seg_key(std_code: str, seg_text: str) -> str:
    """文档段台账键（内容寻址）：分段大小/文档内容变化时 hash 变化，
    续建不会误跳过内容已改变的段；同内容段稳定命中跳过。"""
    h = hashlib.sha1(seg_text.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{std_code}::__seg{h}"


def _assemble_doc_segments(std, std_code: str, seg_size: int) -> list[str]:
    """以文件为单位组装抽取素材，按 seg_size 切分为连续大段。

    段内保持条款完整（条款正文 + 相关表格摘要 + 关联图片题注/描述），
    每个条款块带【条款 编号】标记与章节层级链，供 LLM 跨条款理解语义
    并将抽取结果锚定回条款节点。单条款素材超 seg_size 时截断该条款块。
    整份文档不超 seg_size 时仅返回一段（一次 LLM 调用完成整文件抽取）。
    """
    segs: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for cid, clause in std.clauses.items():
        material = _assemble_clause_material(std, cid, clause)
        if not material or len(material.strip()) < 20:
            continue
        hierarchy = _build_hierarchy_context(std, cid, clause)
        title = getattr(clause, "title", "") or ""
        block = f"【条款 {cid}】{title}\n层级: {hierarchy}\n{material}"
        if len(block) > seg_size:
            block = block[:seg_size]
        if buf and buf_len + len(block) + 2 > seg_size:
            segs.append("\n\n".join(buf))
            buf, buf_len = [], 0
        buf.append(block)
        buf_len += len(block) + 2
    if buf:
        segs.append("\n\n".join(buf))
    return segs


def extract_entities_from_kb(
    kg: KnowledgeGraph,
    cancel_check: "Callable[[], bool] | None" = None,
    doc_codes: "set[str] | None" = None,
    model: str = "",
    progress_cb: "Callable[[int, int], None] | None" = None,
    extracted_keys: "set[str] | None" = None,
    checkpoint_cb: "Callable[[bool], None] | None" = None,
) -> None:
    """从 PageIndex KB 的文档全文抽取实体关系（文件级），合并到图谱。

    以文件（文档）为抽取单位：整份文档素材组装为大段，每段一次 LLM 调用
    （未超限文档一次调用完成）；已有节点（标准号、条款 ID）跳过创建，仅补充边。

    Args:
        kg: 知识图谱实例
        cancel_check: 可选的终止检查函数，返回 True 表示应立即终止
        doc_codes: 指定抽取的标准代码集合；None 表示全量
        model: LLM 模型 ID；空串表示使用系统默认模型
        progress_cb: 可选进度回调 (已完成文档数, 文档总数)，供 UI 展示 X/Y
        extracted_keys: 已提取文档段台账（"std::__seg{hash}" 键集合，调用方持有）。
            提交前跳过台账内段（断点续建不重复消耗 LLM）；
            合并成功后就地 add 新键，由调用方随 checkpoint 持久化。
        checkpoint_cb: 可选 checkpoint 回调 (force)。每合并一段调用
            checkpoint_cb(False)（调用方内部节流）；抽取结束/终止时
            调用 checkpoint_cb(True) 强制保存进度。
    """
    import config as _cfg
    from knowledge_base.page_index import load_kb_merged, _store_enabled
    from graph_rag.ref_docs import ref_doc_sources, iter_ref_docs

    kb_path = _cfg.get_kb_json_path()
    # 外部引用文档（search_refs 白名单，数据在源库）：与本库文档同口径抽取
    try:
        ref_sources = ref_doc_sources()
    except Exception as e:
        logger.warning(f"  外部文档清单读取失败（仅抽取本库）: {e}")
        ref_sources = {}
    if not kb_path.exists() and not _store_enabled(kb_path) and not ref_sources:
        logger.info("page_index 不存在且无外部引用文档，跳过 LLM 抽取")
        return

    # 读取图谱构建参数（KV 优先，降级硬编码默认值）：
    # 并发度/间隔/重试/抽取上限全部可配置，不再使用 config.py 硬编码常量
    from graph_rag.graph_build_config import get_graph_build_config
    cfg = get_graph_build_config()
    max_workers = int(cfg.get("graph_llm_max_workers", 16))
    interval = float(cfg.get("graph_llm_interval", 0.0))
    max_retries = int(cfg.get("graph_llm_max_retries", 2))
    max_entities = int(cfg.get("graph_llm_max_entities", MAX_ENTITIES_PER_CHUNK))
    max_relations = int(cfg.get("graph_llm_max_relations", MAX_RELATIONS_PER_CHUNK))
    # 文件级分段大小：钳制下限，兼容旧条款级 KV 残留小值（否则会退化为逐条调用）
    chunk_size = max(2000, int(cfg.get("graph_llm_chunk_size", CHUNK_SIZE)))
    gleaning = int(cfg.get("graph_llm_gleaning", 0))

    from api.llm_client import get_client
    client = get_client()

    # ── 文档迭代器：分片路径逐标准流式加载；旧整库路径回退整库加载 ──
    if _store_enabled(kb_path):
        from knowledge_base.page_index_store import open_store
        store = open_store(kb_path)
        store.merge_cloud_shards()
        codes = store.doc_codes()
        if doc_codes:
            codes = [c for c in codes if c in doc_codes]
            logger.info(f"  LLM 抽取范围: {len(codes)}/{len(store.doc_codes())} 份文档")
        total_estimate = len(codes)

        def _local_docs():
            for c in codes:
                std = store.get_doc(c)
                if std is not None:
                    yield c, std
    else:
        _docs_list: list[tuple[str, Any]] = []
        if kb_path.exists():
            kb, _ = load_kb_merged(kb_path)
            _docs_list = [(c, s) for c, s in kb.documents.items()
                          if not doc_codes or c in doc_codes]
            logger.info(f"  LLM 抽取范围: {len(_docs_list)}/{len(kb.documents)} 份文档")
        total_estimate = len(_docs_list)

        def _local_docs():
            yield from _docs_list

    # 外部引用文档（跨库只读）与本库文档同口径抽取
    ref_docs: list[tuple[str, Any]] = []
    if ref_sources:
        ref_docs = [(c, s) for c, s, _src in iter_ref_docs(doc_codes)]
        total_estimate += len(ref_docs)
        if ref_docs:
            logger.info(f"  LLM 抽取纳入外部引用文档: {len(ref_docs)} 份（跨库只读）")

    if total_estimate <= 0:
        logger.info("  无可抽取文档，跳过 LLM 抽取")
        return

    if progress_cb:
        progress_cb(0, total_estimate)

    # 有界窗口：在途 future 上限，防止全部文档段文本同时驻留内存
    _window = max(max_workers * 4, 16)

    total_entities = 0
    total_relations = 0
    submitted = 0
    merged_segs = 0
    files_done = 0       # 已完成文档数（含台账整文件跳过）
    skipped_files = 0
    cancelled = False
    file_pending: dict[str, int] = {}   # std_code -> 剩余未合并段数

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map: dict = {}

        def _process_future(fut) -> bool:
            """合并单个已完成 future 入图并释放（主线程串行，networkx 非线程安全）。

            窗口满回收与 as_completed 共用：先合并再弹出，不丢弃抽取成果，
            同时释放 future 持有的文档段文本，避免内存驻留。
            """
            nonlocal total_entities, total_relations, merged_segs, files_done
            meta = future_map.pop(fut, None)
            if meta is None:
                return False
            std_code, key = meta
            try:
                result = fut.result()
            except Exception as e:
                logger.warning(f"  文档 {std_code} 段抽取任务异常: {e}")
                return False
            if not isinstance(result, dict):
                return False
            entities = result.get("entities") or []
            relations = result.get("relations") or []
            if not isinstance(entities, list):
                entities = []
            if not isinstance(relations, list):
                relations = []
            try:
                _merge_to_graph(
                    kg, std_code, entities, relations,
                    max_entities, max_relations,
                )
            except Exception as e:
                # 单段合并失败不中断整体抽取（对齐旧路径容错口径）
                logger.warning(f"  文档 {std_code} 段合并入图失败（跳过）: {e}")
                return False
            total_entities += len(entities)
            total_relations += len(relations)
            merged_segs += 1
            # 台账：合并成功的段记入已提取集合（断点续建不重复抽取）
            if extracted_keys is not None:
                extracted_keys.add(key)
            # 文档级进度：该文档全部段合并完成才计一份完成文档
            left = file_pending.get(std_code, 0) - 1
            file_pending[std_code] = left
            if left <= 0:
                files_done += 1
                if progress_cb:
                    progress_cb(files_done, total_estimate)
            if checkpoint_cb:
                checkpoint_cb(False)
            return True

        def _reap_done(fmap: dict) -> int:
            """窗口满时回收已完成 future：先合并入图再释放（不得丢弃结果）。"""
            done = [f for f in fmap if f.done()]
            for f in done:
                _process_future(f)
            return len(done)

        def _submit_doc(std_code: str, std) -> None:
            """单文档整文件素材分段提交抽取（本库/外部文档共用）"""
            nonlocal submitted, cancelled, skipped_files, files_done
            segs = _assemble_doc_segments(std, std_code, chunk_size)
            pending: list[tuple[int, str, str]] = []
            for i, s in enumerate(segs):
                k = _seg_key(std_code, s)
                # 断点续建：台账内段直接跳过（不消耗 LLM）
                if extracted_keys is not None and k in extracted_keys:
                    continue
                pending.append((i + 1, k, s))
            if not pending:
                # 整文件已在台账（或无可抽素材）：直接计完成文档
                skipped_files += 1
                files_done += 1
                if progress_cb:
                    progress_cb(files_done, total_estimate)
                return
            file_pending[std_code] = len(pending)
            doc_ctx = _doc_semantic_context(std, std_code)
            n_seg = len(segs)
            for seg_idx, key, seg in pending:
                if cancel_check and cancel_check():
                    cancelled = True
                    return
                fut = executor.submit(
                    _extract_doc_segment,
                    client, std_code, seg_idx, n_seg, seg,
                    model, max_retries, doc_ctx, gleaning,
                    max_entities, max_relations,
                )
                future_map[fut] = (std_code, key)
                submitted += 1
                # 提交节流：防止瞬时打满模型 RPM
                if interval > 0:
                    time.sleep(interval)
                # 有界回收：窗口满时先回收已完成 future，释放其文本参数
                if len(future_map) >= _window:
                    _reap_done(future_map)

        for std_code, std in _local_docs():
            if cancel_check and cancel_check():
                logger.info("  LLM 抽取已终止（提交阶段）")
                cancelled = True
                break
            _submit_doc(std_code, std)
            if cancelled:
                break

        if not cancelled:
            for std_code, std in ref_docs:
                if cancel_check and cancel_check():
                    cancelled = True
                    break
                _submit_doc(std_code, std)
                if cancelled:
                    break

        logger.info(f"  LLM 抽取（文件级）: {submitted} 文档段已提交, 并发={max_workers}, "
                    f"间隔={interval}s, 重试={max_retries}, 补抽={gleaning}, "
                    f"分段大小={chunk_size}")

        for fut in as_completed(future_map):
            if cancel_check and cancel_check():
                cancelled = True
                for f in future_map:
                    f.cancel()
                # 终止不丢成果：已完成的 future 全部合并入图后再退出
                # （在途未完成的少量段由下次续建重新抽取）
                for f in list(future_map):
                    if f.done() and not f.cancelled():
                        _process_future(f)
                break
            _process_future(fut)

    # 抽取结束/终止：强制保存 checkpoint（调用方节流逻辑对 force 直通）
    if checkpoint_cb:
        checkpoint_cb(True)
    if cancelled:
        logger.info(f"  LLM 抽取已终止，完成 {files_done}/{total_estimate} 文档"
                    f"（合并 {merged_segs} 段，进度已保存，可续建）")
    else:
        logger.info(
            f"  LLM 抽取完成: {files_done}/{total_estimate} 文档"
            f"（整文件跳过 {skipped_files}）, "
            f"实体 {total_entities}, 关系 {total_relations}"
        )


def _call_llm_json(
    client, messages: list[dict], model: str, max_retries: int,
    std_code: str, clause_id: str, max_tokens: int = 8192,
) -> dict | None:
    """调用 LLM 并解析 JSON 响应（带退避重试）。失败返回 None。

    max_tokens 硬上限：防 runaway 长生成的尾部请求撞网关 ~120s 超时墙；
    8192 足够容纳上限规模输出，截断时由 _parse_json_response 抢救。
    """
    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat(messages, temperature=0.0, model=model or None,
                               max_tokens=max_tokens)
            # 容错：部分网关/客户端直接返回字符串而非 {"answer": ...}
            answer = resp.get("answer", "") if isinstance(resp, dict) else (resp or "")
            parsed = _parse_json_response(answer)
            if parsed is not None:
                return parsed
            last_err = "JSON 解析失败"
        except Exception as e:
            last_err = str(e)
        # 退避后重试（0.5s, 1.0s, 1.5s ...）
        if attempt < max_retries:
            time.sleep(0.5 * (attempt + 1))
    logger.debug(
        f"  条款 {std_code}::{clause_id} 抽取失败（已重试 {max_retries} 次）: {last_err}"
    )
    return None


def _split_seg_half(text: str) -> tuple[str, str] | None:
    """把文档段对半切开（优先在条款块边界 \\n\\n 处切，保持条款完整）。

    用于失败段降级重试：网关约 120s 超时，大段单次生成撞墙时
    切成两半分别抽取再合并，避免整段丢失。过短（<4000 字符）不再切。
    """
    if len(text) < 4000:
        return None
    mid = len(text) // 2
    # 在中点附近 ±25% 范围内找最近的条款块边界
    lo, hi = int(mid * 0.75), int(mid * 1.25)
    cut = text.rfind("\n\n", lo, hi)
    if cut < 0:
        cut = mid
    a, b = text[:cut].strip(), text[cut:].strip()
    if len(a) < 500 or len(b) < 500:
        return None
    return a, b


def _extract_doc_segment(
    client, std_code: str, seg_index: int, seg_total: int, text: str,
    model: str = "", max_retries: int = 0, doc_context: str = "",
    gleaning: int = 0, max_entities: int = 40, max_relations: int = 60,
    _depth: int = 0,
) -> dict | None:
    """对单个文档段（文件级抽取素材）调用 LLM 抽取实体关系（带失败重试 + 可选二次补抽）

    Args:
        seg_index/seg_total: 段序号/总段数（注入 prompt，供 LLM 理解片段位置）
        max_retries: 失败重试次数（调用异常或 JSON 解析失败均触发重试）
        doc_context: 文档级语义背景（标题/品类/国标或品牌手册），提升语义判定
        gleaning: 二次补抽轮数（0=关闭）
        max_entities/max_relations: 注入 prompt 的输出规模上限（压缩生成耗时，
            规避网关 ~120s 超时包装的 HTTP 400）
        _depth: 失败对半切段降级的递归深度（最多 2 层，防无限细分）
    """
    ctx_text = doc_context or f"文档编号: {std_code}"
    prompt = _EXTRACT_PROMPT.format(
        entity_types=_entity_types_text(),
        doc_context=ctx_text,
        standard_code=std_code,
        seg_index=seg_index,
        seg_total=seg_total,
        text=text,
        max_entities=max_entities,
        max_relations=max_relations,
    )
    messages = [
        {"role": "system", "content": "你是工业产品技术文档实体关系抽取专家。"},
        {"role": "user", "content": prompt},
    ]

    seg_label = f"seg{seg_index}/{seg_total}"
    result = _call_llm_json(client, messages, model, max_retries, std_code, seg_label)
    if result is None:
        # 降级：整段失败（多为网关 120s 超时）时对半切段分别抽取再合并，
        # 半段输入/输出减半，单次耗时显著下降，避免整段成果丢失
        halves = _split_seg_half(text) if _depth < 2 else None
        if halves is None:
            return None
        logger.info(f"  文档 {std_code} {seg_label} 整段失败，对半切段降级重试"
                    f"（depth={_depth + 1}, {len(halves[0])}+{len(halves[1])} 字符）")
        merged: dict = {"entities": [], "relations": []}
        got_any = False
        for half in halves:
            r = _extract_doc_segment(
                client, std_code, seg_index, seg_total, half,
                model, max_retries, doc_context, 0,
                max_entities, max_relations, _depth + 1,
            )
            if isinstance(r, dict):
                got_any = True
                ents = r.get("entities") or []
                rels = r.get("relations") or []
                if isinstance(ents, list):
                    merged["entities"].extend(ents)
                if isinstance(rels, list):
                    merged["relations"].extend(rels)
        return merged if got_any else None

    # 二次补抽（gleaning）：追加遗漏实体/关系，默认关闭以控制成本
    for _ in range(max(0, int(gleaning))):
        found = ", ".join(
            str(e.get("name", "")) for e in (result.get("entities") or [])
            if isinstance(e, dict) and e.get("name")
        ) or "（无）"
        glean_prompt = _GLEAN_PROMPT.format(
            found_entities=found,
            doc_context=ctx_text,
            standard_code=std_code,
            seg_index=seg_index,
            seg_total=seg_total,
            text=text,
        )
        glean_msgs = [
            {"role": "system", "content": "你是工业产品技术文档实体关系抽取专家。"},
            {"role": "user", "content": glean_prompt},
        ]
        extra = _call_llm_json(client, glean_msgs, model, max_retries, std_code, seg_label)
        if not isinstance(extra, dict):
            break
        extra_ents = extra.get("entities") or []
        extra_rels = extra.get("relations") or []
        if not extra_ents and not extra_rels:
            break  # 无补充，提前结束
        if isinstance(extra_ents, list):
            result.setdefault("entities", []).extend(extra_ents)
        if isinstance(extra_rels, list):
            result.setdefault("relations", []).extend(extra_rels)

    return result



def _salvage_truncated_json(text: str) -> dict | None:
    """抢救被 max_tokens 截断的 JSON：逐字符扫描（感知字符串/转义），
    在最后一个完整对象边界处截断并补闭数组/花括号，保留已生成的实体/关系。

    仅接受含 entities/relations 数组的结构；失败返回 None。
    """
    stack: list[str] = []
    in_str = False
    esc = False
    last_safe = -1      # 最近一个"完整对象刚结束"的截断点
    safe_stack: list[str] = []   # 该截断点处的括号栈快照（补闭用）
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                return None
            opener = stack.pop()
            if (opener, ch) not in (("{", "}"), ("[", "]")):
                return None
            if ch == "}" and len(stack) >= 2 and stack[-1] == "[" and stack[-2] == "{":
                last_safe = i + 1   # entities/relations 数组内一个完整对象结束
                safe_stack = stack[:]
    if last_safe <= 0:
        return None
    head = text[:last_safe].rstrip().rstrip(",")  # 去掉完整对象后的尾随逗号
    closers = "".join("]" if c == "[" else "}" for c in reversed(safe_stack))
    try:
        obj = json.loads(head + closers)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and ("entities" in obj or "relations" in obj):
        return obj
    return None


def _parse_json_response(text: str) -> dict | None:
    """从 LLM 响应中解析 JSON（容错处理）"""
    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试从 markdown 代码块中提取
    json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # 尝试找到第一个 { 和最后一个 }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # 截断抢救：输出被 max_tokens 截断时保留已完成的对象（避免整段重试/降级）
    if start != -1:
        salvaged = _salvage_truncated_json(text[start:])
        if salvaged is not None:
            logger.info("  LLM 输出被截断，已抢救部分实体/关系（丢弃未完成尾部）")
            return salvaged

    logger.warning(f"无法解析 LLM 响应为 JSON: {text[:100]}...")
    return None


def _canon_variant(kg: KnowledgeGraph, name: str) -> str | None:
    """标准号书写变体匹配：破折号/空格归一后在图中查找同标准的规范节点 ID
    （如 LLM 输出 "GB/T 39554—2020"，图内节点为 "GB/T 39554-2020"）"""
    from graph_rag.kg_store import _canon_std_key
    if not name:
        return None
    key = _canon_std_key(name)
    for n in kg.get_nodes_by_type("Standard"):
        if _canon_std_key(n) == key:
            return n
    return None


def _anchor_node_id(kg: KnowledgeGraph, std_code: str, clause: Any) -> str | None:
    """文件级抽取结果锚定节点：LLM 附 clause 字段且条款节点存在时锚定条款，
    否则锚定文档（Standard）节点；文档节点缺失时返回 None（不建悬空边）。"""
    cid = str(clause or "").strip()
    if cid:
        nid = f"{std_code}::{cid}"
        if kg.graph.has_node(nid):
            return nid
    return std_code if kg.graph.has_node(std_code) else None


def _merge_to_graph(
    kg: KnowledgeGraph,
    std_code: str,
    entities: list[dict],
    relations: list[dict],
    max_entities: int = MAX_ENTITIES_PER_CHUNK,
    max_relations: int = MAX_RELATIONS_PER_CHUNK,
) -> None:
    """将文件级 LLM 抽取结果合并到图谱（实体归一化 + 条款/文档锚定）"""
    for ent in entities[:max_entities]:
        # 容错：LLM 偶尔返回字符串/非法元素而非对象，跳过以避免
        # 'str' object has no attribute 'get'
        if not isinstance(ent, dict):
            continue
        name = str(ent.get("name", "") or "").strip()
        ent_type = str(ent.get("type", "") or "").strip()
        if not name or not ent_type:
            continue
        anchor = _anchor_node_id(kg, std_code, ent.get("clause"))

        # 实体归一化：标准号统一为 Standard 节点（built 属性区分已构建/占位）
        if ent_type in ("标准编号", "引用标准"):
            # 精确命中已有节点（含破折号/空格变体），直接建边
            hit = next((v for v in (name, _canon_variant(kg, name))
                        if v and kg.graph.has_node(v)), None)
            if hit:
                if anchor:
                    kg.add_edge(anchor, hit, "llm_ref")
                continue
            # 未入图的标准号：创建 Standard(built=False) 占位节点
            # （不再使用引用标准/标准编号等独立类型）
            kg.add_node(
                name, "Standard",
                standard_code=name,
                title=name,
                description=str(ent.get("description", "") or "") or f"被引用标准: {name}",
                built=False,
                source="llm_extract",
            )
            if anchor:
                kg.add_edge(anchor, name, "llm_ref")
            continue

        # 创建 LLM 抽取的实体节点（ID 用归一化名去重，显示名保留原文）
        norm = _normalize_entity_name(name)
        if not norm:
            continue
        ent_id = f"llm::{norm}"
        kg.add_node(
            ent_id, ent_type,
            name=name,
            source="llm_extract",
            description=str(ent.get("description", "") or ""),
        )
        # 关联到条款（LLM 锚定）或文档节点
        if anchor:
            kg.add_edge(anchor, ent_id, "extracted_entity")

    for rel in relations[:max_relations]:
        # 容错：非对象元素跳过
        if not isinstance(rel, dict):
            continue
        src = str(rel.get("source", "") or "").strip()
        tgt = str(rel.get("target", "") or "").strip()
        rel_type = str(rel.get("type", "related") or "related").strip()
        if not src or not tgt:
            continue

        # 归一化节点 ID
        src_id = _resolve_entity_id(kg, src, std_code)
        tgt_id = _resolve_entity_id(kg, tgt, std_code)
        if src_id and tgt_id:
            kg.add_edge(src_id, tgt_id, f"llm_{rel_type}")


def _resolve_entity_id(kg: KnowledgeGraph, name: str, std_code: str) -> str | None:
    """将实体名称解析为图谱中的节点 ID"""
    # 精确匹配已有节点
    if kg.graph.has_node(name):
        return name

    # 标准号匹配
    clause_id = f"{std_code}::{name}"
    if kg.graph.has_node(clause_id):
        return clause_id

    # LLM 实体匹配（用归一化名，兼容大小写/全半角/空格变体）
    llm_id = f"llm::{_normalize_entity_name(name)}"
    if kg.graph.has_node(llm_id):
        return llm_id

    # 模糊搜索（名称包含）
    results = kg.search_nodes(name, limit=1)
    if results:
        return results[0]["id"]

    return None
