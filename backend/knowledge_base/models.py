"""
PageIndex 三级索引数据模型
对应 Hierarchical_Retrieval_设计方案.md 第 4/5 章
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# ────────────────── 列名归一 / 跨页续表行对齐 共享工具 ──────────────────
# 跨页续表（如“表2（续）”）由 VLM 独立识别，其表头列名与首页常有细微差异：
#   - 下标字符 vs ASCII：公称外径 dₙ/mm ↔ 公称外径 d_n/mm
#   - 空格 / 下划线 / $ 包裹：d_n ↔ $d_n$ ↔ dn
#   - 单位括号位置不同
# 若按原始列名直接 rows.extend，续表行会落到错误/多余键上，导致切块失真。
# 以下工具用“归一列名”做对齐，保证续表行值映射到首页列。
_SUBSCRIPT_TRANS = str.maketrans({
    'ₐ': 'a', 'ₑ': 'e', 'ₒ': 'o', 'ₓ': 'x', 'ₕ': 'h', 'ₖ': 'k', 'ₗ': 'l',
    'ₘ': 'm', 'ₙ': 'n', 'ₚ': 'p', 'ₛ': 's', 'ₜ': 't', 'ᵢ': 'i', 'ⱼ': 'j', 'ᵣ': 'r',
    '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
    '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9',
})


def norm_col_name(name: str) -> str:
    """列名归一：小写、去下标/空格/下划线/$、去括号单位，用于跨页列对齐。"""
    s = str(name or '').lower().translate(_SUBSCRIPT_TRANS)
    s = re.sub(r'[（(][^）)]*[）)]', '', s)  # 去 (mm)/(MPa) 等单位括号
    s = re.sub(r'[\s_$]', '', s)
    return s


def is_note_text(s: str) -> bool:
    """判断单元格文本是否为表注/脚注（如“注：…”，“注 1：…”，“ᵃ …”）。"""
    t = str(s or '').strip()
    if not t or len(t) < 6:
        return False
    # “注：”/“注 1：”/“注2:” 等编号表注（GB/T 10823 类：“注 1：用于间歇作业…”）
    if re.match(r'^注\s*\d*\s*[：:]', t):
        return True
    # 上标脚注标记开头（ᵃ ᵇ ᶜ …）或 字母+括号（a) b) …）的长文本
    if len(t) > 10 and (
        t[0] in 'ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ'
        or re.match(r'^[a-zＡ-Ｚ][)）]', t)
    ):
        return True
    return False


# ────────────────── Level 3：结构化表格 ─────────────────────────────────

@dataclass
class TableColumn:
    """表格列定义"""
    name:      str          # 列名（"公称外径 dn"）
    unit:      str = ""     # 单位（"mm"、"MPa"）
    data_type: str = "str"  # 数据类型（float / int / str）
    is_key:    bool = False # 是否主键列


@dataclass
class StructuredTable:
    """Level 3 — 表格索引
    Key: (standard_code, table_id)
    """
    table_id:   str                  # 表号（"表1"、"表2"）
    title:      str                  # 表标题（"管材壁厚系列"）
    clause_id:  str = ""             # 所属条款（"5.2"）
    page_num:   int = 0              # 所在页码（PDF 顺序页码）
    page_label: str = ""             # 印刷页码（如 "20"、"III"）
    columns:    list[TableColumn] = field(default_factory=list)
    rows:            list[dict[str, Any]] = field(default_factory=list)  # 每行为 {col_name: value}
    # 表注（如 "ᵃ 抗拉强度 Rₘ 选取材料标准下限值…"）：后处理从数据行中
    # 提取脚注行存入此字段，避免脚注混入行数据干扰查表与问答
    notes:           list[str] = field(default_factory=list)
    # row_index 在构建后自动填充：主键列值 → 行号
    row_index:       dict[str, int] = field(default_factory=dict)
    page_image_refs: list[str] = field(default_factory=list)  # 关联页面图片 base64 data URI

    standard_code: str = ""

    def build_row_index(self, key_col: str | None = None) -> None:
        """构建主键索引；默认使用第一个 is_key=True 的列"""
        if key_col is None:
            for c in self.columns:
                if c.is_key:
                    key_col = c.name
                    break
        if key_col is None and self.columns:
            key_col = self.columns[0].name
        if key_col is None:
            return
        for i, row in enumerate(self.rows):
            key_val = str(row.get(key_col, "")).strip()
            if key_val:
                self.row_index[key_val] = i

    def query_row(self, key_value: str) -> dict | None:
        idx = self.row_index.get(str(key_value).strip())
        return self.rows[idx] if idx is not None else None

    def query_row_by_col(self, col_name: str, value: str) -> dict | None:
        """按指定列的值查找行（非主键列查找，用于 L1-2 condition_cols 查表）"""
        target = str(value).strip()
        # 精确匹配
        for row in self.rows:
            if col_name in row and str(row[col_name]).strip() == target:
                return row
        # 归一化模糊匹配（列名含上下标/空格/单位）
        norm_col = col_name.lower().replace(" ", "").replace("_", "").replace("$", "")
        norm_val = target.lower().replace(" ", "")
        for row in self.rows:
            for k, v in row.items():
                norm_k = k.lower().replace(" ", "").replace("_", "").replace("$", "")
                if norm_k == norm_col:
                    val_str = str(v).strip()
                    if val_str == target or val_str.lower().replace(" ", "") == norm_val:
                        return row
                    # 数值前缀匹配（如 "110" 匹配 "110mm"）
                    if target and target.isdigit() and val_str.startswith(target):
                        return row
        return None

    def to_text(self) -> str:
        """序列化为可嵌入的文本段落（用于向量库）"""
        if self.page_num:
            page_part = f"p.{self.page_num}"
            if self.page_label and self.page_label != str(self.page_num):
                page_part += f" 印刷页{self.page_label}"
            lines = [f"【{self.standard_code} {self.table_id}】{self.title}（{page_part}）"]
        else:
            lines = [f"【{self.standard_code} {self.table_id}】{self.title}"]
        if self.columns:
            hdr = " | ".join(f"{c.name}({c.unit})" if c.unit else c.name for c in self.columns)
            lines.append(hdr)
            lines.append("-" * len(hdr))
        for row in self.rows[:30]:  # 截断过长表格
            vals = " | ".join(str(row.get(c.name, "")) for c in self.columns)
            lines.append(vals)
        if self.notes:
            lines.append("表注:")
            for note in self.notes[:10]:
                lines.append(f"  {note}")
        return "\n".join(lines)

    # ── 跨页续表行对齐与清洗（构建合并 / 加载修复共用）──
    def _key_col_name(self) -> str:
        for c in self.columns:
            if c.is_key:
                return c.name
        return self.columns[0].name if self.columns else ""

    def _align_row(self, row: dict) -> dict:
        """将一行（键名可能来自续表表头）对齐到 self.columns。

        同一列被多个源键映射时（如续表 ASCII 键 d_n 与首页下标键 dₙ 并存），
        优先取“非精确匹配键”（续表真实数据），其次精确匹配键，避免首页
        向下填充残留值覆盖续表真实值。
        """
        clean: dict[str, str] = {c.name: "" for c in self.columns}
        if not self.columns:
            return clean
        # norm(col) -> [(is_exact, value)]
        buckets: dict[str, list[tuple[bool, str]]] = {}
        for k, v in row.items():
            nk = norm_col_name(k)
            buckets.setdefault(nk, []).append((k in [c.name for c in self.columns], str(v)))
        for c in self.columns:
            cands = buckets.get(norm_col_name(c.name), [])
            if not cands:
                continue
            alias = [v for exact, v in cands if not exact and v.strip()]
            exact = [v for exact, v in cands if exact and v.strip()]
            anyv = [v for _, v in cands if v.strip()]
            pick = (alias or exact or anyv or [""])[0]
            clean[c.name] = pick.strip()
        return clean

    _NUM_CELL_RE = re.compile(r'^[+-]?\d+(?:\.\d+)?$')

    def _is_num_cell(self, v) -> bool:
        """纯数值单元格判定：容忍千分位空格/逗号（如负荷能力列 "1 090"/"2,000"）。

        国标负荷能力/重量列普遍带千分位空格，若按裸正则判非数值，
        会把数值表误判为文本表，导致表头残留行守卫（_header_residue_row）失效。
        """
        s = str(v).strip().replace(' ', '').replace(',', '')
        return bool(self._NUM_CELL_RE.match(s))

    def _numeric_dominant(self, rows: list[dict]) -> bool:
        """判定是否数值型规格表：非主键非空单元格中纯数值占比 ≥0.6（样本≥4）。"""
        tot = num = 0
        for r in rows:
            for c in self.columns[1:]:
                v = str(r.get(c.name, "") if isinstance(r, dict) else "").strip()
                if v and v not in ("—", "-", "–"):
                    tot += 1
                    if self._is_num_cell(v):
                        num += 1
        return tot >= 4 and num / tot >= 0.6

    def _header_residue_row(self, row: dict, key_col: str) -> bool:
        """表头残留行：主键为空且非主键非空单元格 ≥80% 为非数值（如 S16…S4 行）。"""
        if str(row.get(key_col, "")).strip():
            return False
        vals = [
            str(v).strip() for k, v in row.items()
            if k != key_col and str(v).strip() and str(v).strip() not in ("—", "-", "–")
        ]
        if len(vals) < 2:
            return False
        return sum(1 for v in vals if not self._is_num_cell(v)) / len(vals) >= 0.8

    def _clean_rows(self, incoming: list[dict], seen_keys: set, seen_sigs: set) -> list[dict]:
        """对齐 + 丢弃表头残留/脚注/空键/重复行，返回可追加的干净行。"""
        key_col = self._key_col_name()
        col_norms = {norm_col_name(c.name) for c in self.columns}
        # 数值型规格表前提：已有行不足时退用 incoming 判定（首页建表场景）
        numeric_table = self._numeric_dominant(
            self.rows if len(self.rows) >= 4 else incoming)
        out: list[dict] = []
        for row in incoming:
            note = next((str(v).strip() for v in row.values() if is_note_text(v)), None)
            # 单单元格脚注行（如 "a 仅对间断使用有效…"/"b 空载叉车的最高速度。"）：
            # 脚注标记+空格开头不像“注：”可单元格级识别，按行级单单元格规则兜底
            if note is None:
                ne = [str(v).strip() for v in row.values() if str(v).strip()]
                if (
                    len(ne) == 1 and len(ne[0]) >= 8
                    and re.match(r'^[a-zA-Z0-9]{1,2}[\s.)）、]', ne[0])
                ):
                    note = ne[0]
            if note:
                if note not in self.notes:
                    self.notes.append(note)
                continue
            # 多级表头压入 rows 的残留行（如 S16…S4 / SDR33…SDR9 行）：
            # 空主键 + 非主键单元格几乎全非数值，仅在数值型表启用防误伤文本表
            if numeric_table and self._header_residue_row(row, key_col):
                continue
            clean = self._align_row(row)
            kv = norm_col_name(clean.get(key_col, ""))
            if kv in col_norms and kv:
                continue  # 主键=列名：表头残留行
            sig = tuple(clean.get(c.name, "") for c in self.columns)
            if kv and (kv in seen_keys or sig in seen_sigs):
                continue  # 主键/整行重复：跨页合并伪影
            if kv:
                seen_keys.add(kv)
            seen_sigs.add(sig)
            out.append(clean)
        return out

    def merge_table_rows(self, incoming: list[dict]) -> int:
        """跨页续表合并：对齐列 + 清洗后追加行，重建主键索引。返回新增行数。"""
        seen_keys = {norm_col_name(str(r.get(self._key_col_name(), ""))) for r in self.rows}
        seen_keys.discard("")
        seen_sigs = {tuple(str(r.get(c.name, "")) for c in self.columns) for r in self.rows}
        added = self._clean_rows(incoming, seen_keys, seen_sigs)
        self.rows.extend(added)
        if added:
            self.row_index.clear()
            self.build_row_index()
        return len(added)

    def add_continuation_rows(self, raw_rows: list[list]) -> int:
        """跨页续表合并（按单元格顺序位置对齐）。

        续表页与首页在版式坐标上不一定完全对齐（缩进/列宽/起始位置可能不同），
        但单元格顺序是确定的：第 i 个单元格对应第 i 列。因此不做列名映射，
        直接按位置 raw[i] → columns[i] 组装行，再走统一清洗（去脚注/去重）。
        """
        if not self.columns:
            return 0
        col_names = [c.name for c in self.columns]
        incoming: list[dict] = []
        for raw in raw_rows:
            if not isinstance(raw, (list, tuple)):
                continue
            vals = [str(v).strip() for v in raw]
            if not any(vals):
                continue
            # 续表页若重复印有表头行（单元格与列名同位置相同），跳过避免混入数据
            ne_idx = [i for i, v in enumerate(vals) if v]
            if ne_idx and sum(
                1 for i in ne_idx
                if i < len(col_names) and norm_col_name(vals[i]) == norm_col_name(col_names[i])
            ) / len(ne_idx) >= 0.8:
                continue
            row = {c.name: (vals[i] if i < len(vals) else "") for i, c in enumerate(self.columns)}
            incoming.append(row)
        return self.merge_table_rows(incoming)

    # ── 压平多级表头检测与重建 ──
    # VLM 可能把多级表头的组标题行（如"管系列"/"S16…S4"/"标准尺寸比"/"SDR33…"）
    # 全部压平进 header，导致 columns 远宽于数据行、行值整体错位。
    def _data_row_width(self) -> int:
        """统计数据行的众数宽度（仅计非空单元格数 ≥2 的行，排除稀疏伪影行）。"""
        from collections import Counter
        widths: list[int] = []
        for r in self.rows:
            vals = [str(r.get(c.name, "")).strip() for c in self.columns]
            ne = sum(1 for v in vals if v)
            if ne >= 2:
                # 有效宽度 = 最后一个非空单元格的位置 + 1
                last = max((i for i, v in enumerate(vals) if v), default=-1)
                widths.append(last + 1)
        if not widths:
            return 0
        return Counter(widths).most_common(1)[0][0]

    def _column_usage(self) -> tuple[int, int, int]:
        """统计列使用情况，返回 (populated_max_width, dead_cols, ncols)。

        - populated_max_width：所有数据行中「最后一个非空单元格位置+1」的最大值
          （表格实际被数据占据的宽度）；
        - dead_cols：在**任何一行都无非空值**的列数——多级表头被压平时，
          组标题列（如"管系列"/"标准尺寸比"/"公称压力"及其 SDR/压力档位）
          不会分到任何数据，成为死列，这是压平表头最可靠的特征。
        """
        ncols = len(self.columns)
        used = [False] * ncols
        pop_max = 0
        for r in self.rows:
            last = -1
            for i, c in enumerate(self.columns):
                if str(r.get(c.name, "")).strip():
                    used[i] = True
                    last = i
            if last >= 0:
                pop_max = max(pop_max, last + 1)
        dead = sum(1 for u in used if not u)
        return pop_max, dead, ncols

    def is_flattened_header(self) -> bool:
        """检测：多级表头被压平进 columns（组标题列成为无数据"死列"）。

        判据（三者同时满足，避免误伤正常窄表/合并单元格表）：
          1. 列数 ≥4；
          2. 存在成组死列：dead ≥2 且 dead/ncols ≥0.2（被压平的组标题列）；
          3. 列数明显超过实际数据宽度：ncols ≥ populated_max + 2。
        例：GB/T 10002.1 表1 → ncols=26、populated_max=8、dead=18 → 命中。
        """
        pop_max, dead, ncols = self._column_usage()
        if ncols < 4 or pop_max <= 0:
            return False
        return dead >= 2 and (dead / ncols) >= 0.2 and ncols >= pop_max + 2

    def repair_flattened_header(self) -> bool:
        """压平多级表头 best-effort 重建。返回是否发生重建。

        策略（按可靠性排序）：
        1) 行区残留表头行重建：若某数据行的非空单元格几乎都是非数值 token
           （疑似被当成数据行的真实叶级表头），且其有效宽度 = 数据行众数宽度，
           则用该行单元格重建 columns（保留首列 is_key），删除该行。
        2) 无法可靠重建时保持原样（交给定向重解析管线用增强 prompt 重识别）。
        """
        if not self.is_flattened_header():
            return False
        w = self._data_row_width()
        if not w:
            return False
        num_re = re.compile(r'^[+-]?\d+(?:\.\d+)?$')
        for idx, r in enumerate(self.rows):
            vals = [str(r.get(c.name, "")).strip() for c in self.columns]
            ne = [v for v in vals if v]
            if len(ne) < 3 or len(ne) != w:
                continue
            non_numeric = sum(1 for v in ne if not num_re.match(v) and v not in ('—', '-', '–'))
            if non_numeric / len(ne) < 0.8:
                continue
            # 该行疑似真实叶级表头：非数值 token 占绝对多数且宽度与数据行一致
            new_cols = [
                TableColumn(name=v or f"列{i+1}", unit="", is_key=(i == 0))
                for i, v in enumerate(vals[:w])
            ]
            self.columns = new_cols
            del self.rows[idx]
            # 旧行的键名来自压平 columns，无法按名映射；按插入顺序位置重排
            # （dict 保持插入序 = 压平列序，行值本就是按位置落入的，顺序对齐成立）
            rebuilt: list[dict] = []
            for r2 in self.rows:
                pos_vals = [str(v).strip() for v in r2.values()]
                rebuilt.append({
                    c.name: (pos_vals[i] if i < len(pos_vals) else "")
                    for i, c in enumerate(self.columns)
                })
            self.rows = rebuilt
            self.row_index.clear()
            self.build_row_index()
            return True
        return False

    def repair_rows(self) -> int:
        """加载期修复：就地重建 self.rows（对齐/去残留/去重/提取表注）。返回清洗后行数。"""
        old = self.rows
        self.rows = []
        seen_keys: set = set()
        seen_sigs: set = set()
        self.rows = self._clean_rows(old, seen_keys, seen_sigs)
        self.row_index.clear()
        self.build_row_index()
        return len(self.rows)


# ────────────────── Level 2：条款内容 ───────────────────────────────────

@dataclass
class ClauseContent:
    """Level 2 — 条款索引
    Key: (standard_code, clause_id)
    """
    clause_id:      str              # 条款号（"4.3"、"9.4.4"）
    title:          str = ""         # 条款标题
    text:           str = ""         # 条款正文
    page_num:       int = 0          # 起始页码（PDF 顺序页码）
    page_label:     str = ""         # 印刷页码（如 "20"、"III"）
    modality:       str = "SHALL"    # 强制级（SHALL / SHOULD / MAY / SHALL_NOT）
    related_tables:  list[str] = field(default_factory=list)  # 关联表格 ID
    cross_refs:      list[str] = field(default_factory=list)  # 交叉引用（"GB/T 10002.1"）
    hierarchy_path:  str = ""         # 章节路径（"第4章 / 4.3 材料助剂"）
    # ── 章节层级语义（构建后处理 _build_clause_hierarchy 确定性推导）──
    parent_id:       str = ""         # 父章节编号（"6.3.1" 的父为 "6.3"）
    ancestor_titles: list[str] = field(default_factory=list)  # 祖先链标题（["第6章 力学性能", "6.3 冲击性能"]）
    page_image_refs: list[str] = field(default_factory=list)  # 关联页面图片 base64 data URI

    standard_code: str = ""

    def _hierarchy_chain(self) -> str:
        """构建章节层级链文本：祖先链 + 自身，体现小章节隶属大章节的语义。

        优先使用 ancestor_titles（构建期确定性推导）；降级用 hierarchy_path。
        例："第6章 力学性能 > 6.3 冲击性能 > 6.3.1 落锤冲击试验"
        """
        segs: list[str] = []
        for a in (self.ancestor_titles or []):
            a = str(a).strip()
            if a:
                segs.append(a)
        if not segs and self.hierarchy_path:
            segs = [s.strip() for s in self.hierarchy_path.split("/") if s.strip()]
            # hierarchy_path 末段通常为自身，去重避免与下面的 own 重复
            if segs and self.clause_id and segs[-1].startswith(self.clause_id):
                segs = segs[:-1]
        own = f"{self.clause_id} {self.title}".strip()
        if not segs or segs[-1] != own:
            segs.append(own)
        return " > ".join(s for s in segs if s)

    def to_text(self) -> str:
        """序列化为可嵌入的文本段落（注入章节层级链，使嵌入与合成感知大小章节关系）"""
        if self.page_num:
            page_part = f"p.{self.page_num}"
            if self.page_label and self.page_label != str(self.page_num):
                page_part += f" 印刷页{self.page_label}"
            head = f"【{self.standard_code} 条款 {self.clause_id}】{self.title}（{page_part}）"
        else:
            head = f"【{self.standard_code} 条款 {self.clause_id}】{self.title}"
        chain = self._hierarchy_chain()
        if chain:
            head = f"[章节层级 {chain}]\n{head}"
        return f"{head}\n{self.text}"


# ────────────────── Level 3b：图片内容 ───────────────────────────────────

@dataclass
class FigureContent:
    """图片切块 — 由 VLM 生成题注(caption)与内容描述(description)
    Key: (standard_code, figure_id)
    """
    figure_id:   str                  # 图号（"图1"、"Figure 2"）
    caption:     str = ""             # 题注（"图1 管材液压试验装置示意图"）
    description: str = ""             # VLM 生成的图片内容描述
    page_num:    int = 0              # 所在页码（PDF 顺序页码）
    page_label:  str = ""             # 印刷页码
    clause_id:   str = ""             # 就近关联的条款号（"6.3.1"）
    standard_code: str = ""
    image_ref:   str = ""             # 关联页面图片引用（OSS key / base64 data URI，用于溯源）

    def to_text(self) -> str:
        """序列化为可嵌入的文本段落（用于向量库 figure 切块）"""
        if self.page_num:
            page_part = f"p.{self.page_num}"
            if self.page_label and self.page_label != str(self.page_num):
                page_part += f" 印刷页{self.page_label}"
            head = f"【{self.standard_code} 图 {self.figure_id}】{self.caption}（{page_part}）"
        else:
            head = f"【{self.standard_code} 图 {self.figure_id}】{self.caption}"
        body = self.description or ""
        return f"{head}\n{body}" if body else head



# ────────────────── Level 1：文档索引 ────────────────────────────────────

@dataclass
class TOCEntry:
    """目录条目"""
    level:    int    # 层级（0=章, 1=节, 2=子节）
    number:   str    # 编号（"4"、"4.3"）
    title:    str    # 标题
    page_num: int    # 页码


@dataclass
class StructuredStandard:
    """Level 1 — 文档索引
    Key: standard_code
    """
    standard_code: str
    title:         str
    version:       str = ""
    toc:           list[TOCEntry] = field(default_factory=list)
    clauses:       dict[str, ClauseContent] = field(default_factory=dict)   # clause_id → Clause
    tables:        dict[str, StructuredTable] = field(default_factory=dict) # table_id  → Table
    figures:       dict[str, FigureContent] = field(default_factory=dict)   # figure_id → Figure
    page_count:    int = 0
    metadata:      dict[str, str] = field(default_factory=dict)
    category:      str = ""  # 品类（"PVC-U 管材"）
    source_file:   str = ""  # 原始文件名（用于 chunk 标签和溯源）

    def to_text(self) -> str:
        """序列化为可嵌入的摘要段落"""
        lines = [
            f"【标准 {self.standard_code}】{self.title}",
            f"版本：{self.version or '现行'}",
            f"品类：{self.category}",
        ]
        if self.toc:
            lines.append("目录：")
            for entry in self.toc[:20]:
                indent = "  " * entry.level
                lines.append(f"{indent}{entry.number} {entry.title}（p.{entry.page_num}）")
        return "\n".join(lines)


# ────────────────── 属性路由规则 ─────────────────────────────────────────

@dataclass
class AttributeRoute:
    """属性路由规则（AttributeRouteIndex 单条记录）"""
    category:         str                  # 品类关键词（"PVC-U 管材"）
    attr_aliases:     list[str]            # 属性别名列表（["壁厚","公称壁厚","wallThickness"]）
    standard_code:    str                  # 目标标准
    table_id:         str                  # 目标表格
    condition_cols:   list[str]            # 条件列名（["dn"]）
    target_column:    str                  # 目标值列名
    pre_transform:    str = ""             # 前置转换（"pressure_to_sdr"）
    priority:         int = 1              # 优先级（1=最高）

    def matches(self, category: str, attr: str) -> bool:
        cat_ok = category.lower() in self.category.lower() or self.category.lower() in category.lower()
        attr_ok = any(a.lower() == attr.lower() for a in self.attr_aliases)
        return cat_ok and attr_ok


# ────────────────── 检索结果 ─────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """统一检索结果（三层共用）"""
    layer:       str          # 命中层（"L1" / "L2" / "L3" / "fallback"）
    confidence:  float        # 置信度（0-1）
    answer_text: str          # 答案文本
    evidence:    dict = field(default_factory=dict)
    # evidence 结构: {standard_code, clause_id, table_id, page_num, row_id, target_column, value}

    # ── 溯源数据（retrieve() 主入口填充，供 /api/query 同步接口落库使用）──
    # 与流式接口 event_stream 的落库标准对齐：
    #   context    = 送入 LLM 的完整检索上下文（LlmTrace.context）
    #   candidates = 送入 LLM 的编号候选列表（回答中「来源编号：N」的同源体系）
    #   hint       = L1 StructuredHint（构建展示版 evidence 用）
    context:     str = ""
    candidates:  list = field(default_factory=list)
    hint:        object = None

    @property
    def hit(self) -> bool:
        return self.layer != "fallback"


# ────────────────── L1 结构化提示 ────────────────────────────────────────

@dataclass
class StructuredHint:
    """
    Layer 1 产出的结构化提示信息，供 L2/L3 使用。
    L1 不再直接返回最终答案，而是把结构化的推断结果作为辅助信息。
    """
    # Query 理解层提取的基础实体
    standard_code: str | None = None
    # 多标准号场景（如「标准文件：GB/T 276、GB/T 307.1」）：全量标准号列表。
    # 非空且长度>1 时，L2 硬过滤按集合放行，避免仅保留首个标准号。
    standard_codes: list[str] = field(default_factory=list)
    category:      str | None = None
    attr:          str | None = None
    dn:            str | None = None
    series:        str | None = None
    pn:            str | None = None
    intent:        str = "general"

    # L1 结构化查找推断结果
    inferred_clauses: list[str] = field(default_factory=list)   # 推断的相关条款号
    inferred_tables:  list[str] = field(default_factory=list)   # 推断的相关表格号

    # L1 精确查到的内容（供 L3 上下文使用）
    exact_clause_text: str = ""       # 精确查到的条款全文
    exact_table_text:  str = ""       # 精确查到的表格全文
    exact_row_data:    dict = field(default_factory=dict)  # 精确查到的表格行数据
    exact_target_column: str = ""     # 属性路由命中的目标列名
    exact_value:       str = ""       # 属性路由命中的目标值

    # 置信度
    confidence:    float = 0.0
    has_exact_hit: bool = False
    source:        str = ""           # 命中来源描述（如"属性路由"、"条款直查"）

    def add_inferred_clause(self, clause_id: str) -> None:
        if clause_id and clause_id not in self.inferred_clauses:
            self.inferred_clauses.append(clause_id)

    def add_inferred_table(self, table_id: str) -> None:
        if table_id and table_id not in self.inferred_tables:
            self.inferred_tables.append(table_id)

    def allowed_standard_codes(self) -> set[str]:
        """返回允许的标准号集合（用于 L2 硬过滤）。
        多标准号场景返回全量集合；单标准号返回单元素集合；均无则返回空集（不过滤）。"""
        codes = {c for c in (self.standard_codes or []) if c}
        if self.standard_code:
            codes.add(self.standard_code)
        return codes


# ────────────────── PageIndex 知识库 ─────────────────────────────────────

@dataclass
class PageIndexKB:
    """完整知识库（内存态）"""
    documents:       dict[str, StructuredStandard]  = field(default_factory=dict)  # std_code → Standard
    clause_index:    dict[tuple[str,str], ClauseContent] = field(default_factory=dict)
    table_index:     dict[tuple[str,str], StructuredTable] = field(default_factory=dict)
    figure_index:    dict[tuple[str,str], FigureContent] = field(default_factory=dict)
    attribute_routes: list[AttributeRoute] = field(default_factory=list)
    cross_refs:      dict[tuple[str,str], list[tuple[str,str]]] = field(default_factory=dict)
    # 表格 → 引用该表格的条款（在 load_kb 后处理中构建）
    clause_table_index: dict[tuple[str,str], list[str]] = field(default_factory=dict)

    # ── 多级索引（Task 4 新增）──
    # 四级目录路径 → standard_code 列表，如 "泵、阀及管路/塑料管材管件/PVC给水管材管件/PVC给水管"
    category_index: dict[str, list[str]] = field(default_factory=dict)
    # 关键词 → [(std_code, clause_id/table_id), ...]
    # None 表示尚未构建（延迟加载，首次 BM25 查询时按需构建）
    keyword_index:  dict[str, list[tuple[str, str]]] | None = field(default=None)
    # 品类+属性 → 路由规则（自动推断 + 人工规则）
    attr_route_index: dict[str, AttributeRoute] = field(default_factory=dict)

    def add_standard(self, std: StructuredStandard) -> None:
        self.documents[std.standard_code] = std
        for cid, clause in std.clauses.items():
            self.clause_index[(std.standard_code, cid)] = clause
        for tid, table in std.tables.items():
            self.table_index[(std.standard_code, tid)] = table
        for fid, figure in getattr(std, "figures", {}).items():
            self.figure_index[(std.standard_code, fid)] = figure

    def find_route(self, category: str, attr: str) -> AttributeRoute | None:
        # 优先查自动构建的 attr_route_index
        key = _route_key(category, attr)
        if key in self.attr_route_index:
            return self.attr_route_index[key]
        # 回退到人工 attribute_routes 列表（L1-1：品类归一化展开）
        from knowledge_base.attribute_route import _expand_category
        categories = _expand_category(category)
        candidates = [r for r in self.attribute_routes if any(r.matches(c, attr) for c in categories)]
        return min(candidates, key=lambda r: r.priority) if candidates else None


def _route_key(category: str, attr: str) -> str:
    """生成 attr_route_index 的键"""
    return f"{category.strip().lower()}::{attr.strip().lower()}"
