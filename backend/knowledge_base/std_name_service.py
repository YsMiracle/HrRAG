# -*- coding: utf-8 -*-
"""
标准全名服务（std_name_service）
──────────────────────────────────────────────────────────────────────
需求：回答最后一步检索「标准编号 → 完整标准名」映射，把回答中提及的标准编号
替换为完整形式，如：

    GB/T 10002.1-2023  →  GB/T 10002.1-2023《给水用硬聚氯乙烯（PVC-U）管材》

标准全名来源：每个标准 PDF 封面页文本（构建时作为 title="封面" 的独立 clause 入库）。
提取优先级：
  1. 封面文本中的书名号《…》内容；
  2. 封面文本中「标准编号行」之后的中文名称块（支持多行拼接，如
     "公共信息图形符号\n第 3 部分：客运货运符号"）；
  3. StructuredStandard.title（当其为真实标准名而非纯文件名时兜底）。

缓存：进程级 TTL（默认 300s），KB 重建/重载后可调用 invalidate() 强制刷新。
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Optional

logger = logging.getLogger("HrRAG.std_name_service")

# ── 标准编号形态（宽松匹配，支持 GB/T、GB_T、GB_T_、GB 25462、JB/T 等）──
# 统一归一化：大写、去空格/下划线/斜杠、长横线→短横线
# 前缀组：GB/T、GB_T_、GB_T、GBT、GB（T 可能出现在斜杠/下划线前后或被字母组吞掉）
# 注意：正则用字符串拼接而非 f-string——f-string 会把 {4} 等量词花括号当作格式占位符
_STD_PREFIX = r'[A-Z]{1,6}(?:\s*[/_]\s*T\s*[/_]?\s*|T\s*[/_]\s*|\s*)?'
# 注意：前后断言仅排除字母/数字/下划线（防 GBT、GB/T… 前缀粘连误匹配），
# 不排除中文——回答中“根据GB/T…”“…2023的规定”等紧邻中文的编号也必须命中
_STD_CODE_RE = re.compile(
    r'(?<![A-Za-z0-9_《（])' + _STD_PREFIX +
    r'(\d+(?:\.\d+)*)\s*([—\-–])\s*(\d{4})(?![A-Za-z0-9》）])',
    re.IGNORECASE,
)
# 无年份的标准编号（GB/T 10002.1、JB/T 47019 等）
_STD_CODE_NOYEAR_RE = re.compile(
    r'(?<![A-Za-z0-9_《（])' + _STD_PREFIX +
    r'(\d+(?:\.\d+)*)(?![A-Za-z0-9》）\d])',
    re.IGNORECASE,
)

# 封面文本中的书名号
_BOOK_RE = re.compile(r'《([^》]{2,80})》')

# 封面中的标准编号行（如 "GB/T 10002.1—2023"、"GB 25462—2010"）
_STD_LINE_RE = re.compile(
    r'^' + _STD_PREFIX + r'\d+(?:\.\d+)*\s*[—\-–]\s*\d{4}$',
    re.IGNORECASE,
)
# 名称块终止标志（遇到即停止收集）
_NAME_STOP_RE = re.compile(
    r'^\d{4}-\d{2}|\d{4}-\d{2}-\d{2}|发布|实施|ICS|CCS|中华人民共和国|'
    r'[\u4e00-\u9fff]{0,4}\s*发布|印刷|[A-Za-z]{4,}',
)
# "代替 GB/T xxx—yyyy" 行：跳过（不收集也不终止，名称在其后）
_NAME_SKIP_RE = re.compile(
    r'^代替\s+' + _STD_PREFIX + r'\d+(?:\.\d+)*\s*[—\-–]\s*\d{4}',
    re.IGNORECASE,
)


def normalize_code(code: str) -> str:
    """归一化标准编号：大写、去空格/下划线/斜杠、长横线→短横线。
    如 "GB_T_10002.1-2023" / "GB/T 10002.1—2023" → "GBT10002.1-2023"
    """
    s = code.upper().replace("_", "").replace("/", "").replace(" ", "")
    return s.replace("—", "-").replace("–", "-")


def _extract_name_from_cover(text: str) -> str:
    """从封面 clause 文本提取中文标准名"""
    if not text:
        return ""
    # 1. 书名号优先
    m = _BOOK_RE.search(text)
    if m:
        name = m.group(1).strip()
        if name:
            return name
    # 2. 编号行之后的中文名称块
    lines = [ln.strip() for ln in text.splitlines()]
    for i, ln in enumerate(lines):
        if not _STD_LINE_RE.match(ln):
            continue
        name_lines: list[str] = []
        for nxt in lines[i + 1:]:
            if _NAME_SKIP_RE.match(nxt):
                continue
            if not nxt:
                if name_lines:
                    break  # 已收集名称后的空行 → 结束
                continue    # 名称前的空行 → 跳过
            if _NAME_STOP_RE.match(nxt):
                break
            name_lines.append(nxt)
            if len(name_lines) >= 3:  # 最多取 3 行（名称通常 ≤2 行）
                break
        if name_lines:
            name = " ".join(name_lines).strip(" \t。；;")
            if name:
                return name
    return ""


def _looks_like_real_name(title: str, code: str) -> bool:
    """判断 title 是否为真实标准名（而非纯文件名形态）"""
    if not title:
        return False
    norm_title = normalize_code(title)
    norm_code = normalize_code(code)
    if norm_title == norm_code:
        return False  # title 就是编号本身
    if norm_code in norm_title:
        return False  # title 包含编号（文件名形态）
    return len(title) >= 4


class _StdNameService:
    def __init__(self, ttl: float = 300.0):
        self.ttl = ttl
        self._map: Optional[dict[str, str]] = None
        self._built_at: float = 0.0
        self._lock = threading.Lock()  # 双检锁：启动预热与首个查询并发时只构建一次

    def invalidate(self) -> None:
        with self._lock:
            self._map = None
            self._built_at = 0.0

    def _ensure(self) -> dict[str, str]:
        if self._map is not None and (time.time() - self._built_at) < self.ttl:
            return self._map
        with self._lock:
            if self._map is not None and (time.time() - self._built_at) < self.ttl:
                return self._map
            self._build()
        return self._map

    def _build(self) -> None:
        try:
            from retrieval.retriever import get_kb
            kb = get_kb()
            result: dict[str, str] = {}
            docs = getattr(kb, "documents", {}) or {}
            for code, std in docs.items():
                name = ""
                # 优先封面 clause
                for cl in (getattr(std, "clauses", {}) or {}).values():
                    if (cl.title or "") == "封面":
                        name = _extract_name_from_cover(cl.text)
                        if name:
                            break
                # 兜底 title
                if not name and _looks_like_real_name(getattr(std, "title", ""), code):
                    name = std.title.strip()
                if not name:
                    continue
                norm = normalize_code(code)
                result[norm] = name
            self._map = result
            self._built_at = time.time()
            logger.info(f"[std_name] 标准全名映射已构建: {len(result)} 份标准")
        except Exception as e:
            logger.warning(f"[std_name] 标准全名映射构建失败（降级不替换）: {e}")
            self._map = {}
            self._built_at = time.time()

    def full_name_of(self, code: str) -> str:
        """返回完整标准名（编号《名称》）；无映射时返回原编号"""
        norm = normalize_code(code)
        name = self._ensure().get(norm)
        if not name:
            return code
        # 原文若已带书名号则不再重复追加
        if "《" in code or code.endswith("》"):
            return code
        return f"{code}《{name}》"

    def replace(self, text: str) -> tuple[str, dict[str, str]]:
        """替换回答中出现的标准编号为完整标准名。

        返回 (替换后文本, 本次实际使用的映射 {norm_code: 完整名})
        """
        if not text:
            return text, {}
        mapping = self._ensure()
        if not mapping:
            return text, {}
        used: dict[str, str] = {}

        def _sub(m: re.Match) -> str:
            raw = m.group(0)
            # 编号后紧跟书名号（已标注完整名）→ 不重复追加
            end = m.end()
            if text[end:end + 1] == "《":
                return raw
            norm = normalize_code(raw)
            name = mapping.get(norm)
            if not name:
                return raw
            full = f"{raw}《{name}》"
            used[norm] = full
            return full

        out = _STD_CODE_RE.sub(_sub, text)
        # 无年份编号：仅当该编号未以完整形式出现时再处理（防止重复追加）
        if not _STD_CODE_RE.search(out):
            out2 = _STD_CODE_NOYEAR_RE.sub(_sub, out)
            if out2 != out:
                out = out2
        return out, used


_service: Optional[_StdNameService] = None


def get_service() -> _StdNameService:
    global _service
    if _service is None:
        _service = _StdNameService()
    return _service


def invalidate() -> None:
    """KB 重建/重载后调用，强制刷新标准名映射"""
    get_service().invalidate()


def full_name_of(code: str) -> str:
    return get_service().full_name_of(code)


def replace_std_codes(text: str) -> tuple[str, dict[str, str]]:
    return get_service().replace(text)
