"""
标准源文件注册表管理：
- 扫描 source/standards 目录
- 从路径提取四级目录
- 推断标准号、标题、品类
- 加载/保存注册表
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Iterable

from .models import StandardEntry, SourceRegistry

logger = logging.getLogger(__name__)

# 支持的源文件格式
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".doc"}

# 标准号基础前缀（与 /T 组合使用）
BASE_PREFIXES = [
    "GB", "CJ", "CJJ", "JG", "QB", "HG", "MT", "SY", "AQ",
    "DL", "JB", "JC", "QJ", "SJ", "TB", "YB", "YS", "HJ",
    "NB", "NY", "QC", "SH", "SL", "SN", "XF",
    # 补充：历史 infer bug 中因前缀缺失被兜底错标为 GB/T 的常见行业标准
    "YD", "SC", "JY", "QX", "HB", "GA", "JT", "WS", "YY",
    "CB", "MH", "TD", "EJ", "LD", "WH", "JR", "YZ", "CY",
]

# 用于正则的标准号前缀模式（同时匹配 X 与 X/T）
PREFIX_PATTERN = "|".join([p for p in BASE_PREFIXES] + [p + "/T" for p in BASE_PREFIXES])


def _md5_file(path: Path) -> str:
    """计算文件 md5"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_levels(relative: Path) -> tuple[str, str, str, str]:
    """
    从相对路径提取四级目录。
    支持两种根目录：
      - dataset/level1/level2/level3/level4/file.pdf
      - data/standards/level1/level2/level3/level4/file.pdf
    若层级不足，后续为空字符串。
    """
    parts = list(relative.parts)
    # 去掉开头的 dataset 或 data/standards
    if parts and parts[0] == "dataset":
        parts = parts[1:]
    elif len(parts) >= 2 and parts[0] == "data" and parts[1] == "standards":
        parts = parts[2:]
    # 最后一个是文件名
    if parts:
        parts = parts[:-1]

    levels = ["", "", "", ""]
    for i, p in enumerate(parts[:4]):
        levels[i] = p
    return tuple(levels)  # type: ignore[return-value]


def _normalize_prefix(name: str) -> str:
    """
    归一化标准号前缀写法：
      - GBT / GB-T -> GB/T
      - DL T / DL-T -> DL/T
      - DB13 T / DB13-T -> DB13/T
    """
    s = name.upper()
    # 下划线分隔的前缀（GB_T / YD_T / JB_T / GB_Z）→ 斜杠写法，统一后续匹配。
    # 历史 bug：OSS 文件名多用下划线（YD_T 3862-2021.pdf），旧逻辑不识别下划线，
    # 导致前缀匹配全部失败、落到兜底被错标为 GB/T。
    s = re.sub(r'\b([A-Z]{2,5})_([TZ])\b', r'\1/\2', s)
    # GB 特例
    s = re.sub(r'\bGBT\b', 'GB/T', s)
    s = re.sub(r'\bGB-T\b', 'GB/T', s)
    # 地方标准 DBxx T / DBxx-T -> DBxx/T
    s = re.sub(r'\b(DB\d{2})\s*[+\-/]?\s*T\b', r'\1/T', s)
    # 通用前缀 X T / X-T -> X/T
    s = re.sub(rf'\b({"|".join(BASE_PREFIXES)})\s*[+\-/]?\s*T\b', r'\1/T', s)
    return s


def infer_standard_code(name: str) -> str:
    """
    从文件名推断标准号。
    支持：
      - GB/T 10002.1-2023、GBT 10002.1-2023、GB T 10002.1-2023
      - DL/T 802.3-2007、DL T 802.3-2007
      - DB13/T 950-2008、DB13 T 950-2008
      - XF 305-2001
      - ASME B18.21.1-1999、ASTM F436-1985、ISO 9001-2015、JIS B 2401-2012 等国际标准
      - 带 OSS 时间戳前缀/下划线分隔的文件名（1790079253896_DIN_929-2000_.pdf、JB_T 13915-2020）
    """
    # 入口清洗：去扩展名、剥离开头 OSS 时间戳前缀（≥10 位数字+分隔符）、
    # 下划线转空格（JB_T → JB T 后续由 _normalize_prefix 归一为 JB/T；
    # DIN_929 → DIN 929）、压缩空白并去首尾分隔符。
    # 历史 bug：不剥时间戳会把时间戳数字当编号（1790079253896_… → 17900）；
    # 不转下划线会使 DIN_929 等国际前缀无法在开头被通用分支匹配。
    s = (name or "").strip()
    s = re.sub(r"(?i)\.(pdf|ofd|docx?|txt)$", "", s)
    s = re.sub(r"^\d{10,}[\s_\-]+", "", s)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" .-")

    normalized = _normalize_prefix(s)

    # 匹配 "PREFIX(/T) NUMBER" 或 "DBxx(/T) NUMBER"
    m = re.search(
        rf'\b({PREFIX_PATTERN}|DB\d{{2}}|DB\d{{2}}/T)\s*(\d{{1,5}}(?:\.\d+)?(?:-\d{{4}})?)',
        normalized,
    )
    if m:
        prefix = m.group(1)
        # 再次确保 GBT/GB-T 被转换
        if prefix in ("GBT", "GB-T"):
            prefix = "GB/T"
        return f"{prefix} {m.group(2)}"

    # 通用标准号：从文件名开头匹配 ASCII 字母数字序列（含空格、点、连字符、斜杠）
    # 匹配 ASME B18.21.1-1999, ASTM F436-1985, BS EN 14399-6-2005, ISO 9001-2015 等
    m = re.match(r'([A-Za-z0-9.\-/ ]+)', s)
    if m:
        candidate = m.group(1).strip()
        # 必须同时包含字母和数字
        if re.search(r'[A-Za-z]', candidate) and re.search(r'\d', candidate):
            # 去除尾部可能混入的单个字母（来自中文标题中的英文字符）
            candidate = re.sub(r'\s+[A-Za-z]$', '', candidate)
            return re.sub(r'\s+', ' ', candidate)

    # 兜底：捕获「真实字母前缀 + 编号」，保留原前缀（下划线视为斜杠），
    # 绝不臆造 GB/T。历史 bug：此处固定返回 f"GB/T {编号}"，导致 YD/T、JB/T、
    # TB/T、SC/T、NB/T、GB/Z 等非 GB 标准全部被错标为 GB/T（本次修复）。
    m = re.match(
        r'\s*([A-Za-z]{1,6}(?:[/_\-][A-Za-z])?)[\s_/\-]*(\d{1,5}(?:\.\d+)?(?:-\d{4})?)',
        s,
    )
    if m:
        prefix = m.group(1).replace("_", "/").upper()
        return f"{prefix} {m.group(2)}"

    return s or name


def _clean_title(name: str) -> str:
    """从文件名提取标题（去掉标准号和多余空格）"""
    title = Path(name).stem
    # 支持所有标准前缀（含 DBxx 地方标准）
    prefix_pattern = "|".join([
        r"GB/T", r"GBT", r"GB-T", r"GB",
        r"CJ/T", r"CJT", r"CJJ", r"CJ",
        r"JG/T", r"JGT", r"JG",
        r"QB/T", r"QBT", r"QB",
        r"HG/T", r"HGT", r"HG",
        r"MT/T", r"MTT", r"MT",
        r"SY/T", r"SYT", r"SY",
        r"AQ/T", r"AQT", r"AQ",
        r"DL/T", r"DLT", r"DL",
        r"JB/T", r"JBT", r"JB",
        r"DB\d{2}/T", r"DB\d{2}T", r"DB\d{2}",
        r"JC/T", r"JCT", r"JC",
        r"QJ/T", r"QJT", r"QJ",
        r"SJ/T", r"SJT", r"SJ",
        r"TB/T", r"TBT", r"TB",
        r"YB/T", r"YBT", r"YB",
        r"YS/T", r"YST", r"YS",
        r"HJ/T", r"HJT", r"HJ",
        r"NB/T", r"NBT", r"NB",
        r"NY/T", r"NYT", r"NY",
        r"QC/T", r"QCT", r"QC",
        r"SH/T", r"SHT", r"SH",
        r"SL/T", r"SLT", r"SL",
        r"SN/T", r"SNT", r"SN",
        r"XF",
    ])
    title = re.sub(rf'({prefix_pattern})\s*[+\-/]?\s*\d{4,5}(?:\.\d+)?(?:-\d{4})?', '', title, flags=re.IGNORECASE)
    # 去掉前导空格、多余空格
    title = title.strip()
    title = re.sub(r'\s+', ' ', title)
    return title


def _infer_category(levels: tuple[str, str, str, str]) -> str:
    """根据四级目录推断品类：优先使用最深层级目录名"""
    for level in reversed(levels):
        if level:
            return level
    return ""


def _should_skip_file(path: Path) -> bool:
    """跳过临时文件、锁文件、隐藏文件"""
    name = path.name
    # Word / Office 锁文件
    if name.startswith("~$"):
        return True
    # 隐藏文件（Unix / macOS）
    if name.startswith("."):
        return True
    # 常见临时文件后缀
    if path.suffix.lower() in {".tmp", ".temp", ".lock", ".bak", ".old"}:
        return True
    return False


def _looks_like_standard(name: str) -> bool:
    """判断文件名是否像标准文件（字母+数字组合前缀即为标准号）"""
    # 以 2+ 字母开头且含数字的组合即为标准号
    if re.match(r'[A-Za-z]{2,}', name) and re.search(r'\d', name):
        return True
    # 纯数字编号 + 年份
    if re.search(r'\d{4,6}(?:\.\d+)?-\d{4}', name):
        return True
    return False


def scan_source_dir(
    source_dir: Path,
    supported_suffixes: Iterable[str] | None = None,
) -> SourceRegistry:
    """
    扫描源文件目录，生成 SourceRegistry。
    """
    if supported_suffixes is None:
        supported_suffixes = SUPPORTED_SUFFIXES

    registry = SourceRegistry()
    source_dir = source_dir.resolve()

    if not source_dir.exists():
        logger.warning(f"源文件目录不存在：{source_dir}")
        return registry

    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in supported_suffixes:
            continue
        if _should_skip_file(path):
            logger.debug(f"跳过临时文件：{path}")
            continue
        if not _looks_like_standard(path.name):
            logger.debug(f"跳过非标准文件：{path.name}")
            continue

        # 使用绝对路径存储，避免跨目录导入问题
        abs_path = path.resolve()
        rel_path = path.relative_to(source_dir)
        levels = _extract_levels(rel_path)

        standard_code = infer_standard_code(path.name)
        title = _clean_title(path.name)
        category = _infer_category(levels)

        entry = StandardEntry(
            file_path=str(abs_path).replace("\\", "/"),
            standard_code=standard_code,
            title=title,
            level1=levels[0],
            level2=levels[1],
            level3=levels[2],
            level4=levels[3],
            category=category,
            file_hash=_md5_file(path),
            file_size=path.stat().st_size,
        )
        registry.add_or_update(entry)
        logger.debug(f"扫描到标准：{standard_code} -> {rel_path}")

    logger.info(f"扫描完成：{len(registry.entries)} 份标准文件（含重复别名）")
    return registry


def load_registry(path: Path) -> SourceRegistry:
    """从 JSON 加载注册表"""
    if not path.exists():
        return SourceRegistry()
    data = json.loads(path.read_text(encoding="utf-8"))
    return SourceRegistry.from_dict(data)


def load_registry_kv_first(path: Path) -> SourceRegistry:
    """加载注册表（应用库 KV 优先，本地文件降级）。

    多端共享场景（本地开发 / K8s 容器），本地 registry 文件可能落后于
    应用库 KV（容器重启丢失文件、其他端上传未同步等）。以 KV 为准加载，
    避免后续 sync_registry 以旧文件为 existing 基础丢弃云端条目。
    """
    kv_data = None
    try:
        from app.kb_meta_kv import kv_load, get_kv_key_registry
        kv_data = kv_load(get_kv_key_registry())
    except Exception:
        pass
    if kv_data and kv_data.get("entries"):
        # KV 数据回种本地文件（保持文件与 KV 一致，供子进程/降级场景使用）
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(kv_data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        return SourceRegistry.from_dict(kv_data)
    return load_registry(path)


def _current_kb_id() -> str:
    """当前作用域 kb_id（活跃库）；取不到时返回空串（不落章，交由还原脚本补齐）。"""
    try:
        from app import kb_registry
        return kb_registry.get_active_id() or ""
    except Exception:
        return ""


def _stamp_owner_kb(registry: SourceRegistry) -> None:
    """为未标记归属库的条目落当前作用域 kb_id 章（幂等：已标记的保留）。

    仅对空 kb_id 条目补章，避免把异库条目错误改写为本库。历史污染条目由
    还原脚本统一重判归属，此处不做强制覆盖。
    """
    kb_id = _current_kb_id()
    if not kb_id:
        return
    for e in registry.entries:
        if not getattr(e, "kb_id", ""):
            e.kb_id = kb_id


def save_registry(registry: SourceRegistry, path: Path) -> None:
    """保存注册表到 JSON（本地文件 + 应用库 KV 双写，多端同步）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    _stamp_owner_kb(registry)  # 落归属库章（跨库污染防护）
    data = registry.to_dict()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    # KV 双写：失败仅告警（应用库不可用时降级为仅本地文件）
    try:
        from app.kb_meta_kv import kv_save, get_kv_key_registry
        kv_save(get_kv_key_registry(), data)
    except Exception as e:
        logger.warning(f"[kb-meta-kv] registry 镜像写入应用库失败（仅本地文件生效）: {e}")
    logger.info(f"注册表已保存：{path}（{len(registry.entries)} 条）")


def sync_registry(
    source_dir: Path,
    registry_path: Path,
) -> SourceRegistry:
    """
    同步注册表：扫描源目录，与已有注册表合并，保留已有条目的状态/构建信息。

    - existing 基础取应用库 KV 优先（load_registry_kv_first）：容器重启/
      多端场景本地文件可能落后，以 KV 为准避免云端条目丢失。
    - 云端条目（oss_url 非空）源文件在 OSS，本地目录扫描不到是正常状态，原样保留；
    - 有构建历史的条目（last_built 非空）同样保留——曾真实进入知识库的文档，
      不因本地无源文件被目录扫描静默丢弃；
    - 新上传条目（uploaded_at 非空或本地源文件仍存在）同样保留——否则首次构建
      期间（last_built 尚空、OSS 持久化可能失败）条目会被整条丢弃，
      导致文档列表丢失文档大小/创建日期等字段（历史 bug）。
    """
    existing = load_registry_kv_first(registry_path)
    scanned = scan_source_dir(source_dir)

    # 保留已有条目的构建状态
    existing_map = {e.standard_code: e for e in existing.entries}

    for entry in scanned.entries:
        old = existing_map.get(entry.standard_code)
        if old:
            # 文件内容变化时重置状态
            if old.file_hash != entry.file_hash:
                entry.status = "pending"
                entry.last_built = ""
                entry.error_msg = ""
                logger.info(f"文件变更：{entry.standard_code}")
            else:
                entry.status = old.status
                entry.last_built = old.last_built
                entry.error_msg = old.error_msg
                entry.category = old.category or entry.category
                entry.title = old.title or entry.title

    # 云端/已构建/新上传条目扫描不到不丢：未被扫描覆盖的条目原样保留
    scanned_codes = {e.standard_code for e in scanned.entries}
    kept = 0
    for code, old in existing_map.items():
        if code not in scanned_codes and (
            old.oss_url or old.last_built or old.uploaded_at
            or (old.file_path and Path(old.file_path).exists())
        ):
            scanned.entries.append(old)
            kept += 1
    if kept:
        logger.info(f"保留 {kept} 条云端/已构建/新上传条目（本地无源文件，不受目录扫描影响）")

    save_registry(scanned, registry_path)
    return scanned
