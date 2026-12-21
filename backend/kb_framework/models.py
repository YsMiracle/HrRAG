"""
知识库构建框架数据模型
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields, MISSING
from pathlib import Path
from typing import Any

import logging

logger = logging.getLogger(__name__)


@dataclass
class StandardEntry:
    """
    单条标准注册信息。
    对应源文件目录中的四级目录结构：
      level1 / level2 / level3 / level4 / 标准文件.pdf
    """
    file_path:     str   # 相对项目根目录的路径（如 data/standards/...）
    standard_code: str   # 标准号，如 "GB/T 10002.1-2023"
    title:         str   # 标准标题
    level1:        str   # 一级目录
    level2:        str   # 二级目录
    level3:        str   # 三级目录
    level4:        str   # 四级目录
    category:      str = ""  # 品类（可由层级映射或人工标注）
    file_hash:     str = ""  # md5，用于增量检测
    file_size:     int = 0
    status:        str = "pending"  # pending / built / failed
    last_built:    str = ""         # ISO 格式时间
    error_msg:     str = ""         # 构建失败信息
    aliases:       list[dict] = field(default_factory=list)  # 重复文件映射关系
    # OSS 批量导入条目：源文件在云端（签名链接），本地仅在构建期间暂存。
    # sync_registry 扫描不到本地源文件属正常状态，需凭此字段保留条目
    oss_url:       str = ""
    uploaded_at:   str = ""         # 上传时间（ISO 格式，列表按此排序）
    # 归属库标记：条目所属知识库 id（与存储 suffix 同源）。用于跨库污染防护——
    # 加载/合并时丢弃「已标记且不等于本库」的条目，杜绝异库条目被并集永久固化。
    # 历史条目为空（未标记），加载时保留（避免还原前误删），由还原脚本统一补章。
    kb_id:         str = ""
    updated_at:    str = ""         # 最近写入时间（ISO 格式，供删除墓碑 ts 比较）

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StandardEntry":
        """反序列化：缺失字段自动补默认值（兼容旧注册表/云端占位条目/不完整数据）。

        必填字段（file_path/standard_code/title/level1-4）缺失时按注解类型
        给空值兜底，不再抛 TypeError；未知字段天然被过滤（只取已知字段）。
        """
        prepared: dict[str, Any] = {}
        for f in fields(cls):
            if f.name in d:
                prepared[f.name] = d[f.name]
            elif f.default is not MISSING:
                prepared[f.name] = f.default
            elif f.default_factory is not MISSING:  # type: ignore[misc]
                prepared[f.name] = f.default_factory()  # type: ignore[misc]
            else:
                ann = str(f.type)
                prepared[f.name] = [] if "list" in ann else ("" if "str" in ann else 0)
        return cls(**prepared)

    @property
    def absolute_path(self) -> Path:
        """返回文件绝对路径"""
        return Path(self.file_path).resolve()

    @property
    def hierarchy_path(self) -> str:
        """返回层级路径，如 "泵、阀及管路/塑料管材管件/PVC给水管材管件/PVC给水管"""
        return "/".join(filter(None, [self.level1, self.level2, self.level3, self.level4]))


@dataclass
class SourceRegistry:
    """标准注册表：管理所有待构建/已构建的标准条目"""
    entries: list[StandardEntry] = field(default_factory=list)
    version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SourceRegistry":
        return cls(
            version=d.get("version", "1.0"),
            entries=[StandardEntry.from_dict(e) for e in d.get("entries", [])],
        )

    def by_standard_code(self, standard_code: str) -> StandardEntry | None:
        for e in self.entries:
            if e.standard_code == standard_code:
                return e
        return None

    def by_hierarchy(self, level1: str = "", level2: str = "", level3: str = "", level4: str = "") -> list[StandardEntry]:
        result = []
        for e in self.entries:
            if level1 and e.level1 != level1:
                continue
            if level2 and e.level2 != level2:
                continue
            if level3 and e.level3 != level3:
                continue
            if level4 and e.level4 != level4:
                continue
            result.append(e)
        return result

    def by_category(self, category: str) -> list[StandardEntry]:
        return [e for e in self.entries if e.category == category]

    def add_or_update(self, entry: StandardEntry) -> None:
        """按 standard_code 去重更新；重复文件记录为 alias，不重复建库"""
        for i, e in enumerate(self.entries):
            if e.standard_code == entry.standard_code:
                # 已存在：记录别名，保留首次出现的主文件
                alias = {
                    "file_path": entry.file_path,
                    "hierarchy_path": entry.hierarchy_path,
                    "file_hash": entry.file_hash,
                    "file_size": entry.file_size,
                }
                e.aliases.append(alias)
                logger.info(
                    f"标准 {entry.standard_code} 存在重复文件，记录为别名："
                    f"{entry.file_path}（主文件：{e.file_path}）"
                )
                return
        self.entries.append(entry)

    def list_hierarchy(self) -> dict[str, Any]:
        """返回层级树状结构"""
        tree: dict = {}
        for e in self.entries:
            node = tree
            for level in [e.level1, e.level2, e.level3, e.level4]:
                if not level:
                    continue
                if level not in node:
                    node[level] = {}
                node = node[level]
            node.setdefault("__standards", []).append(e.standard_code)
        return tree
