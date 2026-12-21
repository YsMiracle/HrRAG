# -*- coding: utf-8 -*-
"""
图谱统计快速读取 —— 概况秒出，不加载完整图谱
═══════════════════════════════════════════════════════════════════
/graph/status 原实现每次 json.load 整份图谱文件（v3 208 万行 / v4
839 万行，冷读数十秒），导致前端"图谱浏览"顶部概况长时间显示 0。

本模块只取 stats 字段，三级加速：
  1. 进程内缓存：key=(路径, mtime, size)，命中零 IO；
  2. sidecar 文件：<图谱路径>.stats.json，构建保存 / 云端恢复时
     顺手写入（几 KB），命中只读小文件；
  3. 尾段提取：stats 是 save_json 写入的最后一个顶层键，读文件
     末尾一小段即可用 raw_decode 解析出来，无需整文件 json.load；
     提取成功后回写 sidecar，后续请求走第 2 级。

全部失败时返回 None，调用方降级回原有整文件读取逻辑。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# 尾段读取窗口：stats 含类型分布 / Top-20 度数节点，通常几 KB；
# 512KB 足够覆盖极端情况，又远小于整文件（数百 MB）
_TAIL_WINDOW = 512 * 1024

# 进程内缓存：path -> (mtime, size, stats)
_stats_cache: dict[str, tuple[float, int, dict]] = {}


def _sidecar_path(graph_path: str | Path) -> str:
    return str(graph_path) + ".stats.json"


def write_stats_sidecar(graph_path: str | Path, stats: dict) -> None:
    """写入 stats sidecar（构建保存 / 云端恢复后调用）。失败静默忽略。"""
    try:
        st = os.stat(graph_path)
        payload = {"mtime": st.st_mtime, "size": st.st_size, "stats": stats}
        tmp = _sidecar_path(graph_path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, _sidecar_path(graph_path))
        _stats_cache[str(graph_path)] = (st.st_mtime, st.st_size, stats)
    except Exception as e:
        logger.debug(f"[graph-overview] stats sidecar 写入失败（忽略）: {e}")


def _valid_stats(obj: object) -> bool:
    return isinstance(obj, dict) and "total_nodes" in obj and "total_edges" in obj


def _extract_stats_from_tail(graph_path: str | Path, size: int) -> dict | None:
    """从文件尾段提取最后一个顶层 stats 对象（raw_decode，免整文件解析）。"""
    try:
        with open(graph_path, "rb") as f:
            if size > _TAIL_WINDOW:
                f.seek(size - _TAIL_WINDOW)
            tail = f.read().decode("utf-8", errors="ignore")
        decoder = json.JSONDecoder()
        # 从右往左找 "stats" 键：最后一个通常就是顶层 stats；
        # 若节点文本里恰好出现同名串，解析/校验失败则继续向前找
        idx = tail.rfind('"stats"')
        while idx >= 0:
            brace = tail.find("{", idx + 7)
            if brace >= 0:
                try:
                    obj, _ = decoder.raw_decode(tail[brace:])
                    if _valid_stats(obj):
                        return obj
                except ValueError:
                    pass
            idx = tail.rfind('"stats"', 0, idx)
    except Exception as e:
        logger.debug(f"[graph-overview] 尾段提取 stats 失败: {e}")
    return None


def read_graph_stats_fast(graph_path: str | Path) -> dict | None:
    """快速读取图谱 stats；失败返回 None（调用方降级整文件读取）。"""
    key = str(graph_path)
    try:
        st = os.stat(graph_path)
    except OSError:
        return None

    # 1) 进程内缓存
    hit = _stats_cache.get(key)
    if hit is not None and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]

    # 2) sidecar 小文件
    try:
        with open(_sidecar_path(graph_path), "r", encoding="utf-8") as f:
            payload = json.load(f)
        if (
            isinstance(payload, dict)
            and payload.get("mtime") == st.st_mtime
            and payload.get("size") == st.st_size
            and _valid_stats(payload.get("stats"))
        ):
            stats = payload["stats"]
            _stats_cache[key] = (st.st_mtime, st.st_size, stats)
            return stats
    except (OSError, ValueError):
        pass

    # 3) 尾段提取 + 回写 sidecar
    stats = _extract_stats_from_tail(graph_path, st.st_size)
    if stats is not None:
        _stats_cache[key] = (st.st_mtime, st.st_size, stats)
        write_stats_sidecar(graph_path, stats)
        return stats
    return None