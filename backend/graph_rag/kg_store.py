"""
知识图谱存储模块
================
KnowledgeGraph 类封装 NetworkX 图，提供：
- 节点/边的增删查
- 多跳邻居遍历
- 社区检测
- JSON 持久化（保存/加载）
- 统计信息
"""
from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)

# ── 文档级节点归一化 ──────────────────────────────────────────────────────
# 历史上同一"标准文档"概念存在多种节点类型：
#   Standard(已构建) / RefStandard(cross_refs 被引标准) /
#   引用标准、标准编号(LLM 抽取，llm:: 前缀) /
#   父标准未构建的 Clause/Table/Unknown 子节点（cross_ref 降级产生的孤儿条款）
# normalize_doc_nodes() 将它们统一为 Standard，并用 built 属性区分：
#   built=True  → 已由 PageIndex 结构化构建（含条款/表格子节点）
#   built=False → 仅被引用、未构建的标准（占位节点）
_STD_CODE_LIKE_RE = re.compile(
    r"^[A-Z]{2,}(?:/[A-Z])?[\s_\-]?\d+(?:\.\d+)*(?:\s*[—–\-]\s*\d{4})?$"
)
_LEGACY_DOC_TYPES = ("RefStandard", "引用标准", "标准编号")


def _canon_std_key(code: str) -> str:
    """标准号规范化 key：统一破折号/空格，用于识别同一标准的不同书写变体
    （如 "GB/T 39554—2020" 与 "GB/T 39554-2020"）"""
    return re.sub(r"[\s_]+", "", code).replace("—", "-").replace("–", "-").upper()


class KnowledgeGraph:
    """知识图谱封装，基于 NetworkX"""

    def __init__(self):
        self.graph: nx.Graph = nx.Graph()
        self.communities: dict[int, list[str]] = {}
        # 辅助索引
        self._nodes_by_type: dict[str, set[str]] = defaultdict(set)
        self._stats: dict[str, Any] = {}

    # ────────────────── 节点操作 ────────────────────────────────────────

    def add_node(self, node_id: str, node_type: str, **attrs) -> None:
        """添加/更新节点"""
        if self.graph.has_node(node_id):
            # 更新已有节点属性（不覆盖已有值）
            node = self.graph.nodes[node_id]
            # 类型升级：此前因 add_edge 隐式创建为 Unknown 的节点，
            # 在显式 add_node 时必须修正为真实类型——否则 Table/Clause
            # 节点会永远停留在 Unknown（add_edge 先于 add_node 创建端点）
            cur_type = node.get("type")
            if node_type and (not cur_type or cur_type == "Unknown"):
                node["type"] = node_type
                self._nodes_by_type[node_type].add(node_id)
            for k, v in attrs.items():
                if v and not node.get(k):
                    node[k] = v
            node["count"] = node.get("count", 0) + 1
        else:
            self.graph.add_node(node_id, type=node_type, count=1, **attrs)
            self._nodes_by_type[node_type].add(node_id)

    def add_edge(self, source: str, target: str, relation: str, **attrs) -> None:
        """添加/更新边"""
        if not source or not target or source == target:
            return
        # 确保端点存在
        if not self.graph.has_node(source):
            self.graph.add_node(source, type="Unknown", count=1)
        if not self.graph.has_node(target):
            self.graph.add_node(target, type="Unknown", count=1)

        if self.graph.has_edge(source, target):
            edge = self.graph.edges[source, target]
            edge["weight"] = edge.get("weight", 1) + 1
            rels = edge.get("relations", [])
            rels.append({"relation": relation, **attrs})
            edge["relations"] = rels
        else:
            self.graph.add_edge(source, target, weight=1,
                                relations=[{"relation": relation, **attrs}])

    def remove_nodes_for_standard(self, std_code: str) -> int:
        """删除指定标准的所有关联节点和边（Clause/Table/Attribute 等）。

        用于增量构建时清除目标文档的旧数据，避免重复或残留。
        NetworkX 的 remove_nodes_from 会自动删除关联边。

        Args:
            std_code: 标准代码，如 'GB/T 39479-2020'

        Returns:
            删除的节点数
        """
        to_remove = set()
        for n in self.graph.nodes():
            if n == std_code or n.startswith(f"{std_code}::"):
                to_remove.add(n)
        # 清理 _nodes_by_type 索引
        for n in to_remove:
            ntype = self.graph.nodes[n].get("type", "Unknown")
            self._nodes_by_type[ntype].discard(n)
        # NetworkX 会自动删除关联边
        self.graph.remove_nodes_from(to_remove)
        return len(to_remove)

    # ────────────────── 文档级节点归一化 ────────────────────────────────

    def normalize_doc_nodes(self) -> dict[str, int]:
        """统一文档级节点为 Standard（built 属性区分已构建/仅被引用）。

        归一规则：
          1. 已构建标准 = Standard 节点且含 standard_code 属性（PageIndex
             构建时写入）；归一后补 built=True
          2. 父标准未构建的 code::xxx 子节点（孤儿条款/表格，多为 cross_ref
             降级或 add_edge 隐式创建）→ 合并入父标准号节点（built=False）
          3. RefStandard / 引用标准 / 标准编号 → Standard(built=False)；
             llm:: 前缀且名称形如标准号时，合并到同一标准的规范节点
          4. Unknown 但 ID 形如标准号 → Standard(built=False)

        在图谱加载（旧图谱一次性修复）与构建保存前（新图谱幂等）调用。
        返回 {"merged": 合并节点数, "retyped": 类型改写数}。
        """
        changes = {"merged": 0, "retyped": 0}

        # ── 1. 已构建标准集合 ──
        # built=True 由 PageIndex 构建时显式写入；旧图谱无 built 属性时，以
        # 「Standard 且含 standard_code」推断为已构建。已明确标记 built=False 的
        # 占位标准（由 RefStandard/引用标准/标准编号归一而来，_retype 会补写
        # standard_code）不参与推断，保证归一化幂等且不会误升级为已构建。
        built_codes: set[str] = set()
        for n, d in self.graph.nodes(data=True):
            if d.get("type") != "Standard":
                continue
            if d.get("built") is True:
                built_codes.add(n)
            elif d.get("built") is not False and d.get("standard_code"):
                d["built"] = True
                built_codes.add(n)
                changes["retyped"] += 1
        canon_map = {_canon_std_key(c): c for c in built_codes}

        def _retype(node_id: str) -> None:
            d = self.graph.nodes[node_id]
            if d.get("type") != "Standard":
                d["type"] = "Standard"
                changes["retyped"] += 1
            d.setdefault("standard_code", node_id)
            if d.get("built") is not True:
                d["built"] = False

        # ── 2. 未构建标准的孤儿子节点 → 合并入父标准号节点 ──
        orphans: list[tuple[str, str]] = []  # (子节点ID, 父标准code)
        for n, d in list(self.graph.nodes(data=True)):
            if "::" not in n or n.startswith("llm::"):
                continue  # llm:: 实体 ID 自带前缀，不参与孤儿子节点归一
            parent = n.split("::", 1)[0]
            if parent in built_codes:
                continue
            t = d.get("type", "Unknown")
            if t in ("Clause", "Table", "Unknown") and (
                    t != "Unknown" or re.match(r"^表?\s*\d+$|^\d+(?:\.\d+)+$",
                                               n.split("::", 1)[1].strip())):
                orphans.append((n, parent))
        for child, parent in orphans:
            if not self.graph.has_node(child):
                continue  # 可能已随前序合并被移除
            if not self.graph.has_node(parent):
                self.graph.add_node(parent, type="Unknown", count=1)
            self._merge_node(child, parent, prefer_source_title=True)
            _retype(parent)
            changes["merged"] += 1

        # ── 3. 遗留文档级类型 → Standard（llm:: 标准号变体先尝试合并）──
        for n, d in list(self.graph.nodes(data=True)):
            if not self.graph.has_node(n):
                continue
            t = d.get("type", "")
            name = str(d.get("name") or d.get("title") or "").strip()
            if n.startswith("llm::") and t in ("引用标准", "标准编号"):
                key = _canon_std_key(name or n[5:])
                target = canon_map.get(key)
                if target and target != n:
                    self._merge_node(n, target)
                    changes["merged"] += 1
                    continue
                if _STD_CODE_LIKE_RE.match(name or n[5:]):
                    # 无规范节点可并入：以名称为新 ID 重建（去掉 llm:: 前缀）
                    new_id = name or n[5:]
                    if new_id != n:
                        if not self.graph.has_node(new_id):
                            self.graph.add_node(new_id, type="Unknown", count=1)
                        self._merge_node(n, new_id, prefer_source_title=True)
                        _retype(new_id)
                        canon_map.setdefault(key, new_id)
                        changes["merged"] += 1
                        continue
                    _retype(n)
                # 名称不像标准号（如"规范或指南"）：保留原 LLM 实体类型
                continue
            if t in _LEGACY_DOC_TYPES:
                _retype(n)
            elif t == "Unknown" and _STD_CODE_LIKE_RE.match(n):
                _retype(n)

        if changes["retyped"] or changes["merged"]:
            self._rebuild_type_index()
        return changes

    def _merge_node(self, src: str, tgt: str, prefer_source_title: bool = False) -> None:
        """将 src 节点合并入 tgt：边重定向、属性补缺、社区成员替换、删除 src。

        prefer_source_title=True 时用 src 的 title/name 覆盖 tgt（tgt 标题
        缺失或仅为标准号占位的场景，如 llm::GB/T 1.1—2009 → GB/T 1.1-2009）。
        """
        if src == tgt or not self.graph.has_node(src):
            return
        if not self.graph.has_node(tgt):
            self.graph.add_node(tgt, type="Unknown", count=0)
        for nb in list(self.graph.neighbors(src)):
            if nb == tgt:
                continue
            edge = self.graph.edges[src, nb]
            self.add_edge(tgt, nb, edge.get("relation", "related"),
                          **{k: v for k, v in edge.items() if k != "relation"})
        td, sd = self.graph.nodes[tgt], self.graph.nodes[src]
        title = sd.get("title") or sd.get("name") or ""
        if prefer_source_title and title and (
                not td.get("title") or td.get("title") == tgt):
            td["title"] = title
        for k, v in sd.items():
            if k in ("type", "count"):
                continue
            if not td.get(k) and v:
                td[k] = v
        if td.get("built") is not True:
            td["built"] = False
        td["count"] = td.get("count", 0) + sd.get("count", 1)
        self.graph.remove_node(src)  # 自动删除关联边
        # 社区成员替换
        for members in self.communities.values():
            if src in members:
                members.remove(src)
                if tgt not in members:
                    members.append(tgt)

    def _rebuild_type_index(self) -> None:
        """按当前节点类型重建 _nodes_by_type 索引（归一化后调用）"""
        self._nodes_by_type = defaultdict(set)
        for n, d in self.graph.nodes(data=True):
            self._nodes_by_type[d.get("type", "Unknown")].add(n)

    # ────────────────── 遍历 ────────────────────────────────────────────

    def get_neighbors(self, node_id: str, depth: int = 1) -> list[str]:
        """获取节点的邻居（支持多跳）"""
        if not self.graph.has_node(node_id):
            return []
        if depth <= 1:
            return list(self.graph.neighbors(node_id))

        visited = {node_id}
        current = {node_id}
        for _ in range(depth):
            next_level = set()
            for n in current:
                next_level.update(self.graph.neighbors(n))
            current = next_level - visited
            visited.update(current)
        return list(visited - {node_id})

    def get_node_info(self, node_id: str) -> dict | None:
        """获取节点详细信息"""
        if not self.graph.has_node(node_id):
            return None
        node = self.graph.nodes[node_id]
        neighbors = list(self.graph.neighbors(node_id))
        return {
            "id": node_id,
            "type": node.get("type", "Unknown"),
            "description": node.get("description", ""),
            "count": node.get("count", 0),
            "degree": len(neighbors),
            "neighbors": neighbors[:20],
            **{k: v for k, v in node.items()
               if k not in ("type", "description", "count")},
        }

    def search_nodes(self, query: str, node_type: str | None = None,
                     limit: int = 20) -> list[dict]:
        """模糊搜索节点（匹配 node_id / title / name / description / content_summary）

        旧实现仅匹配 node_id，导致中文关键词（如“表面缺陷”）永远搜不到。
        现扩展为对 node_id + title + name + description + content_summary
        拼接后的文本做子串匹配，并按（命中位置优先级, 节点度）排序：
        node_id/title/name 命中优于 description，再优于 content_summary
        （Table 节点的内容摘要：列名/列值/表注）。
        """
        results = []
        query_lower = query.lower().strip()
        if not query_lower:
            return results
        for node_id, data in self.graph.nodes(data=True):
            if node_type and data.get("type") != node_type:
                continue
            title = str(data.get("title", "")).lower()
            name = str(data.get("name", "")).lower()
            desc = str(data.get("description", "")).lower()
            cs = str(data.get("content_summary", "")).lower()
            nid_lower = node_id.lower()
            # 命中优先级：0=node_id, 1=title/name, 2=description, 3=content_summary, 99=未命中
            if query_lower in nid_lower:
                rank = 0
            elif query_lower in title or query_lower in name:
                rank = 1
            elif query_lower in desc:
                rank = 2
            elif cs and query_lower in cs:
                rank = 3
            else:
                continue
            results.append({
                "id": node_id,
                "type": data.get("type", "Unknown"),
                "degree": self.graph.degree(node_id),
                "description": data.get("description", ""),
                "_rank": rank,
            })
        results.sort(key=lambda x: (x["_rank"], -x["degree"]))
        for r in results:
            r.pop("_rank", None)
        return results[:limit]

    def get_nodes_by_type(self, node_type: str) -> list[str]:
        """获取指定类型的所有节点"""
        if node_type in self._nodes_by_type:
            return list(self._nodes_by_type[node_type])
        # 兜底：遍历全图
        return [n for n, d in self.graph.nodes(data=True)
                if d.get("type") == node_type]

    # ────────────────── 社区检测 ────────────────────────────────────────

    def detect_communities(self) -> dict[int, list[str]]:
        """社区检测。

        大图（>2万节点）用 Louvain（近线性 O(m·log n)，十万级节点分钟级完成）；
        小图保留贪心模块度优化（CNM）。CNM 复杂度近似 O(n²) 且维护社区对堆，
        68万节点/119万边实测跑 4.8 小时仍未完成（构建卡死在阶段 4/4），
        严禁对大图使用 greedy_modularity_communities。
        """
        n = self.graph.number_of_nodes()
        if n < 3:
            self.communities = {0: list(self.graph.nodes())}
            return self.communities

        try:
            if n > 20_000:
                logger.info(
                    f"社区检测: {n} 节点 / {self.graph.number_of_edges()} 边，"
                    f"使用 Louvain 算法（大图快速路径）"
                )
                comms = nx.community.louvain_communities(self.graph, seed=42)
            else:
                comms = list(nx.community.greedy_modularity_communities(self.graph))
            self.communities = {i: list(c) for i, c in enumerate(comms)}
        except Exception as e:
            logger.warning(f"社区检测失败，使用单社区兜底: {e}")
            self.communities = {0: list(self.graph.nodes())}

        logger.info(f"社区检测完成: {len(self.communities)} 个社区")
        return self.communities

    # ────────────────── 连通分量 ────────────────────────────────────────

    def get_connected_components(self) -> list[set[str]]:
        """获取所有连通分量"""
        return [set(c) for c in nx.connected_components(self.graph)]

    def get_island_stats(self, min_size: int = 3) -> dict:
        """孤岛统计"""
        components = self.get_connected_components()
        components.sort(key=len, reverse=True)
        islands = [c for c in components if len(c) < min_size]
        return {
            "total_components": len(components),
            "largest_component_size": len(components[0]) if components else 0,
            "smallest_component_size": len(components[-1]) if components else 0,
            "island_count": len(islands),
            "island_total_nodes": sum(len(c) for c in islands),
            "components": [
                {"size": len(c), "sample": list(c)[:5]}
                for c in components[:10]
            ],
        }

    # ────────────────── 统计 ────────────────────────────────────────────

    def get_stats(self) -> dict:
        """图谱统计信息"""
        type_dist: dict[str, int] = defaultdict(int)
        for _, data in self.graph.nodes(data=True):
            type_dist[data.get("type", "Unknown")] += 1

        edge_type_dist: dict[str, int] = defaultdict(int)
        for _, _, data in self.graph.edges(data=True):
            for rel in data.get("relations", []):
                edge_type_dist[rel.get("relation", "unknown")] += 1

        degrees = sorted(self.graph.degree(), key=lambda x: -x[1])[:20]

        return {
            **self._stats,
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "total_communities": len(self.communities),
            "node_type_distribution": dict(type_dist),
            "edge_type_distribution": dict(edge_type_dist),
            "top_degree_nodes": [
                {"id": n, "degree": d,
                 "type": self.graph.nodes[n].get("type", "Unknown")}
                for n, d in degrees
            ],
            "connected_components": len(list(nx.connected_components(self.graph))),
        }

    # ────────────────── 持久化 ──────────────────────────────────────────

    def save_json(self, filepath: str, indent: int | None = 2) -> None:
        """保存为 JSON 格式（原子写入：先写临时文件再重命名）。

        indent=None 输出紧凑格式（构建 checkpoint 高频保存时降低体积/耗时）。
        """
        nodes = []
        for n, data in self.graph.nodes(data=True):
            node_data = {"id": n}
            for k, v in data.items():
                node_data[k] = v
            nodes.append(node_data)

        edges = []
        for u, v, data in self.graph.edges(data=True):
            edge_data = {"source": u, "target": v}
            for k, val in data.items():
                edge_data[k] = val
            edges.append(edge_data)

        data = {
            "nodes": nodes,
            "edges": edges,
            "communities": {str(k): v for k, v in self.communities.items()},
            "stats": self.get_stats(),
        }

        import tempfile, shutil
        tmp_path = filepath + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=indent)
            # 原子替换（Windows 上 rename 不覆盖，先删后移）
            if os.path.exists(filepath):
                os.replace(tmp_path, filepath)
            else:
                os.rename(tmp_path, filepath)
        except Exception:
            # 清理临时文件
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        # 顺手写 stats sidecar：/graph/status 概况接口免整文件读取（失败忽略）
        try:
            from graph_rag.graph_overview import write_stats_sidecar
            write_stats_sidecar(filepath, data["stats"])
        except Exception:
            pass
        logger.info(f"图谱已保存: {filepath} ({len(nodes)} 节点, {len(edges)} 边)")

    @classmethod
    def from_json(cls, filepath: str) -> KnowledgeGraph:
        """从 JSON 文件加载图谱（分段释放源数据，控制峰值内存）。

        数百 MB 大图（68万节点/119万边）json.load 整树 + networkx 建图
        若同时驻留会达 6~8GB 峰值（容器 OOMKilled 根因）：每段批量
        写入 networkx 后立即 clear 源列表/批列表，释放原始 dict 开销，
        峰值≈整树+单段 networkx 增量，而非整树+全量图双份共存。
        """
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        kg = cls()

        # 加载节点（批量 add_nodes_from，比逐个 add_node 少大量 Python 层调用开销；
        # 大图谱首次加载是切换知识库的主要耗时来源之一）
        nodes_src = data.get("nodes", [])
        node_batch: list[tuple[str, dict]] = []
        for node in nodes_src:
            node_id = node.pop("id")
            node_type = node.pop("type", "Unknown")
            node["type"] = node_type
            node_batch.append((node_id, node))
            kg._nodes_by_type[node_type].add(node_id)
        kg.graph.add_nodes_from(node_batch)
        # 分段释放：networkx 已拷贝属性，原始节点 dict 与批列表立即释放
        nodes_src.clear()
        del node_batch, nodes_src

        # 加载边（批量 add_edges_from）
        edges_src = data.get("edges", [])
        edge_batch: list[tuple[str, str, dict]] = []
        for edge in edges_src:
            source = edge.pop("source")
            target = edge.pop("target")
            edge_batch.append((source, target, edge))
        kg.graph.add_edges_from(edge_batch)
        edges_src.clear()
        del edge_batch, edges_src

        # 加载社区（成员列表引用转移给 kg，源 dict 随后释放）
        communities_src = data.get("communities", {})
        for k, v in communities_src.items():
            kg.communities[int(k)] = v
        communities_src.clear()
        del communities_src

        kg._stats = data.get("stats", {})
        data.clear()  # 释放剩余顶层引用（stats/社区已由 kg 持有）
        del data

        # 旧图谱一次性归一化文档级节点（RefStandard/引用标准/标准编号/
        # 孤儿条款 → Standard + built 属性）；幂等，新图谱无遗留类型时零开销
        try:
            if any(t in kg._nodes_by_type for t in _LEGACY_DOC_TYPES):
                stats = kg.normalize_doc_nodes()
                logger.info(
                    f"图谱加载归一化: 合并 {stats['merged']} 节点, "
                    f"类型改写 {stats['retyped']} 节点")
        except Exception as e:
            logger.warning(f"图谱节点归一化失败（忽略，使用原始图谱）: {e}")

        return kg

    def to_visualization_data(self) -> dict:
        """导出供前端可视化的数据（精简格式）"""
        # 节点 → 社区 ID 反查（供前端社区聚合总览视图）
        node_community: dict = {}
        for cid, members in self.communities.items():
            for m in members:
                node_community[m] = cid
        nodes = []
        for n, data in self.graph.nodes(data=True):
            nodes.append({
                "id": n,
                "type": data.get("type", "Unknown"),
                "label": n[:30],  # 截断过长名称
                "degree": self.graph.degree(n),
                "description": data.get("description", "")[:100],
                "community": node_community.get(n, -1),
            })

        edges = []
        for u, v, data in self.graph.edges(data=True):
            rel_types = list(set(
                r.get("relation", "") for r in data.get("relations", [])
            ))
            edges.append({
                "source": u,
                "target": v,
                "weight": data.get("weight", 1),
                "relations": rel_types,
            })

        communities = []
        for cid, members in self.communities.items():
            communities.append({
                "id": cid,
                "size": len(members),
                "members": members[:20],  # 截断过大的社区
            })

        return {
            "nodes": nodes,
            "edges": edges,
            "communities": communities,
            "stats": self.get_stats(),
        }
