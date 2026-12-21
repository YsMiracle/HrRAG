from __future__ import annotations

import asyncio
import json
import re
import threading
import time

from retrieval.wiki_contracts import (
    RouteContext, WikiError, canonical_code, check_scope, parse_intent,
)
from retrieval.wiki_gateway import GatewayConfig, WikiGateway, run_bounded
from retrieval.wiki_store import SourceRepository, WikiRepository, source_digest

_ONLINE_SLOTS = threading.BoundedSemaphore(4)
# 路由总预算（秒）：排序/评分读本地 SQLite＋FTS5 索引（毫秒级、零 PG 数据读），
# 仅剩 settings 小行 PG 读与决策调用，8s 充裕；异常一律降级原始链路。
_ROUTE_DEADLINE = 8.0
# 品牌匹配兜底高分：决策模型可能因卡片标题回落章节标题而低估文件名含查询
# 品牌/系列词的样册（稀有词命中即兜底，与 DECISION_INSTRUCTIONS 「品牌文件名命中≥0.8」一致）。
BRAND_MATCH_FLOOR = 0.8
# 品牌槽相关性下限：决策评分≤此值且无品牌稀有词命中的手册视为无关（如鞋类 query
# 误召电气/泵业手册），不填品牌槽、不占路由/配额，避免无关切块污染上下文。
BRAND_RELEVANCE_MIN = 0.05


def _model_display(model):
    """端点 id → 友好名（config.MODEL_NAMES）；懒导入避免检索层模块加载即拉起配置中心。"""
    from config import MODEL_NAMES
    return MODEL_NAMES.get(model, model)


def explicit_query_codes(query):
    stripped = query.lstrip()
    if stripped.startswith("["):
        try:
            value, _ = json.JSONDecoder().raw_decode(stripped)
            if isinstance(value, list) and all(isinstance(code, str) for code in value):
                if not value:
                    raise WikiError("empty_explicit_document_scope", 422)
                return value
        except (ValueError, TypeError):
            pass
    found = []
    for match in re.finditer(r"(?:GB|CJ|JG|QB|HG|ISO|EN|DIN)(?:\s*/\s*T)?\s*\d+(?:\.\d+)*(?:[-—–]\d{4})?", query, re.I):
        before = query[max(0, match.start() - 20):match.start()]
        if re.search(r"排除|不要|不使用|不是|不按", before):
            continue
        if re.search(r"依据|根据|按照|仅(?:使用|限)|标准文件[：:]|在\s*$", before):
            found.append(match[0])
    return found or None


def resolve_codes(requested_codes, available):
    resolved = []
    for code in requested_codes:
        normalized = canonical_code(code)
        matches = [entry for entry in available if canonical_code(entry) == normalized]
        if not matches and not re.search(r"-\d{4}$", normalized):
            matches = [entry for entry in available if re.sub(r"-\d{4}$", "", canonical_code(entry)) == normalized]
        if len(matches) > 1:
            raise WikiError("document_version_ambiguous", 422)
        if len(matches) != 1:
            raise WikiError("document_not_in_knowledge_base", 422)
        resolved.extend(matches)
    return tuple(dict.fromkeys(resolved))


def scoring_candidate(row):
    """评分载荷：rank 行发布时已预压缩 description（标题＋scope/material 标注≤100 字符），
    决策模型任务是评分，不需全量 wiki/证据原文，无需精读全量卡片。"""
    return {"code": row["code"], "title": row["title"], "description": row["description"]}


def resolve_route_composition():
    """Wiki 路由组成（系统设置 KV 持久化、多副本一致）：Top K 总槽位（上限 10）＋
    标准文件槽位＋品牌手册槽位（两者独立可配）。默认 4 = 2 标准＋2 品牌手册（互补槽 0）：
    互补槽 = Top K − 标准 − 品牌，由两车道剩余高分补齐；某类候选不足时另一类高分补满 Top K
    （纯标准类 query 品牌无关被滤除时，标准补满全部槽位，保证目标标准进上下文）。
    旧存储仅含 top_k/std_slots 时品牌槽位回退 Top K − 标准（兼容历史 3+2）。"""
    from retrieval.feature_flags import get_str_setting
    top_k, std_slots, brand_slots = 4, 2, 2
    try:
        data = json.loads(get_str_setting("wiki_route_composition", "") or "{}")
        top_k = int(data.get("top_k", 4))
        std_slots = int(data.get("std_slots", 2))
        if "brand_slots" in data:
            brand_slots = int(data["brand_slots"])
        elif "std_slots" in data:
            brand_slots = top_k - std_slots
    except (ValueError, TypeError, AttributeError):
        pass
    top_k = max(1, min(10, top_k))
    std_slots = max(0, min(top_k, std_slots))
    brand_slots = max(0, min(top_k - std_slots, brand_slots))
    return top_k, std_slots, brand_slots


class WikiRouter:
    def __init__(self, scope, repository, sources, gateway, clock=time.monotonic):
        check_scope(scope)
        self.scope, self.repository, self.sources, self.gateway = scope, repository, sources, gateway
        self.clock = clock

    def route(self, query, enabled, document_codes=None):
        started = self.clock()
        if not query.strip() or len(query) > 4000:
            raise WikiError("wiki_query_length_invalid", 422)
        routing = {"requested": enabled, "enabled": False, "applied": False,
                   "status": "disabled", "strategy": "legacy", "decision_model": self.gateway.config.decision_model,
                   # 溯源展示友好名（端点 id → 模型名称）；未知端点回退原 id
                   "decision_model_display": _model_display(self.gateway.config.decision_model),
                   "kb_id": self.scope.id, "wiki_revision": "", "selected_documents": [],
                   "alternatives": [], "intent": parse_intent(query), "missing_conditions": [],
                   "quality_warnings": [], "fallback_reason": "", "cache_hit": False, "latency_ms": 0}
        codes, hashes = None, {}

        def finish():
            routing["latency_ms"] = round((self.clock() - started) * 1000)
            return RouteContext(self.scope, codes, routing, hashes)

        if enabled is not True and document_codes is None:
            return finish()
        query_codes = explicit_query_codes(query)
        if document_codes is not None or query_codes:
            available = self.sources.codes()
            codes = resolve_codes(document_codes if document_codes is not None else query_codes, available)
            if document_codes is not None and query_codes:
                query_scope = set(resolve_codes(query_codes, available))
                codes = tuple(code for code in codes if code in query_scope)
            if not codes or len(codes) > 20:
                raise WikiError("explicit_document_scope_conflict", 422)
            documents = {code: self.sources.document(code) for code in codes}
            hashes = {code: source_digest(document) for code, document in documents.items()}
            routing.update(status="explicit", applied=True, strategy="explicit_documents", selected_documents=[
                {"code": code, "title": document.get("title", code), "source_file": document.get("source_file", ""),
                 "role": "explicit"} for code, document in documents.items()])
            return finish()
        # 决策模型默认仅在 pro 方案启用（开源版 pro/uat 配置相同，
        # 由管理后台「Wiki 路由」开关控制）；非 pro 方案不调用决策模型，
        # 不读卡片，直接降级原始检索链路。
        if self.gateway.config.profile != "pro":
            routing.update(status="degraded", fallback_reason="wiki_decision_pro_only")
            return finish()
        if not _ONLINE_SLOTS.acquire(timeout=.1):
            routing.update(status="degraded", fallback_reason="wiki_capacity_exceeded")
            return finish()
        try:
            if not self.repository.settings()["enabled"]:
                routing["fallback_reason"] = "wiki_global_disabled"
                return finish()
            routing["enabled"] = True
            # 本地 rank 库（每库一个 SQLite＋FTS5 全文索引）：问答热路径零 PG 数据读，
            # 十万量级 BM25 由索引承担（毫秒级），不再全量加载/逐查分词/扫描 PG。
            # 新鲜度：同副本 publish 即时续写；跨副本 TTL 后台增量同步（非阻塞，
            # 问答立即用本地数据）；启动预热兜底首查。
            self.repository.ensure_rank_sync(self.sources)
            if self.repository.rank_stats()["documents"] == 0:
                raise WikiError("wiki_not_initialized")
            top_k, std_slots, brand_slots = resolve_route_composition()
            # 双车道召回：标准文件/品牌手册各自独立 FTS 召回（每车道 Top12），
            # 避免品牌手册被泛词命中的标准挤出候选池；评分同样分车道。
            revision, std_rows = self.repository.search_rows(query, routing["intent"], category="standard_files")
            _, brand_rows = self.repository.search_rows(query, routing["intent"], category="brand_manual")
            routing["wiki_revision"] = revision
            if self.clock() - started >= _ROUTE_DEADLINE:
                raise WikiError("wiki_deadline_exceeded")

            async def score():
                # 纯评分预排序仅用 FTS5 BM25（search_rows 已完成存活/材质过滤取每车道 Top12）：
                # 语义相关性交由决策模型评分，不读/补齐向量也不调 embed。
                # 决策模型任务是评分：每文件传入≤100字符（不传全量 wiki），单 choice 取 probability。
                # 两车道决策请求并发（asyncio.gather），总耗时≈单次调用。
                async def lane(rows, slots):
                    if not rows or slots <= 0:
                        return {}
                    return await self.gateway.decide(query, routing["intent"],
                                                     [scoring_candidate(row) for row in rows])
                return await asyncio.gather(lane(std_rows, std_slots), lane(brand_rows, brand_slots))

            # 评分调用单次执行、无重试：任何异常（超时/网关错误/非法输出）
            # 都由下方 except 直接降级原始链路，不做第二次尝试。
            std_scores, brand_scores = run_bounded(score(), _ROUTE_DEADLINE - (self.clock() - started))
            # 确定性品牌匹配保障：查询稀有词（品牌/系列/型号）命中文件名/标题的品牌样册
            # 兜底高分，纠正决策模型因卡片标题回落章节标题（如「119型避火服套装」）
            # 而产生的低估/零分（召回已将其排首位，评分却丢弃致无关手册填槽）。
            if brand_rows:
                for code in self.repository.brand_signal_codes(query, brand_rows):
                    brand_scores[code] = max(brand_scores.get(code, 0.0), BRAND_MATCH_FLOOR)
            by_code = {row["code"]: row for row in std_rows + brand_rows}

            def lane_top(scores, rows, slots, min_score=0.0):
                allowed = {row["code"] for row in rows}
                ordered = sorted(((code, value) for code, value in scores.items()
                                  if code in allowed and value > min_score), key=lambda kv: -kv[1])
                return ordered[:slots], ordered[slots:]

            std_top, std_rest = lane_top(std_scores, std_rows, std_slots)
            # 品牌车道加相关性下限：过滤无关极低分手册（不填品牌槽），仅品牌稀有词
            # 命中兜底或决策评分显著者入选；空余槽位由下方槽位互补用标准高分补齐。
            brand_top, brand_rest = lane_top(brand_scores, brand_rows, brand_slots, BRAND_RELEVANCE_MIN)
            top = std_top + brand_top
            # 槽位互补：某类候选/高分不足时用另一类剩余高分补齐 Top K
            # （槽位设为 0 的车道不参与互补，尊重组成设置）。
            rest = (std_rest if std_slots else []) + (brand_rest if brand_slots else [])
            for kv in sorted(rest, key=lambda kv: -kv[1]):
                if len(top) >= top_k:
                    break
                top.append(kv)
            if top:
                selected = [by_code[code] for code, _ in top]
                # 固定组成（默认 3 标准＋2 品牌手册，系统设置可调 Top K≤10）；
                # codes=None 走原问答链路（build_restricted_context 在 codes=None 时
                # 调 build_context，用增强 query 检索）。
                reference = "；".join(f"{row['code']} {row['title']}" for row in selected)
                top_codes = {code for code, _ in top}
                routing.update(status="routed", applied=True, strategy="wiki_scoring",
                               augmented_query=f"{query}\n参考文件：{reference}",
                               composition={"top_k": top_k, "std_slots": std_slots, "brand_slots": brand_slots,
                                            "std_selected": sum(1 for row in selected if row["category"] == "standard_files"),
                                            "brand_selected": sum(1 for row in selected if row["category"] == "brand_manual")},
                               selected_documents=[
                                   {"code": row["code"], "title": row["title"],
                                    "source_file": row["source_file"], "score": round(value, 4),
                                    "category": row["category"]}
                                   for (code, value), row in zip(top, selected)],
                               alternatives=[code for code, _ in sorted(
                                   list(std_scores.items()) + list(brand_scores.items()), key=lambda kv: -kv[1])
                                   if code in by_code and code not in top_codes][:5],
                               quality_warnings=sorted({w for row in selected for w in row["warnings"]}))
            else:
                routing.update(status="no_match", fallback_reason="wiki_no_reliable_match")
        except Exception as exc:
            if isinstance(exc, WikiError) and exc.status_code == 409:
                raise
            reason = exc.reason if isinstance(exc, WikiError) else "wiki_invalid_decision_or_backend_failure"
            routing.update(status="degraded", strategy="legacy", applied=False,
                           selected_documents=[], fallback_reason=reason)
            codes, hashes = None, {}
        finally:
            _ONLINE_SLOTS.release()
        return finish()


def create_services(scope):
    check_scope(scope)
    settings = GatewayConfig.capture()
    repository = WikiRepository(scope, settings.environment, settings.profile)
    sources = SourceRepository(scope, repository.storage)
    gateway = WikiGateway(settings)
    return WikiRouter(scope, repository, sources, gateway)
