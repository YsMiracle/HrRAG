from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

POLICY_VERSION = "shared-wiki-v2"
DEFAULT_DECISION_MODEL = "qwen-plus"


class WikiError(Exception):
    def __init__(self, reason: str, status_code: int = 503):
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code


class WikiRequestFields(BaseModel):
    enable_wiki_routing: StrictBool | None = Field(
        None, description="true 显式启用；false 显式关闭；缺省/null 跟随系统设置（管理开关开启后所有账号默认走 Wiki）")
    document_codes: list[str] | None = Field(None, min_length=1, max_length=20)

    @field_validator("document_codes")
    @classmethod
    def validate_codes(cls, value):
        if value is None:
            return value
        codes = list(dict.fromkeys(code.strip() for code in value))
        if not codes or any(not code or len(code) > 200 for code in codes):
            raise ValueError("document_codes 不得为空或包含空文件号")
        return codes

    @model_validator(mode="after")
    def require_explicit_scope(self):
        # 仅显式启用（true/文件范围）强制 kb_id；缺省跟随系统设置时允许回退活跃库
        if explicitly_requested(self) and not str(getattr(self, "kb_id", None) or "").strip():
            raise ValueError("Wiki/文件范围必须显式指定 kb_id")
        return self


def explicitly_requested(request) -> bool:
    return (getattr(request, "enable_wiki_routing", None) is True
            or getattr(request, "document_codes", None) is not None)


# 缺省门控缓存：kb_id -> (过期时刻, enabled)。settings 为小行 PG 读，
# 5s TTL 摊销每请求开销；管理端写入即时失效，跨副本最迟 5s 收敛。
_DEFAULT_GATE_CACHE: dict[str, tuple[float, bool]] = {}
_DEFAULT_GATE_LOCK = threading.Lock()
_DEFAULT_GATE_TTL = 5.0


def invalidate_default_wiki_cache() -> None:
    with _DEFAULT_GATE_LOCK:
        _DEFAULT_GATE_CACHE.clear()


def default_wiki_enabled(kb_id) -> bool:
    """系统设置（每库管理开关）是否开启 Wiki：缺省请求的跟随依据。
    任何异常（存储不可达/库未注册等）一律 fail-closed 回退旧链路。"""
    try:
        from app.kb_registry import get_active_id
        from app.routers.wiki import services

        key = str(kb_id or "").strip() or get_active_id()
        now = time.monotonic()
        with _DEFAULT_GATE_LOCK:
            entry = _DEFAULT_GATE_CACHE.get(key)
            if entry is not None and entry[0] > now:
                return entry[1]
        enabled = bool(services(key).repository.settings()["enabled"])
        with _DEFAULT_GATE_LOCK:
            _DEFAULT_GATE_CACHE[key] = (now + _DEFAULT_GATE_TTL, enabled)
        return enabled
    except Exception:
        return False


def requested(request) -> bool:
    """运行时 Wiki 门控：显式 false 一律关闭；显式 true/文件范围一律启用；
    缺省/null 跟随系统设置（开关开启后所有账号默认使用）。"""
    flag = getattr(request, "enable_wiki_routing", None)
    if flag is False:
        return False
    if explicitly_requested(request):
        return True
    return default_wiki_enabled(getattr(request, "kb_id", None))


def resolve_scope(kb_id):
    from app.kb_registry import get_entry, resolve_api_scope
    if not isinstance(kb_id, str) or not kb_id.strip():
        raise WikiError("wiki_explicit_kb_required", 422)
    if not get_entry(kb_id):
        raise WikiError("wiki_knowledge_base_not_found", 404)
    scope = resolve_api_scope(kb_id)
    check_scope(scope)
    return scope


def check_scope(scope) -> None:
    from app.kb_registry import get_entry
    entry = get_entry(scope.id)
    if not entry or entry.get("id") != scope.id or entry.get("suffix") != scope.suffix:
        raise WikiError("wiki_scope_not_allowed", 422)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def canonical_code(value: str) -> str:
    return re.sub(r"[\s_]+", "", value).upper().replace("—", "-").replace("–", "-")


MATERIAL_PATTERNS = {
    "PP-R": r"(?<![A-Z])PP[- ]?R(?!CT|[A-Z])|无规共聚聚丙烯",
    "PE-RT": r"(?<![A-Z])PE[- ]?RT(?![A-Z])|耐热聚乙烯",
    # UPVC/U-PVC 为 PVC-U 的常见商业写法（品牌样册普遍使用），须同口径识别，
    # 否则意图材质为空→异材质标准（PP-R/阀门）不被过滤、决策模型缺材质锚点。
    "PVC-U": r"(?<![A-Z])PVC[- ]?U(?![A-Z])|(?<![A-Z])U[- ]?PVC(?![A-Z])|硬聚氯乙烯",
    "PE-X": r"(?<![A-Z])PE[- ]?X(?![A-Z])|交联聚乙烯",
}


def materials(text: str) -> list[str]:
    return [name for name, pattern in MATERIAL_PATTERNS.items()
            if re.search(pattern, text, re.I)]


def parse_intent(query: str) -> dict:
    product = re.split(r"已知条件|推导下列|回答格式", query, maxsplit=1)[0]
    conditions = []
    for match in re.finditer(r"(?<![A-Za-z])(DN|dn)\s*(\d+(?:\.\d+)?)", query):
        conditions.append({"kind": "nominal_bore" if match[1] == "DN" else "outside_diameter",
                           "value": match[2], "raw": match[0]})
    dimension = re.search(r"(\d+(?:\.\d+)?)\s*[×xX*]\s*(\d+(?:\.\d+)?)", query)
    if dimension:
        conditions.extend([
            {"kind": "outside_diameter", "value": dimension[1], "unit": "mm", "raw": dimension[0]},
            {"kind": "wall_thickness", "value": dimension[2], "unit": "mm", "raw": dimension[0]},
        ])
    attribute_section = re.search(r"(?:属性取值|目标属性|属性)[：:]*[【\[]([^】\]]+)", query)
    attribute_text = attribute_section[1] if attribute_section else query
    attributes = [name for name in ("压力", "长度", "执行标准", "环刚度", "壁厚", "外径", "温度")
                  if name in attribute_text]
    clause = re.search(r"(?:条款|第)\s*(\d+(?:\.\d+)+)\s*(?:条|款)?", query)
    return {"product": product[:250], "materials": materials(product), "conditions": conditions,
            "attributes": attributes, "clause_id": clause[1] if clause else None,
            "output_format": query.split("回答格式", 1)[-1] if "回答格式" in query else ""}


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: Literal["clause", "table"]
    ref: str
    title: str = ""
    quote: str
    page_num: int = 0
    page_label: str = ""
    source_hash: str


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["scope", "material", "use", "exclude", "attribute", "alias", "title"]
    text: str = Field(min_length=1, max_length=500)
    evidence_ids: list[str] = Field(min_length=1, max_length=10)


class WikiCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    title: str
    source_file: str = ""
    source_hash: str
    policy_version: str = POLICY_VERSION
    evidence: list[Evidence] = Field(default_factory=list)
    automatic: list[Annotation] = Field(default_factory=list)
    overrides: list[Annotation] = Field(default_factory=list)
    review_required: bool = False
    quality_warnings: list[str] = Field(default_factory=list)
    model: str = "rules"
    build_job_id: str = ""
    embed_model: str = ""
    vector: list[float] = Field(default_factory=list)
    editor: str = ""
    revision: str = ""


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    code: str
    role: Literal["primary", "supplementary"] = "primary"
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    evidence_ids: list[str] = Field(min_length=1, max_length=6)
    reason: str = Field(min_length=1, max_length=300)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["routed", "ambiguous", "no_match"]
    selections: list[Selection] = Field(default_factory=list, max_length=5)
    alternatives: list[str] = Field(default_factory=list, max_length=12)
    missing_conditions: list[str] = Field(default_factory=list, max_length=10)
    clarification: str = Field(default="", max_length=500)


@dataclass(frozen=True)
class RouteContext:
    scope: object
    codes: tuple[str, ...] | None
    routing: dict
    source_hashes: dict[str, str]
    # 源新鲜性基线（DB 钟 ISO，与 updated_at 同口径）：受限检索入口在任何源读取前记录，
    # 回答后 validate_sources 据此走 changed_since 库内轻校验快路径（零全量拉取）。
    # frozen 契约下由入口 object.__setattr__ 写入。
    source_since: str = ""

    @property
    def ambiguous(self) -> bool:
        return self.routing["status"] == "ambiguous"
