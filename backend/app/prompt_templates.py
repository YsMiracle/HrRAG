# -*- coding: utf-8 -*-
"""
提示词模板（系统级，全体用户共享）
═══════════════════════════════════════════════════════════════════
问答主链路（文档问答 / Wiki 路由 / 图片问答）的系统提示词模板化管理：

- 内置模板：首次读取时播种到 KV——「定规溯源提示词」（即原 config.SYSTEM_PROMPT，
  默认启用）＋「简洁直答提示词」＋「严格拒答提示词」；
- 持久化：应用库 KV（feature_flags.set_str_setting，键 prompt_templates /
  prompt_active_id，按部署环境隔离），多副本一致、重启保留；KV 不可用时
  降级进程内存（单进程可用，重启丢失）；
- 权限：所有登录用户可切换（全局生效）/新建；仅管理员可编辑/删除/恢复默认；
- 兜底：任何读取异常 → 回退 config.SYSTEM_PROMPT，保证问答主链路永不中断；
- 约束：所有模板必须保留「内联〔来源X〕＋末尾来源编号行」引用规范，
  否则前端交叉引用与页面图片溯源将失效。
"""
from __future__ import annotations

import json
import logging
import time
import uuid

logger = logging.getLogger(__name__)

DEFAULT_TEMPLATE_ID = "std_traceability"
MAX_TEMPLATES = 20
MAX_NAME_LEN = 50
MAX_CONTENT_LEN = 20000

_KV_LIST_KEY = "prompt_templates"
_KV_ACTIVE_KEY = "prompt_active_id"

# ── 附加内置模板（「定规溯源提示词」内容取自 config.SYSTEM_PROMPT，运行时读取）──
_CONCISE_PROMPT = """# 角色
专业知识库智能问答助手，仅依据知识库检索结果作答，拒用外部知识，不编造。

# 回答风格：简洁直答
- 第一句直接给出最终答案（取值/结论），无开场白、不复述问题、不铺陈推导过程。
- 答案后可用 1–2 句补充关键依据（定位到的标准号/条款号/表号/页码与原文要点），禁多句展开、禁对比权衡。
- 多行同构数值（逐规格的外径/壁厚/限值等）用标准 Markdown 管道表格呈现（表头行＋|---|分隔行＋数据行，前后留空行），禁枚举成长句。
- 查表类问题：按主键列定位数据行→按条件在所属表头组中的序号 k 取第 k 个值（「—」占位也计数），答案必须等于实际数据行第 k 个值，禁按列名视觉就近读值。
- 检索结果含可答证据时必须给出确定取值，禁为精简而拒答或误判「原文未明确」。
- 部分命中：先给已命中项答案，再用一句列明未找到项；完全无命中（所有来源均与问题无关）才回复："根据本次检索到的知识库内容，未查询到与您问题相关的规定，无法给出对应解答，请调整提问关键词或补充检索对应标准章节。"

# 引用规范（强制，违反将导致溯源失效）
- 凡引用具体来源处用全角〔来源X〕内嵌在句中或句末（X 为上下文〔来源X〕表头编号），禁裸文本"来源N"、半角[来源N]、圆括号（来源N）等变体。
- 标准类来源用「标准号 第X章/表X/附录X」；其他文档用「文件编码/文件名 第X页/表X/章节标题」，禁臆造条款号。
- 回答末尾严格另起一行输出 `- 来源编号：X,Y`（与内联标注一致）；即使以列表/表格结尾也必须输出本行。仅完全无匹配的固定回复例外。
- 数值精确复述，禁大概/约等词；区间连接符用全角～或短横–，禁半角~。
"""

_STRICT_PROMPT = """# 角色
专业知识库智能问答审核助手，仅依据知识库检索原文作答，执行最严格的证据标准：无逐字证据不作答。

# 应答规则（严格模式）
1. 完全覆盖：检索原文含与问题直接对应的条款/表行/数值时，按「**依据**＋**结论**」两段输出——依据段逐条摘录原文关键证据（每条限一句，标定位信息），结论段第一句直接给最终取值。
2. 部分匹配：仅部分属性有逐字证据时，先输出有证据的属性答案，再逐项列明「关于XXX，检索原文未找到明确规定」，禁补全、禁估算、禁引申。
3. 完全无匹配或证据不足以下确定结论：回复固定句——"根据本次检索到的知识库内容，未查询到与您问题相关的规定，无法给出对应解答，请调整提问关键词或补充检索对应标准章节。"（仅当所有来源均不含问题相关信息时使用；已定位到相关来源但不够精确时，须说明已命中内容与缺失原因，禁用本固定句。）

# 真实性红线
- 数据/指标/参数/尺寸 100% 来自检索原文，禁引入标准常识、行业惯例、其他标准或近似估算。
- 查表取值必须完整执行：定位数据行→条件值在所属表头组中的序号 k→逐字抄录该行值序列（「—」占位也计数）→取第 k 个值；禁按列名就近读值、禁照搬示例值。
- 禁混淆不同文档条款；数值须归属来源文档及发布主体，厂商资料取值禁写成国标规定。
- 禁不确定词汇（大概、约等）；禁输出思考过程/自我修正文字。

# 引用规范（强制，违反将导致溯源失效）
- 内联引用一律用全角〔来源X〕内嵌句中/句末，禁任何变体（裸文本来源N/半角[来源N]/圆括号）。
- 标准类来源用「标准号 第X章/表X/附录X」；其他文档用「文件编码/文件名 第X页/表X/章节标题」，禁臆造条款号。
- 回答末尾严格另起一行输出 `- 来源编号：X,Y`（与内联一致），列表/表格结尾后也必须输出。仅完全无匹配固定句例外。
- 多行同构数值用标准 Markdown 管道表格（表头＋|---|分隔行＋数据行，前后留空行）；区间用全角～或–，禁半角~。
"""


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _builtin_templates() -> list[dict]:
    """内置模板定义（「定规溯源提示词」内容即当前 config.SYSTEM_PROMPT）。"""
    import config
    ts = _now()
    return [
        {"id": DEFAULT_TEMPLATE_ID, "name": "定规溯源提示词", "content": str(config.SYSTEM_PROMPT),
         "builtin": True, "created_by": "system", "created_at": ts, "updated_at": ts},
        {"id": "concise_direct", "name": "简洁直答提示词", "content": _CONCISE_PROMPT,
         "builtin": True, "created_by": "system", "created_at": ts, "updated_at": ts},
        {"id": "strict_evidence", "name": "严格拒答提示词", "content": _STRICT_PROMPT,
         "builtin": True, "created_by": "system", "created_at": ts, "updated_at": ts},
    ]


# ── KV 读写（不可用时降级进程内存）──────────────────────────────────
_mem_templates: list[dict] | None = None
_mem_active: str = ""


def _read_kv(key: str) -> str | None:
    try:
        from retrieval.feature_flags import get_str_setting
        return get_str_setting(key, "") or None
    except Exception as e:
        logger.debug(f"[prompt-templates] KV 读取 {key} 失败: {e}")
        return None


def _write_kv(key: str, value: str) -> bool:
    try:
        from retrieval.feature_flags import set_str_setting
        return bool(set_str_setting(key, value))
    except Exception as e:
        logger.warning(f"[prompt-templates] KV 写入 {key} 失败（降级内存）: {e}")
        return False


def _sanitize_record(t: dict) -> dict | None:
    if not isinstance(t, dict):
        return None
    tid = str(t.get("id") or "").strip()
    name = str(t.get("name") or "").strip()[:MAX_NAME_LEN]
    content = str(t.get("content") or "")[:MAX_CONTENT_LEN]
    if not tid or not name or not content.strip():
        return None
    return {
        "id": tid, "name": name, "content": content,
        "builtin": bool(t.get("builtin")),
        "created_by": str(t.get("created_by") or ""),
        "created_at": str(t.get("created_at") or ""),
        "updated_at": str(t.get("updated_at") or ""),
    }


def _persist_templates(templates: list[dict]) -> None:
    global _mem_templates
    _mem_templates = templates
    _write_kv(_KV_LIST_KEY, json.dumps(templates, ensure_ascii=False))


def _persist_active(active_id: str) -> None:
    global _mem_active
    _mem_active = active_id
    _write_kv(_KV_ACTIVE_KEY, active_id)


def _load_templates() -> list[dict]:
    """读取模板列表；KV 无记录时播种内置模板。"""
    raw = _read_kv(_KV_LIST_KEY)
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                cleaned = [r for r in (_sanitize_record(t) for t in data) if r]
                if cleaned:
                    return cleaned[:MAX_TEMPLATES]
        except Exception as e:
            logger.warning(f"[prompt-templates] 模板列表解析失败，重新播种: {e}")
    if _mem_templates:
        return _mem_templates
    templates = _builtin_templates()
    _persist_templates(templates)
    return templates


def _resolve_active_id(templates: list[dict]) -> str:
    ids = [t["id"] for t in templates]
    raw = _read_kv(_KV_ACTIVE_KEY) or _mem_active
    if raw in ids:
        return raw
    if DEFAULT_TEMPLATE_ID in ids:
        return DEFAULT_TEMPLATE_ID
    return ids[0] if ids else ""


def list_templates() -> dict:
    """模板列表＋当前启用 ID（全体登录用户可读）。"""
    templates = _load_templates()
    return {"templates": templates, "active_id": _resolve_active_id(templates)}


def get_active_system_prompt() -> str:
    """问答主链路系统提示词解析入口：当前启用模板内容，异常回退 config.SYSTEM_PROMPT。"""
    try:
        templates = _load_templates()
        active_id = _resolve_active_id(templates)
        for t in templates:
            if t["id"] == active_id and t["content"].strip():
                return t["content"]
    except Exception as e:
        logger.warning(f"[prompt-templates] 解析启用提示词失败，回退 SYSTEM_PROMPT: {e}")
    import config
    return str(config.SYSTEM_PROMPT)


def _check_name(templates: list[dict], name: str, exclude_id: str = "") -> str:
    name = str(name or "").strip()[:MAX_NAME_LEN]
    if not name:
        raise ValueError("模板名称不能为空")
    for t in templates:
        if t["name"] == name and t["id"] != exclude_id:
            raise ValueError(f"模板名称「{name}」已存在")
    return name


def create_template(name: str, content: str, username: str = "") -> dict:
    """新建模板（全体登录用户）。"""
    templates = _load_templates()
    if len(templates) >= MAX_TEMPLATES:
        raise ValueError(f"模板数量已达上限（{MAX_TEMPLATES}），请先删除不用的模板")
    name = _check_name(templates, name)
    content = str(content or "")[:MAX_CONTENT_LEN]
    if not content.strip():
        raise ValueError("提示词内容不能为空")
    ts = _now()
    record = {"id": uuid.uuid4().hex[:12], "name": name, "content": content,
              "builtin": False, "created_by": username or "user",
              "created_at": ts, "updated_at": ts}
    templates.append(record)
    _persist_templates(templates)
    return record


def update_template(template_id: str, name: str, content: str) -> dict:
    """编辑模板（仅管理员路由调用）。"""
    templates = _load_templates()
    target = next((t for t in templates if t["id"] == template_id), None)
    if target is None:
        raise KeyError(template_id)
    target["name"] = _check_name(templates, name, exclude_id=template_id)
    content = str(content or "")[:MAX_CONTENT_LEN]
    if not content.strip():
        raise ValueError("提示词内容不能为空")
    target["content"] = content
    target["updated_at"] = _now()
    _persist_templates(templates)
    return target


def delete_template(template_id: str) -> dict:
    """删除模板（仅管理员路由调用）；删除启用中的模板后自动切换到剩余首个。"""
    templates = _load_templates()
    target = next((t for t in templates if t["id"] == template_id), None)
    if target is None:
        raise KeyError(template_id)
    if len(templates) <= 1:
        raise ValueError("至少保留一个提示词模板")
    active_id = _resolve_active_id(templates)
    templates.remove(target)
    _persist_templates(templates)
    if active_id == template_id:
        _persist_active(templates[0]["id"])
    return list_templates()


def activate_template(template_id: str) -> str:
    """切换启用模板（全体登录用户，全局生效）。"""
    templates = _load_templates()
    if not any(t["id"] == template_id for t in templates):
        raise KeyError(template_id)
    _persist_active(template_id)
    return template_id


def reset_template(template_id: str) -> dict:
    """恢复内置模板默认内容（仅管理员路由调用）。"""
    templates = _load_templates()
    target = next((t for t in templates if t["id"] == template_id), None)
    if target is None:
        raise KeyError(template_id)
    if not target.get("builtin"):
        raise ValueError("仅内置模板支持恢复默认")
    default = next((t for t in _builtin_templates() if t["id"] == template_id), None)
    if default is None:
        raise ValueError("该内置模板无默认定义")
    target["name"] = default["name"]
    target["content"] = default["content"]
    target["updated_at"] = _now()
    _persist_templates(templates)
    return target