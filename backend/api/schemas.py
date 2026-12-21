"""
API 请求/响应数据模型（Pydantic v2）

与内部 RetrievalResult 解耦，后续模型优化不影响接口契约。
前端/调用方只需依赖此文件中定义的 Schema。
"""
from __future__ import annotations

from pydantic import BaseModel, Field


# ────────────────── 请求 ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """标准问答请求"""
    query: str = Field(
        ..., min_length=1, max_length=500,
        description="用户问题，如：GB/T 10002.1-2023适用于水温不超过45°C的什么系统",
    )
    vector_store_backend: str | None = Field(
        None, description="向量库后端：chroma / polar，None 时使用全局配置",
    )
    include_page_images: bool = Field(
        False,
        description=(
            "是否在检索上下文中返回页面图片（默认关闭）。"
            "开启后，evidence 中将包含 candidates_with_images 字段，"
            "每个检索分块附带对应的 PDF 页面截图 OSS 签名 URL。"
            "需先在管理后台开启全局图片溯源开关。"
        ),
    )


# ────────────────── 响应 ──────────────────────────────────────────────────

class QueryResponse(BaseModel):
    """标准问答响应（非流式）"""
    answer:      str   = Field(..., description="答案文本")
    layer:       str   = Field(..., description="命中层：L1 / L2 / L3 / fallback")
    confidence:  float = Field(..., description="置信度 0-1")
    hit:         bool  = Field(..., description="是否命中知识库")
    conversation_id: str = Field(
        default="",
        description="本次问答所属会话 ID（与流式接口一致，用于多轮上下文续接）。",
    )
    model:       str   = Field(
        default="",
        description=(
            "本次问答实际使用的 LLM 模型（友好名称），与在线端溯源信息口径一致。"
            "解析规则：req.llm_model or config.LLM_MODEL（已 get_active_profile 同步最新配置），"
            "用于核对接口与在线端是否使用同一模型。原始接口点 ID 见 evidence.llm_model。"
        ),
    )
    evidence:    dict  = Field(
        default_factory=dict,
        description=(
            "轻量溯源元数据：source（最佳出处 standard_code/clause_id/page_num）、"
            "retrieved_sources（全部命中出处）、hint（L1 精确命中信息）、"
            "kb_id/kb_name（本次问答来源知识库）、sources（References 来源摘要，"
            "每项含 kb_id/kb_name）等。"
            "非流式接口不再返回同步渲染的 candidates_with_images；"
            "页面图片签名直链统一由 used_sources[].oss_url 承载。"
        ),
    )
    used_sources: list[dict] = Field(
        default_factory=list,
        description=(
            "真正用于回答的检索上下文（回答中「来源编号：N」写明的来源）。"
            "每项含 {num, standard_code, clause_id, table_id, page_num, page_label, "
            "type, score, text(切块全文), oss_url(页面图片签名直链), "
            "kb_id(来源知识库 ID), kb_name(来源知识库名称)}。"
            "oss_url 上传链路与检索上下文接口 /api/kb/context 一致：生效数据源为 "
            "oss_render 时缺图页并行下载源 PDF→渲染→上传→签名（按请求 kb_id 定位源文件），"
            "已缓存页命中即快速返回；数据源为 ots_snapshot/off 时仅查快照/缓存或置空。"
        ),
    )
    routing: dict | None = Field(
        default=None,
        description="Wiki 路由详情（仅启用 Wiki 检索插件时返回）：应用状态/选中文件/降级原因/质量警告/latency_ms。",
    )
    timing: dict | None = Field(
        default=None,
        description="响应时间拆分（仅启用 Wiki 检索插件时返回）：routing_ms/retrieve_ms/total_ms。",
    )


class StandardInfo(BaseModel):
    """单条标准信息"""
    code:         str = Field(..., description="标准号，如 GB/T 10002.1-2023")
    title:        str = Field(..., description="标准标题")
    category:     str = Field("", description="品类")
    clause_count: int = Field(0, description="条款数")
    table_count:  int = Field(0, description="表格数")
    page_count:   int = Field(0, description="页数")


class InfoResponse(BaseModel):
    """知识库统计信息"""
    standards:             list[StandardInfo] = Field(default_factory=list)
    total_clauses:         int = 0
    total_tables:          int = 0
    total_routes:          int = 0
    vector_count:          int = 0
    simple_rag_count:      int = 0
    vector_store_backend:  str = Field("", description="当前向量库后端：chroma / polar")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status:          str  = "ok"
    kb_loaded:       bool = False
    standards_count: int  = 0
    clauses_count:   int  = 0
    tables_count:    int  = 0


class ErrorResponse(BaseModel):
    """错误响应"""
    error:   bool = True
    message: str
