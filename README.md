[English](README_EN.md) | **简体中文**

# HrRAG（Epistis）— 层级检索增强的标准文档问答系统

HrRAG 是一套面向**标准/规范类文档**（如国标 PDF）的开源 RAG 问答与评测平台：
将 PDF 解析为「文档 → 章节 → 条款/表格」的层级知识库（PageIndex），
通过向量召回 + 关键词 + 属性路由 + 知识图谱（GraphRAG）多路混合检索与重排，
实现可溯源（页码/条款级证据）的高质量问答。

> **只需一个模型 API Key（默认适配阿里云百炼），即可完整运行。**
> 默认使用本地 Chroma 向量库 + SQLite，零外部服务依赖；pgvector / PostgreSQL / Redis 等均为可选。

## 功能特性

- **知识库构建**：PDF 上传 → VLM 页面解析 → 层级切块（条款/表格）→ 向量化入库；支持增量构建、多知识库隔离管理
- **混合检索问答**：向量召回 + 关键词索引 + 属性路由 + GraphRAG 图谱检索，Rerank 精排，SSE 流式输出
- **答案溯源**：条款级证据引用，页面图片高亮定位（本地 OCR 行匹配，零额外 API 花费）；页面截图默认本地存储（`data/page_images/`，后端签名端点分发），OSS 存储可选
- **评测中心**：批量用例评测、多模型对比、LLM 裁判打分、检索上下文导出分析
- **模型接入管理**：OpenAI 兼容端点自由切换（百炼 / OpenAI / DeepSeek / 本地 vLLM 等），管理后台可视化配置
- **工程化**：Redis 缓存（可选，自动降级进程内 LRU）、启动预热、LLM 全链路日志、权限管理

## 架构概览

**RAG 全链路知识查询架构**（意图识别 · 双链路知识库 · 检索模块 · 回答模块 · 评测模块）：

![RAG全链路知识查询架构图](docs/architecture.png)

```mermaid
graph TB
    A[React + Vite 前端] --> B[FastAPI 后端]
    B --> C[检索引擎: 向量 + 关键词 + 属性路由 + GraphRAG]
    C --> D[(向量库: Chroma 默认 / pgvector 可选)]
    B --> E[(应用库: SQLite 默认 / PostgreSQL 可选)]
    B --> F[模型服务: OpenAI 兼容 API<br/>默认阿里云百炼]
    B --> G[知识库构建: PDF → PageIndex → 向量化]
```

## 效果亮点

平台能力已通过 **4 组 × 2000 题消融实验** 与 **6 组 × 100 题对比实验** 验证（共 10,000+ 条 LLM-as-judge 评判，同裁判模型同口径）：

| 实验 | 结果 |
|------|------|
| 小模型 + 完整 RAG 链路 vs 最强联网大模型直答 | 准确率 **83% vs 55%**（+28pp），幻觉率 **2% vs 36%**，质量分 7.33 vs 3.94 |
| Wiki 意图路由（消融验证） | 准确率净增益 **+7.9pp**（同题胜负 590 : 215） |
| A-RAG 智能二次召回（消融验证） | 准确率净增益 **+3.2pp**（同题胜负 459 : 227） |
| GraphRAG 独立链路（消融验证） | 准确率 **+11.0pp**（高准高代价：成功率 86.4%、时延 ×3.6） |
| 稳定性 | 8,000 次真实调用成功率 **99.08%**，主接口成功样本零空回答 |

> 联网直答在数值查表类题目上因「过时数据主导 / 多来源拼接 / 无据编造」幻觉率达 36%~51%，不适合工业数值场景；
> 平台通过【来源N】内联引用 + 证据图回原文的四步溯源链，保证每个数值可审计。

## 快速开始

### 方式一：Docker Compose（推荐）

```bash
# 1. 配置模型 API Key
cp backend/.env.example backend/.env
# 编辑 backend/.env，填入 LLM_API_KEY（百炼 API Key：https://bailian.console.aliyun.com/）

# 2. 构建并启动
docker compose up -d --build

# 3. 访问
#   Web:     http://localhost:8080
#   API 文档: http://localhost:8000/docs
```

> 国内构建加速：docker-compose.yml 中放开 `PIP_INDEX_URL` / `NPM_REGISTRY` 构建参数注释。

### 方式二：Windows 一键脚本

```bat
:: 1. 复制 backend\.env.example 为 backend\.env，填入 LLM_API_KEY
:: 2. 双击或在终端运行：
start_server.bat      :: 后端（自动安装依赖，http://localhost:8000）
start_frontend.bat    :: 前端（自动 npm install，http://localhost:5173）
```

### 方式三：手动启动（跨平台）

```bash
# 后端（Python 3.10+）
cd backend
pip install -r requirements.txt
cp .env.example .env        # 填入 LLM_API_KEY
python server.py --host 0.0.0.0 --port 8000

# 前端（Node 18+）
cd frontend
npm ci
npm run dev                 # http://localhost:5173（/api 自动代理到 8000）
```

### 默认账号

首次启动自动创建本地账号（生产部署请务必修改密码）：

| 账号 | 密码 | 角色 | 密码覆盖环境变量 |
|------|------|------|------------------|
| admin | admin123 | 管理员 | `ADMIN_INITIAL_PASSWORD` |
| demo | demo123 | 普通用户 | `DEMO_INITIAL_PASSWORD` |

### 第一次使用

1. 以 admin 登录 → 「知识库管理」上传标准 PDF → 构建知识库（VLM 解析 + 向量化）
2. 构建完成后进入「问答」页提问，答案附带条款/页码级证据
3. 「评测中心」可批量跑用例、对比不同模型效果

## 模型配置

默认全部模型均为[阿里云百炼](https://bailian.console.aliyun.com/)（DashScope）OpenAI 兼容端点可用模型，
**只需在 `backend/.env` 填写 `LLM_API_KEY`**：

| 用途 | 环境变量 | 默认模型 |
|------|----------|----------|
| 问答主模型 | `LLM_MODEL` | qwen-plus |
| 向量化 | `EMBED_MODEL` | text-embedding-v4 |
| 重排 | `RERANK_MODEL` | gte-rerank-v2 |
| PDF 页面解析（VLM） | `VLM_MODEL` | qwen-vl-plus |
| Query 理解 | `QUERY_LLM_MODEL` | qwen-flash |
| 评测裁判 | `EVAL_MODEL` | qwen-plus |

切换其他供应商：修改 `LLM_API_BASE`（任意 OpenAI 兼容端点）与对应模型名即可；
也可在管理后台「模型接入」页可视化修改。配置优先级：Nacos（可选）> 环境变量 > `backend/.env` > 代码默认值。
前端模型下拉列表随实际配置动态生成：自定义 `LLM_MODEL` 等会自动出现在选项首位；
非百炼端点时仅列实际配置的模型，避免列出该端点不可用的模型。

## 可选集成

所有可选集成**默认关闭**，未配置时自动降级，不影响核心功能：

| 集成 | 用途 | 启用方式 |
|------|------|----------|
| pgvector | 生产级向量库（替代本地 Chroma） | `docker compose --profile pgvector up -d`，`.env` 设 `VECTOR_STORE_BACKEND=polar` + `POLARDB_*` |
| PostgreSQL 应用库 | 替代 SQLite（会话/用户/评测历史） | `.env` 设 `APP_DB_HOST` 等 |
| Redis | 跨进程缓存/队列 | `.env` 设 `REDIS_URL`（不可达自动降级进程内 LRU） |
| Nacos | 配置中心（敏感配置统一下发） | `.env` 设 `NACOS_SERVER` 等 |
| 阿里云 OSS | 知识库批量导入源文件 / 页面图片 OSS 存储（可选，页面图片默认本地存储） | `.env` 设 `OSS_*`；页面图片走 OSS 另设 `PAGE_IMAGE_STORAGE=oss` |

## 云资源接入（阿里云）

配备云资源后**无需改代码**，按下表填 `backend/.env`（或 Nacos 下发）即可接入：

| 云资源 | 对应配置 | 说明 |
|--------|----------|------|
| 百炼（DashScope） | `LLM_API_KEY` | 默认已适配，填 Key 即用 |
| PolarDB PostgreSQL / RDS PostgreSQL | `VECTOR_STORE_BACKEND=polar` + `POLARDB_HOST/PORT/DATABASE/USER/PASSWORD/SCHEMA` | 需 pgvector 扩展；首次连接自动建表（账号需 schema 级 CREATE 权限）；`POLARDB_VECTOR_DIM` 须与 Embedding 模型维度一致（text-embedding-v4 = 1024） |
| 同上（应用库） | `APP_DB_HOST/PORT/NAME/USER/PASSWORD` | 会话/用户/评测历史；可与向量库共用实例；不可达自动回退 SQLite |
| MSE Nacos / 自建 Nacos | `NACOS_SERVER/NAMESPACE/DATA_ID/GROUP` + 鉴权（`NACOS_USERNAME/PASSWORD` 或 MSE RAM `NACOS_AK/NACOS_SK`） | YAML 配置结构见 `backend/nacos_config.py` 顶部说明；优先级 Nacos > 环境变量 > .env；不可达自动降级 |
| 云数据库 Redis / Tair | `REDIS_URL=redis://:password@host:6379/0` | 不可达自动降级进程内 LRU |
| OSS | `OSS_ENDPOINT/OSS_BUCKET/OSS_ACCESS_KEY/OSS_ACCESS_SECRET` | 批量导入源文件 / 上传文件持久化；页面图片默认本地存储，设 `PAGE_IMAGE_STORAGE=oss` 后上传 OSS |
| Tablestore（可选） | `pip install -r requirements-extras.txt` + Nacos `page_snapshot.ots` | 页面快照溯源（外部 OCR 平台写入），默认本地渲染 |

**接入注意事项**

- **网络地址选择**：VPC 内网地址仅同 VPC 内可达（ECS/ACK 部署用内网地址，低延迟免流量费）；
  本地开发机在 VPC 之外，须使用实例的**公网地址**并配置白名单。两者不可混用。
- **连接数上限**：多副本部署时保证 `副本数 × POLARDB_VECTOR_POOL_MAX < 数据库 max_connections`
  （应用库连接池 `APP_DB_POOL_SIZE` 同理）。
- **数据迁移**：本地运行一段时间后切换到 PG 应用库，可用
  `python backend/migrate_sqlite_to_polardb.py` 将 SQLite 历史数据（用户/会话/评测）导入远端。
- **容器部署（ECS Docker / ACK）**：前后端 Dockerfile 均已就绪；健康检查 `GET /api/health`；
  后端数据目录 `/app/data` 建议挂持久卷（Chroma/SQLite/上传文件）；
  敏感配置经环境变量或 Nacos 注入，勿写入镜像。

## 目录结构

```
├── backend/               # FastAPI 后端
│   ├── server.py          # 服务入口
│   ├── config.py          # 全局配置（.env / 环境变量 / Nacos）
│   ├── app/               # 路由、认证、应用数据库
│   ├── knowledge_base/    # PDF 解析、PageIndex、页面图片
│   ├── kb_framework/      # 知识库增量构建框架
│   ├── retrieval/         # 混合检索引擎
│   ├── graph_rag/         # 知识图谱构建与检索
│   ├── evaluation/        # 评测中心
│   ├── vector_store/      # 向量库抽象层（chroma / polar 双后端）
│   ├── infra/             # 缓存、队列等基础设施
│   └── .env.example       # 配置模板（复制为 .env）
├── frontend/              # React + Vite + TypeScript 前端
├── docs/                  # 架构图等文档资源
├── docker-compose.yml     # 一键部署（backend + frontend + 可选 pgvector）
├── start_server.bat       # Windows 后端一键启动
└── start_frontend.bat     # Windows 前端一键启动
```

## API 文档

服务启动后访问 `http://localhost:8000/docs`（Swagger UI）。
所有 `/api/*` 接口需携带 Bearer Token（登录接口获取，默认有效期 24 小时；
本地页面图片端点 `/api/kb/page-image/*` 除外，其自带 HMAC 签名校验），
支持程序化调用：问答、检索上下文、召回、知识库文件管理等。

## 技术栈

- **后端**：Python / FastAPI / SQLAlchemy / ChromaDB / pgvector / NetworkX / PyMuPDF / RapidOCR
- **前端**：React 18 / TypeScript / Vite / ECharts
- **部署**：Docker Compose / Nginx

## License

[MIT](LICENSE)