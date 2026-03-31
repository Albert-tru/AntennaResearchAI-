# AntennaResearchAI

面向探地雷达 / 钻孔天线研究的本地优先智能助手。
旨在构建个人知识检索系统，引入我设定的科研关键词【天线、定向性、工作频段、应用场景、天线效果等】，以图的方式构建论文之间内在的检索关系，激发创新灵感。

本仓库当前是一个可运行的全栈系统：
- 后端：FastAPI + LangGraph + Chroma + BM25 + 可选 GraphRAG
- 前端：Next.js + Graph 可视化
- 异步任务：Celery + Redis（用于仿真任务队列）
- 工具层：MCP Tool Functions（可被 Agent 内部和 MCP Server 复用）

## 1. 当前状态（以代码为准）

### 已实现
- 文献入库与向量检索（Chroma）
- BM25 稀疏检索
- 向量 + BM25 融合检索（RRF + 可选 reranker）
- 查询路由（rag / graph / tool）
- 图检索分支（轻量 LocalGraphRAG + 离线 paper_graph.json 查询接口）
- 工具分支（单位换算、穿透深度估算、参数校验、天线基础计算）
- 问答 API（普通 / 流式）
- 图谱 API（图数据 + 节点详情 + 证据片段）
- 仿真异步任务 API（提交/查询，当前使用占位结果）
- Docker Compose 一键启动 backend + worker + redis + frontend

### 已知限制
- 优化器（Optuna/BoTorch）尚未接入主链路
- CST 真实批处理执行尚未接入（目前任务会生成脚本并写入 mock result）
- 目前 GraphRAG 以轻量实现为主，非 GLiNER + Neo4j 生产版本
- 文档元数据 SQLite 管理尚未系统化落地

## 2. 架构概览

```text
Frontend (Next.js)
    |
    | HTTP
    v
FastAPI (RAG/api.py)
    |
    | invoke
    v
LangGraph Workflow (RAG/Agent/workflow.py)
    |
    +--> router ----> rag_retrieve ----+
    |                                  |
    +--> router ----> graph_retrieve --+--> synthesis --> answer
    |                                  |
    +--> router ----> tool -----------+

Support:
- Retriever: Chroma + BM25 + fusion (+ optional reranker)
- Graph: LocalGraphRAG and offline paper_graph endpoints
- Tooling: mcp_tools.py (domain tools)
- Async simulation: Celery worker + Redis
```

## 3. 关键目录

```text
AIAssistant/
├─ frontend/                    # Next.js 前端
├─ RAG/
│  ├─ api.py                    # FastAPI 服务入口
│  ├─ main.py                   # CLI 入口（build-db / ask / batch-ask / health-check）
│  ├─ mcp_tools.py              # 领域工具函数（可复用）
│  ├─ mcp_server.py             # MCP stdio server
│  ├─ Agent/
│  │  ├─ workflow.py            # LangGraph 编排
│  │  ├─ router.py              # 查询路由
│  │  ├─ nodes.py               # 各节点实现
│  │  ├─ agent_tools.py         # 检索与工具运行器
│  │  ├─ graph_rag.py           # 轻量图检索
│  │  ├─ paper_graph_builder.py # 离线论文图构建
│  │  └─ paper_graph_models.py  # 图数据模型
│  ├─ cst/
│  │  ├─ script_builder.py      # CST 脚本生成
│  │  ├─ result_parser.py       # CST 文本结果解析
│  │  └─ schemas.py             # 仿真输入输出结构
│  ├─ tasks/
│  │  ├─ celery_app.py          # Celery 配置
│  │  └─ simulation_tasks.py    # 仿真异步任务
│  ├─ evaluation/               # 简化评测脚本
│  ├─ Papers/                   # PDF 语料
│  ├─ Chroma_db/                # 向量库持久化目录
│  └─ logs/                     # 运行日志与仿真输出
├─ docker-compose.yml
└─ README.md
```

## 4. 核心后端接口

### 健康检查
- `GET /health`

### 问答
- `POST /ask`
- `GET /ask?query=...`
- `GET /ask-stream?query=...` (SSE)
- `POST /batch-ask`

### 图谱
- `GET /graph?query=...&focus_type=...`
- `GET /graph/node/{node_id}`

### 仿真任务
- `POST /simulate/submit`
- `GET /simulate/{task_id}`

## 5. 快速开始

### 方式 A：Docker（推荐）

```bash
docker compose up -d --build
```

默认端口：
- Frontend: `http://localhost:3000`
- Backend: `http://localhost:8000`
- Redis: `localhost:6379`

### 方式 B：本地后端运行

```bash
cd RAG
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

### CLI 常用命令

```bash
cd RAG
python3 main.py health-check
python3 main.py build-db --papers-dir ./Papers --chroma-path ./Chroma_db --embedding-model-path <model_path>
python3 main.py ask --query "蝶形天线在1GHz常见参数"
python3 main.py batch-ask --queries-file ../test_queries.json
```

## 6. 配置项（常用）

后端读取 `.env` / `RAG/.env`，常用变量：
- `EMBEDDING_MODEL_PATH`
- `VLLM_BASE_URL`
- `VLLM_MODEL`
- `VLLM_MAX_TOKENS`
- `TOP_K`
- `GRAPH_TOP_K`
- `GRAPH_HOPS`
- `MAX_CONTEXT_CHARS`
- `PER_CHUNK_CHARS`
- `CELERY_BROKER_URL`
- `CELERY_RESULT_BACKEND`
- `SIM_JOB_DIR`（仿真任务输出目录，默认 `logs/sim_jobs`）

## 7. 目前效果预览（2026/3/31）

### 构建的知识图谱概览
![alt text](<JL2ISF{]CJN4)CVHHO`L{@R.png>)

### 点击节点可高亮，并在右侧显示节点的详细信息与证据段落
（高亮好丑，我致歉，实在不知道怎么拷打ai了）
![alt text](<3M2PO2%014JHNE$~G$U){@6.png>)

![alt text](<N64X}O%)4{VC@%UPXIT~S4A.png>)

### 问答功能
其实问答功能也和向量检索链路、图谱检索链路挂钩了，本来想的能够流式地展示检索图的路径，还没实现
![alt text](<`HL$~{M2FJZ_0S9Z]]}A}(J.png>)

## 7. MCP 与 Agent 的关系

- `mcp_tools.py` 是领域工具函数本体
- `mcp_server.py` 通过 FastMCP 把工具暴露为 stdio MCP 服务
- Agent 主链路当前直接调用 `mcp_tools.py`（内存调用，低延迟）
- 如果有外部 MCP 客户端（IDE/桌面客户端），可通过 `mcp_server.py` 调用同一套工具

## 8. 最近整理与重构

本次已完成以下整理：
- 明确 Celery 任务模块加载，避免 worker 启动后任务未注册
- 改造 CST 脚本生成器：项目名安全化、空脚本保护
- 改造 CST 结果解析器：文件存在性校验
- 统一仿真任务输出目录为可配置（`SIM_JOB_DIR`）

## 9. 下一步建议（面向可发布）

1. 接入真实 CST Batch Runner，替换 simulation task 的 mock result
2. 增加优化器节点（CSV + Optuna/BoTorch）并接入 workflow
3. 为检索与仿真接口补充自动化测试（最小冒烟 + 回归）
4. 将文档元数据结构化（SQLite/SQLAlchemy）并用于过滤检索

ps：个人感觉最重要的是天线仿真还没验证，这部分弄成了简直大大降低我的牛马研究工作量，交互方面也非常值得考量......
---

项目状态：可运行 MVP（RAG/Graph/Tool/Frontend/Async 全链路可用）
