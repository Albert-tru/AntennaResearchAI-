# AntennaResearchAI-

> 面向探地雷达 / 钻孔天线设计的智能研究助手
> 技术选型与项目规划文档 · v1.0

---

## 目录

1. [项目背景](#1-项目背景)
2. [核心痛点](#2-核心痛点)
3. [系统架构概览](#3-系统架构概览)
4. [开发路线图](#4-开发路线图)
5. [技术选型详解](#5-技术选型详解)
   - 5.1 [文档解析层](#51-文档解析层)
   - 5.2 [Embedding 模型](#52-embedding-模型)
   - 5.3 [向量数据库](#53-向量数据库)
   - 5.4 [GraphRAG 路线](#54-graphrag-路线)
   - 5.5 [检索融合策略](#55-检索融合策略)
   - 5.6 [LLM 生成层](#56-llm-生成层)
   - 5.7 [编排框架](#57-编排框架)
   - 5.8 [优化器](#58-优化器-阶段二)
   - 5.9 [CST 自动化](#59-cst-自动化-阶段三)
6. [项目目录结构](#6-项目目录结构)
7. [核心数据结构](#7-核心数据结构)
8. [差异化亮点](#8-差异化亮点)
9. [依赖清单](#9-依赖清单)

---

## 1. 项目背景

探地雷达（GPR）与钻孔天线设计是一个高度专业化的工程领域，兼具电磁仿真、地质环境、机械约束三重复杂性。现有通用 AI 工具无法理解：

- 土壤介电常数对天线性能的影响
- 钻孔直径对天线结构的几何约束
- 高温高压工况下的材料退化机制
- 时域脉冲波形对探测深度的意义

**AntennaResearchAI** 旨在将领域知识、历史仿真数据与大语言模型能力结合，构建一套专为天线工程师设计的智能研究平台。

---

## 2. 核心痛点

| 痛点 | 现状 | AI 可做的 |
|------|------|-----------|
| 文献检索慢、跨论文综合难 | 手动读论文，靠记忆关联 | RAG 精准召回 + 综述自动生成 |
| 参数设计依赖经验，难以复用 | 经验散落在工程师脑中 | 历史数据结构化 + 代理模型优化 |
| 仿真流程繁琐，CST 操作重复 | 手动建模、手动跑参数扫描 | LLM 生成 VBA 宏 + 自动解析结果 |
| 领域知识碎片化，新人上手慢 | 口口相传，文档分散 | GraphRAG 知识图谱 + 演化地图 |

---

## 3. 系统架构概览

```
输入层
  ├── 学术论文 PDF（IEEE、期刊）
  ├── 历史仿真报告（CST/HFSS 导出）
  ├── 工况手册（钻孔规范、探地雷达标准）
  └── 网络元数据（Semantic Scholar API）
         │
         ▼
文档解析层
  pymupdf + pdfplumber + Unstructured + SentenceWindowNodeParser
         │
    ┌────┴────┐
    │         │
    ▼         ▼
RAG 流水线         GraphRAG 流水线
Embedding          实体抽取（GLiNER）
向量数据库          图数据库（NetworkX / Neo4j）
混合检索            图推理 + 社区摘要
    │         │
    └────┬────┘
         │
         ▼
  检索融合 + 重排序
  LangGraph 编排
         │
         ▼
  LLM 生成层
  GPT-4o / Claude / Qwen2.5 / DeepSeek
         │
         ▼
  输出：问答 · 综述 · 参数推荐 · 仿真脚本
```

---

## 4. 开发路线图

### 阶段一：知识基础（第 1 周，立即可用）

**目标：** 能问、能查、能召回专业文献，能推理

- 把天线论文 PDF 入库（`db_build.py`）
- 实现混合检索（向量 + BM25）
- 测试问答：`"蝶形天线在 1GHz 的典型参数是什么？"`
- 测试综述：`"写综述：探地雷达天线设计方法综述"`
- 同步构建轻量 GraphRAG（GLiNER 实体抽取 + NetworkX 建图）
- 入库时顺便写 SQLite 元数据（论文·作者·年份），为阶段四埋点

**关键风险：** PDF 公式解析不完美，接受上限——pymupdf 保留 Unicode 近似，够用于问答。

---

### 阶段二：优化核心（第 2 周）

**目标：** 能算、能优化，历史数据驱动参数推荐

- 整理历史仿真数据为 CSV（20 条即可起步）
- 实现 `AntennaOptimizer`（高斯过程 + Optuna / botorch）
- 接入 LangGraph 成为独立节点
- CSV 核心列：`freq_ghz, arm_length_mm, flare_angle_deg, feed_gap_mm, substrate_er, s11_db, bandwidth_mhz, sim_tool`

**关键风险：** 特征选取要克制，先选 3–5 个最敏感参数，避免维度灾难。

---

### 阶段三：CST 自动化（第 3 周）

**目标：** 打通输入指标 → 推荐参数 → 仿真脚本 → 解析结果完整闭环

- 实现 `gen_cst_script.py`（模板化 VBA 宏，LLM 只填参数值）
- 实现 `parse_cst_result.py`（解析 S11 文件，提取关键指标）
- LangGraph 打通完整 Pipeline

**关键风险：** LLM 自由生成 VBA 易出单位错误（mm vs m）。方案：固定 VBA 结构模板，LLM 仅填充 `{arm_length}` 等占位符。

---

### 阶段四：GraphRAG 知识图谱（可选，第 4 周起）

**目标：** 领域知识图谱化，支持"演化追踪"类复杂推理

- 用 `db_annotate_entities.py` 抽取论文实体（GLiNER）
- 构建 NetworkX 图：`论文 → 方法 → 参数 → 应用场景`
- 实现"领域演化地图"可视化（Plotly / D3.js）
- 论文量 > 200 篇后迁移至 Neo4j

---

## 5. 技术选型详解

### 5.1 文档解析层

| 工具 | 用途 | 推荐理由 |
|------|------|----------|
| `pymupdf` | PDF 正文提取，保留布局 | 速度快，中英文都好 |
| `pdfplumber` | 表格精准提取 | S 参数表格首选 |
| `Unstructured` | Word / PPT / 内部报告 | 一站式混合文档 |
| `SentenceWindowNodeParser` | 分块，保留上下文窗口 | LlamaIndex 原生，效果好 |

**分块策略建议：** `chunk_size=512, chunk_overlap=64`，窗口大小 `window_size=3`，天线参数描述跨句常见，窗口不能太小。

---

### 5.2 Embedding 模型

| 模型 | 语言 | 部署 | 建议 |
|------|------|------|------|
| `BAAI/bge-m3` | 中英双语 | 本地（需 GPU） | **首选**，天线论文中英混合 |
| `text-embedding-3-small` | 英文为主 | OpenAI API | 快速原型期可用 |
| `jina-embeddings-v3` | 多语言，长文档 | 本地 / API | 备选，长报告效果好 |

**维度选择：** bge-m3 默认 1024 维，对于天线知识库规模（< 5 万条）不需要降维。

---

### 5.3 向量数据库

| 数据库 | 优势 | 适用阶段 |
|--------|------|----------|
| `ChromaDB` | 本地零配置，Python 原生 | 阶段一（< 1 万条）|
| `Weaviate` | 自带混合检索（BM25 + 向量）| 论文量 > 100 篇后 |
| `Qdrant` | 性能强，支持 payload 过滤 | 需要按频段 / 天线类型过滤时 |

**推荐路径：** 阶段一用 ChromaDB 快速验证，后续按论文量决定是否迁移。

---

### 5.4 GraphRAG 路线

#### 方向 A：Microsoft GraphRAG（重量级）

微软开源框架，自动实体抽取、社区摘要、全局问答。

- 优势：效果强，适合"探地雷达领域综述"类全局问题
- 劣势：每次索引需大量 LLM 调用，成本高
- 建议：论文量 > 300 篇、有稳定 API 预算时采用

#### 方向 B：自建轻量图（推荐，阶段一采用）

```
GLiNER 实体抽取 → NetworkX 建图 → 自定义图遍历查询
```

**天线领域核心实体类型：**

| 实体类型 | 示例 |
|----------|------|
| 天线结构 | 蝶形、偶极子、喇叭、螺旋、贴片 |
| 关键参数 | 臂长、张角、馈电间距、带宽、S11 |
| 应用场景 | 探地雷达、钻孔探测、地下管道 |
| 频段 | L 波段、UWB、1GHz、500MHz |
| 材料 | FR4、PTFE、空气填充 |
| 方法 | FDTD、FEM、矩量法、遗传算法 |

- 优势：实体类型固定，GLiNER fine-tune 成本低；完全本地；可控
- 适用：阶段一至三，100 篇论文以内 NetworkX 完全够用

---

### 5.5 检索融合策略

**三级递进，按阶段采用：**

**级别 1（阶段一）：简单合并**
向量 Top-K + 图路径结果直接拼接进 prompt。实现简单，有冗余，够用。

**级别 2（阶段二）：重排序**
使用 `BGE-reranker-v2-m3` 或 `Cohere rerank` 对合并结果重新打分。质量明显提升，推荐作为生产配置。

**级别 3（阶段三）：LangGraph 路由**
两路检索作为独立节点，由 Router Agent 决策：精确参数查询走向量检索，跨论文推理走图检索。

---

### 5.6 LLM 生成层

| 模型 | 适用场景 | 部署方式 |
|------|----------|----------|
| `Qwen2.5-72B` | 中英双语，本地隐私 | 本地 GPU 服务器 |
| `DeepSeek-R1` | 推理型任务，综述写作 | API（低价）|
| `GPT-4o` | 最强综合能力 | OpenAI API |
| `Claude 3.5 Sonnet` | 长文档理解，结构化输出 | Anthropic API |

**建议策略：**
- 日常问答：`DeepSeek` API（成本最低）
- 综述写作：`Claude 3.5` 或 `GPT-4o`
- 本地优先 / 涉密数据：`Qwen2.5-72B` 本地部署

---

### 5.7 编排框架

**LangGraph**（推荐，非普通 LangChain Agents）

```
原因：
1. 状态管理清晰，仿真任务失败易回滚
2. 支持条件边（Router）、循环（Optimizer 迭代）
3. 天然支持多 Agent 并行（文献检索 + 参数优化同时跑）
```

核心节点规划：

```
UserInput → Router
  ├── RAGNode（向量 + 图检索）
  ├── OptimizerNode（高斯过程优化）
  ├── SimulationNode（CST 脚本生成 + 解析）
  └── SynthesisNode（LLM 生成最终答案）
```

---

### 5.8 优化器（阶段二）

| 组件 | 选型 | 理由 |
|------|------|------|
| 代理模型 | 高斯过程（`botorch`） | 小样本（20–100 条）效果最好 |
| 超参搜索 | `Optuna` | 与 botorch 配合，支持多目标 |
| 特征选取 | 臂长、张角、馈电间距（优先） | 最敏感 3–5 个参数，避免维度灾难 |

**CSV 最小列集：**

```
freq_ghz, arm_length_mm, flare_angle_deg, feed_gap_mm,
substrate_er, s11_db, bandwidth_mhz, sim_tool, note
```

---

### 5.9 CST 自动化（阶段三）

**核心设计原则：模板化，LLM 只填值，不生成结构**

```
vba_templates/
  ├── bowtie_antenna.vba       # 蝶形天线模板
  ├── dipole_antenna.vba       # 偶极子天线模板
  └── horn_antenna.vba         # 喇叭天线模板

占位符规范：
  {freq_ghz}         工作频率
  {arm_length_mm}    臂长
  {flare_angle_deg}  张角
  {feed_gap_mm}      馈电间距
  {sim_time_ns}      仿真时间
```

**S11 解析目标指标：**

```python
{
    "s11_min_db": float,       # 最小 S11 值
    "s11_min_freq_ghz": float, # 最小 S11 对应频率
    "bandwidth_mhz": float,    # -10dB 带宽
    "center_freq_ghz": float,  # 中心频率
    "return_loss_db": float    # 回波损耗
}
```

---

## 6. 项目目录结构

```
AntennaResearchAI/
├── config/
│   ├── config.py              # 全局配置
│   └── .env                   # API 密钥（不入 git）
│
├── rag/
│   ├── db_build.py            # PDF 入库，建向量索引
│   ├── retriever.py           # 混合检索（BM25 + 向量）
│   └── qa_chain.py            # 问答 + 综述生成
│
├── graph_rag/
│   ├── annotate_entities.py   # GLiNER 实体抽取
│   ├── knowledge_graph.py     # NetworkX 图构建
│   ├── graph_retriever.py     # 图路径查询
│   └── evolution_map.py       # 领域演化可视化
│
├── optimizer/
│   ├── antenna_optimizer.py   # 高斯过程 + Optuna 主入口
│   └── surrogate_model.py     # botorch 代理模型
│
├── cst/
│   ├── gen_cst_script.py      # 模板填充，生成 VBA 宏
│   ├── parse_cst_result.py    # S11 文件解析
│   └── vba_templates/         # 天线 VBA 模板库
│       ├── bowtie_antenna.vba
│       ├── dipole_antenna.vba
│       └── horn_antenna.vba
│
├── graph/
│   ├── langgraph_flow.py      # LangGraph 主编排
│   └── pipeline.py            # 完整闭环 Pipeline
│
├── utils/
│   ├── pdf_parser.py          # pymupdf + pdfplumber 解析
│   ├── metadata_store.py      # SQLite 元数据管理
│   └── unit_converter.py      # 单位换算工具
│
├── data/
│   ├── papers/                # 原始 PDF 存放
│   ├── sim_history.csv        # 历史仿真数据
│   └── antenna_params_db/     # 专业参数库（材料、介电常数等）
│
├── main.py                    # 统一 CLI 入口
├── requirements.txt
└── README.md
```

---

## 7. 核心数据结构

### 论文元数据（SQLite）

```sql
CREATE TABLE papers (
    id          TEXT PRIMARY KEY,
    title       TEXT,
    authors     TEXT,
    year        INTEGER,
    journal     TEXT,
    antenna_type TEXT,          -- 蝶形 / 偶极子 / 喇叭 ...
    freq_range  TEXT,           -- 如 "0.5-2GHz"
    application TEXT,           -- 探地雷达 / 钻孔 / ...
    file_path   TEXT,
    indexed_at  DATETIME
);
```

### 实体图节点（NetworkX）

```python
# 节点类型
node_types = ["paper", "antenna_type", "parameter", "method", "material", "application", "freq_band"]

# 边类型
edge_types = ["proposes", "uses_method", "targets", "achieves", "cites", "derives_from"]

# 示例
G.add_node("bowtie_antenna", type="antenna_type", label="蝶形天线")
G.add_node("paper_001",      type="paper",        title="...", year=2022)
G.add_edge("paper_001", "bowtie_antenna", relation="proposes")
G.add_edge("paper_001", "GPR",           relation="targets")
```

### 仿真历史 CSV

```
freq_ghz, arm_length_mm, flare_angle_deg, feed_gap_mm, substrate_er, s11_db, bandwidth_mhz, sim_tool, note
1.0,      75.0,          60.0,            2.5,         1.0,          -18.5,  420.0,          CST,      "空气填充蝶形"
1.0,      80.0,          65.0,            3.0,         1.0,          -22.1,  510.0,          CST,      "加宽张角"
```

---

## 8. 差异化亮点

通用天线 AI 工具不具备以下能力，这是 AntennaResearchAI 的核心壁垒：

| 专有能力 | 实现方式 |
|----------|----------|
| 钻孔直径约束校验 | Skill 工具：几何约束验证函数 |
| 土壤介电常数影响建模 | 参数库 + RAG 检索地质类型 |
| 高温高压材料筛选 | 结构化材料数据库 + 条件过滤 |
| 时域脉冲波形分析 | CST 解析 + 穿透深度估算 Skill |
| 历史仿真经验复用 | 高斯过程代理模型 + CSV 知识库 |
| 探地雷达专用综述生成 | GraphRAG 图推理 + LLM 综合写作 |

---

## 9. 依赖清单

```
# 文档解析
pymupdf>=1.23.0
pdfplumber>=0.10.0
unstructured>=0.11.0

# RAG 框架
llama-index>=0.10.0
langchain>=0.2.0
langgraph>=0.1.0

# Embedding & 向量库
chromadb>=0.4.0
sentence-transformers>=2.7.0   # bge-m3

# GraphRAG
gliner>=0.1.0
networkx>=3.2
neo4j>=5.0                     # 阶段四可选

# 优化器
botorch>=0.10.0
optuna>=3.5.0

# 重排序
FlagEmbedding>=1.2.0           # BGE reranker

# LLM 接入
openai>=1.30.0
anthropic>=0.25.0

# 工具
pandas>=2.0.0
numpy>=1.26.0
plotly>=5.20.0                 # 可视化
sqlalchemy>=2.0.0              # SQLite 元数据
python-dotenv>=1.0.0
```

---

*文档版本：v1.0 · 最后更新：2026-03*
*项目状态：阶段一开发中*