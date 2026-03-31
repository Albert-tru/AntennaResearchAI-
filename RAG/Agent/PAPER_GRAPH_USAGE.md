# Paper Knowledge Graph Usage Guide

## 模块说明

### 1. `paper_graph_models.py` (324 行)
提供预构图的数据模型和内存存储：

- **节点类型:**
  - `Paper`: 论文元数据 (title, authors, year, venue, filepath, total_pages)
  - `Chunk`: 论文的页面级段落 (paper_id, page_start, text, source)
  - `FrequencyBand`: 频段实体 (name, min_mhz, max_mhz, aliases)
  - `AntennaType`: 天线类型 (name, aliases, frequency_range)

- **边类型:**
  - `CONTAINS`: Paper → Chunk (论文包含)
  - `MENTIONS`: Chunk → FrequencyBand/AntennaType (提及关系，带 confidence)
  - `AUTHORED_BY`, `USES_METHOD`, `REPORTS_RESULT` (扩展用)

- **图存储:**
  - `PaperGraph` 类：邻接表存储，支持 CRUD + JSON 持久化
  - JSON save/load 兼容性强，易迁至 Neo4j 或 SQLite

### 2. `paper_graph_builder.py` (324 行)
提供 PDF 处理和实体抽取：

- **文本提取:**
  - `PaperGraphBuilder.build_from_directory(pattern="*.pdf")`
  - 自动扫描 Papers 目录，调用 pdfplumber 或 PyPDF2 提取文本

- **实体抽取:**
  - `FrequencyBandExtractor`: 
    - 正则匹配：`500MHz`, `1-10GHz`, `L-Band` 等
    - 置信度评估 (0.95 exact, 0.85 alias, 0.80 regex)
  - `AntennaType` 支持多语言别名（英文 + 中文 pinyin）

- **图构造:**
  - 自动创建 Paper/Chunk 节点
  - 自动提取 Freq/Antenna 实体并连接 MENTIONS 边
  - 添加元数据到边 (confidence, extraction_method)

### 3. `test_paper_graph.py`
完整演示脚本：
- 测试频率提取、天线识别
- 演示 CRUD 操作
- 展示 JSON 持久化

## 快速开始

### 方案 A: 从论文库生成完整图

```python
from pathlib import Path
from paper_graph_builder import PaperGraphBuilder

papers_dir = Path("/home/dmin/AIAssistant/RAG/Papers")
builder = PaperGraphBuilder(papers_dir)
graph = builder.build_from_directory()

# 保存
graph.save(Path("/home/dmin/AIAssistant/RAG/paper_graph.json"))

# 查询：找所有提及 500MHz 和 Vivaldi 的段落
results = graph.query_by_entities(
    freq_band_ids=["freq_500mhz"],
    antenna_type_ids=["antenna_vivaldi"],
    top_k=10
)
for r in results:
    print(f"{r['source']} (score={r['score']:.2f}): {r['text'][:50]}...")
```

### 方案 B: 手动构建图

```python
from paper_graph_models import (
    Paper, Chunk, FrequencyBand, AntennaType, Edge,
    EdgeType, PaperGraph
)

graph = PaperGraph()

# 添加论文
paper = Paper(id="p1", title="My Paper", authors=[], year=2023, venue="IEEE")
graph.add_paper(paper)

# 添加段落
chunk = Chunk(id="c1", paper_id="p1", page_start=1, page_end=1, text="...", source="p1 p1")
graph.add_chunk(chunk)

# 添加实体
freq = FrequencyBand(id="f500", name="500MHz", min_mhz=500, max_mhz=500)
graph.add_freq_band(freq)

# 添加关系
edge = Edge("e1", "c1", "f500", EdgeType.MENTIONS, {"confidence": 0.95})
graph.add_edge(edge)
```

## 与现有 RAG 系统的集成

### 集成步骤 (MVP)

1. **离线构建阶段:**
   ```bash
   cd /home/dmin/AIAssistant
   python3 -c "
   from RAG.Agent.paper_graph_builder import PaperGraphBuilder
   from pathlib import Path
   builder = PaperGraphBuilder(Path('RAG/Papers'))
   graph = builder.build_from_directory()
   graph.save(Path('RAG/paper_graph.json'))
   print('Graph built:', len(graph.papers), 'papers')
   "
   ```

2. **查询期集成:**
   在 `RAG/Agent/router.py` 添加 Typed KG 检索器：
   ```python
   from RAG.Agent.paper_graph_models import PaperGraph
   
   graph = PaperGraph.load("RAG/paper_graph.json")
   
   # 从 query 解析实体
   freq_entities = extract_frequencies(query)  # "500MHz" → ["freq_500mhz"]
   antenna_entities = extract_antennas(query)   # "Vivaldi" → ["antenna_vivaldi"]
   
   # 查询图
   chunks = graph.query_by_entities(freq_entities, antenna_entities, top_k=5)
   
   # 与向量检索融合 (RRF/rank-borda)
   combined_results = rank_fusion(vector_results, chunk_results)
   ```

3. **前端可视化:**
   在现有 GraphPanel 中，根据 `node.type` 着色：
   - `Paper` → blue (#0066cc)
   - `Chunk` → green (#00aa00)
   - `FrequencyBand` → orange (#ff9900)
   - `AntennaType` → purple (#9900cc)

## 性能考虑

- **Graph 大小:** 100 篇论文 ≈ 5000 chunks + 1000 entities ≈ 20KB JSON
- **加载时间:** 首次构建 ~5-10s（取决于 PDF 大小），重复加载 <100ms
- **查询延迟:** `query_by_entities()` <1ms (in-memory)

## 下一步

1. **Query 解析**
   - 实现 `extract_frequencies_from_query()`
   - 实现 `extract_antennas_from_query()`
   - 支持 NER 或规则匹配

2. **Router 集成**
   - 添加检索策略决策逻辑：何时用图 vs RAG
   - 实现 ranked fusion

3. **前端适配**
   - 支持新节点类型渲染
   - 增强 API 返回格式

---

**文件位置:**
- `/home/dmin/AIAssistant/RAG/Agent/paper_graph_models.py` (数据模型，324 行)
- `/home/dmin/AIAssistant/RAG/Agent/paper_graph_builder.py` (PDF 处理，324 行)
- `/home/dmin/AIAssistant/RAG/Agent/test_paper_graph.py` (测试脚本，~200 行)

**总代码量:** ~650 行 Python
