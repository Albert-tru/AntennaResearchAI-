# 阶段一：Router + GraphRAG 基础落地

## 已完成内容
1. 将工作流升级为多分支：预处理 -> 路由 -> RAG检索/Graph检索/Tool -> 综合生成。
2. 路由器支持返回路径、置信度、命中关键词与路由原因。
3. 新增本地 GraphRAG 重排能力：从召回文本中抽取实体，构建轻量图并按 hop 扩展。
4. 在状态中增加 retrieval_trace，用于记录每一阶段的可解释信息。
5. CLI/API 已输出 route、route_confidence、route_reason 与 trace。

## 核心文件
- Agent/router.py
- Agent/graph_rag.py
- Agent/workflow.py
- Agent/nodes.py
- Agent/agent_tools.py
- api.py
- main.py

## 验证方式
```bash
python3 -m py_compile RAG/main.py RAG/api.py RAG/Agent/*.py RAG/Test.py
python3 RAG/Test.py
```

## 结果说明
- 已具备双路检索（RAG + GraphRAG）与 Tool 分流的基础能力。
- 已为后续评测与前端展示提供可观测字段。
