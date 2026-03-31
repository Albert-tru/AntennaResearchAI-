# 阶段二：LangGraph 多 Agent 编排

## 目标
实现 Router / RAG / Tool / Synthesis 四类节点协同，形成可扩展的有状态工作流。

## 已实现
1. Router 节点：根据关键词规则快速判定路径。
2. RAG 节点：BM25 + 向量召回融合。
3. Graph 节点：在召回结果上做图信号增强。
4. Tool 节点：可调用天线工具函数并返回结构化结果。
5. Synthesis 节点：统一生成答案并保留引用。

## 状态字段
- route / route_confidence / route_reason / route_keywords
- retrieval_trace
- retrievals / graph_retrievals / tool_results

## 下一步
- 引入 LLM 路由兜底，降低规则路由误判。
