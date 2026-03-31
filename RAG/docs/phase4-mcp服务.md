# 阶段四：MCP Server 六工具封装

## 已实现
1. 新建 mcp_server.py（stdio 模式）。
2. 新建 mcp_tools.py，提供六个工具：
   - antenna_calc
   - param_validator
   - depth_estimator
   - unit_convert
   - cst_script_builder
   - cst_result_parser
3. ToolRunner 已复用同一套工具函数，保证内部调用和 MCP 对外行为一致。

## 启动方式
```bash
python3 RAG/mcp_server.py
```

## Claude Desktop 配置示例
```json
{
  "mcpServers": {
    "antenna-tools": {
      "command": "python3",
      "args": ["/path/to/AIAssistant/RAG/mcp_server.py"]
    }
  }
}
```
