# 阶段三：CST 异步仿真闭环（脚本生成 + 结果解析）

## 已实现
1. 新增 cst 模块：
   - script_builder.py：生成 VBA 脚本文件
   - result_parser.py：解析 key=value 输出
2. 新增 Celery 任务：simulation.generate_and_parse
3. FastAPI 新增接口：
   - POST /simulate/submit：提交仿真任务
   - GET /simulate/{task_id}：查询任务状态

## 任务流程
1. 接收项目名与参数
2. 生成脚本并落盘
3. 生成占位结果文件（后续替换为真实 CST 输出）
4. 解析关键指标并返回

## 说明
当前实现可直接串联“参数 -> 脚本 -> 结果 -> 指标”的链路，后续只需将占位结果替换为真实 CST 批处理产物。
