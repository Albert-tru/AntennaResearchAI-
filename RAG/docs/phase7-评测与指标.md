# 阶段七：评测与指标固化

## 已实现
1. 新增 evaluation 模块：
   - evaluation/metrics.py：基础 EM 与 token overlap 指标
   - evaluation/benchmark.py：读取标注集与预测集，输出汇总报告
2. 支持命令行一键评测，便于做阶段对比。

## 运行方式
```bash
python3 RAG/evaluation/benchmark.py --dataset your_dataset.json --pred your_predictions.json
```

## 备注
当前是轻量评测基线，后续可接入 RAGAS（faithfulness、answer relevancy、context precision/recall）形成正式简历指标。
