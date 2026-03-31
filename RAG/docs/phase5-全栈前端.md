# 阶段五：FastAPI + Next.js 全栈联动

## 已实现
1. 创建 frontend 工程骨架（Next.js 14 + Tailwind + TypeScript）。
2. 页面提供两种问答模式：
   - 普通问答（POST /ask）
   - 流式问答（GET /ask-stream，SSE）
3. 集成 react-force-graph 演示图谱组件。
4. 后端已启用 CORS，支持前后端联调。

## 关键文件
- frontend/app/page.tsx
- frontend/src/lib/api.ts
- frontend/src/components/GraphPanel.tsx
- api.py (/ask-stream)

## 启动
```bash
# 后端
python3 RAG/api.py

# 前端
cd frontend
npm install
npm run dev
```
