# 阶段六：Docker Compose + GitHub Actions

## 已实现
1. 容器化文件：
   - RAG/Dockerfile
   - frontend/Dockerfile
   - docker-compose.yml
2. 服务编排：
   - backend（FastAPI）
   - worker（Celery）
   - redis
   - frontend（Next.js）
3. CI 工作流：
   - .github/workflows/ci.yml（后端编译检查 + 前端构建检查）
   - .github/workflows/deploy-compose.yml（发布产物打包）

## 本地启动
```bash
docker compose up -d --build
```

## 验证
- 前端：http://localhost:3000
- 后端健康检查：http://localhost:8000/health
