# RAG 智能问答 API

基于 FastAPI 和本地知识库构建的 RAG（检索增强生成）问答服务。

## 功能特性
- 本地文档检索 + DeepSeek 大模型生成回答
- 返回答案及引用来源
- Swagger 交互式文档 (`/docs`)
- 健康检查端点 (`/health`)
- 全局异常处理，统一 JSON 错误响应

## 快速启动

### 环境要求
- Python 3.9+
- 已安装依赖（见 `requirements.txt`）

### 安装依赖（如果还没有）
```bash
pip install fastapi uvicorn pydantic langchain-deepseek langchain-community faiss-cpu huggingface_hub