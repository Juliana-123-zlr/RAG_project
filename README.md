# RAG 智能问答系统

> 基于 LangChain 和 OpenAI 构建的本地知识库检索增强生成（RAG）系统。

## 📖 项目简介

本项目实现了一个轻量级的 RAG（Retrieval-Augmented Generation）应用。它可以从本地文档中提取信息，结合大语言模型进行智能问答。主要用于学习 RAG 技术原理和 API 调用实践。

## ✨ 主要功能

- 支持本地文档（TXT）的加载与分块
- 使用向量数据库（FAISS）进行语义检索
- 基于大语言模型（DeepSeek）生成精准回答
- 提供简洁的 API 接口

## 🛠️ 技术栈

- Python 3.10+
- LangChain
- FAISS
- 国产大模型 API
- FastAPI

## 🚀 快速开始

### 环境准备

确保你的 Python 版本 >= 3.10。

本项目依赖 `python-dotenv` 管理密钥，请先安装所需依赖：

```bash
pip install -r requirements.txt