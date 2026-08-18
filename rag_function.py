from __future__ import annotations
import os
import sys
from typing import List, Dict, Any, Optional
from langchain_community.document_loaders import DirectoryLoader, TextLoader
# ... 其余导入

import os
from typing import List, Dict, Any, Optional

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_deepseek import ChatDeepSeek
from langchain_classic.chains import RetrievalQA


class RAGEngine:
    """
    RAG 引擎类。封装所有初始化逻辑，延迟加载，确保无全局副作用。
    """

    def __init__(
        self,
        data_path: str,
        model_path: str,
        deepseek_api_key: str,
        index_path: str = "faiss_index_directory",
        chunk_size: int = 300,
        chunk_overlap: int = 50,
        embedding_device: str = "cpu",
        llm_temperature: float = 0.8,
        llm_max_tokens: int = 2048,
        retrieval_k: int = 3,
    ):
        # 参数存储在实例属性中，供后续方法使用
        self.data_path = data_path
        self.model_path = model_path
        self.deepseek_api_key = deepseek_api_key
        self.index_path = index_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_device = embedding_device
        self.llm_temperature = llm_temperature
        self.llm_max_tokens = llm_max_tokens
        self.retrieval_k = retrieval_k

        # 延迟加载（惰性初始化）：将 __init__ 仅做配置存储，实际资源在首次调用时构建
        self._retriever: Optional[Any] = None
        self._qa_chain: Optional[RetrievalQA] = None
        self._initialized: bool = False

    def _initialize(self) -> None:
        """
        执行所有资源加载、索引构建和模型初始化。
        仅在第一次调用 rag_query 时触发，避免脚本导入时消耗资源。
        """
        if self._initialized:
            return

        # 设置环境变量（必须放在任何依赖导入之前）
        os.environ["DEEPSEEK_API_KEY"] = self.deepseek_api_key
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

        # 1. 加载文档
        loader = DirectoryLoader(
            self.data_path,
            glob="**.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            silent_errors=False,
        )
        raw_documents = loader.load()
        if not raw_documents:
            raise RuntimeError(f"未在路径 {self.data_path} 加载到任何文档。请检查路径和文件格式。")

        # 2. 文本切分
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        documents = text_splitter.split_documents(raw_documents)

        # 3. 构建向量索引
        embeddings = HuggingFaceBgeEmbeddings(
            model_name=self.model_path,
            model_kwargs={"device": self.embedding_device, "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )

        if os.path.exists(self.index_path):
            vectorstore = FAISS.load_local(
                self.index_path, embeddings, allow_dangerous_deserialization=True
            )
        else:
            vectorstore = FAISS.from_documents(documents, embeddings)
            vectorstore.save_local(self.index_path)

        retriever = vectorstore.as_retriever(search_kwargs={"k": self.retrieval_k})

        # 4. 初始化大语言模型
        llm = ChatDeepSeek(
            model="deepseek-chat",
            temperature=self.llm_temperature,
            max_tokens=self.llm_max_tokens,
        )

        # 5. 构建检索问答链
        self._qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
        )

        self._retriever = retriever
        self._initialized = True

    def rag_query(self, question: str) -> Dict[str, Any]:
        """
        核心问答接口：传入问题，返回结构化字典。
        :param question: 用户提出的问题（字符串）
        :return: 包含 answer 和 sources 的字典
        """
        self._initialize()  # 首次调用时完成所有初始化

        # 调用 QA 链
        response = self._qa_chain.invoke(question)

        # 提取来源文档（去除重复，保留最多 3 个）
        sources = []
        seen = set()
        for doc in response.get("source_documents", [])[:3]:
            # 用文档内容的前 50 个字符作为去重标识
            content_preview = doc.page_content[:50]
            if content_preview not in seen:
                seen.add(content_preview)
                sources.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                })

        return {
            "answer": response["result"],
            "sources": sources,
        }


# ========== 对外暴露的单例工厂函数（简化调用） ==========
_engine: Optional[RAGEngine] = None


def get_rag_engine(
    data_path: str = "D:/AI_study/xunihuanjing/rag_ai_study/pepers_base",
    model_path: str = "D:/AI_study/xunihuanjing/rag_ai_study/models/BAAI/bge-large-zh-v1___5",
    deepseek_api_key: str = "你的API Key",  # 建议从环境变量读取，这里硬编码仅为演示
    index_path: str = "faiss_index_directory",
) -> RAGEngine:
    """
    单例模式：确保整个程序生命周期中只初始化一次 RAG 引擎。
    """
    global _engine
    if _engine is None:
        _engine = RAGEngine(
            data_path=data_path,
            model_path=model_path,
            deepseek_api_key=deepseek_api_key,
            index_path=index_path,
        )
    return _engine


def rag_query(question: str) -> Dict[str, Any]:
    """
    便捷函数：直接传入问题，返回答案字典。
    这是你最终需要在外部调用的接口。
    """
    engine = get_rag_engine()
    return engine.rag_query(question)