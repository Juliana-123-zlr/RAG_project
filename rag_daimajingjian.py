# ========== 1. 离线模式（加速加载） ==========
import os
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

# ========== 2. 配置区 ==========
from dotenv import load_dotenv

# 显式指定 .env 路径（假设脚本位于 rag_ai_study 下，或调整）
env_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("请在 .env 文件中设置 DEEPSEEK_API_KEY")

# 【可选】路径配置
DATA_PATH = "D:/AI_study/xunihuanjing/rag_ai_study/pepers_base"
INDEX_PATH = "faiss_index_directory"
EMBEDDING_MODEL_PATH = "D:/AI_study/xunihuanjing/rag_ai_study/models/BAAI/bge-large-zh-v1___5"

# ========== 3. 全局变量 ==========
_qa_chain = None
_embeddings = None
_vectorstore = None

# ========== 4. 初始化函数 ==========
def init_rag():
    global _qa_chain, _embeddings, _vectorstore
    if _qa_chain is not None:
        return

    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceBgeEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_deepseek import ChatDeepSeek
    from langchain_classic.chains import RetrievalQA

    # 加载文档（仅当索引不存在时）
    documents = None
    if not os.path.exists(INDEX_PATH):
        loader = DirectoryLoader(
            DATA_PATH,
            glob="**.txt",
            loader_cls=TextLoader,
            loader_kwargs={'encoding': 'utf-8'}
        )
        raw_documents = loader.load()
        print(f'✅ 加载了 {len(raw_documents)} 份文档')
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        documents = text_splitter.split_documents(raw_documents)
        print(f'✂️ 切分为 {len(documents)} 个片段')
    else:
        print("📂 索引已存在，跳过文档加载和切分")

    # 嵌入模型
    embeddings = HuggingFaceBgeEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # 向量库
    if os.path.exists(INDEX_PATH):
        vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        print("📂 加载已有索引")
    else:
        vectorstore = FAISS.from_documents(documents, embeddings)
        vectorstore.save_local(INDEX_PATH)
        print("💾 新索引已保存")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 大模型（使用正确变量名）
    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.8,
        max_tokens=2048,
        api_key=api_key   # 修正
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    _qa_chain = qa_chain
    _embeddings = embeddings
    _vectorstore = vectorstore
    print("✅ RAG 初始化完成")

# ========== 5. 核心问答函数 ==========
def rag_query(question: str) -> dict:
    try:
        if _qa_chain is None:
            init_rag()
        response = _qa_chain.invoke(question)
        answer = response['result']
        source_docs = response.get('source_documents', [])
        sources = []
        for doc in source_docs:
            content = doc.page_content
            if len(content) > 200:
                content = content[:200] + "..."
            sources.append({
                "content": content,
                "metadata": doc.metadata
            })
        return {
            "answer": answer,
            "sources": sources,
            "status": "success"
        }
    except Exception as e:
        return {
            "answer": f"处理失败: {str(e)}",
            "sources": [],
            "status": "error",
            "error": str(e)
        }

# ========== 6. 测试入口 ==========
if __name__ == "__main__":
    test_question = "流花湖片区的建筑有哪些？"
    print(f"🔍 测试问题: {test_question}")
    result = rag_query(test_question)
    print(f"💬 回答: {result['answer']}")
    if result['sources']:
        print("📚 来源:")
        for idx, src in enumerate(result['sources'], 1):
            print(f"  {idx}. {src['metadata']}: {src['content']}")
    if result['status'] == 'error':
        print(f"⚠️ 错误信息: {result.get('error')}")