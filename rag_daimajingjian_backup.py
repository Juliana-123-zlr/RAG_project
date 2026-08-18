import os

# ========== 1. 离线模式（加速加载） ==========
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

# ========== 2. 导入必要模块（提前导入以便验证） ==========
from langchain_deepseek import ChatDeepSeek

# ========== 3. 循环输入并验证 API Key（使用 input 明文输入） ==========
print("=" * 50)
print("请准备好您的 DeepSeek API Key")
print("（输入时字符会显示，请确保周围无人偷看）")
print("=" * 50)

while True:
    api_key = input("请输入您的 DeepSeek API Key: ").strip()
    
    if not api_key:
        print("❌ 输入不能为空，请重新输入。\n")
        continue
    
    # 临时设置环境变量（仅用于测试）
    os.environ["DEEPSEEK_API_KEY"] = api_key
    
    # 尝试用该 Key 调用一次 API 验证
    try:
        test_llm = ChatDeepSeek(model="deepseek-chat")
        test_response = test_llm.invoke("你好，请回复'连接成功'")
        print(f"✅ API Key 验证成功！{test_response.content}\n")
        break  # 验证通过，退出循环
    except Exception as e:
        print(f"❌ API Key 验证失败，错误信息：{e}")
        print("请检查密钥是否正确或网络是否通畅，重新输入。\n")
        # 清除已设置的环境变量，避免影响后续
        os.environ.pop("DEEPSEEK_API_KEY", None)

# 确保环境变量已正确设置
os.environ["DEEPSEEK_API_KEY"] = api_key

# ========== 4. 导入其他模块 ==========
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA

# ========== 5. 加载文档 ==========
DATA_PATH = 'D:/AI_study/xunihuanjing/rag_ai_study/pepers_base'
loader = DirectoryLoader(
    DATA_PATH,
    glob="**.txt",
    loader_cls=TextLoader,
    loader_kwargs={'encoding': 'utf-8'}
)
raw_documents = loader.load()
print(f'✅ 加载了 {len(raw_documents)} 份文档')

# ========== 6. 文本切分 ==========
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)
documents = text_splitter.split_documents(raw_documents)
print(f'✂️ 切分为 {len(documents)} 个片段')

# ========== 7. 构建向量索引 ==========
embedding_model = 'D:/AI_study/xunihuanjing/rag_ai_study/models/BAAI/bge-large-zh-v1___5'
embeddings = HuggingFaceBgeEmbeddings(
    model_name=embedding_model,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

INDEX_PATH = "faiss_index_directory"
if os.path.exists(INDEX_PATH):
    vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    print("📂 加载已有索引")
else:
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(INDEX_PATH)
    print("💾 新索引已保存")

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ========== 8. 初始化大模型 ==========
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.8,
    max_tokens=2048
)

# ========== 9. 构建问答链 ==========
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# ========== 10. 测试查询 ==========
query = "流花湖片区的建筑有哪些？"
response = qa_chain.invoke(query)
print("\n💬 回答：", response['result'])