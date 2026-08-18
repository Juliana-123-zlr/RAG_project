# 1. 导入所有需要的模块（放在最前面！）
import os
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_deepseek import ChatDeepSeek          # <-- 就是这一行，必须要有
from langchain_classic.chains import RetrievalQA    # 如果你用旧版RetrievalQA

#设置环境变量（API key和镜像源）
import os
from dotenv import load_dotenv

# 加载 rag_ai_study 文件夹下的 .env 文件
load_dotenv()

# 从环境变量中安全地取出密钥
api_key = os.getenv("OPENAI_API_KEY")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#验证deepseek api
print("正在验证 DeepSeek API Key...")
try:
    test_llm = ChatDeepSeek(model="deepseek-chat")
    test_response = test_llm.invoke("你好，请回复'连接成功'")
    print("✅ API Key 验证成功！", test_response.content)
except Exception as e:
    print(f"❌ API Key 验证失败，请检查密钥和网络！错误信息：{e}")
    exit()  # 直接退出，避免浪费下载时间

#1.加载文档
from langchain_community.document_loaders import DirectoryLoader, TextLoader

#设置知识库路径
DATA_PATH = 'D:/AI_study/xunihuanjing/rag_ai_study/pepers_base'

#创建一个加载器，只处理txt文件
loader = DirectoryLoader(
    DATA_PATH,
    glob = "**.txt",   #只加载txt文件
    loader_cls = TextLoader,
    loader_kwargs={'encoding': 'utf-8'},#txt 文件很可能使用的是 UTF-8 编码，而 TextLoader 在 Windows 中文环境下默认使用 GBK 编码 打开文件，导致解码失败。
    silent_errors = False
)
raw_documents = loader.load()

print(f'成功加载了{len(raw_documents)}份文档。')
if not raw_documents:
    print('提示：未加载到文档，请检查路径、文件格式及依赖库是否完整。')


#2.文本切分
from langchain_text_splitters import RecursiveCharacterTextSplitter

#初始化一个文本切分器
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n","\n"," ","",]
)

#开始切分
documents = text_splitter.split_documents(raw_documents)
print(f'文档被切分成了{len(documents)}个片段。')


#3.建立索引
#3.1选择Embedding模型
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

#指定要用的embedding模型
embedding_model_name = 'D:/AI_study/xunihuanjing/rag_ai_study/models/BAAI/bge-large-zh-v1___5'

import os
model_path = 'D:/AI_study/xunihuanjing/rag_ai_study/models/BAAI/bge-large-zh-v1___5'
if os.path.exists(model_path):
    print(f"✅ 模型路径存在: {model_path}")
    # 列出文件夹内容，确认有 config.json 等文件
    print("文件列表:", os.listdir(model_path)[:5])
else:
    print(f"❌ 路径不存在: {model_path}")
    exit()

#初始化embedding模型
embeddings = HuggingFaceBgeEmbeddings(
    model_name=embedding_model_name,
    model_kwargs={'device': 'cpu',
                  'local_files_only': True},# 添加这一行，强制使用本地文件
    encode_kwargs={'normalize_embeddings': True}
)
#3.2构建向量数据库
import os
from langchain_community.vectorstores import FAISS

index_path = "faiss_index_directory"

if os.path.exists(index_path):
    print("发现已有索引，正在加载...")
    vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
else:
    print("未发现索引，正在构建...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(index_path)
    print("索引已保存")

#把它变成一个检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

#4.引入大预言模型（deepseek）
from langchain_deepseek import ChatDeepSeek

#初始化deepseek模型
llm = ChatDeepSeek(
    model="deepseek-chat", # 或 "deepseek-reasoner" 用于推理
    temperature=0.8, # 控制创造性，0~1
    max_tokens=2048, # 最大输出长度
)

#5.构建检索问答链
from langchain_classic.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(
    llm = llm, # 传入大模型
    chain_type="stuff", # "stuff" 表示将所有检索到的片段一次性送入模型
    retriever=retriever,  # 你刚才构建的检索器
    return_source_documents=True, # 可选，返回引用的文档片段
)

#6.测试问答
query = "流花湖片区的建筑有哪些？它们分别是什么建筑风格？"
response = qa_chain.invoke(query)

#输出答案
print("回答：", response['result'])