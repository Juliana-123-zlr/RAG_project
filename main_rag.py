from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_daimajingjian import rag_query
from fastapi.responses import JSONResponse
from fastapi import FastAPI, HTTPException, Request

# ========== 1. 创建 FastAPI 实例 ==========
app = FastAPI(
    title="RAG 问答 API",
    description="基于本地知识库的智能问答系统",
    version="1.0.0"
)

#=========2.全局异常处理器=========
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    # 如果是 HTTPException，让 FastAPI 默认处理（保留我们自定义的 400/500）
    if isinstance(exc, HTTPException):
        # 这里直接返回 JSON，让默认处理不生效，但我们可统一格式
        # 为了统一，我们仍使用 JSONResponse，但保留状态码和 detail
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail}
        )
    # 其他异常返回 500
    return JSONResponse(
        status_code=500,
        content={"detail": f"服务器内部错误: {str(exc)}"}
    )

# ========== 3. 定义请求体模型 ==========
class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    status: str
    error: str | None = None

# ========== 4. 根路由 ==========
@app.get("/")
async def root():
    return {"message": "RAG API 服务运行中", "docs": "/docs"}

@app.get("/health")
async def health_check():
    return {"status": "ok"}

# ========== 5. POST 路由（推荐使用） ==========
@app.post("/chat", response_model=ChatResponse)
def chat_post(request: ChatRequest):
     # 1. 检查输入是否为空
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        result = rag_query(request.question)
        # 2. 检查 RAG 返回状态
        if result["status"] == "error":
            # 统一按 500 处理，也可以根据错误信息细分，但为了简单
            raise HTTPException(status_code=500, detail=result.get("error", "知识库处理失败"))
        return result
    except HTTPException:
        # 已经是我们主动抛出的异常，直接重新抛出
        raise
    except Exception as e:
        # 其他未知异常
        raise HTTPException(status_code=500, detail=f"服务器内部错误: {str(e)}")
    

# ========== 5. GET 路由（仅用于浏览器快速测试） ==========
@app.get("/ask", response_model=ChatResponse)
def chat_get(question: str):
    # 同样检查输入
    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        result = rag_query(question)
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result.get("error", "知识库处理失败"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise