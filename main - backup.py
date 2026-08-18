from fastapi import FastAPI #导入框架。
from pydantic import BaseModel

app = FastAPI() #创建一个应用实例

#步骤1：定义请求体模型（数据结构蓝图）
class ChatRequest(BaseModel):
    question: str

#步骤2：编写POST路由
@app.post("/chat")
async def chat(request_body: ChatRequest):
    #步骤3：凡哥维纳模型实例地属性，并接响应
    return {"response": f"收到问题： {request_body.question}"}

@app.get("/") #是一个装饰器，告诉FastAPI当用户访问根路径/时，就调用下面的函数。
async def root():
    return {"message": "Hello World"}

#路径参数
@app.get("/items/{item_id}")
async def get_item(item_id: int):
    return {"item_id": item_id,"price": 19.99}

#查询参数
#1.可选查询参数，有默认值
@app.get("/users/")
async def get_users(q: str = None):
    return {"users": ["Alice","Bob"],"filter": q},

#2.必选查询参数，无默认值
@app.get("/products/")
async def get_products(category: str):
    return {"users": category,"items": ["product1","product2"]}

#路径参数与查询参数混合使用
@app.get("/orders/{order_id}")
async def get_order(order_id: int, include_details: bool = False, q: str = None):
    return{
        "order_id": order_id,
        "details_included": include_details,
        "search_query": q,
        "status": "shipped"
    }

#新定义的Pydantic模型
class UserUbdateModel(BaseModel):
    name: str | None = None
    email: str | None = None

#综合路由
@app.put("/users/{user_id}")
async def update_user(
    user_id: int,
    q: str = None,
    age: int = 18,
    user_update: UserUbdateModel = None,
):
    return {
        "user_id": user_id,
        "query_filter": q,
        "age": age,
        "update_data":user_update
    }