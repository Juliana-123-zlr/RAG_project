# test_rag.py
from rag_daimajingjian import rag_query

def main():
    questions = [
        "流花湖片区的建筑有哪些？",
        "介绍一下广州市的气候"
    ]
    for q in questions:
        print(f"\n🔍 问题: {q}")
        result = rag_query(q)
        print(f"💬 回答: {result['answer']}")
        print(f"📚 来源数量: {len(result['sources'])}")
        if result['status'] == 'error':
            print(f"⚠️ 错误: {result.get('error')}")
        print("-" * 50)

if __name__ == "__main__":
    main()