import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()

openai_client = OpenAI()
chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="paper_chunks")


def get_embedding(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


def retrieve_context(question: str, top_k: int = 5) -> list[dict]:
    question_embedding = get_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    contexts = []

    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        contexts.append({
            "text": doc,
            "source": meta.get("source"),
            "page": meta.get("page"),
            "distance": distance
        })

    return contexts


def answer_question(question: str) -> dict:
    contexts = retrieve_context(question, top_k=5)

    context_text = "\n\n".join([
        f"【来源：{item['source']} 第 {item['page']} 页】\n{item['text']}"
        for item in contexts
    ])

    prompt = f"""
你是一个论文和课程资料阅读助手。
请只根据下面提供的 PDF 检索内容回答问题。
如果资料中没有明确答案，请说“根据当前检索内容，无法确定”。

检索内容：
{context_text}

用户问题：
{question}

回答要求：
1. 先用中文直接回答问题
2. 再分点解释依据
3. 最后列出参考来源页码
4. 不要编造 PDF 中没有的信息
"""

    response = openai_client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-5.5"),
        input=prompt
    )

    return {
        "answer": response.output_text,
        "contexts": contexts
    }


if __name__ == "__main__":
    question = input("请输入你的问题：")
    result = answer_question(question)

    print("\n大模型回答：\n")
    print(result["answer"])

    print("\n检索来源：")
    for item in result["contexts"]:
        print(f"{item['source']} 第 {item['page']} 页，distance={item['distance']}")