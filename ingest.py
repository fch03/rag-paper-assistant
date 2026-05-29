from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from openai import OpenAI
import chromadb

load_dotenv()

openai_client = OpenAI()
chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="paper_chunks")


def load_pdf_text(pdf_path: str) -> list[dict]:
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()

        if text:
            pages.append({
                "page": i + 1,
                "text": text
            })

    return pages


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def get_embeddings(texts: list[str], batch_size: int = 50) -> list[list[float]]:
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=batch
        )

        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


def ingest_pdf(pdf_path: str):
    pages = load_pdf_text(pdf_path)

    ids = []
    documents = []
    metadatas = []

    pdf_name = Path(pdf_path).name

    for page in pages:
        chunks = chunk_text(page["text"])

        for idx, chunk in enumerate(chunks):
            ids.append(f"{pdf_name}_p{page['page']}_c{idx}")
            documents.append(chunk)
            metadatas.append({
                "source": pdf_name,
                "page": page["page"]
            })

    if not documents:
        print("没有从 PDF 中读取到文本，请换一个可复制文本的 PDF。")
        return

    print(f"开始生成 Embedding，共 {len(documents)} 个文本块...")

    embeddings = get_embeddings(documents)

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(f"PDF 文件：{pdf_name}")
    print(f"读取页数：{len(pages)}")
    print(f"写入 Chroma 向量库文本块数量：{len(documents)}")
    print("方案 A 索引建立完成。")


if __name__ == "__main__":
    ingest_pdf("data/sample.pdf")