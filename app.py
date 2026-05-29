from pathlib import Path
import streamlit as st
from ingest import ingest_pdf
from qa import answer_question

st.set_page_config(
    page_title="论文与课程资料智能问答助手",
    layout="wide"
)

st.title("论文与课程资料智能问答助手")
st.write("基于 OpenAI Embedding + Chroma + OpenAI API 的 RAG 文档问答 Demo")

uploaded_file = st.file_uploader("上传 PDF 文件", type=["pdf"])

if uploaded_file is not None:
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    file_path = data_dir / uploaded_file.name
    file_path.write_bytes(uploaded_file.getbuffer())

    st.success(f"已上传文件：{uploaded_file.name}")

    if st.button("建立向量索引"):
        with st.spinner("正在解析 PDF、切分文本并生成 Embedding..."):
            ingest_pdf(str(file_path))
        st.success("向量索引建立完成！")

st.divider()

question = st.text_input("请输入你的问题：")

if st.button("开始问答") and question:
    with st.spinner("正在检索相关内容并调用大模型回答..."):
        result = answer_question(question)

    st.subheader("大模型回答")
    st.write(result["answer"])

    st.subheader("检索到的相关原文片段")

    for i, ctx in enumerate(result["contexts"], 1):
        with st.expander(f"片段 {i}｜{ctx['source']} 第 {ctx['page']} 页"):
            st.write(ctx["text"])
            st.caption(f"distance: {ctx['distance']}")