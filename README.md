# 论文与课程资料智能问答助手

本项目是一个基于 OpenAI Embedding、Chroma 和 Streamlit 构建的 RAG 文档问答 Demo。系统支持上传 PDF 文件，对文档进行文本解析、切分、向量化和相似度检索，并调用 OpenAI 大模型基于检索内容生成回答。

## 功能

- PDF 文件上传
- 文本解析与分块
- OpenAI Embedding 向量化
- Chroma 向量数据库检索
- 基于检索内容的大模型问答
- 展示参考来源页码和原文片段

## 技术栈

Python, OpenAI API, OpenAI Embedding, Chroma, Streamlit, RAG, Prompt Engineering, PDF Processing

## 运行方法

```bash
pip install -r requirements.txt