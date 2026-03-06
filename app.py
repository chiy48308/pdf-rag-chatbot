import os
import shutil
import tempfile
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from config import UPLOAD_DIR
from rag.loader import save_uploaded_file, load_pdf
from rag.splitter import split_documents
from rag.vectorstore import build_vectorstore, load_vectorstore
from rag.qa import retrieve_documents, generate_answer

load_dotenv()

st.set_page_config(page_title="PDF LangChain 問答器", page_icon="📄")
st.title("📄 PDF LangChain 問答器")
st.caption("LLM + RAG：上傳 PDF → 建立索引 → 提問 → 顯示答案與來源")

api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY"))
if not api_key:
    st.error("找不到 OPENAI_API_KEY，請先設定 Streamlit Secrets 或 .env")
    st.stop()

# -----------------------------
# Session State
# -----------------------------
if "indexed" not in st.session_state:
    st.session_state.indexed = False

if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

if "page_count" not in st.session_state:
    st.session_state.page_count = 0

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "runtime_chroma_dir" not in st.session_state:
    st.session_state.runtime_chroma_dir = None

# -----------------------------
# Helper
# -----------------------------
def clear_runtime_db():
    runtime_dir = st.session_state.runtime_chroma_dir
    if runtime_dir:
        runtime_path = Path(runtime_dir)
        if runtime_path.exists():
            shutil.rmtree(runtime_path, ignore_errors=True)

    st.session_state.indexed = False
    st.session_state.current_pdf = None
    st.session_state.page_count = 0
    st.session_state.chunk_count = 0
    st.session_state.runtime_chroma_dir = None


# -----------------------------
# UI
# -----------------------------
uploaded_pdf = st.file_uploader("請上傳 PDF", type=["pdf"])

col1, col2 = st.columns(2)

with col1:
    if st.button("建立索引", use_container_width=True):
        if uploaded_pdf is None:
            st.warning("請先上傳 PDF")
        else:
            try:
                with st.spinner("正在讀取 PDF 並建立索引..."):
                    # 若已有舊索引，先刪掉
                    clear_runtime_db()

                    runtime_chroma_dir = Path(tempfile.gettempdir()) / f"pdf_rag_chroma_{uuid.uuid4().hex}"
                    runtime_chroma_dir.mkdir(parents=True, exist_ok=True)

                    pdf_path = save_uploaded_file(uploaded_pdf, UPLOAD_DIR)
                    docs = load_pdf(pdf_path)
                    splits = split_documents(docs)

                    build_vectorstore(splits, runtime_chroma_dir, api_key)

                    st.session_state.indexed = True
                    st.session_state.current_pdf = pdf_path.name
                    st.session_state.page_count = len(docs)
                    st.session_state.chunk_count = len(splits)
                    st.session_state.runtime_chroma_dir = str(runtime_chroma_dir)

                st.success(
                    f"索引完成：{pdf_path.name}｜頁數 {len(docs)}｜chunks {len(splits)}"
                )
            except Exception as e:
                st.session_state.indexed = False
                st.error(f"建立索引失敗：{e}")

with col2:
    if st.button("清除索引", use_container_width=True):
        try:
            clear_runtime_db()
            st.success("已清除索引與本地資料庫")
        except Exception as e:
            st.error(f"清除索引失敗：{e}")

if st.session_state.current_pdf:
    st.info(
        f"目前文件：{st.session_state.current_pdf}｜頁數：{st.session_state.page_count}｜chunks：{st.session_state.chunk_count}"
    )

question = st.text_input(
    "請輸入你的問題",
    placeholder="例如：這份文件的研究方法是什麼？"
)

if st.button("開始問答", use_container_width=True):
    if not st.session_state.indexed:
        st.warning("請先建立 PDF 索引")
    elif not question.strip():
        st.warning("請先輸入問題")
    elif not st.session_state.runtime_chroma_dir:
        st.warning("目前沒有可用的向量資料庫，請重新建立索引")
    else:
        try:
            with st.spinner("正在檢索內容並生成答案..."):
                vectordb = load_vectorstore(Path(st.session_state.runtime_chroma_dir), api_key)
                source_docs = retrieve_documents(vectordb, question, k=3)
                answer = generate_answer(question, source_docs)

            st.subheader("回答")
            st.write(answer)

            st.subheader("來源段落")
            for i, doc in enumerate(source_docs, start=1):
                page = doc.metadata.get("page", "未知")
                source = doc.metadata.get("source", "未知")
                preview = doc.page_content[:800]
                if len(doc.page_content) > 800:
                    preview += "..."

                st.markdown(
                    f"**來源 {i}**｜頁碼：{page}｜檔案：{os.path.basename(source)}"
                )
                st.write(preview)
                st.divider()

        except Exception as e:
            st.error(f"問答失敗：{e}")