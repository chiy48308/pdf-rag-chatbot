import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()


def clear_vector_db(chroma_dir: Path):
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir, ignore_errors=True)

    chroma_dir.mkdir(parents=True, exist_ok=True)

    # 確認目前資料夾可寫
    test_file = chroma_dir / ".write_test"
    with open(test_file, "w", encoding="utf-8") as f:
        f.write("ok")
    test_file.unlink()


def _get_embeddings():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Please check your .env file.")

    return OpenAIEmbeddings(api_key=api_key)


def build_vectorstore(documents, chroma_dir: Path):
    if not documents:
        raise ValueError("No documents provided for vectorstore building.")

    embeddings = _get_embeddings()

    try:
        vectordb = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=str(chroma_dir),
        )
        return vectordb
    except Exception as e:
        raise RuntimeError(f"Failed to build vectorstore: {e}") from e


def load_vectorstore(chroma_dir: Path):
    if not chroma_dir.exists():
        raise FileNotFoundError(f"Vector database directory not found: {chroma_dir}")

    embeddings = _get_embeddings()

    try:
        vectordb = Chroma(
            persist_directory=str(chroma_dir),
            embedding_function=embeddings,
        )
        return vectordb
    except Exception as e:
        raise RuntimeError(f"Failed to load vectorstore: {e}") from e