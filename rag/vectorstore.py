import shutil
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


def clear_vector_db(chroma_dir: Path):
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir, ignore_errors=True)

    chroma_dir.mkdir(parents=True, exist_ok=True)

    test_file = chroma_dir / ".write_test"
    with open(test_file, "w", encoding="utf-8") as f:
        f.write("ok")
    test_file.unlink()


def _get_embeddings(api_key: str):
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing.")

    return OpenAIEmbeddings(api_key=api_key)


def build_vectorstore(documents, chroma_dir: Path, api_key: str):
    if not documents:
        raise ValueError("No documents provided for vectorstore building.")

    embeddings = _get_embeddings(api_key)

    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(chroma_dir),
    )
    return vectordb


def load_vectorstore(chroma_dir: Path, api_key: str):
    embeddings = _get_embeddings(api_key)

    vectordb = Chroma(
        persist_directory=str(chroma_dir),
        embedding_function=embeddings,
    )
    return vectordb