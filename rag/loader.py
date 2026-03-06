from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def save_uploaded_file(uploaded_file, upload_dir: Path) -> Path:
    file_path = upload_dir / uploaded_file.name
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def load_pdf(pdf_path: Path):
    loader = PyPDFLoader(str(pdf_path))
    return loader.load()