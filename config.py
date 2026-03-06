from pathlib import Path
import tempfile

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

# 每次 app 啟動使用新的暫存資料夾
CHROMA_DIR = Path(tempfile.gettempdir()) / "pdf_rag_chroma"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)