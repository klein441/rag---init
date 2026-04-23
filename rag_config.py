from pathlib import Path

# ===== Absolute paths required by the project =====
PROJECT_ROOT = Path(__file__).parent
ENV_PATH = PROJECT_ROOT / ".env"

CSV_DIR_1 = PROJECT_ROOT / "老龄化资源错配分析表"
CSV_DIR_2 = PROJECT_ROOT / "资源效率数据"
PDF_PATH = PROJECT_ROOT / "health.pdf"

# Unified RAG documents directory (recursive load all files)
DOCUMENTS_DIR = PROJECT_ROOT / "ducuments"

CSS_DIR = PROJECT_ROOT / "css"
JS_DIR = PROJECT_ROOT / "js"
LIB_DIR = PROJECT_ROOT / "lib"

# Vector DB persistence path
# NOTE: faiss on Windows may fail writing index under non-ASCII paths.
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store_faiss"
