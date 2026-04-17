from pathlib import Path

# ===== Absolute paths required by the project =====
PROJECT_ROOT = Path(r"E:\比赛项目\计算机设计\rag")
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
VECTOR_STORE_DIR = Path(r"C:\Users\Administrator\rag_vector_store_faiss")
