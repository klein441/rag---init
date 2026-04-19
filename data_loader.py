from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
import csv
import io

from langchain_community.document_loaders import PyPDFLoader


def _decode_bytes_robust(raw: bytes) -> str | None:
    """Decode bytes with best-effort encoding detection."""
    text = None
    try:
        from charset_normalizer import from_bytes

        best = from_bytes(raw).best()
        if best is not None:
            text = str(best)
    except Exception:
        text = None

    if text is None:
        for enc in ("utf-8", "utf-8-sig", "gb18030", "gbk", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except Exception:
                continue
    return text


def _load_csv_file(path: Path) -> List[Document]:
    """
    Robust CSV loader for mixed encodings.
    Creates one Document per row, storing row content as "col: value" lines.
    Never raises: returns [] on failure.
    """
    try:
        raw = path.read_bytes()
    except Exception:
        return []

    text = _decode_bytes_robust(raw)
    if not text:
        return []

    # Sniff delimiter; fall back to comma
    sample = text[:4096]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", "\t", ";", "|"])
        delimiter = dialect.delimiter or ","
    except Exception:
        delimiter = ","

    try:
        f = io.StringIO(text)
        reader = csv.DictReader(f, delimiter=delimiter)
        docs: List[Document] = []
        for i, row in enumerate(reader):
            if not row:
                continue
            lines = []
            for k, v in row.items():
                if k is None:
                    continue
                vv = "" if v is None else str(v)
                lines.append(f"{k}: {vv}")
            page = "\n".join(lines).strip()
            if not page:
                continue
            docs.append(
                Document(
                    page_content=page,
                    metadata={
                        "source_file": str(path),
                        "row": i + 1,
                    },
                )
            )
        return docs
    except Exception:
        return []


def _extract_pdf_with_ocr_fallback(pdf_path: Path) -> List[Document]:
    """
    Extract PDF text and auto-fallback to OCR when page text is empty.
    OCR dependencies are optional: pdf2image + pytesseract.
    """
    docs: List[Document] = []

    if not pdf_path.exists():
        return docs

    base_docs = PyPDFLoader(str(pdf_path)).load()
    has_text = any((d.page_content or "").strip() for d in base_docs)
    if has_text:
        for d in base_docs:
            d.metadata["source_file"] = str(pdf_path)
        return base_docs

    # OCR fallback for scanned PDF
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except Exception:
        # If OCR deps are unavailable, return the original empty extraction result.
        for d in base_docs:
            d.metadata["source_file"] = str(pdf_path)
            d.metadata["ocr_warning"] = (
                "PDF text empty and OCR dependencies not installed"
            )
        return base_docs

    images = convert_from_path(str(pdf_path))
    for idx, img in enumerate(images):
        text = pytesseract.image_to_string(img, lang="chi_sim+eng")
        docs.append(
            Document(
                page_content=text or "",
                metadata={
                    "source": str(pdf_path),
                    "source_file": str(pdf_path),
                    "page": idx + 1,
                    "ocr_used": True,
                },
            )
        )
    return docs


def _load_text_file(path: Path) -> List[Document]:
    """
    Robust text loader for mixed encodings (utf-8/gbk/gb18030, etc.).
    Never raises: returns [] on failure.
    """
    try:
        raw = path.read_bytes()
    except Exception:
        return []

    text = _decode_bytes_robust(raw)
    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={"source_file": str(path)},
        )
    ]


def load_documents_from_directory(documents_dir: Path) -> List[Document]:
    """
    Recursively load ALL supported files under documents_dir.
    Supported:
    - .csv (CSVLoader)
    - .pdf (PyPDFLoader + OCR fallback)
    - .txt/.md/.log/.json/.yaml/.yml (TextLoader)
    Other file types are ignored to avoid binary parsing.
    """
    docs: List[Document] = []
    if not documents_dir.exists():
        return docs

    text_exts = {".txt", ".md", ".log", ".json", ".yaml", ".yml"}
    for p in documents_dir.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext == ".csv":
            docs.extend(_load_csv_file(p))
        elif ext == ".pdf":
            docs.extend(_extract_pdf_with_ocr_fallback(p))
        elif ext in text_exts:
            docs.extend(_load_text_file(p))
        else:
            continue

    return docs
