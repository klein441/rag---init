from __future__ import annotations

import os
import threading
import webbrowser
from pathlib import Path
from typing import Dict, List

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from rag_config import (
    CSS_DIR,
    CSV_DIR_1,
    CSV_DIR_2,
    JS_DIR,
    LIB_DIR,
    PDF_PATH,
    DOCUMENTS_DIR,
    VECTOR_STORE_DIR,
)
from rag_engine import RagEngine

app = Flask(__name__, template_folder="templates")
CORS(app)

# In-memory history: [{"question": "...", "answer": "...", "sources": [...]}]
qa_history: List[Dict] = []
init_error = ""

DEFAULT_SUGGESTIONS = [
    "基于已加载CSV，哪些省份医疗效率排名最高？给出前10并说明指标。",
    "某省（如山东/四川）在不同年份的医疗效率变化趋势如何？",
    "老龄化水平与医疗资源错配之间有什么关系？请引用数据或表字段说明。",
    "请解释health.pdf中关于健康指标/模型结论的核心要点，并给出引用依据。",
    "DEA结果表中各字段含义是什么？如何解读效率值为1与小于1？",
    "资源效率数据中，医疗投入与产出指标分别有哪些？",
]


def _uniq_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for s in items:
        k = (s or "").strip()
        if not k:
            continue
        if k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def build_suggestions(history: List[Dict]) -> List[str]:
    recent_qs = [
        (x.get("question") or "").strip() for x in (history or [])[-6:] if (x.get("question") or "").strip()
    ]
    dynamic: List[str] = []
    for q in recent_qs:
        dynamic.append(f"请基于资料进一步解释：{q}")
        dynamic.append(f"请给出与“{q}”相关的原始数据来源与字段/页码引用。")
    return _uniq_keep_order(DEFAULT_SUGGESTIONS + dynamic)[:10]


def path_to_file_uri(path_obj: Path) -> str:
    # Windows absolute path -> file URI, e.g. file:///E:/demo/a.css
    return path_obj.resolve().as_uri()


def collect_asset_uris(target_dir: Path, suffixes: tuple[str, ...]) -> List[str]:
    if not target_dir.exists():
        return []
    files = []
    for item in target_dir.rglob("*"):
        if item.is_file() and item.suffix.lower() in suffixes:
            files.append(path_to_file_uri(item))
    return sorted(files)


print("[APP] 正在初始化 RAG 引擎...")
rag = RagEngine(
    documents_dir=DOCUMENTS_DIR,
    vector_store_dir=VECTOR_STORE_DIR,
)
try:
    status = rag.initialize()
except Exception as exc:
    init_error = str(exc)
    print(f"[APP] RAG 初始化失败：{init_error}")
    # Keep web service available so the frontend can show error clearly.
    status = rag.status


@app.route("/")
def index():
    css_uris = collect_asset_uris(CSS_DIR, (".css",))
    js_uris = collect_asset_uris(JS_DIR, (".js",))
    lib_css_uris = collect_asset_uris(LIB_DIR, (".css",))
    lib_js_uris = collect_asset_uris(LIB_DIR, (".js",))
    return render_template(
        "rag_web.html",
        css_uris=css_uris,
        js_uris=js_uris,
        lib_css_uris=lib_css_uris,
        lib_js_uris=lib_js_uris,
        status=status,
        # Kept for backward template compatibility even if not displayed
        csv_dir_1=str(CSV_DIR_1),
        csv_dir_2=str(CSV_DIR_2),
        pdf_path=str(PDF_PATH),
    )


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(
        {
            "loaded_docs": status.loaded_docs,
            "chunk_count": status.chunk_count,
            "reused_vector_db": status.reused_vector_db,
            "missing_paths": status.missing_paths,
            "history_count": len(qa_history),
            "init_error": init_error,
        }
    )


@app.route("/api/health", methods=["GET"])
def api_health():
    """Quick connectivity checks for embedding + chat endpoints."""
    checks = {
        "base_url": os.getenv("LONGCHAT_BASE_URL", ""),
        "chat_model": os.getenv("LONGCHAT_CHAT_MODEL", ""),
        "embedding_model": os.getenv("LONGCHAT_EMBEDDING_MODEL", ""),
        "embedding_ok": False,
        "chat_ok": False,
        "errors": [],
    }

    try:
        _ = rag.embeddings.embed_query("健康检查")
        checks["embedding_ok"] = True
    except Exception as exc:
        checks["errors"].append(f"embedding: {str(exc)}")

    try:
        _ = rag.llm.invoke("请回复：ok")
        checks["chat_ok"] = True
    except Exception as exc:
        checks["errors"].append(f"chat: {str(exc)}")

    checks["ok"] = checks["embedding_ok"] and checks["chat_ok"]
    return jsonify(checks)


@app.route("/api/ask", methods=["POST"])
def api_ask():
    if init_error:
        return jsonify({"ok": False, "error": f"系统初始化失败：{init_error}"}), 500

    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"ok": False, "error": "问题不能为空"}), 400

    answer, sources = rag.ask(question)
    item = {"question": question, "answer": answer, "sources": sources}
    qa_history.append(item)
    return jsonify({"ok": True, "data": item})


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify({"ok": True, "data": qa_history})


@app.route("/api/history/clear", methods=["POST"])
def api_history_clear():
    qa_history.clear()
    return jsonify({"ok": True})


@app.route("/api/suggestions", methods=["GET"])
def api_suggestions():
    """Backend generated suggested questions."""
    return jsonify({"ok": True, "data": build_suggestions(qa_history)})


def open_browser():
    webbrowser.open("http://127.0.0.1:5050")


if __name__ == "__main__":
    threading.Timer(1.2, open_browser).start()
    app.run(host="127.0.0.1", port=5050, debug=False)
