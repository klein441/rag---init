from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from data_loader import load_documents_from_directory
from rag_config import ENV_PATH


@dataclass
class RagBuildStatus:
    loaded_docs: int
    chunk_count: int
    reused_vector_db: bool
    missing_paths: List[str]


class RagEngine:
    def __init__(
        self,
        documents_dir: Path,
        vector_store_dir: Path,
    ) -> None:
        load_dotenv(dotenv_path=ENV_PATH)
        self.api_key = (
            os.getenv("LONGCHAT_API_KEY", "").strip()
            or os.getenv("SILICONFLOW_API_KEY", "").strip()
        )
        if not self.api_key:
            raise ValueError(
                "未读取到 LONGCHAT_API_KEY（或 SILICONFLOW_API_KEY），请在 .env 文件中配置。"
            )
        self.base_url = os.getenv(
            "LONGCHAT_BASE_URL", "https://api.longcat.chat/openai"
        ).strip()
        self.embedding_model = os.getenv(
            "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
        ).strip()
        self.chat_model = (
            os.getenv("LONGCHAT_CHAT_MODEL", "").strip()
            or os.getenv("SILICONFLOW_CHAT_MODEL", "").strip()
            or "LongCat-Flash-Chat"
        )

        self.documents_dir = documents_dir
        self.vector_store_dir = vector_store_dir

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.llm = ChatOpenAI(
            model=self.chat_model,
            temperature=0.1,
            api_key=self.api_key,
            base_url=self.base_url,
        )
        self.vector_store = None
        self.retriever = None
        self.status = RagBuildStatus(0, 0, False, [])

    def initialize(self) -> RagBuildStatus:
        print("[RAG] 初始化开始：检查数据路径与向量库...")
        missing_paths: List[str] = []
        if not self.documents_dir.exists():
            missing_paths.append(str(self.documents_dir))

        if self.vector_store_dir.exists() and not os.getenv("REBUILD_VECTOR_STORE", "").strip():
            print("[RAG] 检测到本地向量库，正在加载 FAISS...")
            # FAISS on Windows has issues with spaces in paths, use short path
            import subprocess
            try:
                # Try to get Windows short path (8.3 format) to avoid space issues
                result = subprocess.run(
                    ['cmd', '/c', 'for', '%I', 'in', f'("{self.vector_store_dir.resolve()}")', 'do', '@echo', '%~sI'],
                    capture_output=True, text=True, check=True
                )
                folder_path = result.stdout.strip()
                if not folder_path or not Path(folder_path).exists():
                    folder_path = str(self.vector_store_dir.resolve())
            except Exception:
                folder_path = str(self.vector_store_dir.resolve())
            
            print(f"[RAG] 使用路径: {folder_path}")
            self.vector_store = FAISS.load_local(
                folder_path=folder_path,
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True,
            )
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 6},
            )
            self.status = RagBuildStatus(
                loaded_docs=0,
                chunk_count=0,
                reused_vector_db=True,
                missing_paths=missing_paths,
            )
            print("[RAG] 已复用本地向量库，初始化完成。")
            return self.status

        print("[RAG] 未找到本地向量库，开始加载 ducuments 目录下所有文件...")
        docs = load_documents_from_directory(self.documents_dir)
        print(f"[RAG] 文档加载完成，共 {len(docs)} 条文档。")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=120,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        print(f"[RAG] 文本分块完成，共 {len(chunks)} 个分块。")
        # SiliconFlow embeddings reject empty input strings; drop blank chunks.
        chunks = [c for c in chunks if (c.page_content or "").strip()]
        print(f"[RAG] 过滤空分块后，共 {len(chunks)} 个可向量化分块。")

        print("[RAG] 开始本地 Embedding 并构建 FAISS...")
        try:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        except Exception as exc:
            err_text = str(exc)
            raise RuntimeError(f"构建向量库失败：{err_text}") from exc

        # Ensure persistence directory exists before FAISS writes index files.
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        
        # FAISS on Windows has issues with spaces in paths, use short path
        import subprocess
        try:
            result = subprocess.run(
                ['cmd', '/c', 'for', '%I', 'in', f'("{self.vector_store_dir.resolve()}")', 'do', '@echo', '%~sI'],
                capture_output=True, text=True, check=True
            )
            save_path = result.stdout.strip()
            if not save_path or not Path(save_path).exists():
                save_path = str(self.vector_store_dir.resolve())
        except Exception:
            save_path = str(self.vector_store_dir.resolve())
        
        print(f"[RAG] 保存到路径: {save_path}")
        self.vector_store.save_local(save_path)
        print(f"[RAG] FAISS 已持久化到：{self.vector_store_dir}")
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 6},
        )

        self.status = RagBuildStatus(
            loaded_docs=len(docs),
            chunk_count=len(chunks),
            reused_vector_db=False,
            missing_paths=missing_paths,
        )
        print("[RAG] 初始化完成。")
        return self.status

    def ask(self, question: str) -> Tuple[str, List[Dict[str, str]]]:
        if not self.retriever:
            raise RuntimeError("RAG 尚未初始化，请先执行初始化流程。")

        docs = self.retriever.invoke(question)
        context = "\n\n".join(
            f"[来源:{d.metadata.get('source_file')}] {d.page_content}" for d in docs
        )

        prompt = ChatPromptTemplate.from_template(
            "你是严谨的数据问答助手。\n"
            "请仅依据给定资料回答，优先使用资料中的数字、字段名与事实。\n"
            "如果资料中不存在答案，请明确说“资料中未找到相关信息”。\n"
            "禁止编造。\n\n"
            "问题：{question}\n\n"
            "资料：\n{context}\n"
        )
        chain = prompt | self.llm
        answer = chain.invoke({"question": question, "context": context}).content

        sources: List[Dict[str, str]] = []
        for d in docs:
            sources.append(
                {
                    "source_file": str(d.metadata.get("source_file", "")),
                    "page": str(d.metadata.get("page", "")),
                }
            )
        return answer, sources
