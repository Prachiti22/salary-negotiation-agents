"""RAG salary-lookup tool: a Chroma vector store searched with LangChain."""
from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from . import config


def default_embeddings() -> Embeddings:
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=config.EMBED_MODEL)


def build_store(docs: list[Document], embeddings: Embeddings | None = None,
                persist_dir: str | None = config.CHROMA_DIR, batch_size: int = 32) -> Chroma:
    """Embed in small batches (one big request can crash Ollama's embedding runner)."""
    import shutil
    import time
    if persist_dir:
        shutil.rmtree(persist_dir, ignore_errors=True)       # start clean on every build
    store = Chroma(collection_name="salaries", embedding_function=embeddings or default_embeddings(),
                   persist_directory=persist_dir)
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        for attempt in range(4):
            try:
                store.add_documents(batch)
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  batch {i // batch_size + 1} failed ({type(e).__name__}), retrying...")
                time.sleep(3 * (attempt + 1))
        print(f"  embedded {min(i + batch_size, len(docs))}/{len(docs)}", end="\r", flush=True)
    print()
    return store


def load_store(embeddings: Embeddings | None = None, persist_dir: str = config.CHROMA_DIR) -> Chroma:
    return Chroma(collection_name="salaries", embedding_function=embeddings or default_embeddings(),
                  persist_directory=persist_dir)


class SalaryLookup:
    """The tool an agent may call. Logs every call so we can count RAG usage."""

    def __init__(self, store: Chroma, k: int = config.RAG_TOP_K):
        self.retriever = store.as_retriever(search_kwargs={"k": k})
        self.calls: list[str] = []

    def __call__(self, query: str) -> str:
        self.calls.append(query)
        hits = self.retriever.invoke(query)
        if not hits:
            return "No matching salary data found."
        return "\n".join(f"- {d.page_content}" for d in hits)
