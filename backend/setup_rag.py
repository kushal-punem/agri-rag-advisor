"""
Run once before starting app.py:
python setup_rag.py
"""
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# Resolved relative to this file, not the current working directory, so the
# backend and this script always agree on the location regardless of where they
# are launched from. Defaults to the index committed at the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
FAISS_INDEX_DIR = Path(os.getenv("FAISS_INDEX_DIR", REPO_ROOT / "faiss_index")).resolve()
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Hand-written Q&A for diseases the KisanVaani dataset doesn't cover (grape
# black rot, strawberry leaf scorch, pepper bacterial spot), each based on a
# university extension fact sheet named in its "source" field.
EXTRA_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "data" / "extra_knowledge.json"


def format_qa(question: str, answer: str) -> str:
    """The text format every knowledge-base entry is stored and searched in."""
    return f"Crop Issue/Question: {question}\nSolution/Answer: {answer}"


def load_extra_knowledge() -> list[Document]:
    entries = json.loads(EXTRA_KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    return [
        Document(page_content=format_qa(e["question"], e["answer"]), metadata={"source": e["source"]})
        for e in entries
    ]

_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Embedding model — local HuggingFace sentence-transformer, no API key required.
    Loaded lazily so importing this module (as app.py does) has no side effects."""
    global _embeddings
    if _embeddings is None:
        print(f"🧠 Loading local embedding model ({EMBEDDING_MODEL_NAME})...")
        print("   (First run will download ~80 MB — subsequent runs use local cache)")
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _embeddings


# --- LCEL INGESTION CHAIN ---

def _dedup_key(text: str) -> str:
    """Texts that differ only in case or whitespace count as duplicates."""
    return " ".join(text.lower().split())


def drop_duplicates(documents: list[Document]) -> list[Document]:
    """Keep the first copy of each text.

    The KisanVaani dataset repeats most of its rows (about 2,300 unique rows
    out of 22,615). Duplicates would fill several of the top-k search results
    with the same text, crowding out other relevant chunks.
    """
    seen = set()
    unique = []
    for doc in documents:
        key = _dedup_key(doc.page_content)
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    print(f"🧹 Removed {len(documents) - len(unique)} duplicates → {len(unique)} left.")
    return unique


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split documents into ~800-char overlapping chunks."""
    print("✂️  Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = text_splitter.split_documents(documents)
    print(f"   → {len(chunks)} chunks created.")
    return chunks


def embed_and_store(chunks: list[Document]) -> FAISS:
    """Embed each chunk and persist the resulting FAISS index to disk."""
    print("💾 Embedding chunks and building FAISS index...")
    vector_db = FAISS.from_documents(documents=chunks, embedding=get_embeddings())
    vector_db.save_local(str(FAISS_INDEX_DIR))
    print(f"   → Vector store saved to: {FAISS_INDEX_DIR}/  (index.faiss + index.pkl)")
    return vector_db


dedup_step = RunnableLambda(drop_duplicates)
chunking_step = RunnableLambda(chunk_documents)
embedding_and_storage_step = RunnableLambda(embed_and_store)

# Duplicates are dropped again after chunking, since different documents can
# share identical chunks.
ingestion_chain = dedup_step | chunking_step | dedup_step | embedding_and_storage_step


def build_vector_db():
    # Imported here so the backend only needs `datasets` when it actually rebuilds the index.
    from datasets import load_dataset

    # 1. Download Dataset from Hugging Face Hub
    print("📥 Downloading Agriculture Dataset from Hugging Face...")
    hf_dataset = load_dataset("KisanVaani/agriculture-qa-english-only", split="train")

    # 2. Convert rows into LangChain Documents
    print("🔄 Converting dataset into LangChain format...")
    # The whole dataset is used: after removing duplicates it is about the same
    # size as the first 2,000 rows were, so building stays fast.
    documents = []
    for row in hf_dataset:
        doc = Document(
            page_content=format_qa(row["question"], row["answers"]),
            metadata={"source": "HuggingFace: KisanVaani/agriculture-qa-english-only"},
        )
        documents.append(doc)
    print(f"   → {len(documents)} documents loaded.")

    extra = load_extra_knowledge()
    documents.extend(extra)
    print(f"   → {len(extra)} extra documents added from {EXTRA_KNOWLEDGE_PATH.name}.")

    # 3. Run the full ingestion chain: dedup -> chunk -> dedup -> embed -> store
    ingestion_chain.invoke(documents)

    print()
    print("✅ Success! RAG database is ready.")
    print("   You can now start the backend:  cd backend && uvicorn app:app --port 8000")

if __name__ == "__main__":
    build_vector_db()