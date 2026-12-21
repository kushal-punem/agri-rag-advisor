"""
retrieval.py — knowledge-base retrieval: FAISS search, then cross-encoder reranking.

Kept free of any LLM or API-key dependency so the backend and the offline
retrieval evaluation (evaluation/retrieval_eval.py) run exactly the same code.
"""
import os
import logging
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from sentence_transformers import CrossEncoder

from setup_rag import build_vector_db, get_embeddings, FAISS_INDEX_DIR

logger = logging.getLogger("Kissan_ai")

# Retrieve the top CANDIDATE_K chunks from FAISS, then keep the best RERANK_TOP_N
# after reranking them with the cross-encoder.
CANDIDATE_K = int(os.getenv("RAG_CANDIDATE_K", "10"))
RERANK_TOP_N = int(os.getenv("RAG_RERANK_TOP_N", "5"))
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

NO_DOCS_CONTEXT = "No specific documents found. Rely on general organic agricultural knowledge."


def load_vector_db() -> FAISS:
    """Load the vector DB using a local HuggingFace embedding model (no API key needed)."""
    if not (FAISS_INDEX_DIR / "index.faiss").exists():
        logger.info(f"No FAISS index at {FAISS_INDEX_DIR}. Building it for the first time. This may take a minute...")
        build_vector_db()

    logger.info(f"Loading FAISS index from {FAISS_INDEX_DIR}")
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def build_search_query(user_query: str, image_analysis: Optional[str] = None) -> str:
    """The text that is embedded and searched for.

    - The question comes first. The embedding model reads only the first 256
      tokens, so a long image analysis placed first would cut the question off.
    - No "organic" wording is added: it pulled generic "what is organic farming"
      chunks into the results. The synthesis prompt asks for organic advice instead.
    - Without an image, search on the question alone, not on the no-image
      placeholder text.
    """
    if image_analysis:
        return f"{user_query}\nImage analysis: {image_analysis}"
    return user_query


def format_docs(docs) -> str:
    """Join the retrieved chunks into the single context string given to the LLM."""
    if not docs:
        return NO_DOCS_CONTEXT
    return "\n\n".join(doc.page_content for doc in docs)


_retrieval_chain = None


def get_retrieval_chain():
    """Build the retrieval chain on first use: query -> FAISS top-K -> rerank -> top-N Documents.

    Loading is deferred so the caller decides when the index and models load
    (the backend sets up logging first).
    """
    global _retrieval_chain
    if _retrieval_chain is not None:
        return _retrieval_chain

    vector_db = load_vector_db()
    retriever = vector_db.as_retriever(search_kwargs={"k": CANDIDATE_K})
    reranker = CrossEncoder(RERANKER_MODEL_NAME)

    def rerank_top_n(inputs: dict) -> list:
        query = inputs["query"]
        docs = inputs["docs"]
        if not docs:
            return []
        pairs = [(query, doc.page_content) for doc in docs]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
        return [doc for doc, _ in ranked[:RERANK_TOP_N]]

    _retrieval_chain = (
        RunnableParallel(docs=retriever, query=RunnablePassthrough())
        | RunnableLambda(rerank_top_n)
    )
    return _retrieval_chain
