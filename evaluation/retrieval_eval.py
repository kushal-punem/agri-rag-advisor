"""
retrieval_eval.py — offline evaluation of the retrieval step only. No API keys needed.

Runs every golden question through the same retrieval code the backend uses
(backend/retrieval.py: FAISS top-K -> cross-encoder rerank -> top-N) and checks
whether the returned chunks are about the right disease.

A chunk counts as relevant when it mentions both the crop and the disease
(for the healthy-tomato category, just the crop), using the keywords in
CATEGORY_TERMS below. Keyword matching is a cheap proxy for relevance: it can
miss a chunk that describes a disease without naming it. It is meant for quick,
repeatable before/after comparisons; eval.py does the LLM-judged scoring.

Metrics, averaged over the golden questions:
- hit_rate        share of questions with at least one relevant chunk in the top N
- mrr             mean reciprocal rank of the first relevant chunk (0 if none)
- crop_hit_rate   share of questions with at least one chunk that names the crop
- duplicate_rate  share of returned chunks that repeat an earlier chunk for the same question

Usage (from the repo root, with the backend requirements installed):
    python evaluation/retrieval_eval.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent / "backend"))

from retrieval import (  # noqa: E402  (needs the sys.path entry above)
    CANDIDATE_K,
    RERANK_TOP_N,
    build_search_query,
    get_retrieval_chain,
)

GOLDEN_DATASET_PATH = BASE_DIR / "golden_dataset.json"
RESULTS_PATH = BASE_DIR / "retrieval_eval_results.json"

# category -> (crop keywords, disease keywords). Matched case-insensitively as substrings.
CATEGORY_TERMS = {
    "Apple___Apple_scab": (["apple"], ["scab", "venturia"]),
    "Corn__maize____Common_rust_": (["maize", "corn"], ["rust", "puccinia"]),
    "Grape___Black_rot": (["grape", "vine"], ["black rot", "guignardia"]),
    "Pepper,_bell___Bacterial_spot": (["pepper", "capsicum"], ["bacterial spot", "xanthomonas"]),
    "Potato___Early_blight": (["potato"], ["early blight", "alternaria"]),
    "Potato___Late_blight": (["potato"], ["late blight", "phytophthora"]),
    "Strawberry___Leaf_scorch": (["strawberr"], ["leaf scorch", "diplocarpon"]),
    "Tomato___Early_blight": (["tomato"], ["early blight", "alternaria"]),
    "Tomato___Late_blight": (["tomato"], ["late blight", "phytophthora"]),
    "Tomato___healthy": (["tomato"], []),
}


def load_golden_dataset() -> list:
    """The golden dataset contains // comments, which plain json can't read."""
    text = GOLDEN_DATASET_PATH.read_text(encoding="utf-8")
    return json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.MULTILINE))


def mentions_any(text: str, terms: list) -> bool:
    return any(term in text for term in terms)


def evaluate_question(entry: dict, docs: list) -> dict:
    crop_terms, disease_terms = CATEGORY_TERMS[entry["category"]]
    chunks = [doc.page_content for doc in docs]
    lowered = [chunk.lower() for chunk in chunks]

    first_relevant_rank = None
    for rank, text in enumerate(lowered, start=1):
        relevant = mentions_any(text, crop_terms) and (
            not disease_terms or mentions_any(text, disease_terms)
        )
        if relevant:
            first_relevant_rank = rank
            break

    return {
        "id": entry["id"],
        "category": entry["category"],
        "user_query": entry["user_query"],
        "hit": first_relevant_rank is not None,
        "reciprocal_rank": 1 / first_relevant_rank if first_relevant_rank else 0.0,
        "crop_hit": any(mentions_any(text, crop_terms) for text in lowered),
        "num_chunks": len(chunks),
        "num_duplicates": len(chunks) - len(set(chunks)),
        "chunks": [chunk[:160] for chunk in chunks],
    }


def summarize(rows: list) -> dict:
    total_chunks = sum(r["num_chunks"] for r in rows)
    return {
        "questions": len(rows),
        "hit_rate": round(sum(r["hit"] for r in rows) / len(rows), 3),
        "mrr": round(sum(r["reciprocal_rank"] for r in rows) / len(rows), 3),
        "crop_hit_rate": round(sum(r["crop_hit"] for r in rows) / len(rows), 3),
        "duplicate_rate": round(sum(r["num_duplicates"] for r in rows) / total_chunks, 3)
        if total_chunks else 0.0,
    }


def main():
    golden_entries = load_golden_dataset()
    unknown = {e["category"] for e in golden_entries} - CATEGORY_TERMS.keys()
    if unknown:
        raise SystemExit(f"Add keywords to CATEGORY_TERMS for: {sorted(unknown)}")

    chain = get_retrieval_chain()
    # Text-only, like eval.py: the search query is built without an image analysis.
    rows = [
        evaluate_question(entry, chain.invoke(build_search_query(entry["user_query"])))
        for entry in golden_entries
    ]

    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    print(f"Retrieval: FAISS top-{CANDIDATE_K} -> rerank -> top-{RERANK_TOP_N}\n")
    print(f"{'category':32} {'hit':>5} {'mrr':>6} {'crop':>5} {'dups':>5}")
    for category, category_rows in by_category.items():
        s = summarize(category_rows)
        print(f"{category:32} {s['hit_rate']:5.2f} {s['mrr']:6.2f} {s['crop_hit_rate']:5.2f} {s['duplicate_rate']:5.2f}")
    overall = summarize(rows)
    print(f"{'OVERALL':32} {overall['hit_rate']:5.2f} {overall['mrr']:6.2f} {overall['crop_hit_rate']:5.2f} {overall['duplicate_rate']:5.2f}")

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "config": {"candidate_k": CANDIDATE_K, "rerank_top_n": RERANK_TOP_N},
                "overall": overall,
                "by_category": {c: summarize(r) for c, r in by_category.items()},
                "questions": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nDetails saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
