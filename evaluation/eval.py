"""
eval.py — end-to-end evaluation of the running backend on the golden set.

Two steps, both resumable, because Groq's free tier allows only about 100
requests per model per day:

1. run    Send each golden question (with its photo, by default) to /diagnose and
          save the response. Questions already answered are skipped.
2. score  Judge the saved answers with RAGAS (faithfulness, context precision).
          Each question costs about 7 judge-LLM calls, so --score-limit lets you
          spread scoring over several days. Questions already scored are skipped.

Also reported, without any LLM calls (keyword rules in categories.py):
- retrieval hit rate  a returned chunk names the right crop and disease
- diagnosis rate      (image mode) the answer names the right disease. Counted only
                      for questions that don't name the disease themselves, and not
                      for the healthy category. Lenient: an answer that mentions the
                      disease only to rule it out still counts.

Usage (backend running, from the repo root):
    python evaluation/eval.py                         # run + score whatever is left
    python evaluation/eval.py --mode text             # questions without photos
    python evaluation/eval.py --ids 1,4,7             # only these questions
    python evaluation/eval.py --skip-score            # only collect answers
    python evaluation/eval.py --skip-run --score-limit 10
    python evaluation/eval.py --ids 3 --rerun         # throw away and redo saved results
"""
import argparse
import base64
import json
import math
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from categories import CATEGORY_TERMS, first_relevant_rank, mentions_any

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
# A separate model from the backend's answer model, so judging doesn't use up
# the same free-tier daily request limit.
JUDGE_MODEL = os.getenv("RAGAS_JUDGE_MODEL", "openai/gpt-oss-20b")
REQUEST_TIMEOUT_SECONDS = 200

BASE_DIR = Path(__file__).resolve().parent
GOLDEN_DATASET_PATH = BASE_DIR / "golden_dataset.json"
METRICS = ("faithfulness", "context_precision")


def results_path(mode: str) -> Path:
    return BASE_DIR / f"eval_results_{mode}.json"


def load_results(path: Path) -> dict:
    if not path.exists():
        return {}
    return {row["id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["results"]}


def save_results(path: Path, mode: str, rows: dict) -> None:
    ordered = [rows[i] for i in sorted(rows)]
    path.write_text(
        json.dumps(
            {"mode": mode, "summary": summarize(ordered, mode), "results": ordered},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def image_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def diagnosis_check(entry: dict, answer, mode: str):
    """True/False if the answer names the right disease; None when not measurable."""
    _, disease_terms = CATEGORY_TERMS[entry["category"]]
    if mode != "image" or not answer or not disease_terms:
        return None
    if mentions_any(entry["user_query"], disease_terms):
        return None  # the question itself names the disease
    return mentions_any(answer, disease_terms)


# --- STEP 1: RUN ---

def run_question(entry: dict, mode: str) -> dict:
    payload = {"user_query": entry["user_query"], "location": entry["location"]}
    if mode == "image":
        payload["images_base64"] = [image_to_base64(BASE_DIR / entry["image_path"])]

    start = time.monotonic()
    retry_after = None
    try:
        response = requests.post(f"{BACKEND_URL}/diagnose", json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        try:
            data = response.json()
        except ValueError:
            data = {}
        # The backend reports pipeline failures as a non-2xx status with "error" in the body.
        if not response.ok and not data.get("error"):
            response.raise_for_status()
        error = data.get("error")
        retry_after = response.headers.get("Retry-After")
    except Exception as e:
        data, error = {}, f"{type(e).__name__}: {e}"
    latency = time.monotonic() - start

    answer = data.get("final_answer")
    contexts = data.get("rag_contexts") or []
    rank = first_relevant_rank(contexts, entry["category"])
    return {
        "id": entry["id"],
        "category": entry["category"],
        "user_query": entry["user_query"],
        "reference_answer": entry["reference_answer"],
        "final_answer": answer,
        "rag_contexts": contexts,
        "error": error,
        "error_code": data.get("error_code"),
        "retry_after_s": int(retry_after) if retry_after and retry_after.isdigit() else None,
        "weather_soil_failed": data.get("weather_soil_failed"),
        "retrieval_failed": data.get("retrieval_failed"),
        "latency_s": round(latency, 1),
        "retrieval_hit": rank is not None,
        "first_relevant_rank": rank,
        "diagnosis_correct": diagnosis_check(entry, answer, mode),
        "faithfulness": None,
        "context_precision": None,
    }


def is_answered(row) -> bool:
    return bool(row and row["final_answer"] and not row["error"])


def is_daily_limit(row: dict) -> bool:
    """A rate limit that won't clear within a minute: in practice a daily limit.

    Short per-minute limits are already retried inside the backend (the Groq SDK
    honours retry-after of up to a minute), so they don't reach this point.
    """
    return row.get("error_code") == "rate_limited" and (row.get("retry_after_s") or 0) > 60


def run_pipeline(entries: list, rows: dict, mode: str, path: Path, pause: float) -> None:
    todo = [e for e in entries if not is_answered(rows.get(e["id"]))]
    print(f"Run: {len(todo)} question(s) to send to {BACKEND_URL}/diagnose ({mode} mode)")
    for n, entry in enumerate(todo, start=1):
        print(f"  [{n}/{len(todo)}] #{entry['id']} {entry['category']}: {entry['user_query'][:50]}")
        row = run_question(entry, mode)
        rows[entry["id"]] = row
        save_results(path, mode, rows)  # save after each question, so a crash loses nothing
        if row["error"]:
            print(f"      FAILED: {row['error'][:200]}")
            if is_daily_limit(row):
                # Every later request would fail too, and each failure still
                # spends requests on retries.
                print("\nStopped: a Groq daily limit was reached. Run again later to continue; "
                      "answered questions are skipped.")
                break
        if n < len(todo):
            time.sleep(pause)  # stay under the free tier's tokens-per-minute limit


# --- STEP 2: SCORE ---

def score_with_ragas(rows: dict, ids: list, mode: str, path: Path, limit) -> None:
    pending = [
        r for r in (rows[i] for i in sorted(ids) if i in rows)
        if is_answered(r) and r["rag_contexts"] and any(r[m] is None for m in METRICS)
    ]
    if limit:
        pending = pending[:limit]
    print(f"\nScore: {len(pending)} answer(s) to judge with RAGAS ({JUDGE_MODEL})")
    if not pending:
        return

    from langchain_groq import ChatGroq
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import context_precision, faithfulness

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise SystemExit("GROQ_API_KEY not set. It is needed for the RAGAS judge LLM.")

    judge = LangchainLLMWrapper(
        ChatGroq(
            model=JUDGE_MODEL,
            temperature=0,
            api_key=groq_api_key,
            max_retries=2,
            timeout=120,
            # gpt-oss models reason before answering. At the default effort the
            # judge spent its whole output budget reasoning and returned nothing
            # (RAGAS: LLMDidNotFinishException). Prompt + max_tokens must also stay
            # under the free tier's 8,000 tokens per minute.
            reasoning_effort="low",
            max_tokens=4096,
        )
    )
    metric_objects = {"faithfulness": faithfulness, "context_precision": context_precision}

    # Score each metric only for the answers still missing it, so a partly
    # failed earlier run doesn't repeat judge calls that already succeeded.
    for name in METRICS:
        todo = [r for r in pending if r[name] is None]
        if not todo:
            continue
        print(f"  {name}: {len(todo)} answer(s)")
        dataset = EvaluationDataset(samples=[
            SingleTurnSample(
                user_input=r["user_query"],
                response=r["final_answer"],
                # One entry per reranked chunk, in rank order, so context precision
                # scores the ranking instead of one concatenated blob.
                retrieved_contexts=r["rag_contexts"],
                reference=r["reference_answer"],
            )
            for r in todo
        ])
        result = evaluate(
            dataset,
            metrics=[metric_objects[name]],
            llm=judge,
            # One request at a time, few retries: the free tier is rate limited,
            # and retrying a used-up daily limit only wastes requests.
            run_config=RunConfig(timeout=180, max_workers=1, max_retries=2),
            raise_exceptions=False,
        )
        for row, value in zip(todo, result.to_pandas()[name]):
            # A failed judgement comes back as NaN: leave it unscored so a later run retries it.
            row[name] = None if value is None or math.isnan(value) else round(float(value), 3)
        save_results(path, mode, rows)


# --- SUMMARY ---

def _mean(values) -> dict:
    values = [v for v in values if v is not None]
    return {"mean": round(sum(values) / len(values), 3) if values else None, "n": len(values)}


def summarize(rows: list, mode: str) -> dict:
    answered = [r for r in rows if is_answered(r)]
    diagnosed = [r["diagnosis_correct"] for r in answered if r["diagnosis_correct"] is not None]
    return {
        "questions": len(rows),
        "answered": len(answered),
        "errors": len(rows) - len(answered),
        "avg_latency_s": _mean(r["latency_s"] for r in answered)["mean"],
        "weather_or_soil_unavailable": sum(bool(r["weather_soil_failed"]) for r in answered),
        "retrieval_hit_rate": _mean(float(r["retrieval_hit"]) for r in answered),
        "diagnosis_rate": _mean(float(d) for d in diagnosed) if mode == "image" else None,
        "faithfulness": _mean(r["faithfulness"] for r in answered),
        "context_precision": _mean(r["context_precision"] for r in answered),
        "judge_model": JUDGE_MODEL,
    }


def print_summary(summary: dict) -> None:
    print("\n=== Summary ===")
    print(f"Answered: {summary['answered']}/{summary['questions']}   errors: {summary['errors']}")
    print(f"Average latency: {summary['avg_latency_s']} s   weather/soil unavailable: {summary['weather_or_soil_unavailable']}")
    for key in ("retrieval_hit_rate", "diagnosis_rate", "faithfulness", "context_precision"):
        value = summary[key]
        if value is not None:
            print(f"{key:20} {value['mean']}  (n={value['n']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["image", "text"], default="image",
                        help="send each question with its photo (default) or text only")
    parser.add_argument("--ids", help="comma-separated golden ids, e.g. 1,4,7 (default: all)")
    parser.add_argument("--rerun", action="store_true", help="discard saved results for the selected ids first")
    parser.add_argument("--skip-run", action="store_true", help="don't call the backend; only score saved answers")
    parser.add_argument("--skip-score", action="store_true", help="don't run RAGAS")
    parser.add_argument("--score-limit", type=int, help="judge at most this many answers in this run")
    parser.add_argument("--pause", type=float, default=20,
                        help="seconds between backend requests (default 20, for the free tier's token limit)")
    args = parser.parse_args()

    entries = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    if args.ids:
        wanted = {int(i) for i in args.ids.split(",")}
        entries = [e for e in entries if e["id"] in wanted]

    path = results_path(args.mode)
    rows = load_results(path)
    if args.rerun:
        for entry in entries:
            rows.pop(entry["id"], None)

    if not args.skip_run:
        run_pipeline(entries, rows, args.mode, path, args.pause)
    if not args.skip_score:
        score_with_ragas(rows, [e["id"] for e in entries], args.mode, path, args.score_limit)

    if rows:
        save_results(path, args.mode, rows)
        print_summary(summarize([rows[i] for i in sorted(rows)], args.mode))
        print(f"\nResults saved to {path}")


if __name__ == "__main__":
    main()
