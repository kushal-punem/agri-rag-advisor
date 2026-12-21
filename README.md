# 🌾 Kisaan AI — Crop Doctor & Yield Optimizer

An AI-powered agricultural assistant. A farmer uploads photos of a crop, and the app diagnoses the problem with a vision model, retrieves organic farming knowledge (RAG), checks the local weather and soil, and writes short, organic, chemical-free advice.

Built with Groq LLMs, LangChain, LangGraph, FAISS, Hugging Face embeddings, an MCP tool server, FastAPI and Streamlit.

**Deployed Link** https://kisaan-ai.streamlit.app/

---

# 🚀 Features

- 📷 Crop disease diagnosis from up to 3 photos, using a vision LLM
- 🌱 Short, organic, chemical-free advice, grounded in the retrieved knowledge; steps that don't come from it are labelled "(general advice)"
- 🔍 Retrieval-Augmented Generation: FAISS search + cross-encoder reranking over a de-duplicated agriculture Q&A dataset, plus sourced notes for diseases the dataset lacks
- 🌦️ Live weather from OpenWeatherMap and a soil profile for Indian states and cities, served by an MCP tool server
- 🛡️ Graceful degradation: if weather, soil or retrieval fails, you still get advice, with a warning saying what was missing
- 🚦 Safe error handling: clear messages and proper HTTP status codes (429 with `Retry-After` when the free tier's limits are hit), input validation, and no API keys or internal details in errors
- 📊 Evaluation: an offline retrieval test (no API keys) and an end-to-end RAGAS evaluation (faithfulness, context precision) over a 30-question golden set with photos
- ✅ 49 offline tests (pytest)

---

# 🧠 Tech Stack

| Layer | Tools |
|---|---|
| LLMs (via Groq) | `qwen/qwen3.8-27b` (vision), `openai/gpt-oss-120b` (answers), `openai/gpt-oss-20b` (evaluation judge) |
| Orchestration | LangChain (LCEL), LangGraph |
| Retrieval | FAISS, `all-MiniLM-L6-v2` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker |
| Tools | MCP server built with FastMCP, OpenWeatherMap API |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Evaluation & tests | RAGAS, pytest |

---

# 🏗️ System Architecture

The Streamlit frontend sends the request to a FastAPI backend, which runs a LangGraph pipeline:

```text
Streamlit UI ──POST /diagnose──▶ FastAPI backend: validate request, then run the graph

  START ─┬─▶ 1. vision_node ──────▶ 3. retrieval_node ─┬─▶ 4. synthesis_node ─▶ END
         │                                              │
         └─▶ 2. weather_soil_node ──────────────────────┘

  1. vision_node        Vision LLM returns a short diagnosis: crop, disease, confidence,
                        key signs (skipped for text-only requests)
  2. weather_soil_node  Weather + soil fetched concurrently over one long-lived MCP
                        session (mcp_server.py → OpenWeatherMap). Runs in parallel with
                        vision, since it only needs the location
  3. retrieval_node     Searches with the farmer's question first, then the diagnosis:
                        FAISS top-10 → cross-encoder rerank → top-5
  4. synthesis_node     gpt-oss-120b writes a short answer from all collected context
```

Vision and synthesis are critical steps: if they fail, the API returns an error with a non-2xx status (see [API](#-api)). Weather, soil and retrieval are non-critical: if they fail, the pipeline continues and sets `weather_soil_failed` or `retrieval_failed` so the UI can warn the user.

---

# 📂 Project Structure

```text
agri-rag-advisor/
├── backend/
│   ├── app.py                  # FastAPI app, request validation, LangGraph pipeline
│   ├── retrieval.py            # FAISS search + reranking (no API keys needed)
│   ├── errors.py               # Maps LLM errors to safe API errors
│   ├── mcp_server.py           # MCP server: get_weather, get_soil_condition tools
│   ├── setup_rag.py            # Builds the FAISS index
│   ├── data/
│   │   └── extra_knowledge.json  # Sourced Q&A for diseases the dataset lacks
│   ├── requirements.in         # Direct dependencies (edit this)
│   └── requirements.txt        # Pinned versions (generated)
├── frontend/
│   ├── app.py                  # Streamlit UI
│   └── requirements.in / .txt
├── evaluation/
│   ├── retrieval_eval.py       # Offline retrieval test (no API keys)
│   ├── eval.py                 # End-to-end evaluation with RAGAS (resumable)
│   ├── categories.py           # Keyword rules shared by both evaluations
│   ├── golden_dataset.json     # 30 questions with photos, 10 crop/disease categories
│   ├── images/                 # Photos for the golden set
│   ├── retrieval_eval_results.json
│   ├── eval_results_image.json
│   └── requirements.in / .txt
├── tests/                      # pytest suite (offline)
├── faiss_index/                # Prebuilt vector index (index.faiss + index.pkl)
├── requirements-dev.txt        # Backend requirements + pytest
├── logs/                       # Backend logs (created at runtime, git-ignored)
└── .env                        # API keys (you create this; git-ignored)
```

---

# ⚙️ Installation

Requires **Python 3.11**.

## 1️⃣ Clone the repository

```bash
git clone https://github.com/kushal-punem/agri-rag-advisor.git
cd agri-rag-advisor
```

## 2️⃣ Create a virtual environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac
```bash
python3 -m venv venv
source venv/bin/activate
```

## 3️⃣ Install dependencies

Each component has its own pinned requirements file. The versions are compatible, so one environment can hold all of them:

```bash
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
pip install -r evaluation/requirements.txt   # only needed to run the evaluation
pip install -r requirements-dev.txt          # only needed to run the tests
```

To change a dependency, edit the matching `requirements.in` and regenerate the pinned file with the command at the top of it (uses [uv](https://docs.astral.sh/uv/)).

---

# 🔑 Environment Variables

Create a `.env` file in the **repository root**:

```env
GROQ_API_KEY=your_groq_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
```

Both services have free plans: [Groq](https://console.groq.com) and [OpenWeatherMap](https://openweathermap.org) (the free "Current Weather" API; no card needed). A new OpenWeatherMap key can take a while to activate.

Put `OPENWEATHER_API_KEY` in `.env` rather than only exporting it in your shell. The MCP server runs as a subprocess with a minimal environment and reads the key from `.env` itself.

Without an OpenWeatherMap key the app still works, but weather is reported as unavailable and the UI shows a warning.

### Optional settings

| Variable | Default | Purpose |
|---|---|---|
| `BACKEND_URL` | `http://localhost:8000` | Where the frontend and evaluation script send requests |
| `GROQ_TEXT_MODEL` | `openai/gpt-oss-120b` | Model that writes the answer |
| `GROQ_VISION_MODEL` | `qwen/qwen3.8-27b` | Model that analyses photos. Groq retires models from time to time; change the name here |
| `GROQ_RETRY_MAX_ATTEMPTS` | `3` | Attempts per LLM call. Retries are done by the Groq SDK, only for errors that can succeed on retry (rate limits, timeouts, 5xx) |
| `GROQ_TIMEOUT_SECONDS` | `30` | Timeout for each LLM call |
| `MAX_IMAGES` | `3` | Photos per request (the vision model accepts at most 3). Set the same value for the backend and frontend |
| `MAX_IMAGE_MB` | `4` | Maximum size of each photo |
| `FAISS_INDEX_DIR` | `<repo>/faiss_index` | Location of the vector index |
| `RAG_CANDIDATE_K` | `10` | Documents fetched from FAISS before reranking |
| `RAG_RERANK_TOP_N` | `5` | Documents kept after reranking |
| `MCP_TOOL_TIMEOUT_SECONDS` | `20` | Timeout for each weather/soil tool call |
| `RAGAS_JUDGE_MODEL` | `openai/gpt-oss-20b` | Judge LLM used by the evaluation |

### Groq free-tier limits

Measured on a free account in December 2026, per model, over a rolling 24 hours: about **100 requests per day**, **8,000 tokens per minute** and **200,000 tokens per day**; the vision model also allows only **1,000 output tokens per minute**. In practice that is roughly one photo request per minute and a few dozen per day. When a limit is hit, the API answers `429` with a `Retry-After` header and the UI shows how long to wait.

---

# 📚 RAG Database

A prebuilt index is included in `faiss_index/`, so this step is optional. If the index is missing, the backend builds it automatically on first start.

To rebuild it manually:

```bash
python backend/setup_rag.py
```

This script:
- Downloads the KisanVaani agriculture Q&A dataset (22,615 rows, of which only 2,331 are unique) and removes duplicates
- Adds the sourced Q&A in `backend/data/extra_knowledge.json`, covering grape black rot, strawberry leaf scorch and pepper bacterial spot, which the dataset lacks; each entry names the university extension fact sheet it is based on
- Splits the text into ~800-character chunks and drops duplicate chunks
- Embeds them with `all-MiniLM-L6-v2` (runs locally, no API key needed) and saves the FAISS index to `faiss_index/`

---

# ▶️ Run the Application

Start the backend and the frontend in two terminals.

**Terminal 1 — backend**
```bash
cd backend
uvicorn app:app --port 8000
```

The first start downloads the embedding and reranker models (~180 MB in total). Check it's up with `curl http://localhost:8000/health`.

**Terminal 2 — frontend**
```bash
streamlit run frontend/app.py
```

Then open http://localhost:8501.

The repository also includes a `.devcontainer` that starts both in GitHub Codespaces (create the `.env` file first).

---

# 🔌 API

### `POST /diagnose`

Request:

```json
{
  "images_base64": ["<base64 JPEG>", "..."],
  "user_query": "How do I treat this disease organically?",
  "location": "Lucknow, India"
}
```

- `images_base64` is optional: up to 3 base64-encoded JPEGs of up to 4 MB each. Without it, the pipeline skips image analysis and answers from the question and the knowledge base. The Streamlit UI always requires at least one photo, and shrinks photos to 1600 px before uploading.
- `user_query` (up to 1,000 characters) and `location` (up to 200) are required and can't be blank.

Response:

| Field | Description |
|---|---|
| `final_answer` | Markdown advice (`null` if `error` is set) |
| `error` | A message safe to show users, set when the request failed |
| `error_code` | A stable code for clients (see below) |
| `weather_soil_failed` | `true` if weather or soil data was unavailable |
| `retrieval_failed` | `true` if the knowledge-base lookup failed |
| `rag_context` | Retrieved documents joined into one string, as given to the LLM |
| `rag_contexts` | The same documents as a list, in rerank order |

Errors use the same response shape with a non-2xx status:

| HTTP | `error_code` | When |
|---|---|---|
| 413 | `request_too_large` | The request body is larger than the photo limits allow |
| 422 | `invalid_request` | A field is missing, blank, too long, or a photo is too large, not a JPEG or not valid base64 |
| 422 | `image_rejected` | The vision model couldn't read a photo |
| 429 | `rate_limited` | A Groq usage limit was hit. The `Retry-After` header says how many seconds to wait |
| 503 | `ai_unavailable` | Groq timed out or is down |
| 500 | `server_misconfigured` | Invalid API key or a model name Groq no longer serves |
| 500 | `internal_error` | Anything else |

Full error details are written to the backend log, never to the response.

### `GET /health`

Returns `{"status": "ok"}`.

---

# 📊 Evaluation

The golden set (`evaluation/golden_dataset.json`) has 30 questions, each with a photo: 3 for each of 10 crop/disease categories (apple scab, corn common rust, grape black rot, bell-pepper bacterial spot, potato early and late blight, strawberry leaf scorch, tomato early and late blight, and healthy tomato).

## Offline retrieval test (no API keys)

```bash
python evaluation/retrieval_eval.py
```

Runs every golden question through the backend's retrieval code and checks, with keyword rules (`evaluation/categories.py`), whether the top-5 chunks name the right crop and disease. Results go to `evaluation/retrieval_eval_results.json`.

| Change | Hit rate | Duplicate chunks |
|---|---|---|
| Original index (first 2,000 dataset rows) | 0.10 | 32% |
| Full dataset, duplicates removed | 0.60 | 0% |
| Search with the question first, no extra wording | 0.67 | 0% |
| Sourced notes for missing diseases | **0.93** | 0% |

## End-to-end evaluation with RAGAS

With the backend running:

```bash
python evaluation/eval.py                          # run + score whatever is left
python evaluation/eval.py --mode text              # questions without photos
python evaluation/eval.py --ids 1,4,7              # only these questions
python evaluation/eval.py --skip-run --score-limit 10
python evaluation/eval.py --help                   # all options
```

The script works in two resumable steps, because Groq's free tier allows only about 100 requests per model per day:

1. **run** sends each question (with its photo) to `/diagnose` and saves the response to `evaluation/eval_results_image.json`. It skips answered questions, and stops when a daily limit is hit.
2. **score** judges the saved answers with RAGAS, using `gpt-oss-20b` (a different model from the app's, so judging doesn't use up the app's daily limit). Each answer costs about 7 judge calls, so `--score-limit` spreads scoring over several days.

Metrics:
- **Faithfulness**: share of the answer's claims supported by the retrieved documents. Weather and soil claims count as unsupported, because the judge sees only the documents, so even a fully grounded answer scores below 1.
- **Context precision**: are the relevant documents ranked near the top?
- **Retrieval hit rate** and **diagnosis rate** (does the answer name the right disease, for questions that don't name it themselves): keyword checks, no LLM calls.

Baseline before the prompt changes (photo mode, 30 questions): retrieval hit rate 0.83, diagnosis rate 0.72, faithfulness 0.04 (11 scored), context precision 0.76 (12 scored), with answers of about 1,000 words.

---

# ✅ Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

49 tests, about 10 seconds. They need no network and no API keys (a dummy Groq key is set, so no test can make a real Groq call). They cover the API end to end with the LLM steps and weather faked, error handling, input validation, the weather and soil tools, retrieval helpers, deduplication and the evaluation helpers.

---

# 📸 How It Works

1. Upload up to 3 crop photos
2. Enter your location and question
3. The vision model diagnoses the crop's problem
4. Weather and soil conditions are fetched for your location, at the same time
5. Relevant agricultural knowledge is retrieved and reranked
6. The LLM writes short, organic recommendations based on that knowledge

---

# 📊 Dataset

- **KisanVaani/agriculture-qa-english-only** (Hugging Face Datasets): agricultural questions and answers covering crop diseases, pests and farming practices
- **backend/data/extra_knowledge.json**: 9 Q&A on grape black rot, strawberry leaf scorch and pepper bacterial spot, based on Penn State, NC State and UC IPM extension fact sheets

---

# ⚠️ Known Limitations

- Groq's free tier allows roughly one photo request per minute and a few dozen per day.
- The vision model sometimes misdiagnoses (e.g. grape black rot as Cercospora leaf spot).
- Tomato late blight is barely covered by the knowledge base.
- Soil data comes from a small built-in table of Indian states and cities. Other locations get a generic "Standard Loamy Soil" default.
- OpenWeatherMap doesn't know districts or regions such as "Hooghly" or "Kashmir"; weather is then reported as unavailable.
- If the MCP server crashes while the backend is running, weather and soil stay unavailable until the backend restarts.
- The retrieval hit rate and diagnosis rate are keyword checks: a cheap, repeatable proxy, not a judgement of correctness.

---

# 🔥 Future Improvements

- Multi-language farmer support
- Voice-based interaction
- Live satellite crop monitoring
- Mobile application deployment
- Fine-tuned agriculture-specific LLM

---

# 👨‍💻 Author

Kushal Punem

---

# ⭐ Acknowledgements

- Groq
- Hugging Face
- LangChain
- Streamlit
- OpenWeatherMap
- KisanVaani Dataset
- Penn State Extension, NC State Extension and UC IPM (fact sheets behind the extra knowledge)
