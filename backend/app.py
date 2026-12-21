
import os
import asyncio
import base64
import binascii
import sys
import logging
from pathlib import Path
from typing import TypedDict,Optional
from contextlib import asynccontextmanager, AsyncExitStack

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from dotenv import load_dotenv
from errors import ApiError, describe_llm_error
from retrieval import build_search_query, format_docs, get_retrieval_chain

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph,START,END

MCP_SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "mcp_server.py")

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# --- LOGGING SETUP ---
BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = BASE_DIR.parent / "logs" / "Kissan_ai.log"
LOG_FILE.parent.mkdir(exist_ok=True)
logger=logging.getLogger("Kissan_ai")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _formatter= logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s |%(message)s"
    )
    _file_handler = logging.FileHandler(LOG_FILE,encoding="utf-8")
    _file_handler.setFormatter(_formatter)
    _console_handler = logging.StreamHandler()
    _console_handler.setFormatter(_formatter)
    logger.addHandler(_file_handler)
    logger.addHandler(_console_handler)

# --- RETRY / TIMEOUT CONFIG ---
# Retries are left to the Groq SDK. It retries only errors that can succeed on a
# second try (rate limits, timeouts, 5xx, connection errors), backs off
# exponentially and honours the server's retry-after header. It does not retry
# errors such as an invalid API key (401) or a bad request (400).
GROQ_RETRY_MAX_ATTEMPTS = int(os.getenv("GROQ_RETRY_MAX_ATTEMPTS", "3"))
# langchain-groq passes no timeout to the SDK by default, so a stuck request
# would wait forever.
GROQ_TIMEOUT_SECONDS = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30"))

# --- INITIALIZATION ---

# Loads the FAISS index, embedding model and reranker (see retrieval.py).
retrieval_chain = get_retrieval_chain()

# Groq retires models from time to time (qwen/qwen3.6-27b was shut down on
# 2026-09-14), so both names can be changed in .env without a code change.
TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")

# initializing Groq LLM (text/reasoning model)
llm = ChatGroq(
    model=TEXT_MODEL,
    temperature=0.3,
    api_key=groq_api_key,
    max_retries=GROQ_RETRY_MAX_ATTEMPTS - 1,
    timeout=GROQ_TIMEOUT_SECONDS,
)

# vision model
vision_llm = ChatGroq(
    model=VISION_MODEL,
    temperature=0.3,
    api_key=groq_api_key,
    max_retries=GROQ_RETRY_MAX_ATTEMPTS - 1,
    timeout=GROQ_TIMEOUT_SECONDS,
    # The prompt asks for under 100 words; this caps a runaway reply.
    max_tokens=300,
)

mcp_client = MultiServerMCPClient(
    {
        "crop_doctor_tools": {
            "command": sys.executable,
            "args": [MCP_SERVER_SCRIPT],
            "transport": "stdio",
        }
    }
)

MCP_SERVER_NAME = "crop_doctor_tools"
MCP_TOOL_TIMEOUT_SECONDS = float(os.getenv("MCP_TOOL_TIMEOUT_SECONDS", "20"))

# A single long-lived MCP session (opened in `lifespan`) reused for every request.
# mcp_client.get_tools() would instead spawn a fresh `python mcp_server.py`
# subprocess for every tool call.
_mcp_session = None


async def _call_tool(name: str, location: str) -> str:
    """Calls an MCP tool and returns its text. Raises if the tool reported an error.

    Uses the MCP session directly rather than the LangChain tool wrappers, which by
    default turn tool errors into ordinary-looking text ("Error calling tool ...")
    that would then be passed to the LLM as if it were real weather data.
    """
    if _mcp_session is None:
        raise RuntimeError("MCP session is not available.")
    result = await asyncio.wait_for(
        _mcp_session.call_tool(name, {"location": location}),
        timeout=MCP_TOOL_TIMEOUT_SECONDS,
    )
    text = "\n".join(
        block.text for block in result.content if getattr(block, "text", None)
    )
    if result.isError:
        raise RuntimeError(f"{name} failed: {text}")
    return text




# --- LCEL CHAINS ---
 
# 1. Vision chain: prompt (text + N images)|vision_llm|output parser
def build_vision_messages(inputs: dict) -> list:
    # A short, fixed-format diagnosis instead of a free-form essay:
    # - the vision model's free tier allows only 1,000 output tokens per minute,
    #   and a free-form analysis used ~800 of them;
    # - this text is also part of the search query, where a clear disease name
    #   retrieves better than paragraphs of description.
    # Answering the farmer's question is left to the synthesis step.
    content = [
        {
            "type": "text",
            "text": (
                "You are a plant pathologist. You have been given "
                f"{len(inputs['img_base64_list'])} photo(s) of the same plant, "
                "possibly from different angles or showing different affected areas. "
                "Analyze them together. "
                f"The farmer says: \"{inputs['user_query']}\"\n\n"
                "Reply in exactly this format, in under 100 words:\n"
                "Crop: <crop name>\n"
                "Diagnosis: <the single most likely disease, pest or nutrient deficiency; "
                "or \"Healthy\"; or \"Uncertain\">\n"
                "Confidence: <high, medium or low>\n"
                "Key signs: <one or two sentences on what you see that supports the diagnosis>"
            ),
        }
    ]
    for img_base64 in inputs["img_base64_list"]:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
        })
    return [HumanMessage(content=content)]


vision_chain = RunnableLambda(build_vision_messages) | vision_llm | StrOutputParser()

# 2. Retrieval chain (retrieval.py): FAISS top-K -> rerank -> top-N Documents.
#    The node formats them into one context string for the LLM and also keeps
#    them as separate chunks for evaluation.

# 3. Synthesis chain: prompt (all collected context) | llm | output parser
SYSTEM_PROMPT = (
    "You are an agricultural advisor specializing in organic and sustainable farming. "
    "You only recommend chemical-free, eco-friendly solutions. "
    "Ground your advice in the reference knowledge you are given, and never invent "
    "facts, product names, doses or statistics. "
    "Format your response using markdown headings and bullet points."
)

# Asks for a short answer built from the retrieved references. The earlier,
# open-ended prompt produced ~900-word answers that were almost entirely the
# model's own knowledge: RAGAS faithfulness 0.04 (evaluation/eval.py).
SYNTHESIS_TEMPLATE = """
A farmer has asked: "{user_query}"

**Data collected:**
- **Image analysis:** {image_analysis}
- **Location:** {location}
- **Current weather:** {weather}
- **Soil:** {soil}

**Reference knowledge (retrieved from the knowledge base):**
{rag_context}

Write a short, practical answer of under 300 words, with these sections:

## Diagnosis
Confirm the crop and the problem from the image analysis.

## What to do
Organic, chemical-free steps. Base them on the reference knowledge. Mark any step
that does not come from the reference knowledge with "(general advice)".

## Your weather and soil
One or two points that use the weather and soil data above. Leave this section
out if both are "unavailable".

## Prevention
Two or three tips.

If the reference knowledge does not cover this problem, say so in one sentence
and keep the general advice brief.
"""
 
synthesis_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", SYNTHESIS_TEMPLATE),
])
synthesis_chain = synthesis_prompt | llm | StrOutputParser()
 
class KissanState(TypedDict):
    # inputs
    images_base64:list
    user_query:str
    location:str


    # populated by vision_node
    img_base64_list:list
    image_analysis:str

    # populated by weather_soil_node
    weather:str
    soil:str
    weather_soil_failed:bool

    # populated by retrieval_node
    rag_context:str
    rag_contexts:list
    retrieval_failed:bool

    # populated by synthesis_node
    final_answer:str

    # error tracking (hard-fail signal, set by vision_node or synthesis_node)
    error:Optional[ApiError]


NO_IMAGE_ANALYSIS = (
    "No image provided. Diagnose based on the farmer's question and retrieved agricultural knowledge."
)


async def vision_node(state:KissanState)->dict:
    try:
        img_base64_list=state.get("images_base64")
         # No image provided → continue with text-only pipeline
        if not img_base64_list:
            logger.info("No image provided — skipping vision analysis.")
            return {
                "img_base64_list": [],
                "image_analysis": NO_IMAGE_ANALYSIS,
            }

        # Image provided → perform vision analysis
        image_analysis=await vision_chain.ainvoke({
            "user_query":state["user_query"],
            "img_base64_list":img_base64_list,
        })
        return{
            "img_base64_list":img_base64_list,
            "image_analysis":image_analysis
        }
    except Exception as e:
        logger.exception(f"vision_node hard-failed: {e}")
        return{"error":describe_llm_error(e, "vision")}

async def weather_soil_node(state:KissanState)->dict:
    """Non-critical node — degrades gracefully instead of crashing the graph.
    Weather and soil are fetched concurrently and degrade independently, so a
    weather failure doesn't also discard the soil data.
    Runs in parallel with vision_node (it only needs the location), so it can't
    skip work when vision fails; synthesis_node checks for that error instead."""
    weather, soil = await asyncio.gather(
        _call_tool("get_weather", state["location"]),
        _call_tool("get_soil_condition", state["location"]),
        return_exceptions=True,
    )

    failed = False
    if isinstance(weather, BaseException):
        logger.warning(f"weather lookup degraded: {weather!r}")
        weather, failed = "unavailable", True
    if isinstance(soil, BaseException):
        logger.warning(f"soil lookup degraded: {soil!r}")
        soil, failed = "unavailable", True

    return {"weather":weather,"soil":soil,"weather_soil_failed":failed}


async def retrieval_node(state:KissanState)->dict:
    """Non-critical node — degrades gracefully instead of crashing the graph."""
    if state.get("error"):
        return{}

    try:
        image_analysis = state["image_analysis"] if state.get("img_base64_list") else None
        search_query = build_search_query(state["user_query"], image_analysis)

        docs=await retrieval_chain.ainvoke(search_query)
        return{
            "rag_context":format_docs(docs),
            "rag_contexts":[doc.page_content for doc in docs],
            "retrieval_failed":False,
        }
    
    except Exception as e:
        logger.warning(f"retrieval node degraded:{e}")
        return{
            "rag_context":"No reference data available - rely on generic farming knowledge.",
            "rag_contexts":[],
            "retrieval_failed":True
        }

async def synthesis_node(state:KissanState)->dict:
    """Critical node — hard-fails into state['error'] if retries are exhausted."""
    if state.get("error"):
        return {}

    try:
        final_answer=await synthesis_chain.ainvoke({
            "user_query": state["user_query"],
            "image_analysis": state["image_analysis"],
            "location": state["location"],
            "weather": state["weather"],
            "soil": state["soil"],
            "rag_context": state["rag_context"],
        })
        return {"final_answer":final_answer}
    except Exception as e:
        logger.exception(f"synthesis_node hard-failed: {e}")
        return{"error":describe_llm_error(e, "synthesis")}

builder=StateGraph(KissanState)

builder.add_node("vision_node", vision_node)
builder.add_node("weather_soil_node", weather_soil_node)
builder.add_node("retrieval_node", retrieval_node)
builder.add_node("synthesis_node", synthesis_node)

# Weather/soil needs only the location, so it runs alongside vision instead of
# after it. Synthesis waits for both branches (the list form of add_edge is a join).
#
#   START ─┬─> vision_node ──> retrieval_node ─┬─> synthesis_node ─> END
#          └─> weather_soil_node ──────────────┘
builder.add_edge(START,"vision_node")
builder.add_edge(START,"weather_soil_node")
builder.add_edge("vision_node","retrieval_node")
builder.add_edge(["retrieval_node","weather_soil_node"],"synthesis_node")
builder.add_edge("synthesis_node",END)

kisaan_graph = builder.compile()


 
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Open one MCP session for the lifetime of the app and reuse it for every request.
    # If it can't start, the API still serves requests; weather/soil are reported as unavailable.
    global _mcp_session
    async with AsyncExitStack() as stack:
        try:
            session = await stack.enter_async_context(mcp_client.session(MCP_SERVER_NAME))
            tools = await session.list_tools()
            _mcp_session = session
            logger.info(f"MCP session started with tools: {sorted(t.name for t in tools.tools)}")
        except Exception as e:
            logger.error(f"Could not start MCP session; weather/soil will be unavailable: {e!r}")
        logger.info("Backend startup complete — vector DB loaded.")
        try:
            yield
        finally:
            _mcp_session = None
 
 
app = FastAPI(title="Crop Doctor API", lifespan=lifespan)


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """Reject an oversized request before its body is read into memory.

    Relies on the Content-Length header, which requests and browsers send. A
    chunked upload without it is still caught by the field limits, but only
    after it has been read.
    """
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
        body = DiagnoseResponse(
            error=f"The request is too large. Send at most {MAX_IMAGES} photos of up to {MAX_IMAGE_MB:g} MB each.",
            error_code="request_too_large",
        )
        return JSONResponse(status_code=413, content=body.model_dump())
    return await call_next(request)


FIELD_LABELS = {"images_base64": "Photos", "user_query": "Question", "location": "Location"}


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    """Return validation errors in the same shape as other errors, with a readable message."""
    first = exc.errors()[0]
    loc = first.get("loc", ())
    field = loc[1] if len(loc) > 1 else (loc[0] if loc else "request")
    message = first.get("msg", "Invalid request").removeprefix("Value error, ")
    body = DiagnoseResponse(
        error=f"{FIELD_LABELS.get(field, field)}: {message}",
        error_code="invalid_request",
    )
    return JSONResponse(status_code=422, content=body.model_dump())
 
 
# --- REQUEST LIMITS ---
# qwen/qwen3.8-27b accepts at most 3 images per request (Groq model docs); more
# would fail at Groq with a confusing error.
MAX_IMAGES = int(os.getenv("MAX_IMAGES", "3"))
MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "4"))
MAX_IMAGE_BYTES = int(MAX_IMAGE_MB * 1024 * 1024)
MAX_IMAGE_BASE64_CHARS = MAX_IMAGE_BYTES * 4 // 3 + 4  # base64 is 4/3 the size of its bytes
MAX_QUERY_CHARS = 1000
MAX_LOCATION_CHARS = 200
# Largest acceptable request body: all images at full size plus 64 KB for the rest.
MAX_BODY_BYTES = MAX_IMAGES * MAX_IMAGE_BASE64_CHARS + 64 * 1024

JPEG_MAGIC = b"\xff\xd8\xff"


class DiagnoseRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    # Base64-encoded JPEGs; optional (text-only requests skip image analysis).
    images_base64: Optional[list[str]] = None
    user_query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    location: str = Field(min_length=1, max_length=MAX_LOCATION_CHARS)

    @field_validator("images_base64")
    @classmethod
    def check_images(cls, images):
        if not images:
            return images
        if len(images) > MAX_IMAGES:
            raise ValueError(f"send at most {MAX_IMAGES} photos")
        for n, image in enumerate(images, start=1):
            # Check the size before decoding, so an oversized image is never decoded.
            if len(image) > MAX_IMAGE_BASE64_CHARS:
                raise ValueError(f"photo {n} is larger than {MAX_IMAGE_MB:g} MB")
            try:
                data = base64.b64decode(image, validate=True)
            except (binascii.Error, ValueError):
                raise ValueError(f"photo {n} is not valid base64") from None
            # The vision request labels every image as JPEG (build_vision_messages).
            if not data.startswith(JPEG_MAGIC):
                raise ValueError(f"photo {n} is not a JPEG image")
        return images
 
 
class DiagnoseResponse(BaseModel):
    final_answer: Optional[str] = None
    # Set, with a non-2xx status, if image analysis or answer generation failed.
    # error is a message safe to show users; error_code is stable for clients:
    # invalid_request (422), request_too_large (413), rate_limited (429, with
    # Retry-After), ai_unavailable (503), image_rejected (422),
    # server_misconfigured or internal_error (500).
    error: Optional[str] = None
    error_code: Optional[str] = None
    weather_soil_failed: bool = False
    retrieval_failed: bool = False
    rag_context: Optional[str] = None
    rag_contexts: Optional[list[str]] = None
 
 
@app.get("/health")
def health():
    return {"status": "ok"}
 
 
@app.post("/diagnose", response_model=DiagnoseResponse)
async def diagnose(request: DiagnoseRequest):
    result = await kisaan_graph.ainvoke({
        "images_base64": request.images_base64,
        "user_query": request.user_query,
        "location": request.location,
    })
    error = result.get("error")
    body = DiagnoseResponse(
        final_answer=result.get("final_answer"),
        error=error.message if error else None,
        error_code=error.code if error else None,
        weather_soil_failed=result.get("weather_soil_failed", False),
        retrieval_failed=result.get("retrieval_failed", False),
        rag_context=result.get("rag_context"),
        rag_contexts=result.get("rag_contexts"),
    )
    if error:
        headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
        return JSONResponse(status_code=error.status, content=body.model_dump(), headers=headers)
    return body