"""
API tests: requests go through validation, the LangGraph pipeline and error
handling. The LLM chains and the weather/soil tools are replaced with fakes;
retrieval runs for real on the local FAISS index (no network needed once the
embedding and reranker models are in the Hugging Face cache).
"""
import base64

import groq
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

import app as backend
from retrieval import RERANK_TOP_N

# A tiny but genuine JPEG header is enough: the backend checks the magic bytes,
# and the vision step is faked.
JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 32).decode()
PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode()


def text_request(**overrides):
    return {"user_query": "How do I treat late blight on potato organically?",
            "location": "Agra, Uttar Pradesh, India", **overrides}


@pytest.fixture
def client():
    # Without `with`, TestClient skips the lifespan, so no MCP subprocess starts.
    return TestClient(backend.app)


@pytest.fixture
def fakes(monkeypatch):
    """Replace the LLM chains and MCP tools; record what reached them."""
    seen = {"synthesis_inputs": [], "tools": []}

    async def fake_tool(name, location):
        seen["tools"].append((name, location))
        return f"fake {name} for {location}"

    def fake_synthesis(inputs):
        seen["synthesis_inputs"].append(inputs)
        return "fake answer"

    monkeypatch.setattr(backend, "_call_tool", fake_tool)
    monkeypatch.setattr(backend, "vision_chain", RunnableLambda(lambda inputs: "Crop: Potato\nDiagnosis: Late blight"))
    monkeypatch.setattr(backend, "synthesis_chain", RunnableLambda(fake_synthesis))
    return seen


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


# --- successful requests ---

def test_text_only_request(client, fakes):
    response = client.post("/diagnose", json=text_request())
    data = response.json()
    assert response.status_code == 200
    assert data["final_answer"] == "fake answer" and data["error"] is None
    assert len(data["rag_contexts"]) == RERANK_TOP_N
    assert any("late blight" in chunk.lower() for chunk in data["rag_contexts"])
    assert not data["weather_soil_failed"] and not data["retrieval_failed"]
    inputs = fakes["synthesis_inputs"][0]
    assert inputs["image_analysis"] == backend.NO_IMAGE_ANALYSIS
    assert inputs["weather"].startswith("fake get_weather")
    assert inputs["soil"].startswith("fake get_soil_condition")


def test_photo_request_passes_the_image_analysis_on(client, fakes):
    response = client.post("/diagnose", json=text_request(images_base64=[JPEG_B64]))
    assert response.status_code == 200
    assert "Diagnosis: Late blight" in fakes["synthesis_inputs"][0]["image_analysis"]


def test_whitespace_is_stripped(client, fakes):
    client.post("/diagnose", json=text_request(location="  Pune, India  "))
    assert ("get_weather", "Pune, India") in fakes["tools"]


def test_weather_failure_degrades_gracefully(client, fakes, monkeypatch):
    async def failing_tool(name, location):
        raise RuntimeError("tool down")

    monkeypatch.setattr(backend, "_call_tool", failing_tool)
    data = client.post("/diagnose", json=text_request()).json()
    assert data["final_answer"] == "fake answer"
    assert data["weather_soil_failed"] is True
    assert fakes["synthesis_inputs"][0]["weather"] == "unavailable"


# --- pipeline errors ---

def test_rate_limited_vision_returns_429_with_retry_after(client, fakes, monkeypatch):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    error = groq.RateLimitError("tokens per day ... org_01secret",
                                response=httpx.Response(429, headers={"retry-after": "283"}, request=request), body=None)

    def raise_error(inputs):
        raise error

    monkeypatch.setattr(backend, "vision_chain", RunnableLambda(raise_error))
    response = client.post("/diagnose", json=text_request(images_base64=[JPEG_B64]))
    assert response.status_code == 429
    assert response.headers["retry-after"] == "283"
    assert response.json()["error_code"] == "rate_limited"
    assert "org_01secret" not in response.text
    assert fakes["synthesis_inputs"] == []  # synthesis is skipped after a hard failure


def test_unexpected_synthesis_failure_returns_500(client, fakes, monkeypatch):
    def raise_error(inputs):
        raise ValueError("internal detail")

    monkeypatch.setattr(backend, "synthesis_chain", RunnableLambda(raise_error))
    response = client.post("/diagnose", json=text_request())
    assert response.status_code == 500
    assert response.json()["error_code"] == "internal_error"
    assert "internal detail" not in response.text


# --- request validation ---

@pytest.mark.parametrize("overrides,message", [
    ({"user_query": "   "}, "Question:"),
    ({"location": ""}, "Location:"),
    ({"user_query": "x" * 1001}, "Question:"),
    ({"images_base64": [JPEG_B64] * 4}, "at most 3 photos"),
    ({"images_base64": [PNG_B64]}, "not a JPEG"),
    ({"images_base64": ["not base64!"]}, "not valid base64"),
])
def test_invalid_requests_are_rejected_with_a_readable_message(client, fakes, overrides, message):
    response = client.post("/diagnose", json=text_request(**overrides))
    data = response.json()
    assert response.status_code == 422
    assert data["error_code"] == "invalid_request"
    assert message in data["error"]
    assert fakes["synthesis_inputs"] == []


def test_missing_field(client, fakes):
    response = client.post("/diagnose", json={"user_query": "hi"})
    assert response.status_code == 422
    assert response.json()["error"].startswith("Location:")


def test_oversized_image_is_rejected_before_decoding(client, fakes, monkeypatch):
    monkeypatch.setattr(backend, "MAX_IMAGE_BASE64_CHARS", 20)
    response = client.post("/diagnose", json=text_request(images_base64=[JPEG_B64]))
    assert response.status_code == 422
    assert "larger than" in response.json()["error"]


def test_oversized_body_is_rejected_with_413(client, fakes, monkeypatch):
    monkeypatch.setattr(backend, "MAX_BODY_BYTES", 100)
    response = client.post("/diagnose", json=text_request(user_query="x" * 200))
    assert response.status_code == 413
    assert response.json()["error_code"] == "request_too_large"
