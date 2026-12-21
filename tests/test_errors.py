import groq
import httpx
import pytest

from errors import describe_llm_error

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def groq_error(cls, status, headers=None, message="detail with org_01secret"):
    response = httpx.Response(status, headers=headers or {}, request=REQUEST)
    return cls(message, response=response, body=None)


def test_rate_limit_uses_retry_after_in_minutes():
    error = describe_llm_error(groq_error(groq.RateLimitError, 429, {"retry-after": "283"}), "vision")
    assert (error.status, error.code, error.retry_after) == (429, "rate_limited", 283)
    assert "about 5 minutes" in error.message


def test_rate_limit_rounds_fractional_seconds_up():
    error = describe_llm_error(groq_error(groq.RateLimitError, 429, {"retry-after": "7.4"}), "synthesis")
    assert error.retry_after == 8
    assert "about 8 seconds" in error.message


def test_rate_limit_without_retry_after():
    error = describe_llm_error(groq_error(groq.RateLimitError, 429), "synthesis")
    assert error.retry_after is None
    assert "try again later" in error.message


@pytest.mark.parametrize("exc", [
    groq.APITimeoutError(request=REQUEST),
    groq.APIConnectionError(request=REQUEST),
    groq_error(groq.InternalServerError, 503),
])
def test_unreachable_service_is_503(exc):
    assert describe_llm_error(exc, "synthesis").status == 503


def test_bad_request_means_bad_image_only_in_vision():
    exc = groq_error(groq.BadRequestError, 400)
    assert describe_llm_error(exc, "vision").code == "image_rejected"
    assert describe_llm_error(exc, "synthesis").code == "internal_error"


@pytest.mark.parametrize("cls,status", [
    (groq.AuthenticationError, 401),
    (groq.PermissionDeniedError, 403),
    (groq.NotFoundError, 404),
])
def test_configuration_problems(cls, status):
    assert describe_llm_error(groq_error(cls, status), "vision").code == "server_misconfigured"


def test_unknown_exception_is_internal_error():
    error = describe_llm_error(ValueError("boom"), "synthesis")
    assert (error.status, error.code) == (500, "internal_error")


def test_messages_never_include_the_raw_error():
    for exc in [groq_error(groq.RateLimitError, 429), groq_error(groq.AuthenticationError, 401), ValueError("org_01secret")]:
        assert "org_01secret" not in describe_llm_error(exc, "vision").message
