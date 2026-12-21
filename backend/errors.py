"""
errors.py — turns exceptions from the LLM calls into safe, user-facing API errors.

Raw Groq errors must not reach users: they are confusing ("Error code: 429 -
{...}") and contain internal details such as the Groq organization ID. The full
exception is logged on the server instead.
"""
import math
from dataclasses import dataclass
from typing import Optional

import groq


@dataclass
class ApiError:
    status: int                         # HTTP status code for the response
    code: str                           # stable, machine-readable error code
    message: str                        # safe to show to the user
    retry_after: Optional[int] = None   # seconds, sent as the Retry-After header


def _retry_after_seconds(e: Exception) -> Optional[int]:
    response = getattr(e, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return max(1, math.ceil(float(value))) if value else None
    except ValueError:
        return None


def _wait_text(seconds: int) -> str:
    if seconds < 90:
        return f"{seconds} seconds"
    return f"{math.ceil(seconds / 60)} minutes"


def describe_llm_error(e: Exception, stage: str) -> ApiError:
    """Map an exception from an LLM call to an ApiError.

    stage is "vision" or "synthesis": a rejected request in the vision step is
    almost always an image the model can't read.
    """
    if isinstance(e, groq.RateLimitError):
        retry_after = _retry_after_seconds(e)
        wait = f"Please try again in about {_wait_text(retry_after)}." if retry_after else "Please try again later."
        return ApiError(429, "rate_limited", f"The AI service is busy right now (usage limit reached). {wait}", retry_after)
    # APIConnectionError also covers timeouts; InternalServerError covers 5xx responses.
    if isinstance(e, (groq.APIConnectionError, groq.InternalServerError)):
        return ApiError(503, "ai_unavailable", "The AI service is not responding. Please try again in a minute.")
    if isinstance(e, groq.BadRequestError) and stage == "vision":
        return ApiError(422, "image_rejected", "The image could not be analysed. Please try a different photo (JPEG or PNG).")
    # A bad or missing API key, or a model name Groq no longer serves.
    if isinstance(e, (groq.AuthenticationError, groq.PermissionDeniedError, groq.NotFoundError)):
        return ApiError(500, "server_misconfigured", "The server is not configured correctly. Please contact the administrator.")
    return ApiError(500, "internal_error", "Something went wrong while preparing your advice. Please try again.")
