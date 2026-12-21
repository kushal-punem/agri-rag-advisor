from categories import first_relevant_rank, is_relevant
from eval import diagnosis_check, is_daily_limit

APPLE = "Apple___Apple_scab"


def test_relevance_needs_crop_and_disease():
    assert is_relevant("How to manage scab on apple trees", APPLE)
    assert not is_relevant("How to manage scab on potatoes", APPLE)
    assert not is_relevant("Apple trees need pruning", APPLE)
    assert is_relevant("Tomato plants need staking", "Tomato___healthy")


def test_first_relevant_rank():
    chunks = ["Potato blight", "Apple pruning", "Apple scab control"]
    assert first_relevant_rank(chunks, APPLE) == 3
    assert first_relevant_rank(chunks[:2], APPLE) is None


def test_diagnosis_check():
    entry = {"category": APPLE, "user_query": "Why does my apple tree have dark spots?"}
    assert diagnosis_check(entry, "This is apple scab.", "image") is True
    assert diagnosis_check(entry, "This is powdery mildew.", "image") is False
    assert diagnosis_check(entry, "This is apple scab.", "text") is None
    # Not measurable when the question already names the disease.
    named = {"category": APPLE, "user_query": "How do I treat apple scab?"}
    assert diagnosis_check(named, "Apple scab ...", "image") is None


def test_is_daily_limit():
    assert is_daily_limit({"error_code": "rate_limited", "retry_after_s": 283})
    assert not is_daily_limit({"error_code": "rate_limited", "retry_after_s": 8})
    assert not is_daily_limit({"error_code": "ai_unavailable", "retry_after_s": None})
