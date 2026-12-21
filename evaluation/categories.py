"""
categories.py — keyword rules for the golden-set categories, shared by
retrieval_eval.py and eval.py.

Keyword matching is a cheap, repeatable proxy for relevance: it can miss text
that describes a disease without naming it.
"""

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


def mentions_any(text: str, terms: list) -> bool:
    text = text.lower()
    return any(term in text for term in terms)


def is_relevant(text: str, category: str) -> bool:
    """A chunk is relevant if it names the crop and the disease (for healthy categories, just the crop)."""
    crop_terms, disease_terms = CATEGORY_TERMS[category]
    return mentions_any(text, crop_terms) and (not disease_terms or mentions_any(text, disease_terms))


def first_relevant_rank(chunks: list, category: str):
    """1-based rank of the first relevant chunk, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if is_relevant(chunk, category):
            return rank
    return None
