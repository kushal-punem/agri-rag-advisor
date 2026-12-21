from langchain_core.documents import Document

from retrieval import NO_DOCS_CONTEXT, build_search_query, format_docs
from setup_rag import drop_duplicates, format_qa, load_extra_knowledge


def test_search_query_is_the_question_without_an_image():
    assert build_search_query("How do I treat apple scab?") == "How do I treat apple scab?"


def test_search_query_puts_the_question_before_the_image_analysis():
    # The embedder reads only the first 256 tokens, so the question must come first.
    query = build_search_query("What is wrong?", "Crop: Apple\nDiagnosis: Apple scab")
    assert query.startswith("What is wrong?")
    assert "Diagnosis: Apple scab" in query


def test_format_docs():
    assert format_docs([]) == NO_DOCS_CONTEXT
    docs = [Document(page_content="a"), Document(page_content="b")]
    assert format_docs(docs) == "a\n\nb"


def test_drop_duplicates_ignores_case_and_whitespace_and_keeps_first():
    docs = [Document(page_content=t, metadata={"n": i})
            for i, t in enumerate(["Neem oil helps.", "neem  oil helps.", "Rotate crops.", "Neem oil helps.\n"])]
    unique = drop_duplicates(docs)
    assert [d.page_content for d in unique] == ["Neem oil helps.", "Rotate crops."]
    assert unique[0].metadata["n"] == 0


def test_extra_knowledge_entries_are_sourced_and_formatted():
    docs = load_extra_knowledge()
    assert docs, "extra_knowledge.json should not be empty"
    for doc in docs:
        assert doc.metadata["source"].startswith("https://")
        assert doc.page_content.startswith("Crop Issue/Question: ")
        assert "\nSolution/Answer: " in doc.page_content
    assert format_qa("Q?", "A.") == "Crop Issue/Question: Q?\nSolution/Answer: A."
