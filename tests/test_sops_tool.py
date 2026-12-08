from langchain_core.documents import Document

from tools.sops import _document_matches_identifier, make_get_sop_rules


def test_get_sop_rules_returns_concatenated_docs(stub_retriever):
    tool = make_get_sop_rules(stub_retriever)
    result = tool.invoke({"query": "pH injectables"})
    assert "6.8 and 7.4" in result


def test_get_sop_rules_handles_empty(stub_retriever):
    stub_retriever.docs = []
    tool = make_get_sop_rules(stub_retriever)
    assert tool.invoke({"query": "unknown"}) == "No SOP rules found for the given query."


def test_get_sop_rules_limits_evidence_documents(stub_retriever):
    stub_retriever.docs = [
        Document(page_content=f"Evidence {index}", metadata={"source_name": f"sop-{index}.pdf"})
        for index in range(3)
    ]

    content = make_get_sop_rules(stub_retriever).invoke({"query": "pH"})

    assert content.count("[source:") == 3


def test_get_sop_rules_keeps_retriever_ranking_without_word_filter(stub_retriever):
    # Found by the benchmark: a filter on the query's first word ("long") dropped
    # the chunk with the answer.
    stub_retriever.docs = [
        Document(
            page_content="Let the cells settle onto the grid, about 5-10 min.",
            metadata={"source_name": "SOP_Labs.pdf"},
        ),
        Document(page_content="Long-term storage.", metadata={"source_name": "other.pdf"}),
    ]

    content = make_get_sop_rules(stub_retriever).invoke(
        {"query": "How long should cells settle on the haemocytometer?"}
    )

    assert "SOP_Labs.pdf" in content
    assert "other.pdf" in content


def test_get_sop_rules_prioritizes_explicit_sop_identifier(stub_retriever):
    stub_retriever.docs = [
        Document(
            page_content="SOP-02 storage temperature is 2-8 C.",
            metadata={"document_id": "SOP-02", "source_name": "sop-02.pdf"},
        ),
        Document(
            page_content="SOP-07 incubation time is 24 hours.",
            metadata={"document_id": "SOP-07", "source_name": "sop-07.pdf"},
        ),
    ]

    content = make_get_sop_rules(stub_retriever).invoke({"query": "SOP-02 storage temperature"})

    assert "sop-02.pdf" in content
    assert "sop-07.pdf" not in content


def test_sop_identifier_formats_match_same_document():
    doc = Document(page_content="Storage requirements.", metadata={"document_id": "sop-02"})

    assert _document_matches_identifier(doc, "sop-2")


def test_sop_identifier_does_not_match_longer_identifier():
    doc = Document(page_content="Storage requirements.", metadata={"document_id": "sop-020"})

    assert not _document_matches_identifier(doc, "sop-02")
