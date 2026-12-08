from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from rag.ingest import chunk_batches
from rag.loader import (
    clean_page_text,
    enrich_document_metadata,
    find_repeated_lines,
    has_midword_breaks,
    is_toc_page,
    split_into_sections,
)
from rag.query_rewriter import build_query_retriever
from rag.retriever import summarize_retrieval_results
from tools.sops import make_get_sop_rules


def test_query_retriever_uses_multi_query_and_keeps_original(monkeypatch):
    class RecordingRetriever(BaseRetriever):
        queries: list[str] = Field(default_factory=list)

        def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
            self.queries.append(query)
            return [Document(page_content="shared evidence"), Document(page_content=query)]

    base_retriever = RecordingRetriever()
    fake_llm = FakeListChatModel(responses=["pH range\npH limits"])
    monkeypatch.setattr("rag.query_rewriter.get_llm", lambda settings: fake_llm)

    retriever = build_query_retriever(base_retriever)
    results = retriever.invoke("pH injectables")

    assert isinstance(retriever, MultiQueryRetriever)
    assert "pH injectables" in base_retriever.queries
    assert len(results) == 4
    assert [doc.page_content for doc in results].count("shared evidence") == 1


def test_enrich_document_metadata_includes_source_fields(tmp_path):
    source_dir = tmp_path / "sops"
    source_dir.mkdir()
    source_file = source_dir / "sop_general_lab_2016-01.pdf"
    source_file.write_bytes(b"test")

    doc = Document(page_content="sample text", metadata={"page": 3})
    enriched = enrich_document_metadata(doc, source_dir, source_file)

    assert enriched.metadata["source"].endswith("sop_general_lab_2016-01.pdf")
    assert enriched.metadata["source_path"].endswith("sop_general_lab_2016-01.pdf")
    assert enriched.metadata["document_id"] == "sop_general_lab_2016-01"
    assert enriched.metadata["doc_type"] == "sops"
    assert enriched.metadata["source_category"] == "sop"
    assert enriched.metadata["title"] == "sop general lab 2016 01"
    assert enriched.metadata["page_start"] == 3
    assert enriched.metadata["page_end"] == 3


def test_clean_page_text_rejoins_wrapped_lines_and_split_ranges():
    # Shapes taken from the shipped PDFs.
    raw = (
        "HAEMOCYTOMETER\n \n1.\n \nClean the coverslip.\n \n"
        "5. Let the cells settle, about 5\n-\n10 min.\n"
        "Fill out an Accident report within 24 \nhours."
    )

    cleaned = clean_page_text(raw)

    assert cleaned.split("\n") == [
        "HAEMOCYTOMETER",
        "1. Clean the coverslip.",
        "5. Let the cells settle, about 5-10 min. Fill out an Accident report within 24 hours.",
    ]


def test_midword_breaks_are_joined_only_where_the_file_uses_them():
    broken = ["Wind back the c\noarse feed and t\nhe wheel. " * 10]
    wrapped = ["the oven \nshould be clear and \nthe door \nclosed. " * 10 + "Issues\nthat"]

    assert has_midword_breaks(broken)
    assert not has_midword_breaks(wrapped)
    assert "coarse" in clean_page_text(broken[0], join_midword=True)


def test_running_headers_and_toc_pages_are_detected():
    pages = [
        f"Biosafety Manual {n}\n{word} is on this page." for n, word in enumerate("abcdefghij")
    ]
    toc = "\n".join(f"Chapter {n} ........................ {n * 10}" for n in range(6))

    assert find_repeated_lines(pages) == {"biosafety manual"}
    assert is_toc_page(toc)
    assert not is_toc_page(pages[0])


def test_split_into_sections_groups_text_under_headings():
    text = "Intro line.\nINCUBATOR\nSet to 37 C.\n4.2 Large Spills\nEvacuate the area."

    assert split_into_sections(text) == [
        (None, "Intro line."),
        ("INCUBATOR", "Set to 37 C."),
        ("4.2 Large Spills", "Evacuate the area."),
    ]


def test_chunk_batches_limits_embedding_batch_size():
    chunks = list(range(7))

    assert list(chunk_batches(chunks, 3)) == [[0, 1, 2], [3, 4, 5], [6]]


def test_summarize_retrieval_results_tracks_source_metadata():
    docs = [
        Document(
            page_content="The pH range is between 6.8 and 7.4.",
            metadata={
                "source": "/data/sops/sop_general_lab_2016-01.pdf",
                "source_name": "sop_general_lab_2016-01.pdf",
                "document_id": "sop_general_lab_2016-01",
                "title": "sop general lab 2016 01",
                "section_title": "pH requirements",
                "page_start": 14,
                "page_end": 14,
            },
        )
    ]

    summary = summarize_retrieval_results(docs)

    assert summary["total_docs"] == 1
    assert summary["documents"][0]["source_name"] == "sop_general_lab_2016-01.pdf"
    assert summary["documents"][0]["document_id"] == "sop_general_lab_2016-01"
    assert summary["documents"][0]["section_title"] == "pH requirements"
    assert summary["documents"][0]["page_start"] == 14


def test_make_get_sop_rules_includes_explicit_evidence_metadata():
    class FakeRetriever:
        def invoke(self, query):
            return [
                Document(
                    page_content="The pH range is between 6.8 and 7.4.",
                    metadata={
                        "source": "/data/sops/sop_general_lab_2016-01.pdf",
                        "source_name": "sop_general_lab_2016-01.pdf",
                        "document_id": "sop_general_lab_2016-01",
                        "title": "sop general lab 2016 01",
                        "section_title": "pH requirements",
                        "page_start": 14,
                        "page_end": 14,
                    },
                )
            ]

    tool = make_get_sop_rules(FakeRetriever())
    result = tool.invoke("pH range")

    assert "sop_general_lab_2016-01" in result
    assert "pH requirements" in result
    assert "page 14" in result
    assert "sop general lab 2016 01" in result
