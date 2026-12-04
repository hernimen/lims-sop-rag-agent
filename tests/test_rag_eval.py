from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from rag.ingest import chunk_batches
from rag.loader import enrich_document_metadata, split_document_into_sections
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


def test_split_document_into_sections_keeps_section_metadata():
    doc = Document(
        page_content=(
            "Purpose\n\nThis SOP describes the procedure.\n\n"
            "Safety\n\nWear gloves and goggles before handling samples."
        ),
        metadata={"title": "sample sop", "source_name": "sample.pdf"},
    )

    sections = split_document_into_sections(doc)

    assert len(sections) >= 2
    assert all("section_title" in section.metadata for section in sections)
    assert sections[0].metadata["title"] == "sample sop"
    assert sections[0].metadata["source_name"] == "sample.pdf"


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
