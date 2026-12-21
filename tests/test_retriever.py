from langchain_core.documents import Document

from rag.retriever import BM25Retriever as ProjectBM25Retriever


def test_bm25_retriever_constructs_and_returns_matching_documents():
    matching = Document(
        page_content="autoclave liquid cycle requires slow exhaust.",
        metadata={"source_name": "autoclave.pdf"},
    )
    unrelated = [
        Document(page_content=f"Store sample batch {index} in cold storage.")
        for index in range(9)
    ]
    retriever = ProjectBM25Retriever.from_documents([matching, *unrelated], k=1)

    result = retriever.invoke("autoclave liquid cycle")
    assert len(result) == 1
    assert result[0].page_content == matching.page_content
    assert result[0].metadata["source_name"] == "autoclave.pdf"


def test_bm25_retriever_is_independent_of_sunset_community_package():
    assert ProjectBM25Retriever.__module__ == "rag.retriever"
