import logging

from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import OllamaEmbeddings

from core.config import Settings, get_settings
from rag.loader import load_and_split_docs
from rag.query_rewriter import build_query_retriever
from rag.reranker import CrossEncoderDocumentCompressor, build_reranker

logger = logging.getLogger(__name__)


def summarize_retrieval_results(docs: list[Document]) -> dict:
    """Return a compact record of retrieved docs for observability and debugging."""
    summarized = []
    for doc in docs:
        metadata = doc.metadata or {}
        summarized.append(
            {
                "source": metadata.get("source", "unknown"),
                "source_name": metadata.get("source_name") or metadata.get("source", "unknown"),
                "document_id": metadata.get("document_id") or "unknown-document",
                "title": metadata.get("title") or "untitled",
                "section_title": metadata.get("section_title") or "section",
                "page_start": metadata.get("page_start"),
                "page_end": metadata.get("page_end"),
                "content_preview": doc.page_content[:200],
            }
        )

    return {
        "total_docs": len(docs),
        "documents": summarized,
    }


def build_embeddings(settings: Settings | None = None) -> OllamaEmbeddings:
    settings = settings or get_settings()
    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)


def build_vector_store(settings: Settings | None = None) -> Chroma:
    settings = settings or get_settings()
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=build_embeddings(settings),
        persist_directory=settings.chroma_persist_dir,
    )


def build_retriever(settings: Settings | None = None) -> BaseRetriever:
    settings = settings or get_settings()
    # The reranker picks the final reranker_top_k from a wider candidate pool.
    k = settings.retriever_candidate_k if settings.reranking_enabled else settings.retriever_k

    vector_retriever = build_vector_store(settings).as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": k,
            "score_threshold": settings.retriever_score_threshold,
        },
    )

    bm25 = BM25Retriever.from_documents(load_and_split_docs(settings), k=k)

    logger.info(
        "retriever.built k=%d bm25_w=%.2f vector_w=%.2f",
        k,
        settings.bm25_weight,
        settings.vector_weight,
    )

    ensemble = EnsembleRetriever(
        retrievers=[bm25, vector_retriever],
        weights=[settings.bm25_weight, settings.vector_weight],
    )

    retriever: BaseRetriever = ensemble
    if settings.query_rewriting_enabled:
        retriever = build_query_retriever(ensemble, settings)
        logger.info(
            "retriever.query_rewriting_enabled strategy=%s variants=%d",
            settings.query_rewriting_strategy,
            settings.query_rewriting_num_variants,
        )

    if settings.reranking_enabled:
        compressor = CrossEncoderDocumentCompressor(reranker=build_reranker(settings))
        retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=retriever,
        )
        logger.info(
            "retriever.reranking_enabled model=%s top_k=%d",
            settings.reranker_model,
            settings.reranker_top_k,
        )

    return retriever
