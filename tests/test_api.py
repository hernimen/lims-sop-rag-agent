import logging
import os
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, ToolMessage

import api.deps as api_deps
from api.deps import get_agent_invoke
from api.main import configure_langfuse
from api.routes.chat import extract_citations
from api.schemas import Citation
from core.config import Settings
from middleware.tracing import flush_langfuse


def test_unused_agent_graph_dependency_is_removed():
    assert not hasattr(api_deps, "get_agent_graph")


def test_configure_langfuse_sets_environment(monkeypatch):
    for variable in (
        "LANGFUSE_TRACING",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "OTEL_SERVICE_NAME",
    ):
        monkeypatch.setenv(variable, "original")

    settings = Settings(
        langfuse_tracing=True,
        langfuse_public_key="public-test",
        langfuse_secret_key="secret-test",
        langfuse_base_url="https://example.test",
    )

    configure_langfuse(settings)

    assert os.environ["LANGFUSE_PUBLIC_KEY"] == "public-test"
    assert os.environ["LANGFUSE_SECRET_KEY"] == "secret-test"
    assert os.environ["LANGFUSE_BASE_URL"] == "https://example.test"
    assert os.environ["OTEL_SERVICE_NAME"] == "lims-agent"


def test_flush_langfuse_logs_client_errors(monkeypatch, caplog):
    client = MagicMock()
    client.flush.side_effect = RuntimeError("network down")
    monkeypatch.setattr("middleware.tracing.get_client", lambda: client)

    with caplog.at_level(logging.WARNING, logger="middleware.tracing"):
        flush_langfuse(Settings(langfuse_tracing=True))

    client.flush.assert_called_once_with()
    assert "langfuse.flush_failed" in caplog.text


def test_chat_completions_smoke(client):
    response = client.post(
        "/api/v1/chat/completions",
        json={"message": "hello", "thread_id": "t1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "response": "stub response",
        "thread_id": "t1",
        "citations": [],
        "grounded": None,
    }


def test_chat_completions_hides_citations_for_invalid_response(client):
    async def invalid_invoke(inputs: dict, config: dict | None = None) -> dict:
        return {
            "messages": [
                ToolMessage(
                    content="A caustic substance has 2 < pH < 12.",
                    tool_call_id="call-1",
                    artifact=[{"source_name": "irrelevant.pdf"}],
                ),
                AIMessage(content="I do not have that information in the authorized SOPs."),
            ],
            "_validation": {"is_valid": False},
        }

    client.app.dependency_overrides[get_agent_invoke] = lambda: invalid_invoke

    response = client.post(
        "/api/v1/chat/completions",
        json={"message": "pH for injectables", "thread_id": "t1"},
    )

    assert response.json()["grounded"] is False
    assert response.json()["citations"] == []


def testextract_citations_preserves_structured_source_metadata():
    messages = [
        ToolMessage(
            content="The pH range is between 6.8 and 7.4.",
            tool_call_id="call-1",
            artifact=[
                {
                    "source_name": "sop_general_lab.pdf",
                    "document_id": "sop-01",
                    "title": "general lab sop",
                    "section": "pH requirements",
                    "pages": [14],
                    "excerpt": "The pH range is between 6.8 and 7.4.",
                }
            ],
        )
    ]

    assert extract_citations(messages) == [
        Citation(
            source_name="sop_general_lab.pdf",
            document_id="sop-01",
            title="general lab sop",
            section="pH requirements",
            pages=[14],
            excerpt="The pH range is between 6.8 and 7.4.",
        )
    ]


def testextract_citations_does_not_fallback_when_artifact_is_empty():
    messages = [
        ToolMessage(
            content=(
                "[source: legacy.pdf | document_id: legacy-01 | title: Legacy | "
                "section: Old | page 2]\nLegacy evidence."
            ),
            tool_call_id="call-1",
            artifact=[],
        )
    ]

    assert extract_citations(messages) == []


def test_health_route_reports_liveness(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_ready_route_reports_dependency_status(client, monkeypatch):
    monkeypatch.setattr("api.routes.health._check_chroma_ready", lambda: True)
    monkeypatch.setattr("api.routes.health._check_ollama_ready", lambda: True)

    response = client.get("/health/ready")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["checks"]["chroma"] == "ok"
    assert payload["checks"]["ollama"] == "ok"


def test_health_ready_route_returns_503_when_dependency_fails(client, monkeypatch):
    monkeypatch.setattr("api.routes.health._check_chroma_ready", lambda: True)

    def fail_ollama() -> bool:
        raise RuntimeError("ollama unavailable")

    monkeypatch.setattr("api.routes.health._check_ollama_ready", fail_ollama)

    response = client.get("/health/ready")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "error"
    assert "ollama" in payload["checks"]
