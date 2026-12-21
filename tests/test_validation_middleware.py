from contextlib import contextmanager
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langfuse import Langfuse
from langfuse.types import (
    MaskOtelSpansParams,
    OtelSpanData,
    OtelSpanIdentifier,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from core.config import Settings
from middleware.tracing import (
    redact_langfuse_data,
    redact_otel_span_data,
)
from middleware.validation import (
    ValidationMiddleware,
)


def _settings(**overrides) -> Settings:
    defaults = dict(
        langfuse_public_key="fake-public",
        langfuse_secret_key="fake-secret",
        block_uncertain_responses=True,
        langfuse_tracing=False,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_validation_middleware_delegates_tracing_to_adapter(monkeypatch):
    settings = _settings(langfuse_tracing=True)
    tracing_adapter = MagicMock()
    tracing_factory = MagicMock(return_value=tracing_adapter)
    monkeypatch.setattr(
        "middleware.validation.LangfuseTracer",
        tracing_factory,
        raising=False,
    )

    middleware = ValidationMiddleware(settings)

    tracing_factory.assert_called_once_with(settings)
    assert middleware.tracing is tracing_adapter


class _StubGraph:
    """Small LangChain Runnable used to exercise validation and callback injection."""

    def __init__(self, response_text: str):
        self._runnable = RunnableLambda(self._respond)
        self._response_text = response_text
        self.last_config: dict | None = None

    async def _respond(self, _input_data: dict) -> dict:
        return {"messages": [AIMessage(content=self._response_text)]}

    async def ainvoke(self, input_data: dict, config: dict | None = None) -> dict:
        self.last_config = config
        return await self._runnable.ainvoke(input_data, config=config)


class _ToolEvidenceGraph:
    async def ainvoke(self, input_data: dict, config: dict | None = None) -> dict:
        return {
            "messages": [
                ToolMessage(
                    content="A caustic substance has 2 < pH < 12.",
                    tool_call_id="call-1",
                ),
                AIMessage(content="The pH range for injectables is 2 < pH < 12."),
            ]
        }


@pytest.mark.asyncio
async def test_langfuse_trace_uses_agent_root_and_redacts_content(monkeypatch):
    fake_client = MagicMock()
    fake_handler = MagicMock()
    fake_handler.last_trace_id = "trace-123"
    root_updates = []
    client_options = {}

    class FakeRoot:
        trace_id = "trace-123"

        def update(self, **kwargs):
            root_updates.append(kwargs)

    @contextmanager
    def fake_observation(**kwargs):
        assert kwargs["as_type"] == "agent"
        assert kwargs["name"] == "lims-agent-turn"
        assert kwargs["input"] == {"message": "[REDACTED]"}
        yield FakeRoot()

    @contextmanager
    def fake_propagate(**kwargs):
        assert kwargs["session_id"] == "thread-42"
        assert kwargs["trace_name"] == "lims-agent-turn"
        assert kwargs["metadata"]["feature"] == "chat-completions"
        yield

    monkeypatch.setattr(
        "middleware.tracing.Langfuse",
        lambda **kw: client_options.update(kw) or fake_client,
    )
    monkeypatch.setattr("middleware.tracing.get_client", lambda **kw: fake_client)
    monkeypatch.setattr("middleware.tracing.CallbackHandler", lambda **kw: fake_handler)
    fake_client.start_as_current_observation = fake_observation
    monkeypatch.setattr("middleware.tracing.propagate_attributes", fake_propagate)

    middleware = ValidationMiddleware(_settings(langfuse_tracing=True))
    graph = _StubGraph("The pH range is 7.0-7.4")
    invoke = middleware.wrap_agent(graph)

    await invoke(
        {"messages": [("user", "What is the pH range?")]},
        {"configurable": {"thread_id": "thread-42"}},
    )

    assert fake_handler in graph.last_config["callbacks"]
    assert root_updates[-1]["output"] == {"message": "[REDACTED]"}
    assert client_options["mask"] is redact_langfuse_data
    assert client_options["mask_otel_spans"] is redact_otel_span_data


def test_langfuse_data_redaction_preserves_structure_and_removes_values():
    assert redact_langfuse_data(
        data={
            "messages": [{"role": "user", "content": "confidential SOP question"}],
            "count": 3,
        }
    ) == {
        "messages": [{"role": "[REDACTED]", "content": "[REDACTED]"}],
        "count": "[REDACTED]",
    }


def test_otel_redaction_removes_prompt_and_completion_content():
    identifier = OtelSpanIdentifier(trace_id="a" * 32, span_id="b" * 16)
    params = MaskOtelSpansParams(
        spans={
            identifier: OtelSpanData(
                trace_id=identifier.trace_id,
                span_id=identifier.span_id,
                parent_span_id=None,
                name="chat",
                instrumentation_scope_name="test",
                instrumentation_scope_version=None,
                attributes={
                    "gen_ai.prompt.0.content": "confidential question",
                    "gen_ai.completion.0.content": "confidential answer",
                    "gen_ai.request.model": "test-model",
                    "gen_ai.usage.input_tokens": 12,
                },
                resource_attributes={},
            )
        }
    )

    result = redact_otel_span_data(params=params)

    assert result is not None
    patch = result.span_patches[identifier]
    assert patch is not None
    assert set(patch.delete_attributes) == {
        "gen_ai.prompt.0.content",
        "gen_ai.completion.0.content",
    }
    assert "gen_ai.request.model" not in patch.delete_attributes
    assert "gen_ai.usage.input_tokens" not in patch.delete_attributes


def test_langfuse_sdk_exports_redacted_observation_data():
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"test-{uuid4()}",
        secret_key="test-secret",
        base_url="http://127.0.0.1:1",
        span_exporter=exporter,
        flush_at=1,
        mask=redact_langfuse_data,
        mask_otel_spans=redact_otel_span_data,
    )
    try:
        with client.start_as_current_observation(
            as_type="agent",
            name="privacy-test",
            input={"message": "secret user question"},
        ) as observation:
            observation.update(output={"message": "secret model response"})
        client.flush()

        spans = exporter.get_finished_spans()
        assert spans
        attributes = repr([span.attributes for span in spans])
        assert "secret user question" not in attributes
        assert "secret model response" not in attributes
        assert "langfuse.content_redacted" in attributes
    finally:
        client.shutdown()


def test_no_langfuse_handler_when_tracing_enabled_but_keys_blank():
    middleware = ValidationMiddleware(
        _settings(langfuse_tracing=True, langfuse_public_key="", langfuse_secret_key="")
    )
    assert middleware.tracing.client is None


@pytest.mark.asyncio
async def test_validation_reads_tool_evidence_before_final_answer():
    middleware = ValidationMiddleware(_settings(langfuse_tracing=False))
    invoke = middleware.wrap_agent(_ToolEvidenceGraph())

    result = await invoke(
        {"messages": [("user", "What is the pH range for injectables?")]},
        config={},
    )

    assert result["_validation"]["is_valid"] is False
    assert result["messages"][-1].content == (
        "I do not have that information in the authorized SOPs."
    )


@pytest.mark.asyncio
async def test_validated_invoke_works_without_langfuse_tracing():
    middleware = ValidationMiddleware(_settings(langfuse_tracing=False))

    invoke = middleware.wrap_agent(_StubGraph("The pH range is 7.0-7.4"))
    result = await invoke({"messages": []}, config={})

    assert result["messages"][-1].content == "The pH range is 7.0-7.4"


@pytest.mark.asyncio
async def test_validated_invoke_records_langfuse_score_when_tracing_enabled(monkeypatch):
    fake_client = MagicMock()
    fake_handlers = []

    class FakeRoot:
        trace_id = "trace-1"

        def update(self, **kwargs):
            pass

    @contextmanager
    def fake_observation(**kwargs):
        yield FakeRoot()

    @contextmanager
    def fake_propagate(**kwargs):
        yield

    def make_handler(**kwargs):
        handler = MagicMock()
        handler.last_trace_id = f"trace-{len(fake_handlers) + 1}"
        fake_handlers.append(handler)
        return handler

    monkeypatch.setattr("middleware.tracing.get_client", lambda **kw: fake_client)
    monkeypatch.setattr("middleware.tracing.Langfuse", lambda **kw: fake_client)
    monkeypatch.setattr("middleware.tracing.CallbackHandler", make_handler)
    fake_client.start_as_current_observation = fake_observation
    monkeypatch.setattr("middleware.tracing.propagate_attributes", fake_propagate)

    middleware = ValidationMiddleware(_settings(langfuse_tracing=True))
    graph = _StubGraph("The pH range is 7.0-7.4")
    invoke = middleware.wrap_agent(graph)

    await invoke({"messages": []}, config={})

    assert fake_handlers[0] in graph.last_config["callbacks"]
    fake_client.create_score.assert_called_once_with(
        trace_id="trace-1",
        name="hallucination_check",
        value=1.0,
        data_type="NUMERIC",
    )


@pytest.mark.asyncio
async def test_validated_invoke_creates_one_langfuse_handler_per_request(monkeypatch):
    fake_client = MagicMock()
    handlers = []

    def make_handler(**kwargs):
        handler = MagicMock()
        handler.last_trace_id = f"trace-{len(handlers) + 1}"
        handlers.append(handler)
        return handler

    monkeypatch.setattr("middleware.tracing.get_client", lambda **kw: fake_client)
    monkeypatch.setattr("middleware.tracing.Langfuse", lambda **kw: fake_client)
    monkeypatch.setattr("middleware.tracing.CallbackHandler", make_handler)

    middleware = ValidationMiddleware(_settings(langfuse_tracing=True))
    invoke = middleware.wrap_agent(_StubGraph("The pH range is 7.0-7.4"))

    await invoke({"messages": []}, config={})
    await invoke({"messages": []}, config={})

    assert len(handlers) == 2


@pytest.mark.asyncio
async def test_validated_invoke_survives_langfuse_score_failure(monkeypatch):
    fake_client = MagicMock()
    fake_client.create_score.side_effect = RuntimeError("network down")
    fake_handler = MagicMock()
    fake_handler.last_trace_id = "trace-123"
    monkeypatch.setattr("middleware.tracing.get_client", lambda **kw: fake_client)
    monkeypatch.setattr("middleware.tracing.Langfuse", lambda **kw: fake_client)
    monkeypatch.setattr("middleware.tracing.CallbackHandler", lambda **kw: fake_handler)

    middleware = ValidationMiddleware(_settings(langfuse_tracing=True))
    invoke = middleware.wrap_agent(_StubGraph("The pH range is 7.0-7.4"))

    result = await invoke({"messages": []}, config={})

    assert result["messages"][-1].content == "The pH range is 7.0-7.4"


@pytest.mark.asyncio
async def test_invalid_response_is_replaced_and_flagged():
    middleware = ValidationMiddleware(_settings(langfuse_tracing=False))
    invoke = middleware.wrap_agent(_StubGraph("I think the pH is probably 7.2"))

    result = await invoke({"messages": []}, config={})

    last = result["messages"][-1]
    assert last.content == "I do not have that information in the authorized SOPs."
    assert last.additional_kwargs["validation_failed"]["is_valid"] is False


def _build_real_agent_graph(response_text: str):
    """A real compiled StateGraph with a checkpointer, so persistence is genuine."""

    def node(_state: dict) -> dict:
        return {"messages": [AIMessage(content=response_text, id="ai-1")]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", node)
    workflow.add_edge(START, "agent")
    return workflow.compile(checkpointer=MemorySaver())


@pytest.mark.asyncio
async def test_invalid_response_is_corrected_in_checkpointed_state():
    agent_graph = _build_real_agent_graph("I think the pH is probably 7.2")
    middleware = ValidationMiddleware(_settings(langfuse_tracing=False))
    invoke = middleware.wrap_agent(agent_graph)
    config = {"configurable": {"thread_id": "thread-1"}}

    result = await invoke({"messages": []}, config=config)

    fallback = "I do not have that information in the authorized SOPs."
    assert result["messages"][-1].content == fallback

    state = await agent_graph.aget_state(config)
    persisted_last_message = state.values["messages"][-1]
    assert (
        persisted_last_message.content == "I do not have that information in the authorized SOPs."
    )
