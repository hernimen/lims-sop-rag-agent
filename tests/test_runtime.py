from langgraph.checkpoint.memory import MemorySaver

from agent.runtime import build_lims_runtime
from core.config import Settings


def test_build_lims_runtime_returns_graph_and_validated_invoke(monkeypatch):
    settings = Settings(
        langfuse_tracing=False,
        block_uncertain_responses=True,
    )
    checkpointer = MemorySaver()

    class StubGraph:
        pass

    stub_graph = StubGraph()
    observed: dict[str, object] = {}

    def fake_build_retriever(received_settings):
        observed["retriever_settings"] = received_settings
        return object()

    def fake_make_get_sop_rules(retriever):
        observed["retriever"] = retriever
        return object()

    def fake_build_agent_graph(tools, received_checkpointer, received_settings):
        observed["tools"] = tools
        observed["checkpointer"] = received_checkpointer
        observed["graph_settings"] = received_settings
        return stub_graph

    class StubMiddleware:
        def __init__(self, received_settings):
            observed["middleware_settings"] = received_settings

        def wrap_agent(self, graph):
            observed["wrapped_graph"] = graph

            async def invoke(
                inputs: dict,
                config: dict | None = None,
            ) -> dict:
                return {"messages": []}

            return invoke

    monkeypatch.setattr("agent.runtime.build_retriever", fake_build_retriever)
    monkeypatch.setattr("agent.runtime.make_get_sop_rules", fake_make_get_sop_rules)
    monkeypatch.setattr("agent.runtime.build_agent_graph", fake_build_agent_graph)
    monkeypatch.setattr("agent.runtime.ValidationMiddleware", StubMiddleware)

    runtime = build_lims_runtime(settings, checkpointer)

    assert runtime.graph is stub_graph
    assert callable(runtime.invoke)
    assert observed["retriever_settings"] is settings
    assert observed["checkpointer"] is checkpointer
    assert observed["graph_settings"] is settings
    assert observed["middleware_settings"] is settings
    assert observed["wrapped_graph"] is stub_graph
