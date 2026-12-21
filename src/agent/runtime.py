from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from agent.graph import build_agent_graph
from core.config import Settings
from middleware.validation import ValidationMiddleware
from rag.retriever import build_retriever
from tools.samples import get_sample_data
from tools.sops import make_get_sop_rules

AgentInvoke = Callable[[dict[str, Any], dict[str, Any] | None], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class LimsRuntime:
    graph: CompiledStateGraph
    invoke: AgentInvoke


def build_lims_runtime(
    settings: Settings,
    checkpointer: BaseCheckpointSaver,
) -> LimsRuntime:
    retriever = build_retriever(settings)
    tools = [get_sample_data, make_get_sop_rules(retriever)]
    graph = build_agent_graph(tools, checkpointer, settings)
    invoke = ValidationMiddleware(settings).wrap_agent(graph)
    return LimsRuntime(graph=graph, invoke=invoke)
