import logging
from collections.abc import Awaitable, Callable
from typing import Any

from agent.validators import ResponseValidator
from core.config import Settings
from middleware.tracing import LangfuseTracer

logger = logging.getLogger(__name__)


class ValidationMiddleware:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.validator = ResponseValidator()
        self.tracing = LangfuseTracer(settings)

    def wrap_agent(
        self, agent_graph: Any
    ) -> Callable[[dict[str, Any], dict[str, Any] | None], Awaitable[dict[str, Any]]]:
        async def validated_invoke(
            input_data: dict[str, Any], config: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            invoke_config = dict(config or {})
            query = self._extract_query(input_data)
            thread_id = self._extract_thread_id(config)

            with self.tracing.trace_agent_turn(invoke_config, thread_id) as trace:
                result = await agent_graph.ainvoke(input_data, config=invoke_config)
                result = await self._validate_and_record(
                    agent_graph,
                    input_data,
                    config,
                    result,
                    query,
                )
                self.tracing.record_validation(trace, result["_validation"])
                return result

        return validated_invoke

    async def _validate_and_record(
        self,
        agent_graph: Any,
        input_data: dict[str, Any],
        config: dict[str, Any] | None,
        result: dict[str, Any],
        query: str,
    ) -> dict[str, Any]:
        last_message = result["messages"][-1]
        tool_outputs = self._extract_tool_outputs(result["messages"])
        validation = self.validator.validate_response(
            response=str(last_message.content),
            query=query,
            tool_outputs=tool_outputs if tool_outputs else None,
            strict_mode=self.settings.block_uncertain_responses,
        )

        if not validation["is_valid"]:
            logger.error("validation.failed violations=%s", validation["violations"])
            fallback = "I do not have that information in the authorized SOPs."
            validation["raw_answer"] = str(last_message.content)
            last_message.content = fallback
            if hasattr(last_message, "additional_kwargs"):
                last_message.additional_kwargs["validation_failed"] = validation

            if config is not None and hasattr(agent_graph, "aupdate_state"):
                await agent_graph.aupdate_state(
                    config,
                    {"messages": [last_message]},
                    as_node="agent",
                )

        result["_validation"] = validation
        return result

    def _extract_tool_outputs(self, messages: list[Any]) -> list[str]:
        tool_outputs: list[str] = []
        final_ai_seen = False
        for msg in reversed(messages):
            if hasattr(msg, "type") and msg.type == "tool":
                tool_outputs.append(str(msg.content))
            elif hasattr(msg, "type") and msg.type == "ai":
                if final_ai_seen:
                    break
                final_ai_seen = True
        return tool_outputs

    def _extract_query(self, input_data: dict[str, Any]) -> str:
        messages = input_data.get("messages", [])
        if not messages:
            return ""

        latest_message = messages[-1]
        if isinstance(latest_message, tuple):
            return str(latest_message[1])
        return str(getattr(latest_message, "content", ""))

    def _extract_thread_id(self, config: dict[str, Any] | None) -> str:
        if not config:
            return "anonymous"
        configurable = config.get("configurable", {})
        return str(configurable.get("thread_id") or "anonymous")
