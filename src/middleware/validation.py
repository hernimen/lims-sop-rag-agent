import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any

from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langfuse.types import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanPatch,
)

from agent.validators import ResponseValidator
from core.config import Settings

logger = logging.getLogger(__name__)

LANGFUSE_SERVICE_NAME = "lims-agent"
_CONTENT_ATTRIBUTE_PREFIXES = (
    "gen_ai.prompt.",
    "gen_ai.completion.",
    "gen_ai.input.",
    "gen_ai.output.",
    "llm.input_messages",
    "llm.output_messages",
    "llm.prompts",
    "llm.completions",
)
_CONTENT_ATTRIBUTE_NAMES = {
    "input.value",
    "output.value",
    "langfuse.observation.input",
    "langfuse.observation.output",
}


def redact_langfuse_data(*, data: Any, **kwargs: Any) -> Any:
    if isinstance(data, dict):
        return {key: redact_langfuse_data(data=value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [redact_langfuse_data(data=value) for value in data]
    return "[REDACTED]"


def redact_otel_span_data(
    *, params: MaskOtelSpansParams
) -> MaskOtelSpansResult | None:
    span_patches = {}
    for identifier, span in params.spans.items():
        sensitive_attributes = tuple(
            key
            for key in span.attributes
            if key.lower() in _CONTENT_ATTRIBUTE_NAMES
            or key.lower().endswith(".content")
            or key.lower().startswith(_CONTENT_ATTRIBUTE_PREFIXES)
        )
        if sensitive_attributes:
            span_patches[identifier] = OtelSpanPatch(
                delete_attributes=sensitive_attributes,
                set_attributes={"langfuse.content_redacted": True},
            )
    return MaskOtelSpansResult(span_patches=span_patches) if span_patches else None


class ValidationMiddleware:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.validator = ResponseValidator()
        tracing_enabled = (
            settings.langfuse_tracing
            and bool(settings.langfuse_public_key)
            and bool(settings.langfuse_secret_key)
        )
        if tracing_enabled:
            os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
            os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
            os.environ["LANGFUSE_BASE_URL"] = settings.langfuse_base_url
            os.environ["OTEL_SERVICE_NAME"] = LANGFUSE_SERVICE_NAME
            Langfuse(
                mask=redact_langfuse_data,
                mask_otel_spans=redact_otel_span_data,
            )
            self._langfuse_client: Langfuse | None = get_client()
            self._langfuse_enabled = True
        else:
            self._langfuse_client = None
            self._langfuse_enabled = False

    def wrap_agent(
        self, agent_graph: Any
    ) -> Callable[[dict[str, Any], dict[str, Any] | None], Awaitable[dict[str, Any]]]:
        async def validated_invoke(
            input_data: dict[str, Any], config: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            invoke_config = dict(config or {})
            langfuse_handler: CallbackHandler | None = None
            query = self._extract_query(input_data)
            thread_id = self._extract_thread_id(config)

            if self._langfuse_client is not None and self._langfuse_enabled:
                langfuse_handler = CallbackHandler()
                callbacks = invoke_config.get("callbacks")
                if callbacks is None:
                    invoke_config["callbacks"] = [langfuse_handler]
                elif isinstance(callbacks, list):
                    invoke_config["callbacks"] = [*callbacks, langfuse_handler]
                else:
                    invoke_config["callbacks"] = [callbacks, langfuse_handler]

                llm_model = (
                    self.settings.groq_model
                    if self.settings.llm_provider == "groq"
                    else self.settings.llm_model
                )
                with self._langfuse_client.start_as_current_observation(
                    as_type="agent",
                    name="lims-agent-turn",
                    input={"message": "[REDACTED]"},
                ) as root, propagate_attributes(
                    session_id=thread_id,
                    trace_name="lims-agent-turn",
                    metadata={
                        "feature": "chat-completions",
                        "llm_provider": self.settings.llm_provider,
                        "llm_model": llm_model,
                        "reranking_enabled": self.settings.reranking_enabled,
                    },
                ):
                    result = await agent_graph.ainvoke(input_data, config=invoke_config)
                    result = await self._validate_and_record(
                        agent_graph,
                        input_data,
                        config,
                        result,
                        query,
                    )

                    root.update(
                        output={"message": "[REDACTED]"},
                        metadata={
                            "validation_is_valid": result["_validation"]["is_valid"],
                            "retriever_k": self.settings.retriever_k,
                        },
                    )
                    trace_id = getattr(root, "trace_id", None)
                    if trace_id is not None:
                        self._record_validation_score(
                            trace_id,
                            result["_validation"],
                        )
                    return result

            result = await agent_graph.ainvoke(input_data, config=invoke_config)
            return await self._validate_and_record(
                agent_graph,
                input_data,
                config,
                result,
                query,
            )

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

    def _record_validation_score(
        self,
        trace_id: str,
        validation: dict[str, Any],
    ) -> None:
        if self._langfuse_client is None:
            return
        try:
            self._langfuse_client.create_score(
                trace_id=trace_id,
                name="hallucination_check",
                value=1.0 if validation["is_valid"] else 0.0,
                data_type="NUMERIC",
            )
        except Exception:
            logger.warning("langfuse.score_failed", exc_info=True)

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
