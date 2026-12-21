import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langfuse.types import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanPatch,
)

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


def configure_langfuse(settings: Settings) -> None:
    tracing_enabled = (
        settings.langfuse_tracing
        and bool(settings.langfuse_public_key)
        and bool(settings.langfuse_secret_key)
    )
    if settings.langfuse_tracing and not tracing_enabled:
        logger.warning("langfuse.tracing_disabled reason=missing_credentials")
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_BASE_URL"] = settings.langfuse_base_url
    os.environ["OTEL_SERVICE_NAME"] = LANGFUSE_SERVICE_NAME


def flush_langfuse(settings: Settings) -> None:
    if not settings.langfuse_tracing:
        return
    try:
        get_client().flush()
    except Exception:
        logger.warning("langfuse.flush_failed", exc_info=True)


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


class LangfuseTracer:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client: Langfuse | None = None
        if (
            settings.langfuse_tracing
            and settings.langfuse_public_key
            and settings.langfuse_secret_key
        ):
            Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                base_url=settings.langfuse_base_url,
                mask=redact_langfuse_data,
                mask_otel_spans=redact_otel_span_data,
            )
            self.client = get_client()

    @contextmanager
    def trace_agent_turn(
        self,
        invoke_config: dict[str, Any],
        thread_id: str,
    ) -> Iterator[Any | None]:
        if self.client is None:
            yield None
            return

        handler = CallbackHandler()
        callbacks = invoke_config.get("callbacks")
        if callbacks is None:
            invoke_config["callbacks"] = [handler]
        elif isinstance(callbacks, list):
            invoke_config["callbacks"] = [*callbacks, handler]
        else:
            invoke_config["callbacks"] = [callbacks, handler]

        llm_model = (
            self.settings.groq_model
            if self.settings.llm_provider == "groq"
            else self.settings.llm_model
        )
        with self.client.start_as_current_observation(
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
            yield root

    def record_validation(self, trace: Any | None, validation: dict[str, Any]) -> None:
        if trace is None or self.client is None:
            return

        trace.update(
            output={"message": "[REDACTED]"},
            metadata={
                "validation_is_valid": validation["is_valid"],
                "retriever_k": self.settings.retriever_k,
            },
        )
        trace_id = getattr(trace, "trace_id", None)
        if trace_id is None:
            return
        try:
            self.client.create_score(
                trace_id=trace_id,
                name="hallucination_check",
                value=1.0 if validation["is_valid"] else 0.0,
                data_type="NUMERIC",
            )
        except Exception:
            logger.warning("langfuse.score_failed", exc_info=True)
