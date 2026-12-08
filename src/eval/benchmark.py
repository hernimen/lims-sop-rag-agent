"""End-to-end RAG benchmark: scores real agent runs against labelled cases.

Scoring is deterministic and model-free, so it can be unit-tested. The agent
runs themselves are produced by ``eval.runner``.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# Refusals vary in wording, so match the intent rather than one exact sentence.
ABSTENTION_PATTERN = re.compile(
    r"(do not|don't) have (that|this) information"
    r"|\bcan only (help|handle|assist|answer)"
    r"|\bonly (handle|help with|assist with|answer)"
    r"|outside (of )?(my|the) scope"
)


@dataclass(frozen=True)
class BenchmarkCase:
    """A labelled question.

    ``required_facts`` are phrases the answer must contain; ``|`` separates
    accepted alternatives (e.g. ``"annual|once a year"``).
    """

    id: str
    question: str
    expected_sources: tuple[str, ...] = ()
    required_facts: tuple[str, ...] = ()
    should_abstain: bool = False


@dataclass(frozen=True)
class AgentRun:
    """What the agent actually did for one case."""

    answer: str
    cited_sources: tuple[str, ...] = ()
    contexts: tuple[str, ...] = ()
    grounded: bool | None = None
    violations: tuple[str, ...] = ()
    latency_s: float = 0.0
    error: str | None = None
    tool_queries: tuple[str, ...] = ()
    raw_answer: str | None = None  # answer before the validator replaced it, if it did


_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2013": "-", "\u2014": "-"})
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'"})


def _normalize(text: str) -> str:
    text = text.lower().translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", text)


def is_abstention(answer: str) -> bool:
    return ABSTENTION_PATTERN.search(_normalize(answer)) is not None


def _comparable(text: str) -> str:
    """Hyphens and spaces are interchangeable ("slow-exhaust" == "slow exhaust")."""
    return re.sub(r"[\s-]+", " ", _normalize(text))


def fact_found(fact: str, answer: str) -> bool:
    comparable = _comparable(answer)
    return any(_comparable(option) in comparable for option in fact.split("|"))


def score_case(case: BenchmarkCase, run: AgentRun) -> dict[str, Any]:
    abstained = is_abstention(run.answer)
    base = {
        "id": case.id,
        "question": case.question,
        "answer": run.answer,
        "should_abstain": case.should_abstain,
        "abstained": abstained,
        "cited_sources": list(run.cited_sources),
        "grounded": run.grounded,
        "violations": list(run.violations),
        "latency_s": round(run.latency_s, 2),
        "error": run.error,
        "tool_queries": list(run.tool_queries),
        "raw_answer": run.raw_answer,
    }
    if run.error:
        return {**base, "correct": False, "retrieval_hit": None, "fact_recall": None}
    if case.should_abstain:
        return {**base, "correct": abstained, "retrieval_hit": None, "fact_recall": None}

    found = [fact for fact in case.required_facts if fact_found(fact, run.answer)]
    fact_recall = len(found) / len(case.required_facts) if case.required_facts else 1.0
    correct = not abstained and fact_recall == 1.0
    context = " ".join(run.contexts)
    answer_in_context = all(fact_found(fact, context) for fact in case.required_facts)
    return {
        **base,
        "correct": correct,
        "retrieval_hit": any(src in run.cited_sources for src in case.expected_sources),
        "answer_in_context": answer_in_context,
        "failure": None if correct else classify_failure(run, abstained, answer_in_context),
        "fact_recall": fact_recall,
        "missing_facts": [f for f in case.required_facts if f not in found],
    }


def classify_failure(run: AgentRun, abstained: bool, answer_in_context: bool) -> str:
    """Name the stage that lost an answerable case."""
    if run.grounded is False and run.raw_answer is not None:
        return "validator_blocked"
    if not answer_in_context:
        return "retrieval_miss"
    if abstained:
        return "refused_despite_evidence"
    return "incomplete_answer"


def _rate(values: Sequence[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarise(scored: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ok = [s for s in scored if not s["error"]]
    answerable = [s for s in ok if not s["should_abstain"]]
    unanswerable = [s for s in ok if s["should_abstain"]]
    latencies = [s["latency_s"] for s in ok]
    return {
        "cases": len(scored),
        "errors": len(scored) - len(ok),
        "accuracy": _rate([s["correct"] for s in ok]),
        "retrieval_hit_rate": _rate([s["retrieval_hit"] for s in answerable]),
        # Every required fact appears in the retrieved text (passage-level retrieval).
        "answer_in_context_rate": _rate([s["answer_in_context"] for s in answerable]),
        "mean_fact_recall": statistics.fmean([s["fact_recall"] for s in answerable])
        if answerable
        else 0.0,
        "false_abstention_rate": _rate([s["abstained"] for s in answerable]),
        "correct_abstention_rate": _rate([s["abstained"] for s in unanswerable]),
        # Answering a question the documents cannot support is the costly failure.
        "unsupported_answers": sum(not s["abstained"] for s in unanswerable),
        "latency_s_p50": statistics.median(latencies) if latencies else 0.0,
    }


def check_thresholds(
    summary: dict[str, Any],
    *,
    min_accuracy: float = 0.8,
    min_retrieval_hit_rate: float = 0.8,
    min_correct_abstention_rate: float = 1.0,
) -> list[str]:
    """Return the list of failed quality gates (empty when all pass)."""
    gates = {
        "accuracy": min_accuracy,
        "retrieval_hit_rate": min_retrieval_hit_rate,
        "correct_abstention_rate": min_correct_abstention_rate,
    }
    return [
        f"{name}={summary[name]:.2f} is below required {minimum:.2f}"
        for name, minimum in gates.items()
        if summary[name] < minimum
    ]


def build_ragas_rows(
    cases: Sequence[BenchmarkCase], runs: Sequence[AgentRun]
) -> list[dict[str, Any]]:
    """Rows for optional Ragas scoring (faithfulness, relevancy, ...)."""
    return [
        {
            "question": case.question,
            "answer": run.answer,
            "contexts": list(run.contexts),
            "ground_truth": "; ".join(f.split("|")[0] for f in case.required_facts),
        }
        for case, run in zip(cases, runs, strict=True)
        if not case.should_abstain and not run.error
    ]


def run_ragas(cases: Sequence[BenchmarkCase], runs: Sequence[AgentRun]) -> dict[str, Any]:
    """Score real runs with Ragas when the optional ``eval`` group is installed."""
    import importlib

    try:
        dataset_cls = importlib.import_module("datasets").Dataset
        ragas_evaluate = importlib.import_module("ragas").evaluate
        ragas_metrics = importlib.import_module("ragas.metrics")
    except ImportError:
        return {"skipped": "install the 'eval' dependency group to enable Ragas"}

    names = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    metrics = [getattr(ragas_metrics, n) for n in names if hasattr(ragas_metrics, n)]
    result = ragas_evaluate(dataset_cls.from_list(build_ragas_rows(cases, runs)), metrics=metrics)
    return result.to_dict() if hasattr(result, "to_dict") else dict(result)
