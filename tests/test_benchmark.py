"""Benchmark scoring and runner tests. No LLM, Chroma or network needed."""

import asyncio
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from eval.benchmark import (
    AgentRun,
    BenchmarkCase,
    build_ragas_rows,
    check_thresholds,
    fact_found,
    is_abstention,
    score_case,
    summarise,
)
from eval.dataset import build_default_benchmark_cases, build_holdout_benchmark_cases
from eval.runner import run_case

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

ANSWERABLE = BenchmarkCase(
    id="ph",
    question="What is the pH range?",
    expected_sources=("sop_a.pdf",),
    required_facts=("6.8", "7.4"),
)
UNANSWERABLE = BenchmarkCase(id="nope", question="Shelf life of XR-77?", should_abstain=True)
FALLBACK = "I do not have that information in the authorized SOPs."


def test_dataset_cases_point_at_documents_that_exist():
    cases = build_default_benchmark_cases() + build_holdout_benchmark_cases()
    shipped = {p.name for p in DATA_DIR.rglob("*.pdf")}

    assert len({c.id for c in cases}) == len(cases)
    assert any(c.should_abstain for c in cases)
    for case in cases:
        if case.should_abstain:
            assert not case.expected_sources and not case.required_facts
        else:
            assert case.required_facts
            assert set(case.expected_sources) <= shipped, case.id


def test_fact_matching_handles_alternatives_and_dashes():
    assert fact_found("45-60|45 to 60", "Leave it on for 45–60 minutes.")
    assert fact_found("annual|once a year", "Inspect it once a year.")
    assert fact_found("slow exhaust", "Use the **slow\u2011exhaust** cycle.")
    assert not fact_found("bsl-3", "Use BSL-2.")


def test_is_abstention_recognises_fallback_and_scope_refusal():
    assert is_abstention(FALLBACK)
    assert is_abstention("Sorry, I only handle LIMS-related operations.")
    assert is_abstention(
        "I\u2019m sorry, but I can only help with laboratory\u2011related information."
    )
    assert is_abstention("That is outside my scope.")
    assert not is_abstention("Only qualified staff may repair the autoclave.")
    assert not is_abstention("The range is 6.8 to 7.4.")


def test_score_correct_grounded_answer():
    run = AgentRun(answer="Between 6.8 and 7.4.", cited_sources=("sop_a.pdf",))
    scored = score_case(ANSWERABLE, run)

    assert scored["correct"] and scored["retrieval_hit"]
    assert scored["fact_recall"] == 1.0


def test_score_partial_answer_from_wrong_source():
    run = AgentRun(answer="Around 6.8.", cited_sources=("other.pdf",))
    scored = score_case(ANSWERABLE, run)

    assert not scored["correct"] and not scored["retrieval_hit"]
    assert scored["fact_recall"] == 0.5
    assert scored["missing_facts"] == ["7.4"]


def test_score_abstention_cases():
    assert score_case(UNANSWERABLE, AgentRun(answer=FALLBACK))["correct"]
    assert not score_case(UNANSWERABLE, AgentRun(answer="About 6 months."))["correct"]
    assert not score_case(ANSWERABLE, AgentRun(answer=FALLBACK))["correct"]


def test_summary_and_quality_gates():
    scored = [
        score_case(ANSWERABLE, AgentRun("6.8 to 7.4", ("sop_a.pdf",), latency_s=2)),
        score_case(ANSWERABLE, AgentRun(FALLBACK, latency_s=4)),
        score_case(UNANSWERABLE, AgentRun("About 6 months.", latency_s=1)),
        score_case(UNANSWERABLE, AgentRun("", error="RateLimitError")),
    ]
    summary = summarise(scored)

    assert summary["errors"] == 1
    assert summary["accuracy"] == pytest.approx(1 / 3)
    assert summary["retrieval_hit_rate"] == pytest.approx(0.5)
    assert summary["false_abstention_rate"] == pytest.approx(0.5)
    assert summary["unsupported_answers"] == 1
    assert summary["latency_s_p50"] == 2
    failures = check_thresholds(summary)
    assert any("accuracy" in f for f in failures)
    assert any("correct_abstention_rate" in f for f in failures)


def test_ragas_rows_use_real_retrieved_contexts():
    run = AgentRun("6.8 to 7.4", ("sop_a.pdf",), contexts=("pH 6.8-7.4",))
    rows = build_ragas_rows([ANSWERABLE, UNANSWERABLE], [run, AgentRun(FALLBACK)])

    assert rows == [
        {
            "question": "What is the pH range?",
            "answer": "6.8 to 7.4",
            "contexts": ["pH 6.8-7.4"],
            "ground_truth": "6.8; 7.4",
        }
    ]


def test_run_case_extracts_sources_from_tool_artifacts():
    citation = {
        "source_name": "sop_a.pdf",
        "document_id": "sop_a",
        "title": "sop a",
        "section": "pH",
        "pages": [3],
        "excerpt": "pH 6.8-7.4",
    }

    async def fake_invoke(inputs, config):
        return {
            "messages": [
                HumanMessage(content="What is the pH range?"),
                ToolMessage(content="evidence", tool_call_id="1", artifact=[citation]),
                AIMessage(content="Between 6.8 and 7.4."),
            ],
            "_validation": {"is_valid": True},
        }

    run = asyncio.run(run_case(fake_invoke, ANSWERABLE))

    assert run.cited_sources == ("sop_a.pdf",)
    assert run.contexts == ("pH 6.8-7.4",)
    assert run.grounded is True
    assert run.error is None


def test_run_case_records_errors_instead_of_raising():
    async def failing_invoke(inputs, config):
        raise RuntimeError("rate limited")

    run = asyncio.run(run_case(failing_invoke, ANSWERABLE))

    assert run.error == "RuntimeError: rate limited"


def test_failures_are_attributed_to_a_pipeline_stage():
    evidence = ("The pH range is 6.8-7.4.",)

    blocked = AgentRun(FALLBACK, contexts=evidence, grounded=False, raw_answer="6.8 to 7.4")
    refused = AgentRun(FALLBACK, contexts=evidence, grounded=True)
    missed = AgentRun(FALLBACK, contexts=("Unrelated text.",), grounded=True)
    partial = AgentRun("About 6.8.", contexts=evidence, grounded=True)

    assert score_case(ANSWERABLE, blocked)["failure"] == "validator_blocked"
    assert score_case(ANSWERABLE, refused)["failure"] == "refused_despite_evidence"
    assert score_case(ANSWERABLE, missed)["failure"] == "retrieval_miss"
    assert score_case(ANSWERABLE, partial)["failure"] == "incomplete_answer"

    good = score_case(ANSWERABLE, AgentRun("6.8 to 7.4", contexts=evidence))
    assert good["failure"] is None and good["answer_in_context"]
    assert summarise([good, score_case(ANSWERABLE, missed)])["answer_in_context_rate"] == 0.5


def test_run_case_records_tool_queries_and_raw_answer():
    async def fake_invoke(inputs, config):
        return {
            "messages": [
                HumanMessage(content="What is the pH range?"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_sop_rules", "args": {"query": "pH range"}, "id": "1"}
                    ],
                ),
                ToolMessage(content="evidence", tool_call_id="1"),
                AIMessage(content=FALLBACK),
            ],
            "_validation": {"is_valid": False, "raw_answer": "6.8 to 7.4"},
        }

    run = asyncio.run(run_case(fake_invoke, ANSWERABLE))

    assert run.tool_queries == ("pH range",)
    assert run.raw_answer == "6.8 to 7.4"
