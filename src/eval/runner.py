"""Run the benchmark against the real agent (retriever + LLM + validation).

Usage:
    uv run python -m eval.runner                     # uses the provider in .env
    LLM_PROVIDER=groq uv run python -m eval.runner   # or override it
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from agent.graph import build_agent_graph
from api.routes.chat import extract_citations
from core.config import Settings, get_settings
from eval.benchmark import AgentRun, BenchmarkCase, check_thresholds, score_case, summarise
from eval.dataset import build_default_benchmark_cases, build_holdout_benchmark_cases
from middleware.validation import ValidationMiddleware
from rag.retriever import build_retriever
from tools.samples import get_sample_data
from tools.sops import make_get_sop_rules

AgentInvoke = Callable[[dict[str, Any], dict[str, Any] | None], Awaitable[dict[str, Any]]]


def build_agent_invoke(settings: Settings) -> AgentInvoke:
    """Same wiring as the API, with an in-memory checkpointer."""
    tools = [get_sample_data, make_get_sop_rules(build_retriever(settings))]
    graph = build_agent_graph(tools, MemorySaver(), settings)
    return ValidationMiddleware(settings).wrap_agent(graph)


async def run_case(invoke: AgentInvoke, case: BenchmarkCase) -> AgentRun:
    config = {"configurable": {"thread_id": f"bench-{case.id}-{uuid.uuid4().hex[:6]}"}}
    started = time.perf_counter()
    try:
        result = await invoke({"messages": [("user", case.question)]}, config)
    except Exception as exc:  # noqa: BLE001 - one failing case must not stop the run
        return AgentRun(
            answer="",
            latency_s=time.perf_counter() - started,
            error=f"{type(exc).__name__}: {exc}"[:300],
        )
    # Retrieval is scored from tool evidence even when validation blocks the answer.
    citations = extract_citations(result["messages"])
    validation = result.get("_validation", {})
    tool_queries = tuple(
        str(call.get("args", {}).get("query", ""))
        for message in result["messages"]
        for call in (getattr(message, "tool_calls", None) or [])
        if call.get("name") == "get_sop_rules"
    )
    return AgentRun(
        answer=str(result["messages"][-1].content),
        cited_sources=tuple(dict.fromkeys(c.source_name for c in citations)),
        contexts=tuple(c.excerpt for c in citations),
        grounded=validation.get("is_valid"),
        violations=tuple(str(v) for v in validation.get("violations", [])),
        latency_s=time.perf_counter() - started,
        tool_queries=tool_queries,
        raw_answer=validation.get("raw_answer"),
    )


async def run_cases(
    invoke: AgentInvoke, cases: Sequence[BenchmarkCase], delay_s: float = 0.0
) -> list[AgentRun]:
    runs = []
    for case in cases:  # sequential: keeps latency honest and respects rate limits
        runs.append(await run_case(invoke, case))
        await asyncio.sleep(delay_s)
    return runs


def format_report(summary: dict[str, Any], scored: Sequence[dict[str, Any]]) -> str:
    rows = [
        f"{'PASS' if s['correct'] else 'FAIL'}  {s['id']:<34} "
        + (f"ERROR {s['error']}" if s["error"] else f"sources={s['cited_sources']}")
        + (f"  [{s['failure']}]" if s.get("failure") else "")
        for s in scored
    ]
    totals = [
        f"accuracy                {summary['accuracy']:.0%}",
        f"retrieval hit rate      {summary['retrieval_hit_rate']:.0%}",
        f"answer in context       {summary['answer_in_context_rate']:.0%}",
        f"mean fact recall        {summary['mean_fact_recall']:.0%}",
        f"correct abstentions     {summary['correct_abstention_rate']:.0%}",
        f"false abstentions       {summary['false_abstention_rate']:.0%}",
        f"unsupported answers     {summary['unsupported_answers']}",
        f"errors                  {summary['errors']}",
        f"latency p50             {summary['latency_s_p50']:.1f}s",
    ]
    return "\n".join([*rows, "", *totals])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the end-to-end RAG benchmark.")
    parser.add_argument("--out", type=Path, default=Path("eval_report.json"))
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds between cases.")
    parser.add_argument("--ragas", action="store_true", help="Also score with Ragas.")
    parser.add_argument(
        "--set",
        choices=("dev", "holdout", "all"),
        default="dev",
        help="dev is tuned against and gated; holdout is only reported.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    cases = {
        "dev": build_default_benchmark_cases(),
        "holdout": build_holdout_benchmark_cases(),
        "all": build_default_benchmark_cases() + build_holdout_benchmark_cases(),
    }[args.set]
    runs = asyncio.run(run_cases(build_agent_invoke(settings), cases, args.delay))
    scored = [score_case(case, run) for case, run in zip(cases, runs, strict=True)]
    summary = summarise(scored)

    report: dict[str, Any] = {
        "provider": settings.llm_provider,
        "model": settings.groq_model if settings.llm_provider == "groq" else settings.llm_model,
        "case_set": args.set,
        "retriever_k": settings.retriever_k,
        "reranking": settings.reranking_enabled,
        "chunk_size": settings.chunk_size,
        "summary": summary,
        "cases": scored,
    }
    if args.ragas:
        from eval.benchmark import run_ragas

        report["ragas"] = run_ragas(cases, runs)

    args.out.write_text(json.dumps(report, indent=2))
    print(format_report(summary, scored))
    print(f"\nFull report: {args.out}")

    failures = check_thresholds(summary) if args.set == "dev" else []
    if failures:
        print("\nQuality gate failed: " + "; ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
