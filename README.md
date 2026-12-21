# Agentic LIMS SOP Assistant

An assistant that answers questions about laboratory SOPs and equipment manuals.
It uses a LangGraph agent with hybrid retrieval, cites the document, page and
section behind every answer, and says it doesn't know when the documents don't
cover the question.

I built it to work on the parts of RAG that are hard in practice: finding the
right passage, keeping answers grounded in it, and measuring whether any of that
actually works. Authentication, scaling and other deployment concerns are out of
scope.

## What it does

- Hybrid search (Chroma vectors + BM25) over SOPs and equipment manuals.
- A LangGraph agent that decides whether to search the documents or call a tool.
- Structured citations: source file, document ID, title, section, pages and the
  supporting excerpt.
- A grounding check on the final answer: numbers, units and key terms must appear
  in the retrieved evidence, otherwise the answer is replaced with a refusal.
- A sample-data tool for questions about sample status.
- An end-to-end benchmark that runs the real agent and scores its answers.
- Optional query expansion (`MultiQueryRetriever`) is off in `.env.example`;
  cross-encoder reranking is enabled there and requires the optional `reranking`
  dependency group.

## Architecture

```mermaid
flowchart TD
    PDFs[SOPs and equipment manuals] --> Ingest[Load, enrich, split]
    Ingest --> Embeddings[Embeddings]
    Ingest --> BM25[BM25 index]
    Embeddings --> Chroma[(Chroma)]

    User[User query] --> API[FastAPI]
    API --> Agent[LangGraph agent]
    Agent -->|SOP question| SOP[SOP retrieval tool]
    Agent -->|Sample question| Sample[Sample data tool]
    SOP --> Rewrite[Query rewriting - optional]
    Rewrite --> Hybrid[Hybrid retrieval]
    Hybrid --> Chroma
    Hybrid --> BM25
    Chroma --> Evidence[Evidence with provenance]
    BM25 --> Evidence
    Evidence --> Agent
    Sample --> Agent
    Agent --> Validate[Grounding validation]
    Validate --> Answer[Grounded answer or refusal]
```

| Module | Responsibility |
| --- | --- |
| `api/` | FastAPI app and chat routes |
| `agent/` | LangGraph workflow, prompts and the grounding validator |
| `rag/` | PDF loading, chunking, query rewriting, retrieval, reranking |
| `tools/` | SOP evidence and sample-data tools |
| `middleware/` | Runs the validator on every final answer |
| `llm/` | Provider factory for Groq, Ollama or Anthropic |
| `eval/` | Benchmark cases, scoring and the runner |
| `data/` | The SOPs and manuals used in the demo |

## How a question is answered

1. PDFs are split into chunks and tagged with source, page and section.
2. The agent gets the question and picks a tool.
3. For SOP questions, the retriever runs vector and keyword search and returns
   the top chunks with their metadata.
4. The agent answers from those chunks.
5. The validator checks the answer against the evidence. If it isn't supported,
   the user gets "I do not have that information in the authorized SOPs."

Citations come from the tool's structured output, never from parsing the text
of the answer.

## Example questions

These come from the documents in `data/`:

- "How full can containers of liquid be when loading the autoclave?" (75%)
- "Which autoclave cycle should be used for liquids?" (slow exhaust)
- "How soon must the spill report form be submitted after a minor spill?"
  (within 3 days)
- "Within how many days must routinely generated chemical waste be disposed of?"
  (90 days)
- "What is the shelf life of reagent XR-77 after opening?" The reagent isn't in
  the documents, so the agent refuses instead of guessing.

## Data

`data/` holds publicly available documents used only as a demo corpus: the
CDC/NIH *Biosafety in Microbiological and Biomedical Laboratories* (6th edition),
Queen's University's spill response procedure, a college laboratory operations
manual, a general laboratory SOP and an autoclave SOP. Copyright stays with their
authors. The sample-data tool returns fictional records (`SMP-1042`, `SMP-2077`).

## Running locally

You need Python 3.12+, `uv`, Ollama for embeddings and an LLM provider. The
easiest setup is Groq for the chat model (free API key from
https://console.groq.com/keys).

```bash
ollama pull nomic-embed-text
cp .env.example .env           # set LLM_PROVIDER=groq and GROQ_API_KEY
make install
make ingest
make dev
```

The API runs at `http://127.0.0.1:8000` (`/docs`, `GET /health`,
`POST /api/v1/chat/completions`). Settings such as the provider, model,
`RETRIEVER_K`, retrieval weights, query rewriting and reranking are read from
`.env`.

Reranking is on in `.env.example` and the benchmark results below depend on it.
It needs the optional `reranking` group (`uv sync --group groq --group reranking`);
the cross-encoder model is downloaded from Hugging Face on first use. Without
the group the reranker logs a warning and keeps the first `RERANKER_TOP_K`
results unranked. Changing `CHUNK_SIZE` or the loader requires `make ingest`.

## Testing

```bash
make test        # unit tests, no LLM or network needed
make lint
make typecheck
make benchmark   # runs the real agent end to end
```

### Langfuse observability

Set `LANGFUSE_TRACING=true`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and
`LANGFUSE_BASE_URL` to trace LangChain and LangGraph executions. Tracing is
disabled unless tracing is enabled and both Langfuse keys are configured.

Each agent invocation receives its own callback handler, and the validation
result is recorded as the `hallucination_check` score on that trace.

Langfuse SDK v5 creates one named `lims-agent-turn` agent root per chat turn.
The thread ID becomes the session ID, and provider/model/retrieval metadata is
attached to the trace. LangChain callbacks capture generations, retrieval,
tool calls, and nesting automatically.

The OpenTelemetry service name is `lims-agent`. To reduce sensitive-data
exposure, Langfuse inputs and outputs are redacted by default, including user
messages, model responses, and retrieved tool content. Trace structure, model
and token attributes, safe trace metadata, and the validation score remain
available for debugging. This masking applies to this application's Langfuse
export; it does not change application responses or data sent to the configured
LLM provider.

### Benchmark

`make benchmark` runs the whole pipeline (retrieval, agent, LLM and validator)
on 17 development questions written from the documents in `data/`:

- 14 questions with a known answer. Each one lists the file it comes from and the
  facts the answer has to contain. They cover autoclave use, the laminar flow
  cabinet, the oven, eyewash, chemical waste, spill response and BMBL
  containment levels.
- 3 questions the agent should refuse: a reagent and an instrument that aren't in
  the documents, and an off-topic question.

A separate held-out set of 10 questions (8 answerable, 2 to refuse) was written
after the changes below and is not used for tuning. Run it with
`uv run python -m eval.runner --set holdout` (or `--set all`). Only the
development set is gated.

| Metric | Meaning |
| --- | --- |
| Accuracy | Has every required fact, or correctly refuses |
| Retrieval hit rate | The right document was among the cited sources |
| Answer in context | Every required fact appears in the retrieved text |
| Fact recall | Share of required facts found in the answer |
| Correct refusals | Unanswerable questions that were refused |
| Unsupported answers | Unanswerable questions that got an answer anyway |

Every answer, citation and validator decision is saved to `eval_report.json`,
with the agent's search queries, the answer the validator replaced (if any) and,
for each miss, the stage that lost it: `retrieval_miss`, `validator_blocked`,
`refused_despite_evidence` or `incomplete_answer`.
The command fails if accuracy or retrieval hit rate is under 80%, or if any
unanswerable question gets an answer. With the `eval` dependency group,
`--ragas` adds Ragas scores for the same runs.

### Results

Groq `openai/gpt-oss-120b`, `nomic-embed-text` embeddings.

| Version | Accuracy | Retrieval hit | Fact recall | Correct refusals | Unsupported answers |
| --- | --- | --- | --- | --- | --- |
| Baseline* | 47% | 93% | 39% | 100% | 0 |
| Validator fixes | 59% | 93% | 50% | 100% | 0 |
| Validator fixes + `RETRIEVER_K=8` | 65% | 100% | 61% | 100% | 0 |
| + text cleaning, section chunks, no word filter, reranking | 94% | 100% | 96% | 100% | 0 |
| + prompt: search again before refusing | 94% | 100% | 96% | 100% | 0 |
| Held-out set (10 questions), final version | 100% | 100% | 100% | 100% | 0 |

\*Scored before two fixes to the benchmark's own matching rules, so it is a few
points low. The `RETRIEVER_K=8` result was the same in two separate runs.
Answer in context went from 9/14 to 13/14 with the retrieval changes (measured
without the LLM). The prompt change made no measurable difference on this set;
it is kept because it only adds a second search before a refusal.

What the first runs showed:

- The validator was rejecting correct answers. It flagged words like "should",
  "be" and "at" as unsupported, didn't match "switched" with "switch" or "eyes"
  with "eye", and read list numbers ("1.", "2.") as made-up values. All three are
  fixed and covered by tests.
- With 4 chunks per search, the 600-page BMBL manual pushed the shorter SOPs out
  of the results. With 8, the right document was retrieved for every question.

What the 65% → 94% step fixed:

- The PDF text was broken mid-word and mid-number ("Let t\nhe cells", "5\n-\n10",
  "24 \nhours"). The loader now rejoins wrapped lines and split ranges, drops
  running headers, table-of-contents pages and duplicate chunks, and splits on
  headings into 1,000-character chunks that start with the document and section
  name. BMBL went from 3,477 to about 2,000 chunks.
- The SOP tool kept only chunks containing the first word of the query that
  wasn't a stop word, which was often "long", "much" or "after". It now keeps
  the retriever's ranking and only filters on an explicit SOP code.
- Each retriever now fetches 20 candidates and a cross-encoder keeps the best 8.
- The validator blocked a correct eyewash answer because the question said
  "flushed" and the SOP says "rinse". It now blocks only when most of the
  question's terms used in the answer are missing from the evidence; a single
  paraphrased term is recorded as a warning.

### Known limitations

- `spill-unknown-material` still misses "Activate the Fire Alarm": that step is in
  a hazmat chunk that isn't in the top 8 for the agent's query.
- Latency: on the Groq free tier (8,000 tokens per minute) the larger evidence
  chunks hit the token limit, so median latency in the benchmark is about 20 s,
  most of it waiting on rate-limit retries. Retrieval and reranking take about
  0.2 s.
- 27 questions in total is still small; one question is about 6 points on the
  development set.
- For a large spill of unknown material, the agent says to evacuate but leaves
  out activating the fire alarm. The validator checks that what is said is
  supported, not that nothing important is missing.
- The validator can still be too strict when a word from the question falls just
  outside the retrieved chunk.
- 17 questions is a regression check, not a statistically solid benchmark, and
  results can shift a little between runs because the LLM isn't fully
  deterministic.
