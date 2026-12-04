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
- Optional query expansion (`MultiQueryRetriever`) and cross-encoder reranking,
  both off by default in `.env`.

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

## Testing

```bash
make test        # unit tests, no LLM or network needed
make lint
make typecheck
make benchmark   # runs the real agent end to end
```

### Benchmark

`make benchmark` runs the whole pipeline (retrieval, agent, LLM and validator)
on 17 questions written from the documents in `data/`:

- 14 questions with a known answer. Each one lists the file it comes from and the
  facts the answer has to contain. They cover autoclave use, the laminar flow
  cabinet, the oven, eyewash, chemical waste, spill response and BMBL
  containment levels.
- 3 questions the agent should refuse: a reagent and an instrument that aren't in
  the documents, and an off-topic question.

| Metric | Meaning |
| --- | --- |
| Accuracy | Has every required fact, or correctly refuses |
| Retrieval hit rate | The right document was among the cited sources |
| Fact recall | Share of required facts found in the answer |
| Correct refusals | Unanswerable questions that were refused |
| Unsupported answers | Unanswerable questions that got an answer anyway |

Every answer, citation and validator decision is saved to `eval_report.json`.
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

\*Scored before two fixes to the benchmark's own matching rules, so it is a few
points low. The `RETRIEVER_K=8` result was the same in two separate runs.

What the first runs showed:

- The validator was rejecting correct answers. It flagged words like "should",
  "be" and "at" as unsupported, didn't match "switched" with "switch" or "eyes"
  with "eye", and read list numbers ("1.", "2.") as made-up values. All three are
  fixed and covered by tests.
- With 4 chunks per search, the 600-page BMBL manual pushed the shorter SOPs out
  of the results. With 8, the right document was retrieved for every question.

### Known limitations

- In 4 questions the right document is found but not the paragraph with the
  answer, so the agent refuses. Section-aware chunking and reranking a larger set
  of candidates are the next things to try.
- For a large spill of unknown material, the agent says to evacuate but leaves
  out activating the fire alarm. The validator checks that what is said is
  supported, not that nothing important is missing.
- The validator can still be too strict when a word from the question falls just
  outside the retrieved chunk.
- 17 questions is a regression check, not a statistically solid benchmark, and
  results can shift a little between runs because the LLM isn't fully
  deterministic.
