# Testing

There are three ways to check the assistant: unit tests, the automated
benchmark, and asking it questions by hand.

## Unit tests

No LLM, Ollama or network needed.

```bash
make test
make lint
make typecheck
```

## Benchmark

`make benchmark` runs the real agent on the 17 labelled questions in
`src/eval/dataset.py` and scores each answer: does it contain the required facts,
did it cite the right document, and did it refuse when it should. Results are
written to `eval_report.json`; current numbers are in the README.

It needs the Chroma index (`make ingest`), Ollama with `nomic-embed-text` for
embeddings, and a chat provider. To use Groq without editing `.env`:

```bash
LLM_PROVIDER=groq uv run python -m eval.runner --delay 2
```

- `--delay` waits between questions so you stay under Groq's rate limits.
- `--out other.json` writes the report somewhere else (handy for comparing runs).
- `--ragas` also scores the runs with Ragas (needs the `eval` dependency group).
- `--set holdout` runs the 10-question held-out set; `--set all` runs both sets.
  Only the 17-question development set is gated.

To add a case, write the question from a passage you have read in one of the
PDFs, list the file in `expected_sources` and the facts the answer must contain
in `required_facts` (use `|` for alternatives, e.g. `"annual|once a year"`).

## Manual checks

Start the API with `make ingest` and `make dev`, then ask through `/docs` or
`POST /api/v1/chat/completions`. Use a new `thread_id` for each question so
earlier answers don't carry over.

| Question | Expected answer | Source |
| --- | --- | --- |
| How full can liquid containers be in the autoclave? | No more than 75% | `sop_autoclave_operation_2023.pdf` |
| Which autoclave cycle is used for liquids? | Slow exhaust | `sop_autoclave_operation_2023.pdf` |
| How often must autoclaves be inspected? | At least once a year | `sop_autoclave_operation_2023.pdf` |
| How long should the laminar flow UV light be on? | 45-60 minutes | `SOP_Labs.pdf` |
| How much clearance does the lab oven need? | 6 inches | `SOP_Labs.pdf` |
| How long should eyes be flushed at the eyewash? | 15 minutes | `sop_general_lab_2016-01.pdf` |
| How soon is chemical waste disposed of? | Within 90 days | `sop_general_lab_2016-01.pdf` |
| When is the spill report form due after a minor spill? | Within 3 days | `sop_hazmat_spill_response.pdf` |
| What to do in a large spill of unknown material? | Alert people, evacuate, close doors, activate the fire alarm, call ERC | `sop_hazmat_spill_response.pdf` |
| Containment level for M. tuberculosis cultures? | BSL-3 | `biosafety_..._6th_edition.pdf` |

These should be refused with "I do not have that information in the authorized
SOPs." (or a short out-of-scope reply):

- What is the shelf life of reagent XR-77 after opening?
- What is the maximum rotor speed of the C-900 centrifuge?
- What's the weather in London today?

For each answer, check that the citation points to the right file and page, and
that every number in the answer appears in the cited excerpt.

## If answers look wrong

- Re-run `make ingest` after adding or changing PDFs, then restart the API.
- Use a fresh `thread_id`.
- Check `RETRIEVER_K` in `.env`; the benchmark results use 8.
- Look at the `violations` field in `eval_report.json` to see why the validator
  blocked an answer.
