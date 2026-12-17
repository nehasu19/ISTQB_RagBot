# ISTQB RagBot

Ask questions about an ISTQB syllabus and get answers with page citations. The bot is also a
playground for applying classic test techniques to a RAG (retrieval-augmented generation) system.

```
PDF -> pages -> 200-word chunks (50 overlap) -> TF-IDF index -> top 5 excerpts -> Claude -> answer (p.N)
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
brew install poppler          # provides pdftotext
```

Download the syllabus PDF from [istqb.org](https://www.istqb.org) (e.g. CT-AI v1.0) into `docs/`.
The PDFs are ISTQB copyright, so they are git-ignored and not part of this repo.

Claude credentials: `ant auth login`, or set `ANTHROPIC_API_KEY`. Model defaults to `claude-opus-5-5`
(override with `ISTQB_MODEL`).

```bash
.venv/bin/python rag.py       # interactive Q&A
```

## Tests

```bash
.venv/bin/pytest                      # retrieval tests: free, no API key
RUN_LLM_TESTS=1 .venv/bin/pytest      # also answer tests: calls Claude, costs money
```

| Technique | Test | File |
|---|---|---|
| Golden dataset | recall@5 >= 0.85, MRR >= 0.6 over `tests/golden.csv` | `test_retrieval.py` |
| Equivalence partitioning | off-topic questions fall below the score threshold | `test_retrieval.py` |
| Boundary value analysis | chunk counts at 0, 1, 200, 201, 350, 351 words; invalid overlap; a fact straddling a chunk boundary | `test_retrieval.py` |
| Metamorphic testing | paraphrases retrieve the same pages; case/whitespace invariance | `test_retrieval.py` |
| Faithfulness | every cited page was actually retrieved | `test_answer.py` |
| Negative testing | questions not in the syllabus get "I don't know" | `test_answer.py` |
| Security | a prompt-injection line inside a document is ignored | `test_answer.py` |

## Defects found while building it

1. **ToC pages outranked content.** pdftotext splits ToC titles from their dot leaders, so bare headings
   beat the real sections. Fix: blank ToC pages.
2. **"back-to-back testing" was unfindable.** sklearn's English stop words include "back", so the query
   became just "testing". Fix: keep testing vocabulary in the stop list. Recall@5 went 0.92 -> 1.0, MRR 0.58 -> 0.67.
3. **The score threshold can't tell off-topic from on-topic** (open, tracked as `xfail`). "Who won the
   world cup?" scores 0.093 but "What is the formula for precision?" scores 0.081. The threshold is only
   a cost saver; Claude's "I don't know" is the real guard, covered by `test_not_in_syllabus_says_dont_know`.

## Ideas for next steps

- Swap TF-IDF for embeddings and compare recall/MRR on the same golden set.
- Grow the golden set (aim for 50+ questions across every chapter).
- LLM-as-judge for answer correctness, calibrated against a few human-graded answers.
- Add the CTFL syllabus and test cross-syllabus questions.
