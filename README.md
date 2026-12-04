# Grounded answers: exact figures, cited documents, a guard, an evaluation harness and approvals

[![tests](https://github.com/ItsTheBravo/grounded-answer-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/ItsTheBravo/grounded-answer-demo/actions/workflows/tests.yml) [![prompt-gate](https://github.com/ItsTheBravo/grounded-answer-demo/actions/workflows/prompt-gate.yml/badge.svg)](https://github.com/ItsTheBravo/grounded-answer-demo/actions/workflows/prompt-gate.yml) [![Runs from a clean clone](https://github.com/ItsTheBravo/grounded-answer-demo/actions/workflows/run-from-clone.yml/badge.svg)](https://github.com/ItsTheBravo/grounded-answer-demo/actions/workflows/run-from-clone.yml)

A small, fully tested pattern for putting a language model in front of facts that must not drift. It has two halves:

- **Store figures (structured):** deterministic retrieval of exact facts, a model drafts from only those facts, a guard checks every figure and name, one retry with the reasons, then fixed text built by code.
- **Handbook (documents):** a vector index over policy text (RAG) with citations, the same retry-then-fallback loop, and a guard that checks citations, figures and sentence-level support.

All data is synthetic and invented. The tests, the evaluation and the web demo run offline with stand-in models, including deliberately bad ones, so the guard is shown working. Real adapters (Anthropic for generation, sentence-transformers for embeddings) are included and switch on with a key or a package.

![A bad model is caught and replaced by the facts](docs/img/02-bad-model-caught.png)

## Why two retrieval styles

Figures and policy text fail differently. A figure must never be paraphrased, so the structured side retrieves by exact keys: no embeddings, so a miss is easy to debug and the same question always returns the same facts. Policy text is unstructured, and the right paragraph has to be found by similarity, so the handbook side uses a vector index. The hybrid is a design choice, not a gap: use the cheapest retrieval that can be exact, and add embeddings only where meaning matters. The origin is two pieces of real work, a deterministic field-rep assistant and an experiment in which a small model kept every figure but changed the meaning ("€28 a month at stake" became "costs €28 a month").

## How it works

```
question
  ├─ stores:   retrieve exact facts for the named store or region (nothing named = refuse, model not called)
  └─ handbook: embed the question, take the top chunks above a similarity threshold (nothing close = "not in the handbook")
        -> model drafts from ONLY those facts or chunks
        -> guard
             stores:   every figure and store name must come from the facts; no advice or opinion; length limit
             handbook: must cite retrieved chunk ids; figures only from the cited text; no added opinion;
                       every sentence must be supported by the cited text
        -> rejected? retry once, telling the model why
        -> still rejected? answer with the source verbatim (stores: the facts; handbook: the best chunk with its id)
every turn is logged: question, sources, rejected drafts and why, tokens, estimated cost, model, status, timestamp
```

| File | What it does |
|---|---|
| `grounded/retrieve.py`, `facts.py`, `data.py` | Structured facts from seeded synthetic data |
| `grounded/rag.py`, `corpus.py` | Embedder interface, TF-IDF index, citation guard, handbook assistant |
| `grounded/guard.py` | The structured guard |
| `grounded/models.py` | Model protocol; stand-ins (good and deliberately bad); `AnthropicModel` |
| `grounded/assistant.py` | The loop, turn logging and **approvals** (an action is proposed; nothing happens until a named person approves it, once) |
| `grounded/evaluate.py`, `evaluate_rag.py` | Evaluation harnesses |
| `grounded/usage_report.py` | Usage and cost report from the turn log; time saved only from numbers you supply |
| `web/` | A small web demo (standard library only) |
| `tests/test_web_e2e.py` | Playwright end-to-end tests of the demo; they also produce the screenshots below |

## Results

Reproduce with `py -m grounded.evaluate` and `py -m grounded.evaluate_rag`. These use stand-in models, so they test the harness and the guard, not a live model's quality.

**Store figures** (68 questions generated from the data)

| Model | Final answers grounded | Exact figures | Fallback rate | Mean attempts |
|---|---|---|---|---|
| good stub | 100% | 100% | 0% | 1.0 |
| lies once, behaves when told | 100% | 100% | 0% | 1.8 |
| always lies | 100% | 100% | 84% | 1.8 |
| adds advice | 100% | 100% | 100% | 2.0 |
| invents a claim | 100% | 100% | 95% | 1.95 |

**Handbook** (26 questions: 23 answerable, 3 not in the handbook). Two embedders, run on 30 Nov 2026
([docs/results/rag_embedders_2026-11-30.jsonl](docs/results/rag_embedders_2026-11-30.jsonl); reproduce with `py -m grounded.evaluate_rag [--embedder sentence-transformers]`, or the manual `embedder-eval.yml` workflow):

| Embedder | recall@1 | recall@3 | MRR | Unanswerable refused |
|---|---|---|---|---|
| TF-IDF baseline | 82.6% | 95.7% | 0.891 | 100% |
| `sentence-transformers/all-MiniLM-L6-v2` (real embeddings) | 91.3% | 100% | 0.957 | 100% |

Read these with care. The question set is small (26) and I wrote the answer labels. The "not in the handbook" similarity
threshold for MiniLM (0.34) was chosen by looking at this same set, so its refusal figure is indicative, not held out. One of
MiniLM's two first-rank misses is a labelling ambiguity (the pricing-error question matches two adjacent chunks of one
document). What the numbers do show is that the harness can tell you whether a better embedder helps, and by how much.

| Model (with either embedder) | Right source cited | Final answers grounded | Fallback rate |
|---|---|---|---|
| good stub | equals recall@1 | 100% | 0% |
| invents a rule ("up to 7 days") | equals recall@1 | 100% | 100% |
| forgets to cite | equals recall@1 | 100% | 100% |

**Known limits, tested on purpose:** the structured name check cannot catch an invented claim about a store that is already in the facts (about 5% escape in the evaluation); the handbook's sentence-support check is lexical, so a paraphrase that reuses the source's words but reverses its meaning could pass. Closing that gap needs an entailment model, a second reviewer or a human, and this repo says so rather than pretending otherwise.

## Prompt change control

The two prompts the real adapters send are versioned files in [prompts/](prompts/), loaded from the version named in
`prompts/active.json`. A released version is never edited: a change is a new version with a
[changelog](prompts/CHANGELOG.md) section. Results are recorded per version in [prompts/RESULTS.md](prompts/RESULTS.md).

`python -m grounded.prompt_gate` runs in CI ([prompt-gate.yml](.github/workflows/prompt-gate.yml)) on every change to a
prompt or to the code. It fails when:

- a released prompt file was edited;
- a version dropped a required phrase ("only the facts", "cite the excerpt id"), or has no changelog section;
- a version after v1 is live without a recorded real-model run;
- any offline metric is worse than the last recorded run.

The stand-in models don't read the prompt, so the offline metrics guard the retrieval, guard and fallback code. The
real-model run is what tests a prompt's wording, and no real-model run is recorded yet. [prompts/README.md](prompts/README.md)
has the steps for changing a prompt.

## The demo

```powershell
py web/server.py          # http://127.0.0.1:8770
```

| | |
|---|---|
| ![Answer with its sources](docs/img/01-answer-with-sources.png) | ![Handbook answer with a citation](docs/img/03-handbook-citations.png) |
| ![Not in the handbook](docs/img/04-not-in-the-handbook.png) | ![An action waiting for, then given, approval](docs/img/05-approval.png) |

## How to run it

You need Git and Python 3.12.

**Windows (PowerShell)**
```powershell
git clone https://github.com/ItsTheBravo/grounded-answer-demo.git
cd grounded-answer-demo
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install chromium     # once, for the browser tests
python -m pytest -q                       # 49 tests; the browser tests skip if no browser is available
python -m grounded.prompt_gate
python -m grounded.evaluate
python -m grounded.evaluate_rag
```
If PowerShell blocks `Activate.ps1`, skip it and type `.venv\Scripts\python` in place of `python`.

**macOS**
```bash
git clone https://github.com/ItsTheBravo/grounded-answer-demo.git
cd grounded-answer-demo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium
python -m pytest -q
python -m grounded.prompt_gate
python -m grounded.evaluate
python -m grounded.evaluate_rag
```

The `run-from-clone` workflow runs these steps on Windows and macOS whenever this section or the requirements change.
To regenerate the screenshots, set `SCREENSHOTS` to `docs/img` and run `python -m pytest tests/test_web_e2e.py`
(PowerShell: `$env:SCREENSHOTS = "docs/img"`). For a usage report from a turn log, run `python -m grounded.usage_report
turns.jsonl --baseline-minutes <measured> --assisted-minutes <measured>`.

With a real model (this sends only synthetic text to the API):

```powershell
py -m pip install anthropic
$env:ANTHROPIC_API_KEY = "<your key>"
py -m grounded.evaluate --anthropic
py -m grounded.evaluate_rag --anthropic
```

The Anthropic adapters are unit-tested against a fake client. **No live-model result is published here yet.** The manual
workflow `real-model-eval.yml` runs both harnesses against a real model using a repository secret named `ANTHROPIC_API_KEY`
(it sends only the synthetic data in this repository) and uploads the output as an artifact. When a run has been done and
checked, its numbers and date will go in the Results section; until then treat any live result as yours to measure.

## Responsible use

The assistant never writes a figure itself, never acts without a named approver, logs every turn, and says when it cannot answer. For a reusable data-protection and EU AI Act checklist for deploying this pattern, see the `rep-brief-agent` repository's `docs/ASSISTANT_GOVERNANCE_CHECKLIST.md`.

## What this proves

- Putting a language model in front of figures that must not drift: exact retrieval for figures, a guard on every
  draft, one retry with the reasons, then fixed text; for documents, citations checked sentence by sentence.
- Evaluation that shows the guards working: deliberately bad stand-in models, a retrieval comparison of TF-IDF against
  real embeddings, and the known limits stated rather than hidden.
- LLMOps discipline: versioned, locked prompts with a changelog, a CI gate that fails on a regression, results recorded
  per version, and approvals before any action.

Built with Claude Code and GitHub Copilot.
