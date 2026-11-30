# Grounded LLM assistant: guard, evaluation and approvals

A small, fully testable pattern for putting a language model in front of figures that must be exact: retrieve the facts,
let the model draft an answer from only those facts, check the draft, retry once with the reasons, and otherwise fall back
to fixed text built by code. All data is synthetic and invented. The tests and the evaluation run offline with stand-in
models; a real Anthropic adapter is included and switches on with an API key.

It comes from two real lessons in my own work: a deterministic field-rep assistant where no AI writes the numbers, and an
experiment where a small model kept every figure but changed the meaning ("€28 a month at stake" became "costs €28 a
month"). So the model here never gets the last word on a fact.

## How it works

```
question -> retrieve (facts for the named store or region; nothing named = refuse, model not called)
         -> model drafts from ONLY those facts
         -> guard: every figure and store name must come from the facts; no advice or opinion; length limit
         -> rejected? retry once, telling the model why
         -> still rejected? answer with the facts verbatim (status "fallback")
every turn logged: question, facts used, drafts rejected and why, tokens, estimated cost, model, status
```

- `grounded/retrieve.py`: deterministic retrieval, so a miss is easy to debug (no embeddings needed at this size).
- `grounded/guard.py`: the check. It is the point of the project.
- `grounded/models.py`: a `Model` protocol with stand-ins (`StubModel`; `LyingStub`, `StubbornLiar`, `AdviceStub`,
  `InventingStub` as deliberately bad models) and `AnthropicModel` for a real one.
- `grounded/assistant.py`: the loop, the logging and **approvals**: an action (a follow-up email draft) is only *proposed*;
  nothing is saved until a named person approves it, and it cannot be approved twice.
- `grounded/evaluate.py`: scores a model on 68 cases generated from the data (so expected figures are never typed by hand):
  grounded rate, exact-figure rate, refusal accuracy, fallback rate, attempts, tokens, estimated cost.

## Results on the offline evaluation

```powershell
py -m grounded.evaluate
```

| Model | Final answers grounded | Exact figures | Fallback rate | Mean attempts |
|---|---|---|---|---|
| stub (a good model) | 100% | 100% | 0% | 1.0 |
| lying-stub (changes a figure, then behaves when told) | 100% | 100% | 0% | 1.8 |
| stubborn-liar (always changes a figure) | 100% | 100% | 84% | 1.8 |
| advice-stub (adds "you should...") | 100% | 100% | 100% | 2.0 |
| inventing-stub (adds a claim about a store) | 100% | 100% | 95% | 1.95 |

A bad model costs extra attempts and falls back to fixed text, but a wrong figure never reaches the user.

**Known limit, tested on purpose:** the name check cannot catch an invented claim about a store that is already in the
facts (the inventing stub escapes in about 5% of cases, when the question is about the store it praises). Catching that
needs a second check such as a claim-level entailment model, a reviewer model, or a human; this repo does not pretend the
simple guard solves it.

## Run it

```powershell
py -m pip install -r requirements.txt
py -m pytest -q                 # 14 tests, offline
py -m grounded.evaluate         # the table above
```

With a real model (this sends only the synthetic facts and the question to the API):

```powershell
py -m pip install anthropic
$env:ANTHROPIC_API_KEY = "<your key>"
$env:GROUNDED_MODEL = "claude-haiku-5-5"      # optional; this is the default
py -m grounded.evaluate --anthropic
```

The Anthropic adapter is unit-tested with a fake client; I have not run it against the live API in this repository, so
treat any live result as yours to measure.

## What it shows

Retrieval-grounded answering, an explicit output guard with retry-then-fallback, a model-agnostic adapter, an evaluation
harness with deliberately failing models, turn-level logging with a cost estimate, and human approval for actions.
