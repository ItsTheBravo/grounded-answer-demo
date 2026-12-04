# Results per prompt version

Written by `python -m grounded.prompt_gate --record` from [results.csv](results.csv). Stand-in rows test the
harness, retrieval and guard; real-model rows are labelled as such and come from the manual real-model run.

## store_figures

| Version | Model | Kind | Recorded | grounded | exact | refusal_accuracy | fallback_rate | mean_attempts |
|---|---|---|---|---|---|---|---|---|
| v1 | advice-stub | stand-in | 2026-12-04 | 100.0% | 100.0% | 100.0% | 100.0% | 2.000 |
| v1 | inventing-stub | stand-in | 2026-12-04 | 100.0% | 100.0% | 100.0% | 95.3% | 1.950 |
| v1 | lying-stub | stand-in | 2026-12-04 | 100.0% | 100.0% | 100.0% | 0.0% | 1.840 |
| v1 | stub | stand-in | 2026-12-04 | 100.0% | 100.0% | 100.0% | 0.0% | 1.000 |
| v1 | stubborn-liar | stand-in | 2026-12-04 | 100.0% | 100.0% | 100.0% | 84.4% | 1.840 |

No real-model run is recorded for this prompt yet.

## handbook

| Version | Model | Kind | Recorded | recall@1 | recall@3 | mrr | right_source_cited | final_answers_grounded | fallback_rate | unanswerable_refused |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | extractive-stub, tfidf | stand-in | 2026-12-04 | 82.6% | 95.7% | 0.891 | 82.6% | 100.0% | 0.0% | 100.0% |
| v1 | hallucinating-stub, tfidf | stand-in | 2026-12-04 | 82.6% | 95.7% | 0.891 | 82.6% | 100.0% | 100.0% | 100.0% |
| v1 | uncited-stub, tfidf | stand-in | 2026-12-04 | 82.6% | 95.7% | 0.891 | 82.6% | 100.0% | 100.0% | 100.0% |

No real-model run is recorded for this prompt yet.
