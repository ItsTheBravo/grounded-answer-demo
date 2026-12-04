# Prompts

The prompts the real model adapters send, as versioned files. `grounded/prompts.py` loads the version named in
[active.json](active.json). [CHANGELOG.md](CHANGELOG.md) records every version, and [RESULTS.md](RESULTS.md) holds the
results each was released with.

| File | What it holds |
|---|---|
| `store_figures/v<n>.txt`, `handbook/v<n>.txt` | One file per released version, never edited |
| `active.json` | The version each prompt uses now |
| `lock.json` | Each released version's fingerprint, so an edit to a released file fails the gate |
| `contracts.json` | Phrases every version must keep, such as "only the facts" and "cite the excerpt id" |
| `results.csv`, `RESULTS.md` | Recorded evaluation results per version: stand-in and real-model rows, labelled |

## Changing a prompt

1. Copy the active version to the next number (`v1.txt` to `v2.txt`), edit the copy and point `active.json` at it.
2. Add a `## <prompt> v2` section to CHANGELOG.md: what changed and why.
3. `python -m grounded.prompt_gate --lock` locks the new file.
4. Run the real-model evaluation on the branch (the manual `real-model-eval` workflow) and record its output:
   `python -m grounded.prompt_gate --record-real <output.jsonl>`. Until then the gate fails, so the change can't be
   merged without a real-model result.
5. `python -m grounded.prompt_gate --record` records the stand-in results, and the gate must pass.

The gate runs in CI (`prompt-gate.yml`) on every change to a prompt or to the code. It fails if:

- a released file changed;
- a version lost a contract phrase or has no changelog section;
- a version after v1 went live with no real-model run recorded;
- any offline metric is worse than the last recorded run.

The stand-in models don't read the prompt, so the offline metrics guard the retrieval, guard and fallback code. A
prompt's wording is tested by the real-model run in step 4.
