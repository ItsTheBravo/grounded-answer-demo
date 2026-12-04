"""Change control for the prompts: released versions stay as released, each keeps its contract, and the evaluation can't
regress.

    python -m grounded.prompt_gate                          # the CI check: exit 1 on any problem
    python -m grounded.prompt_gate --lock                   # lock a new version file (never re-locks a released one)
    python -m grounded.prompt_gate --record                 # after an accepted change: record this run's results
    python -m grounded.prompt_gate --record-real run.jsonl  # record a real-model run's output, labelled as such

The checks:
1. Every prompts/<name>/v<n>.txt is in prompts/lock.json with the same fingerprint: a released version is never edited.
2. prompts/active.json names an existing version of each prompt, and prompts/CHANGELOG.md has a section for every version.
3. Every version still says what prompts/contracts.json requires (use only the facts, quote figures exactly, and so on).
4. A version after v1 can't be active until a real-model run of it is recorded.
5. The offline evaluation is no worse than the last recorded run for the active versions.

The stand-in models don't read the prompt, so check 5 guards the retrieval, guard and fallback code that every answer
depends on, not the prompt's wording. The prompt's wording is covered by checks 3 and 4.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

from . import prompts

HIGHER_IS_BETTER = {"grounded", "exact", "refusal_accuracy", "recall@1", "recall@3", "mrr", "right_source_cited",
                    "final_answers_grounded", "unanswerable_refused"}
GOOD_MODELS = {"stub", "lying-stub", "extractive-stub"}   # their final drafts pass, so their fallback rate must not rise
STORE_METRICS = ["grounded", "exact", "refusal_accuracy", "fallback_rate", "mean_attempts"]
HANDBOOK_METRICS = ["recall@1", "recall@3", "mrr", "right_source_cited", "final_answers_grounded", "fallback_rate",
                    "unanswerable_refused"]
FIELDS = ["recorded", "prompt", "version", "model", "kind", "metric", "value"]


def _versions(root: Path) -> dict[str, list[str]]:
    return {folder.name: sorted(p.stem for p in folder.glob("v*.txt"))
            for folder in sorted(root.iterdir()) if folder.is_dir()}


def check_files(root: Path = prompts.ROOT) -> list[str]:
    problems: list[str] = []
    lock = json.loads((root / "lock.json").read_text(encoding="utf-8"))
    contracts = json.loads((root / "contracts.json").read_text(encoding="utf-8"))
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    versions = _versions(root)
    for name, found in versions.items():
        for version in found:
            key, text = f"{name}/{version}.txt", prompts.load(name, version, root)
            if key not in lock:
                problems.append(f"{key} isn't locked: run with --lock once its changelog entry is written")
            elif lock[key] != prompts.fingerprint(text):
                problems.append(f"{key} was changed after release: put the change in a new version instead")
            if f"## {name} {version}" not in changelog:
                problems.append(f"CHANGELOG.md has no section '## {name} {version}'")
            missing = [phrase for phrase in contracts.get(name, []) if phrase.lower() not in text.lower()]
            if missing:
                problems.append(f"{key} no longer says: {', '.join(missing)}")
    for key in lock:
        name, version = key.split("/")[0], key.split("/")[-1].removesuffix(".txt")
        if version not in versions.get(name, []):
            problems.append(f"{key} is locked but missing: released versions are kept")
    for name, version in prompts.active(root).items():
        if version not in versions.get(name, []):
            problems.append(f"active.json names {name} {version}, which doesn't exist")
    return problems


def read_results(root: Path = prompts.ROOT) -> list[dict]:
    path = root / "results.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check_live(root: Path = prompts.ROOT, results: list[dict] | None = None) -> list[str]:
    results = read_results(root) if results is None else results
    problems = []
    for name, version in prompts.active(root).items():
        has_real = any(r["prompt"] == name and r["version"] == version and r["kind"] == "real-model" for r in results)
        if version != "v1" and not has_real:
            problems.append(f"{name} {version} is active but no real-model run of it is recorded: run the real-model "
                            f"evaluation and record it with --record-real before making it active")
    return problems


def run_offline() -> dict[str, dict[tuple[str, str], float]]:
    """The offline evaluations with every stand-in model, as {prompt: {(model, metric): value}}."""
    from .corpus import chunks
    from .data import generate
    from .evaluate import build_cases, evaluate
    from .evaluate_rag import evaluate as evaluate_rag
    from .models import AdviceStub, InventingStub, LyingStub, StubbornLiar, StubModel
    from .rag import ExtractiveStub, HallucinatingStub, Index, TfidfEmbedder, UncitedStub

    data = generate()
    cases = build_cases(data)
    store = {}
    for model in (StubModel(), LyingStub(), StubbornLiar(), AdviceStub(), InventingStub()):
        result = evaluate(model, cases, data)
        store.update({(model.name, m): float(result[m]) for m in STORE_METRICS})
    index = Index(chunks(), TfidfEmbedder())
    handbook = {}
    for model in (ExtractiveStub(), HallucinatingStub(), UncitedStub()):
        result = evaluate_rag(index, model)
        handbook.update({(f"{model.name}, tfidf", m): float(result[m]) for m in HANDBOOK_METRICS})
    return {"store_figures": store, "handbook": handbook}


def baseline(results: list[dict], name: str, version: str) -> dict[tuple[str, str], float]:
    rows = [r for r in results if r["prompt"] == name and r["version"] == version and r["kind"] == "stand-in"]
    if not rows:
        return {}
    latest = max(r["recorded"] for r in rows)
    return {(r["model"], r["metric"]): float(r["value"]) for r in rows if r["recorded"] == latest}


def regressions(before: dict[tuple[str, str], float], now: dict[tuple[str, str], float]) -> list[str]:
    problems = []
    for (model, metric), old in sorted(before.items()):
        new = now.get((model, metric))
        if new is None:
            problems.append(f"{model} {metric}: no longer measured")
        elif metric in HIGHER_IS_BETTER and new < old:
            problems.append(f"{model} {metric} fell from {old:g} to {new:g}")
        elif metric == "fallback_rate" and model.split(",")[0] in GOOD_MODELS and new > old:
            problems.append(f"{model} fallback rate rose from {old:g} to {new:g}: good drafts are being rejected")
        elif metric == "fallback_rate" and model.split(",")[0] not in GOOD_MODELS and new < old:
            problems.append(f"{model} fallback rate fell from {old:g} to {new:g}: the guard catches it less often")
    return problems


def check_evaluation(root: Path = prompts.ROOT) -> list[str]:
    results, now = read_results(root), run_offline()
    problems = []
    for name, version in prompts.active(root).items():
        before = baseline(results, name, version)
        if not before:
            problems.append(f"no recorded stand-in results for {name} {version}: record a baseline with --record")
        problems += [f"{name} {version}: {p}" for p in regressions(before, now[name])]
    return problems


def lock(root: Path = prompts.ROOT) -> list[str]:
    path = root / "lock.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    added = []
    for name, found in _versions(root).items():
        for version in found:
            key = f"{name}/{version}.txt"
            if key not in current:
                current[key] = prompts.fingerprint(prompts.load(name, version, root))
                added.append(key)
    path.write_text(json.dumps(dict(sorted(current.items())), indent=2) + "\n", encoding="utf-8")
    return added


def record(rows: list[dict], root: Path = prompts.ROOT) -> None:
    results = read_results(root) + rows
    with (root / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    write_table(results, root)


def write_table(results: list[dict], root: Path = prompts.ROOT) -> None:
    """prompts/RESULTS.md: one table per prompt, one row per recorded run of a model on a version."""
    lines = ["# Results per prompt version", "",
             "Written by `python -m grounded.prompt_gate --record` from [results.csv](results.csv). Stand-in rows test the",
             "harness, retrieval and guard; real-model rows are labelled as such and come from the manual real-model run.", ""]
    for name, metrics in (("store_figures", STORE_METRICS), ("handbook", HANDBOOK_METRICS)):
        rows = [r for r in results if r["prompt"] == name]
        lines += [f"## {name}", "", "| Version | Model | Kind | Recorded | " + " | ".join(metrics) + " |",
                  "|---|---|---|---|" + "---|" * len(metrics)]
        runs = sorted({(r["version"], r["model"], r["kind"], r["recorded"]) for r in rows})
        for version, model, kind, recorded in runs:
            values = {r["metric"]: r["value"] for r in rows
                      if (r["version"], r["model"], r["kind"], r["recorded"]) == (version, model, kind, recorded)}
            shown = [_show(m, values.get(m)) for m in metrics]
            lines.append(f"| {version} | {model} | {kind} | {recorded} | " + " | ".join(shown) + " |")
        if not any(r["kind"] == "real-model" for r in rows):
            lines.append("")
            lines.append("No real-model run is recorded for this prompt yet.")
        lines.append("")
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def _show(metric: str, value: str | None) -> str:
    if value in (None, ""):
        return "-"
    number = float(value)
    return f"{number:.3f}" if metric in ("mrr", "mean_attempts") else f"{number:.1%}"


def rows_for(results_by_prompt: dict[str, dict[tuple[str, str], float]], kind: str, root: Path) -> list[dict]:
    today, versions = dt.date.today().isoformat(), prompts.active(root)
    return [{"recorded": today, "prompt": name, "version": versions[name], "model": model, "kind": kind,
             "metric": metric, "value": f"{value:g}"}
            for name, values in results_by_prompt.items() for (model, metric), value in sorted(values.items())]


def real_rows(path: Path, root: Path) -> list[dict]:
    """The JSON lines a real-model evaluation prints (grounded.evaluate / evaluate_rag), stand-ins left out."""
    stand_ins = {"stub", "lying-stub", "stubborn-liar", "advice-stub", "inventing-stub", "extractive-stub",
                 "hallucinating-stub", "uncited-stub"}
    found: dict[str, dict[tuple[str, str], float]] = {"store_figures": {}, "handbook": {}}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("{"):
            continue
        row = json.loads(line)
        if row["model"] in stand_ins:
            continue
        if "recall@1" in row:
            found["handbook"].update({(f"{row['model']}, {row['embedder']}", m): float(row[m]) for m in HANDBOOK_METRICS})
        else:
            found["store_figures"].update({(row["model"], m): float(row[m]) for m in STORE_METRICS})
    return rows_for({k: v for k, v in found.items() if v}, "real-model", root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lock", action="store_true", help="lock new version files")
    parser.add_argument("--record", action="store_true", help="record this run's stand-in results")
    parser.add_argument("--record-real", type=Path, metavar="JSONL", help="record a real-model run's output")
    args = parser.parse_args(argv)
    root = prompts.ROOT
    if args.lock:
        print("locked:", ", ".join(lock(root)) or "nothing new")
    if args.record_real:
        rows = real_rows(args.record_real, root)
        record(rows, root)
        print(f"recorded {len(rows)} real-model results")
    if args.record:
        rows = rows_for(run_offline(), "stand-in", root)
        record(rows, root)
        print(f"recorded {len(rows)} stand-in results")
    problems = check_files(root) + check_live(root) + check_evaluation(root)
    for problem in problems:
        print("prompt gate:", problem)
    if not problems:
        print("prompt gate: released prompts unchanged, contracts kept, no regression for "
              + ", ".join(f"{k} {v}" for k, v in prompts.active(root).items()))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
