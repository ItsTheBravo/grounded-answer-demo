"""Usage and impact report from the assistant's turn log (JSON lines, written when `log_path` is set).

    py -m grounded.usage_report turns.jsonl
    py -m grounded.usage_report turns.jsonl --baseline-minutes 15 --assisted-minutes 1

Reported straight from the log: turns, turns per day, share answered, refused and replaced by fixed text, attempts, latency
percentiles, tokens and estimated cost. Time saved is only calculated when you pass BOTH numbers, which you must have
measured (for example by timing a handful of reps doing the task each way); it is printed with the assumption beside it and
counts only turns that were answered, never refusals. Nothing is estimated for you.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def report(rows: list[dict], baseline_minutes: float | None = None, assisted_minutes: float | None = None) -> dict:
    n = len(rows)
    status = Counter(r["status"] for r in rows)
    answered = status["ok"] + status["fallback"]
    days = Counter(r.get("at", "")[:10] for r in rows if r.get("at"))
    seconds = [r.get("seconds", 0.0) for r in rows]
    out = {
        "turns": n,
        "days_with_use": len(days),
        "turns_per_day": dict(sorted(days.items())),
        "answered_by_model": status["ok"],
        "replaced_by_fixed_text": status["fallback"],
        "refused": status["refused"],
        "answered_share": round(answered / n, 3) if n else 0.0,
        "mean_attempts": round(statistics.mean(r.get("attempts", 0) for r in rows), 2) if n else 0.0,
        "latency_p50_s": percentile(seconds, 50),
        "latency_p95_s": percentile(seconds, 95),
        "tokens": sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in rows),
        "est_cost_usd": round(sum(r.get("cost_usd", 0.0) for r in rows), 6),
        "distinct_questions": len({r["question"].strip().lower() for r in rows}),
    }
    if baseline_minutes is not None and assisted_minutes is not None:
        saved = answered * (baseline_minutes - assisted_minutes)
        out["time_saved_minutes"] = round(saved, 1)
        out["time_saved_basis"] = (f"{answered} answered turns x ({baseline_minutes:g} min without - {assisted_minutes:g} min with); "
                                   "both figures supplied by you, refusals not counted")
    return out


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--baseline-minutes", type=float, help="measured minutes per lookup WITHOUT the assistant")
    parser.add_argument("--assisted-minutes", type=float, help="measured minutes per lookup WITH the assistant")
    args = parser.parse_args()
    print(json.dumps(report(read(args.log), args.baseline_minutes, args.assisted_minutes), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
