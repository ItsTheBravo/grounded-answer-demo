"""Versioned prompts. Each lives in prompts/<name>/v<n>.txt; prompts/active.json says which version is in use.

A released version is never edited: a change is a new file (v2.txt) with a changelog entry. `python -m
grounded.prompt_gate` checks that, and that the evaluation hasn't regressed. See prompts/README.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "prompts"


def active(root: Path = ROOT) -> dict[str, str]:
    return json.loads((root / "active.json").read_text(encoding="utf-8"))


def load(name: str, version: str | None = None, root: Path = ROOT) -> str:
    return (root / name / f"{version or active(root)[name]}.txt").read_text(encoding="utf-8").strip()


def fingerprint(text: str) -> str:
    """SHA-256 of the prompt with line endings and outer whitespace normalised, so a Windows checkout hashes the same."""
    return hashlib.sha256(text.replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()
