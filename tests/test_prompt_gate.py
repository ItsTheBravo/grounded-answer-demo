"""Prompt change control: the models send the active prompt versions, and the gate catches an edited release, a lost
contract phrase, a version that goes live without a real-model run, and a regression in the evaluation."""
import json
import shutil

import pytest

from grounded import models, prompt_gate, prompts, rag


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "prompts"
    shutil.copytree(prompts.ROOT, root)
    return root


def new_version(root, text, changelog=True):
    (root / "store_figures" / "v2.txt").write_text(text, encoding="utf-8")
    if changelog:
        with (root / "CHANGELOG.md").open("a", encoding="utf-8") as handle:
            handle.write("\n## store_figures v2\n\nA test version.\n")
    prompt_gate.lock(root)
    (root / "active.json").write_text(json.dumps({"store_figures": "v2", "handbook": "v1"}), encoding="utf-8")


def test_the_models_send_the_active_prompts():
    assert models.SYSTEM == prompts.load("store_figures")
    assert rag.AnthropicRagModel.SYSTEM == prompts.load("handbook")


def test_the_committed_prompts_pass_the_gate():
    assert prompt_gate.check_files() == []
    assert prompt_gate.check_live() == []
    assert prompt_gate.check_evaluation() == []


def test_an_edited_release_is_caught(folder):
    path = folder / "store_figures" / "v1.txt"
    path.write_text(path.read_text(encoding="utf-8").strip() + " Be friendly.", encoding="utf-8")
    assert any("changed after release" in p for p in prompt_gate.check_files(folder))


def test_a_line_ending_change_is_not_an_edit(folder):
    path = folder / "handbook" / "v1.txt"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert prompt_gate.check_files(folder) == []


def test_a_new_version_must_keep_its_contract_and_have_a_changelog_section(folder):
    new_version(folder, "Answer from the facts. Keep it short.", changelog=False)
    problems = prompt_gate.check_files(folder)
    assert any("no longer says" in p and "exactly as written" in p for p in problems)
    assert any("no section '## store_figures v2'" in p for p in problems)


def test_a_new_version_cant_go_live_without_a_real_model_run(folder):
    new_version(folder, prompts.load("store_figures") + " Use plain words.")
    assert prompt_gate.check_files(folder) == []
    assert any("no real-model run" in p for p in prompt_gate.check_live(folder))
    real = [{"recorded": "2026-12-04", "prompt": "store_figures", "version": "v2", "model": "a-real-model",
             "kind": "real-model", "metric": "grounded", "value": "1"}]
    assert prompt_gate.check_live(folder, real) == []


def test_regressions_are_caught_in_the_right_direction():
    before = {("stub", "grounded"): 1.0, ("stub", "fallback_rate"): 0.0, ("inventing-stub", "fallback_rate"): 0.953,
              ("extractive-stub, tfidf", "recall@1"): 0.826}
    assert prompt_gate.regressions(before, dict(before)) == []
    worse = {("stub", "grounded"): 0.97, ("stub", "fallback_rate"): 0.05, ("inventing-stub", "fallback_rate"): 0.9,
             ("extractive-stub, tfidf", "recall@1"): 0.783}
    assert len(prompt_gate.regressions(before, worse)) == 4
    better = {("stub", "grounded"): 1.0, ("stub", "fallback_rate"): 0.0, ("inventing-stub", "fallback_rate"): 1.0,
              ("extractive-stub, tfidf", "recall@1"): 0.87}
    assert prompt_gate.regressions(before, better) == []


def test_a_real_model_run_is_recorded_as_real_and_stand_ins_are_left_out(folder, tmp_path):
    output = tmp_path / "run.jsonl"
    output.write_text("\n".join(json.dumps(row) for row in [
        {"model": "stub", "grounded": 1.0, "exact": 1.0, "refusal_accuracy": 1.0, "fallback_rate": 0.0, "mean_attempts": 1.0},
        {"model": "a-real-model", "grounded": 1.0, "exact": 0.97, "refusal_accuracy": 1.0, "fallback_rate": 0.03,
         "mean_attempts": 1.1}]), encoding="utf-8")
    rows = prompt_gate.real_rows(output, folder)
    assert {r["model"] for r in rows} == {"a-real-model"} and {r["kind"] for r in rows} == {"real-model"}
    prompt_gate.record(rows, folder)
    assert "| v1 | a-real-model | real-model |" in (folder / "RESULTS.md").read_text(encoding="utf-8")
