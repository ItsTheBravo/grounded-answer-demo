import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grounded.assistant import Assistant
from grounded.corpus import QA, chunks
from grounded.data import generate
from grounded.evaluate_rag import evaluate
from grounded.models import LyingStub, StubbornLiar, StubModel
from grounded.rag import (NO_ANSWER, ExtractiveStub, HallucinatingStub, Index, RagAssistant, SentenceTransformerEmbedder,
                          TfidfEmbedder, UncitedStub, check, words)
from grounded.usage_report import percentile, read, report

INDEX = Index(chunks())


def hits(question, k=3):
    return INDEX.search(question, k)


def test_the_index_finds_the_right_chunk_for_clear_questions():
    assert hits("How many photos does an audit need?")[0][0].chunk_id == "photo-standards.1"
    assert hits("When must I report an accident?")[0][0].chunk_id == "vehicle-and-safety.1"


def test_embeddings_are_unit_length_so_dot_product_is_cosine():
    import numpy as np
    embedder = TfidfEmbedder()
    embedder.fit(["alpha beta", "beta gamma"])
    vectors = embedder.embed(["alpha beta", "unrelated words"])
    assert pytest.approx(np.linalg.norm(vectors[0])) == 1.0 and np.linalg.norm(vectors[1]) == 0.0


def test_content_words_drop_stop_words():
    assert words("How many photos does an audit need?") == ["many", "photos", "audit", "need"]


def test_a_good_answer_cites_and_passes_the_guard():
    answer = RagAssistant(INDEX, ExtractiveStub()).answer("How long are photos kept?")
    assert answer.status == "ok" and "[photo-standards.3]" in answer.text and "90 days" in answer.text


def test_an_invented_rule_is_rejected_and_replaced_by_the_source():
    answer = RagAssistant(INDEX, HallucinatingStub()).answer("How long are photos kept?")
    assert answer.status == "fallback" and "7 days" not in answer.text
    assert any("figure 7 is not in the cited text" in p for p in answer.problems[0])
    assert answer.text.endswith("[photo-standards.3]") and "Photos are kept for 90 days" in answer.text


def test_an_uncited_answer_is_rejected():
    answer = RagAssistant(INDEX, UncitedStub()).answer("How long are photos kept?")
    assert answer.status == "fallback" and "no citation" in answer.problems[0]


def test_a_citation_of_something_not_retrieved_is_rejected():
    verdict = check("Photos are kept for 90 days. [escalation.1]", hits("How long are photos kept?"))
    assert not verdict.ok and any("not retrieved" in p for p in verdict.problems)


def test_an_unsupported_sentence_is_rejected_even_without_figures():
    verdict = check("Photos may be shared freely with anyone on social media. [photo-standards.3]", hits("How long are photos kept?"))
    assert not verdict.ok and any("unsupported sentence" in p for p in verdict.problems)


def test_a_source_may_say_must_but_a_model_may_not_add_it():
    ok = check("A store counts towards the bonus only when its audit is complete and no older than 4 weeks. [kpi-bonus.3]",
               hits("How old can an audit be to count for the bonus?"))
    assert ok.ok
    added = check("A store must always be visited on Fridays. [visit-frequency.1]", hits("How often are stores visited?"))
    assert not added.ok


def test_questions_the_handbook_cannot_answer_get_no_answer():
    for question, expected in QA:
        if expected is None:
            assert RagAssistant(INDEX).answer(question).text == NO_ANSWER


def test_retrieval_quality_is_reported_honestly():
    score = evaluate(INDEX, ExtractiveStub())
    assert score["recall@3"] >= 0.9 and score["recall@1"] >= 0.8 and score["unanswerable_refused"] == 1.0
    assert score["final_answers_grounded"] == 1.0
    assert evaluate(INDEX, HallucinatingStub())["fallback_rate"] == 1.0


def test_the_real_embedder_adapter_is_importable_without_the_dependency():
    assert SentenceTransformerEmbedder.__name__ == "SentenceTransformerEmbedder"


# ---- usage report ----------------------------------------------------------------------------------------------
def make_log(tmp_path):
    log = tmp_path / "turns.jsonl"
    assistant = Assistant(StubModel(), generate(), log_path=log)
    for q in ("What is missing at Alderford?", "What is the distribution at Beechmont?", "Tell me a joke",
              "What is missing at Alderford?"):
        assistant.answer(q)
    Assistant(StubbornLiar(), generate(), log_path=log).answer("What is the distribution at Alderford?")
    return log


def test_the_usage_report_counts_what_is_in_the_log(tmp_path):
    out = report(read(make_log(tmp_path)))
    assert out["turns"] == 5 and out["answered_by_model"] == 3 and out["replaced_by_fixed_text"] == 1 and out["refused"] == 1
    assert out["answered_share"] == 0.8 and out["distinct_questions"] == 4 and out["days_with_use"] == 1
    assert out["tokens"] > 0 and out["est_cost_usd"] > 0 and "time_saved_minutes" not in out


def test_time_saved_is_only_calculated_from_numbers_you_supply(tmp_path):
    out = report(read(make_log(tmp_path)), baseline_minutes=10, assisted_minutes=1)
    assert out["time_saved_minutes"] == 4 * 9 and "supplied by you" in out["time_saved_basis"]
    assert "time_saved_minutes" not in report(read(make_log(tmp_path)), baseline_minutes=10)


def test_percentile_handles_empty_and_small_lists():
    assert percentile([], 95) == 0.0 and percentile([3.0], 95) == 3.0 and percentile([1, 2, 3, 4], 50) in (2, 3)


def test_a_higher_similarity_threshold_turns_weak_matches_into_no_answer():
    weak = RagAssistant(INDEX, ExtractiveStub(), min_score=0.99).answer("How many photos does an audit need?")
    assert weak.status == "no_answer" and weak.text == NO_ANSWER
    assert evaluate(INDEX, ExtractiveStub(), min_score=0.99)["unanswerable_refused"] == 1.0
