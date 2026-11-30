import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grounded.assistant import REFUSAL, Assistant
from grounded.data import generate
from grounded.evaluate import build_cases, evaluate
from grounded.facts import build_facts, numbers_in
from grounded.guard import check
from grounded.models import AdviceStub, AnthropicModel, Draft, InventingStub, LyingStub, StubbornLiar, StubModel
from grounded.retrieve import retrieve

DATA = generate()
FACTS = build_facts(DATA)


def facts_for(q):
    return retrieve(q, DATA, FACTS)


def test_data_is_deterministic_and_synthetic():
    assert [s.distribution for s in generate().stores] == [s.distribution for s in DATA.stores]
    assert len(DATA.stores) == 20 and DATA.by_name("alderford").store_id == "S001"


def test_numbers_are_normalised():
    assert numbers_in("1,204 stores, 87.0% and 87.5%") == {"1204", "87", "87.5"}


def test_retrieval_picks_the_store_and_topic_and_returns_nothing_for_the_unknown():
    assert [f.kind for f in facts_for("What is missing at Alderford?")] == ["missing"]
    assert {f.kind for f in facts_for("Tell me about S002")} == {"distribution", "missing", "visit"}
    assert [f.fact_id for f in facts_for("How is region North doing?")] == ["region.North"]
    assert facts_for("Who won the match?") == [] and facts_for("How is Atlantis doing?") == []


def test_guard_accepts_the_facts_and_rejects_changed_figures_unknown_stores_and_advice():
    facts = facts_for("What is the distribution at Alderford?")
    assert check(facts[0].text, facts).ok
    wrong = facts[0].text.replace(str(DATA.by_name("Alderford").distribution), "99.9")
    assert "figure 99.9 is not in the facts" in check(wrong, facts).problems
    assert any("Dunmore" in p for p in check(facts[0].text + " Dunmore is higher.", facts).problems)
    assert any("opinion" in p for p in check(facts[0].text + " You should fix it.", facts).problems)
    assert not check("", facts).ok


def test_a_good_model_is_accepted_first_time():
    a = Assistant(StubModel(), DATA).answer("What is the distribution at Alderford?")
    assert (a.status, a.attempts) == ("ok", 1) and a.facts == ["S001.distribution"]


def test_a_lie_is_caught_and_the_retry_with_reasons_fixes_it():
    a = Assistant(LyingStub(), DATA).answer("What is the distribution at Alderford?")
    assert (a.status, a.attempts) == ("ok", 2) and a.problems and "not in the facts" in a.problems[0][0]
    assert check(a.text, facts_for("What is the distribution at Alderford?")).ok


def test_a_model_that_keeps_lying_gets_fixed_text_never_its_own_words():
    q = "What is the distribution at Alderford?"
    a = Assistant(StubbornLiar(), DATA).answer(q)
    assert a.status == "fallback" and a.text == " ".join(f.text for f in facts_for(q))


@pytest.mark.parametrize("model", [AdviceStub(), InventingStub()])
def test_advice_and_invented_names_are_rejected(model):
    a = Assistant(model, DATA).answer("What is the distribution at Alderford?")
    assert a.status == "fallback" and "should" not in a.text.lower() and "Dunmore" not in a.text


def test_unanswerable_questions_are_refused_without_calling_the_model():
    class Boom:
        name = "boom"

        def draft(self, *args, **kwargs):
            raise AssertionError("the model must not be called")

    a = Assistant(Boom(), DATA).answer("Tell me a joke")
    assert (a.status, a.text, a.attempts) == ("refused", REFUSAL, 0)


def test_every_turn_is_logged_with_cost(tmp_path):
    log = tmp_path / "turns.jsonl"
    assistant = Assistant(StubModel(), DATA, log_path=log)
    assistant.answer("What is missing at Alderford?")
    assistant.answer("Tell me a joke")
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["ok", "refused"] and rows[0]["cost_usd"] > 0 and rows[0]["model"] == "stub"


def test_an_action_does_nothing_until_a_named_person_approves_it():
    assistant = Assistant(StubModel(), DATA)
    action = assistant.propose_followup("S001")
    assert assistant.outbox == [] and action.approved_by is None
    with pytest.raises(ValueError):
        assistant.approve(action.action_id, " ")
    done = assistant.approve(action.action_id, "owner")
    assert assistant.outbox == [done] and done.approved_by == "owner"
    with pytest.raises(KeyError):
        assistant.approve(action.action_id, "owner")      # cannot be approved twice
    with pytest.raises(KeyError):
        assistant.propose_followup("S999")


def test_the_evaluation_scores_every_model_on_the_same_cases():
    cases = build_cases(DATA)
    scores = {m.name: evaluate(m, cases, DATA) for m in (StubModel(), LyingStub(), StubbornLiar(), AdviceStub(), InventingStub())}
    for score in scores.values():
        assert score["grounded"] == 1.0 and score["exact"] == 1.0 and score["refusal_accuracy"] == 1.0
    assert scores["stub"]["fallback_rate"] == 0.0 and scores["stub"]["mean_attempts"] == 1.0
    assert scores["lying-stub"]["fallback_rate"] == 0.0 and scores["lying-stub"]["mean_attempts"] > 1.5
    assert scores["stubborn-liar"]["fallback_rate"] > 0.8 and scores["advice-stub"]["fallback_rate"] == 1.0
    # a known limit: an invented comparison about a store already in the facts is not caught by the name check
    assert 0.9 < scores["inventing-stub"]["fallback_rate"] < 1.0


def test_the_anthropic_adapter_builds_a_grounded_prompt_and_reads_usage():
    class Message:
        content = [type("Block", (), {"type": "text", "text": "Alderford has no missing lines."})()]
        usage = type("Usage", (), {"input_tokens": 120, "output_tokens": 9})()

    class Client:
        def __init__(self):
            self.calls = []
            self.messages = self

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return Message()

    client = Client()
    model = AnthropicModel("claude-haiku-5-5", client=client)
    draft = model.draft("What is missing at Alderford?", facts_for("What is missing at Alderford?"), ["figure 9 is not in the facts"])
    assert draft == Draft("Alderford has no missing lines.", 120, 9)
    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5" and "ONLY the facts" in call["system"]
    user = call["messages"][0]["content"]
    assert "[S001.missing]" in user and "rejected for: figure 9 is not in the facts" in user
