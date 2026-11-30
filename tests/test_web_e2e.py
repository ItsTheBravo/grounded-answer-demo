"""End-to-end tests of the web demo with Playwright (a real browser), which also write the README screenshots.

    py -m pip install playwright pytest && py -m playwright install chromium
    SCREENSHOTS=docs/img py -m pytest tests/test_web_e2e.py

If no browser can be launched the tests are skipped, so the rest of the suite still runs anywhere.
"""
import json
import os
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "web"))

sync_api = pytest.importorskip("playwright.sync_api")
import server as web  # noqa: E402

SHOTS = Path(os.environ["SCREENSHOTS"]) if os.environ.get("SCREENSHOTS") else None


@pytest.fixture(scope="module")
def base_url():
    httpd = web.serve(0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        launched = None
        for options in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
            try:
                launched = p.chromium.launch(**options)
                break
            except Exception:       # noqa: BLE001 - try the next browser
                continue
        if launched is None:
            pytest.skip("no browser available for Playwright")
        yield launched
        launched.close()


@pytest.fixture
def page(browser, base_url):
    context = browser.new_context(viewport={"width": 1200, "height": 780})
    page = context.new_page()
    page.goto(base_url)
    yield page
    context.close()


def shot(page, name):
    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(SHOTS / name))


def ask(page, question, mode=None, model=None):
    if mode:
        page.get_by_label("Source").select_option(mode)
    if model:
        page.get_by_label("Model").select_option(model)
    page.get_by_label("Question").fill(question)
    page.get_by_role("button", name="Ask", exact=True).click()
    page.locator("#status").wait_for()


def test_the_page_is_labelled_and_offers_examples(page):
    assert page.title() == "Grounded answers demo"
    for label in ("Source", "Model", "Question", "Store id", "Approver"):
        assert page.get_by_label(label).count() == 1
    assert page.locator("#examples button").count() == 4


def test_a_store_question_is_answered_from_its_facts(page):
    ask(page, "What is missing at Alderford?")
    assert page.locator("#status").inner_text() == "grounded"
    assert "Alderford" in page.locator("#text").inner_text()
    assert page.locator("#sources li").first.inner_text() == "S001.missing"
    shot(page, "01-answer-with-sources.png")


def test_a_model_that_keeps_lying_is_replaced_by_the_facts_and_the_reasons_are_shown(page):
    ask(page, "What is the distribution at Alderford?", model="stubborn liar")
    assert page.locator("#status").inner_text() == "fallback: model rejected"
    assert "is not in the facts" in page.locator("#problems").inner_text()
    assert page.locator("#attempts").inner_text() == "2"
    shot(page, "02-bad-model-caught.png")


def test_a_model_that_lies_once_is_fixed_by_the_retry(page):
    ask(page, "What is the distribution at Alderford?", model="lying (retry fixes it)")
    assert page.locator("#status").inner_text() == "grounded"
    assert page.locator("#attempts").inner_text() == "2"


def test_an_unanswerable_question_is_refused(page):
    ask(page, "Tell me a joke")
    assert page.locator("#status").inner_text() == "refused"
    assert "name a store or a region" in page.locator("#text").inner_text().lower()


def test_handbook_answers_cite_their_source(page):
    ask(page, "How many photos does an audit need?", mode="handbook")
    assert page.locator("#status").inner_text() == "grounded"
    assert "[photo-standards.1]" in page.locator("#text").inner_text()
    assert page.locator("#sources li").first.inner_text() == "photo-standards.1"
    shot(page, "03-handbook-citations.png")


def test_a_handbook_model_that_invents_a_rule_is_rejected(page):
    ask(page, "How long are photos kept?", mode="handbook", model="hallucinating")
    assert page.locator("#status").inner_text() == "fallback: model rejected"
    assert "7 days" not in page.locator("#text").inner_text()
    assert "figure 7 is not in the cited text" in page.locator("#problems").inner_text()


def test_a_question_the_handbook_does_not_cover_says_so(page):
    ask(page, "What is the company holiday allowance?", mode="handbook")
    assert page.locator("#status").inner_text() == "not in the handbook"
    shot(page, "04-not-in-the-handbook.png")


def test_an_action_waits_for_a_named_approver(page):
    page.get_by_role("button", name="Propose follow-up").click()
    page.locator("#pending").filter(has_text="not sent").wait_for()
    assert page.get_by_role("button", name="Approve").is_enabled()
    assert page.locator("#outbox-table").count() == 0
    page.get_by_role("button", name="Approve").click()
    page.locator("#outbox-table").wait_for()
    assert "alex.reviewer" in page.locator("#outbox-table").inner_text()
    assert page.get_by_role("button", name="Approve").is_disabled()
    shot(page, "05-approval.png")


def test_an_unknown_store_cannot_be_proposed(page):
    page.get_by_label("Store id").fill("S999")
    page.get_by_role("button", name="Propose follow-up").click()
    page.locator("#pending").filter(has_text="Unknown store").wait_for()
    assert page.get_by_role("button", name="Approve").is_disabled()


def test_the_api_rejects_bad_requests(base_url):
    request = urllib.request.Request(base_url + "/api/approve", data=json.dumps({"action_id": "nope", "by": "x"}).encode(),
                                     headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request)
    assert caught.value.code == 400
