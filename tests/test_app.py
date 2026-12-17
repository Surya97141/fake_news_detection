"""Tests for the classifier, the Groq second opinion (with a fake client), the Streamlit
app and the Flask API. No network and no API key needed:  python -m pytest"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
from detector import explain, predict, strip_source  # noqa: E402

AGENCY = ("WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a bill to fund the "
          "government through December, officials said.")
BLOG = ("You won't believe what this senator just said on live TV!!! Watch the video before "
        "they delete it. Featured image via Twitter.")


def test_reuters_markers_are_removed():
    assert "reuters" not in strip_source(AGENCY).lower()
    assert strip_source(AGENCY).startswith("The U.S. Senate")


def test_predictions_and_explanations_point_the_same_way():
    assert predict(AGENCY)["prediction"] == "Real"
    assert predict(BLOG)["prediction"] == "Fake"
    words = explain(BLOG)
    assert words["towards_fake"] and all(c > 0 for _, c in words["towards_fake"])
    assert all(c < 0 for _, c in words["towards_real"])


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        predict("Reuters")


# Groq, with a fake client

class FakeGroq:
    reply = {"verdict": "fake", "confidence": 1.4, "red_flags": ["no sources"], "reasoning": "x"}
    error = None
    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        FakeGroq.calls.append(kwargs)
        if FakeGroq.error:
            raise FakeGroq.error
        content = json.dumps(FakeGroq.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.fixture
def fake_groq(monkeypatch):
    import groq
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(groq, "Groq", FakeGroq)
    FakeGroq.error, FakeGroq.calls = None, []
    return FakeGroq


def test_second_opinion_requests_strict_json_and_clamps_confidence(fake_groq):
    result = llm.second_opinion("x" * 10_000)
    request = fake_groq.calls[0]
    assert request["model"] == llm.DEFAULT_MODEL
    assert request["response_format"]["json_schema"]["strict"] is True
    assert len(request["messages"][1]["content"]) < llm.MAX_ARTICLE_CHARS + 20
    assert result["verdict"] == "fake" and result["confidence"] == 1.0


def test_rate_limit_becomes_a_friendly_error(fake_groq):
    import groq

    class RateLimited(groq.GroqError):
        status_code = 429

    fake_groq.error = RateLimited("slow down")
    with pytest.raises(llm.LLMUnavailable, match="free-tier limit"):
        llm.second_opinion(BLOG)


def test_no_key_means_not_configured(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert not llm.is_configured()
    with pytest.raises(llm.LLMUnavailable):
        llm.second_opinion(BLOG)


# Streamlit app

def _app(monkeypatch, key):
    from streamlit.testing.v1 import AppTest
    if key:
        monkeypatch.setenv("GROQ_API_KEY", key)
    else:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def _check_blog_example(at):
    next(b for b in at.button if b.label.startswith("Try: Viral")).click().run()
    next(b for b in at.button if b.label == "Check").click().run()


def test_app_without_key_shows_verdict_and_words(monkeypatch):
    at = _app(monkeypatch, None)
    _check_blog_example(at)
    assert any("Looks fake" in e.value for e in at.error)
    assert any("Words pushing towards fake" in m.value for m in at.markdown)
    assert any("no Groq API key" in c.value for c in at.caption)


def test_app_second_opinion(monkeypatch):
    monkeypatch.setattr(llm, "second_opinion", lambda text: {
        "verdict": "real", "confidence": 0.7, "red_flags": [], "reasoning": "Plausible.",
        "model": "test-model"})
    at = _app(monkeypatch, "test-key")
    _check_blog_example(at)
    ask = next(b for b in at.button if b.label.startswith("Ask "))
    assert "3 left" in ask.label
    ask.click().run()
    assert any("Real (confidence 70%" in s.value for s in at.success)
    assert any("The two disagree" in c.value for c in at.caption)


# Flask API

def test_flask_predict():
    from app import app
    client = app.test_client()
    assert client.get("/").status_code == 200
    reply = client.post("/predict", json={"text": BLOG}).get_json()
    assert reply["prediction"] == "Fake" and 0.5 <= reply["fake_probability"] <= 1
    assert client.post("/predict", json={}).status_code == 400
