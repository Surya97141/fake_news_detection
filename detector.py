"""Load the trained classifier and make predictions. Shared by train.py and both apps."""

import re
from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "model" / "pipeline.joblib"

_DATELINE = re.compile(r"^.{0,120}?\(Reuters\)\s*-\s*")
_REUTERS = re.compile(r"reuters", re.IGNORECASE)


def strip_source(text: str) -> str:
    """Remove the Reuters dateline and any other mention of Reuters.

    In the training data almost every real article carries a Reuters dateline and no
    fake one does, so leaving it in would teach the model to look for one word.
    """
    return _REUTERS.sub("", _DATELINE.sub("", text)).strip()


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _vocabulary():
    return load_model().named_steps["tfidf"].get_feature_names_out()


def predict(text: str) -> dict:
    """Return the label ("Real" or "Fake") and the probability that the text is fake."""
    cleaned = strip_source(text)
    if not cleaned:
        raise ValueError("No text to classify.")
    fake_probability = float(load_model().predict_proba([cleaned])[0][1])
    return {
        "prediction": "Fake" if fake_probability >= 0.5 else "Real",
        "fake_probability": round(fake_probability, 4),
    }


def explain(text: str, top_n: int = 8) -> dict:
    """The words in this text that pushed the prediction hardest each way.

    For a linear model this is exact, not an approximation: each word's contribution
    to the score is its TF-IDF weight in this text times the model's coefficient for it.
    Positive contributions push towards "Fake", negative ones towards "Real".
    """
    pipeline = load_model()
    tfidf, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    row = tfidf.transform([strip_source(text)])
    words = _vocabulary()
    contributions = sorted(
        ((words[i], float(weight * clf.coef_[0][i])) for i, weight in zip(row.indices, row.data)),
        key=lambda item: item[1],
    )
    return {
        "towards_fake": [(w, round(c, 4)) for w, c in reversed(contributions[-top_n:]) if c > 0],
        "towards_real": [(w, round(c, 4)) for w, c in contributions[:top_n] if c < 0],
    }
