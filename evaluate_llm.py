"""Compare the trained classifier with the Groq LLM on the same held-out articles.

    GROQ_API_KEY=... python evaluate_llm.py            # 80 articles (40 real, 40 fake)
    GROQ_API_KEY=... python evaluate_llm.py --n 40

The articles come from the test split in train.py, so the classifier has never seen
them. Requests are paced for Groq's free tier (10 per minute, 100 per day), so 80
articles take about 10 minutes. Answers are saved to model/llm_eval_cache.jsonl as they
arrive: if the run stops (daily limit, network), run it again later and it picks up
where it left off. Results go to model/llm_comparison.json.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

import llm
from detector import predict
from train import SEED, load_data, split_data

ROOT = Path(__file__).resolve().parent
CACHE_PATH = ROOT / "model" / "llm_eval_cache.jsonl"
RESULTS_PATH = ROOT / "model" / "llm_comparison.json"
SECONDS_BETWEEN_REQUESTS = 7


def sample_test_articles(n: int) -> pd.DataFrame:
    df = load_data()
    _, X_test, _, y_test = split_data(df)
    test = pd.DataFrame({"text": X_test, "label": y_test})
    per_class = n // 2
    return pd.concat([
        test[test.label == label].sample(per_class, random_state=SEED) for label in (0, 1)
    ]).reset_index().rename(columns={"index": "article_id"})


def load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    rows = (json.loads(line) for line in CACHE_PATH.read_text().splitlines() if line)
    return {(row["article_id"], row["model"]): row for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=80, help="number of articles (even)")
    args = parser.parse_args()
    if not llm.is_configured():
        raise SystemExit("Set GROQ_API_KEY first.")

    sample = sample_test_articles(args.n)
    cache = load_cache()
    model = llm.model_name()
    print(f"{len(sample)} test articles, LLM: {model}")

    for i, row in enumerate(sample.itertuples(), 1):
        key = (int(row.article_id), model)
        if key in cache:
            continue
        started = time.monotonic()
        try:
            answer = llm.second_opinion(row.text)
        except llm.LLMUnavailable as error:
            print(f"Stopped at article {i}: {error} Run again later to continue.")
            break
        entry = {"article_id": key[0], "model": model, "verdict": answer["verdict"],
                 "confidence": answer["confidence"],
                 "seconds": round(time.monotonic() - started, 2)}
        cache[key] = entry
        with CACHE_PATH.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"  {i}/{len(sample)}: {answer['verdict']}")
        time.sleep(SECONDS_BETWEEN_REQUESTS)

    answered = sample[[(int(a), model) in cache for a in sample.article_id]].copy()
    if answered.empty:
        return
    truth = answered.label.map({0: "real", 1: "fake"})
    llm_verdicts = answered.article_id.map(lambda a: cache[(int(a), model)]["verdict"])
    started = time.monotonic()
    clf_verdicts = answered.text.map(lambda t: predict(t)["prediction"].lower())
    clf_seconds = (time.monotonic() - started) / len(answered)
    decided = llm_verdicts != "uncertain"

    results = {
        "articles": int(len(answered)),
        "llm_model": model,
        "classifier_accuracy": round(float((clf_verdicts == truth).mean()), 4),
        "llm_accuracy": round(float((llm_verdicts == truth).mean()), 4),
        "llm_uncertain_share": round(float((~decided).mean()), 4),
        "llm_accuracy_when_decided": round(float((llm_verdicts[decided] == truth[decided]).mean()), 4)
        if decided.any() else None,
        "agreement": round(float((clf_verdicts == llm_verdicts).mean()), 4),
        "classifier_seconds_per_article": round(clf_seconds, 4),
        "llm_seconds_per_article": round(float(answered.article_id.map(
            lambda a: cache[(int(a), model)]["seconds"]).mean()), 2),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    if len(answered) < len(sample):
        print(f"Partial: {len(answered)} of {len(sample)} articles so far.")


if __name__ == "__main__":
    main()
