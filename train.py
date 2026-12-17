"""Train the fake news classifier and save it to model/pipeline.joblib.

    python train.py

Data: data/True.csv and data/Fake.csv (the ISOT "Fake and Real News" dataset).

Two things in this dataset make a classifier look better than it is, and both are
handled here:

* Almost every real article starts with a Reuters dateline ("WASHINGTON (Reuters) - ")
  and none of the fake ones do, so a model can score ~99% just by spotting "Reuters".
  strip_source() in detector.py removes these markers before training and before
  every prediction.
* Some articles appear in the data more than once. Duplicates are dropped before the
  train/test split, so the same text can't end up on both sides.

The TF-IDF vocabulary is fitted on the training split only (it lives inside the
pipeline), and the test split is used once, for the numbers printed at the end.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from detector import MODEL_PATH, strip_source

ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "model" / "metrics.json"
SEED = 42

def load_data() -> pd.DataFrame:
    real = pd.read_csv(ROOT / "data" / "True.csv").assign(label=0)
    fake = pd.read_csv(ROOT / "data" / "Fake.csv").assign(label=1)
    df = pd.concat([real, fake], ignore_index=True)
    df["text"] = df["text"].fillna("").map(strip_source)
    df = df[df["text"] != ""]
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def split_data(df: pd.DataFrame):
    """The 80/20 split used for training and for every evaluation (evaluate_llm.py too)."""
    return train_test_split(df["text"], df["label"], test_size=0.2, stratify=df["label"],
                            random_state=SEED)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.9,
                                  max_features=50_000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=2000, C=4.0)),
    ])


def main() -> None:
    df = load_data()
    print(f"{len(df)} articles after cleaning "
          f"({(df.label == 0).sum()} real, {(df.label == 1).sum()} fake)")

    X_train, X_test, y_train, y_test = split_data(df)

    pipeline = build_pipeline().fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    report = classification_report(y_test, predictions, target_names=["Real", "Fake"],
                                   digits=4, output_dict=True)
    print(classification_report(y_test, predictions, target_names=["Real", "Fake"], digits=4))
    print("Confusion matrix (rows = actual Real/Fake, columns = predicted):")
    print(confusion_matrix(y_test, predictions))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps({
        "test_size": int(len(y_test)),
        "accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "scikit_learn": sklearn.__version__,
    }, indent=2) + "\n")
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} and {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
