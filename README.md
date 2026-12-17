# Fake News Detector

A text classifier that reads a news article and estimates whether it is real or fake.
It uses TF-IDF features and logistic regression, trained on about 39,000 labelled
articles, and comes with a Streamlit app and a small Flask API.

The first version was built at the Galgotias Creator Hackathon in May 2025.

## Results

On a held-out test set of 7,728 articles:

| | Precision | Recall | F1 |
|---|---|---|---|
| Real | 0.982 | 0.991 | 0.986 |
| Fake | 0.989 | 0.978 | 0.983 |
| **Accuracy** | | | **0.985** |

`python train.py` reproduces these numbers in about half a minute.

### What the number does and doesn't mean

The dataset is the ISOT Fake and Real News dataset (2015–2017). Its real articles are
Reuters wire stories, and its fake ones come from sites flagged as unreliable. That has
two consequences:

- **There's a shortcut.** 99% of the real articles contain "(Reuters)" and none of the
  fake ones do, so a model can score near-perfectly by spotting one word. `train.py`
  removes the Reuters dateline and every mention of Reuters, both for training and for
  each prediction.
- **Even without the shortcut, the model learns style, not truth.** The words that push
  hardest towards "real" are things like "said" and the days of the week (wire-service
  phrasing); the ones that push towards "fake" include "featured image", "via" and
  "read" (blog phrasing). A false story written in a sober news style can pass as real.

So the 98.5% means the model tells these two sources apart very well. It doesn't
fact-check, and it will do worse on articles from other outlets or other years.

## How it works

`train.py`:

1. Loads `data/True.csv` and `data/Fake.csv`, strips the Reuters markers, and drops
   empty and duplicate articles (38,639 remain).
2. Splits 80/20, stratified by label, before fitting anything, so the vocabulary is
   learned from the training split only.
3. Fits a pipeline of TF-IDF (single words and word pairs, up to 50,000 features,
   sublinear term frequency) and logistic regression.
4. Saves the pipeline to `model/pipeline.joblib` (1 MB) and the test metrics to
   `model/metrics.json`.

`detector.py` loads that pipeline once and applies the same cleaning before predicting,
so the apps and the training script can't drift apart.

## Running it

```bash
git clone https://github.com/Surya97141/fake_news_detection
cd fake_news_detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The trained model is in the repository, so the app works without retraining. To retrain,
or to run the Flask version:

```bash
pip install -r requirements-dev.txt
python train.py                    # retrain and print the test metrics
python app.py                      # Flask page and JSON API at http://127.0.0.1:5000
python test_api.py                 # send one request to the running Flask app
```

The Flask API takes `POST /predict` with `{"text": "..."}` and returns
`{"prediction": "Real" | "Fake", "fake_probability": 0.0–1.0}`.

## Deploying to Streamlit Community Cloud

1. In Community Cloud, create an app from this repository, branch `main`, main file
   `streamlit_app.py`.
2. Under **Advanced settings**, pick Python 3.12.
3. Deploy. No secrets are needed.

Community Cloud installs `requirements.txt`. scikit-learn, numpy and scipy are pinned
to the versions that trained the model, because a pickled model can fail to load on
other versions. If you retrain with different versions, update the pins to match.

Before deploying, the pinned requirements were installed in a clean `python:3.12-slim`
container, where the model loaded and the Streamlit server answered its health check.

## Project structure

```
streamlit_app.py     Streamlit app
app.py               Flask app (templates/index.html) with a /predict endpoint
detector.py          loads the model, cleans text, predicts
train.py             training and evaluation
model/               trained pipeline and its test metrics
data/                True.csv and Fake.csv
```

## Ideas for later

- Evaluate on articles from other outlets and years to measure how far the style
  shortcut carries.
- Compare with a fine-tuned transformer, and check claims against live sources instead
  of relying on writing style.

## Author

**Surya Pratap Singh**, B.Tech CSE (Data Science), Galgotias College of Engineering &
Technology. [GitHub](https://github.com/Surya97141) ·
[LinkedIn](https://www.linkedin.com/in/surya-singh-b575591b5)

## License

MIT. See [LICENSE](LICENSE).
