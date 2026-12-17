# Fake News Detector

A text classifier that reads a news article and estimates whether it is real or fake.
It uses TF-IDF features and logistic regression, trained on about 39,000 labelled
articles, and shows which words drove each decision. An LLM on Groq can give a second
opinion that judges the content rather than the style, and a script measures the two
against each other. It comes with a Streamlit app and a small Flask API.

**Live app:** https://fakenewsdetection-4zgmkubgjbstfzkusux5xx.streamlit.app/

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
so the apps and the training script can't drift apart. It also explains each prediction:
for a linear model, a word's contribution is exactly its TF-IDF weight times the model's
coefficient for it, so the app lists the words that pushed hardest towards "fake" and
towards "real". On the sample texts in the app these are words like "featured image",
"via" and "watch" on one side, and "said" and "on tuesday" on the other, which is the
style effect described above made visible.

## The LLM second opinion

`llm.py` sends the article (first 3,000 characters) to an LLM on Groq and asks for a
verdict (real, fake or uncertain), a confidence, a list of red flags and a short
reasoning, using Groq's strict JSON-schema mode so the reply always has that shape. The
default model is `openai/gpt-oss-120b`; Groq retired Llama 3.3 70B for free-tier
accounts in August 2026. Set `GROQ_MODEL` to use another one.

The two approaches fail in different ways. The classifier only knows writing style; the
LLM reads the claims but has no web search, so it can't verify recent events and can be
confidently wrong. The app shows both and says when they disagree.

Everything works without a key: the second-opinion section then says it isn't enabled.
With a key, each visitor gets three second opinions per session, because Groq's free
tier allows about 100 requests a day in total.

### Head-to-head

`evaluate_llm.py` runs both on the same 80 held-out test articles (40 real, 40 fake)
and writes `model/llm_comparison.json`: accuracy for each, how often the LLM answered
"uncertain" (counted as wrong), how often they agree, and the time per article. It's
paced for the free tier (about 10 minutes) and resumes where it stopped if it hits the
daily limit. Once that file is committed, the app shows the table too.

Results on 80 held-out articles (December 2026):

| | Trained classifier | `openai/gpt-oss-120b` |
|---|---|---|
| Accuracy | 98.8% (79/80) | 60.0% (48/80) |
| Accuracy when it gave an answer | 98.8% | 77.4% (48/62) |
| Answered "uncertain" | never | 22.5% (18/80) |
| Time per article | about 3 ms | about 1.4 s |

| LLM answer | on real articles | on fake articles |
|---|---|---|
| real | 24 | 4 |
| fake | 10 | 24 |
| uncertain | 6 | 12 |

The two agreed on 59% of the articles. The classifier wins easily here, but that's
partly home advantage: it was trained on these two sources and picks up their styles,
while the LLM sees each article cold and has to judge the content. The LLM's mistakes
point the same way: it called 10 of the 40 genuine Reuters stories fake, and it hedged on fake articles more often than it
was fooled by them. Neither is a fact-checker; they're useful in different ways, which
is why the app shows both.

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
python -m pytest                   # tests (no network or API key needed)
python app.py                      # Flask page and JSON API at http://127.0.0.1:5000
python test_api.py                 # send one request to the running Flask app
```

To enable the second opinion locally, set `GROQ_API_KEY` in your environment (a free
key from [console.groq.com](https://console.groq.com)), or put it in
`.streamlit/secrets.toml`, which is git-ignored.

The Flask API takes `POST /predict` with `{"text": "..."}` and returns
`{"prediction": "Real" | "Fake", "fake_probability": 0.0–1.0}`.

## Deploying to Streamlit Community Cloud

1. In Community Cloud, create an app from this repository, branch `main`, main file
   `streamlit_app.py`.
2. Under **Advanced settings**, pick Python 3.12.
3. Optionally, under **Secrets**, add the Groq key to enable the second opinion:

   ```toml
   GROQ_API_KEY = "gsk_..."
   ```

4. Deploy.

Community Cloud installs `requirements.txt`. scikit-learn, numpy and scipy are pinned
to the versions that trained the model, because a pickled model can fail to load on
other versions. If you retrain with different versions, update the pins to match.

Before deploying, the pinned requirements were installed in a clean `python:3.12-slim`
container, where the model loaded and the Streamlit server answered its health check.

## Project structure

```
streamlit_app.py     Streamlit app
app.py               Flask app (templates/index.html) with a /predict endpoint
detector.py          loads the model, cleans text, predicts, explains
llm.py               the Groq second opinion
train.py             training and evaluation
evaluate_llm.py      classifier vs LLM on the same test articles
model/               trained pipeline, its test metrics, comparison results
tests/               pytest suite (Groq is faked, no key needed)
data/                True.csv and Fake.csv
```

## Ideas for later

- Evaluate on articles from other outlets and years to measure how far the style
  shortcut carries.
- Compare with a fine-tuned transformer.
- Give the LLM a news search so it can check claims against current sources.

## Author

**Surya Pratap Singh**, B.Tech CSE (Data Science), Galgotias College of Engineering &
Technology. [GitHub](https://github.com/Surya97141) ·
[LinkedIn](https://www.linkedin.com/in/surya-singh-b575591b5)

## License

MIT. See [LICENSE](LICENSE).
