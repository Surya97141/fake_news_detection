# 🕵️ Real-Time Fake News Detector

> An NLP-powered system that detects fake news in real time by cross-verifying claims against live news sources using semantic similarity and zero-shot classification.

---

## 🚀 Overview

Fake news spreads faster than corrections. This project tackles that problem head-on by building a pipeline that:
- Fetches **live news articles** via NewsAPI for real-time claim verification
- Uses **zero-shot text classification** (`facebook/bart-large-mnli`) to categorize news content
- Applies **semantic similarity analysis** to compare claims against verified sources
- Delivers a verdict on whether a given news article or claim is likely **real or fake**

Built during the **Galgotias Creator Hackathon (GCH), May 2025**.

---

## 🧠 How It Works

```
User submits a claim or article
        ↓
NewsAPI fetches related live articles
        ↓
Semantic similarity scores computed
        ↓
Zero-shot classification via BART-large-MNLI
        ↓
Verdict: REAL / FAKE / UNCERTAIN
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python |
| NLP Model | `facebook/bart-large-mnli` (HuggingFace) |
| Live News | NewsAPI |
| Similarity | Semantic similarity (sentence embeddings) |
| Interface | Streamlit / Gradio |
| Dev Tools | Jupyter Notebook, Git |

---

## 📁 Project Structure

```
├── src/
│   ├── classifier.py       # Zero-shot classification logic
│   ├── similarity.py       # Semantic similarity scoring
│   └── news_fetcher.py     # NewsAPI integration
├── templates/              # UI templates
├── model/                  # Saved model configs
├── data/                   # Sample test claims
├── app.py                  # Main application entry
├── main.py                 # Pipeline orchestration
├── test_api.py             # API tests
└── requirements.txt        # Dependencies
```

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/Surya97141/<repo-name>.git
cd <repo-name>

# Install dependencies
pip install -r requirements.txt
```

### Set your NewsAPI key
```bash
export NEWS_API_KEY="your_api_key_here"
```
Get a free key at [newsapi.org](https://newsapi.org)

### Run the app
```bash
streamlit run app.py
# or
python main.py
```

---

## 🧪 Example

```python
claim = "Scientists discover water on Mars in liquid form"
result = detect_fake_news(claim)
# Output: {"verdict": "UNCERTAIN", "similarity_score": 0.61, "sources_checked": 5}
```

---

## 📊 Key Features

- **Real-time verification** — doesn't rely on a static dataset, checks live news
- **Zero-shot classification** — no fine-tuning needed, works on unseen categories
- **Semantic similarity** — goes beyond keyword matching to understand meaning
- **Hackathon-tested** — built and delivered under time-constrained conditions

---

## 🔮 Future Improvements

- Add support for regional language news
- Fine-tune a custom classification model on labeled fake news datasets
- Deploy as a browser extension for real-time fact-checking while browsing

---

## 👤 Author

**Surya Pratap Singh**  
B.Tech CSE (Data Science) — Galgotias College of Engineering & Technology  
[GitHub](https://github.com/Surya97141) · [LinkedIn](https://www.linkedin.com/in/surya-singh-b575591b5)
