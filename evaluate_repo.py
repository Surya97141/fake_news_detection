# evaluate_repo.py
# Run: python3 evaluate_repo.py

import os, glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, classification_report, confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("    FAKE NEWS DETECTION - AUTO EVALUATION SCRIPT")
print("=" * 60)

# ── 1. Auto-find CSV files ────────────────────────────────────
csv_files = glob.glob("**/*.csv", recursive=True)
print(f"\n[+] CSV files found: {csv_files}")

if not csv_files:
    print("[-] No CSV found. Creating sample data for demo...")
    from sklearn.datasets import fetch_20newsgroups
    cats = ['talk.politics.misc', 'sci.med']
    data = fetch_20newsgroups(subset='all', categories=cats)
    df = pd.DataFrame({'text': data.data, 'label': data.target})
    df['label'] = df['label'].map({0: 'FAKE', 1: 'REAL'})
    df.to_csv("sample_data.csv", index=False)
    csv_files = ["sample_data.csv"]
    print("[+] Sample dataset created: sample_data.csv")

# ── 2. Load Data ──────────────────────────────────────────────
df = pd.read_csv(csv_files[0])
print(f"\n[+] Loaded: {csv_files[0]}")
print(f"    Shape  : {df.shape}")
print(f"    Columns: {list(df.columns)}")
print(f"    Sample :\n{df.head(3)}")

# ── 3. Auto-detect text + label columns ──────────────────────
text_col   = next((c for c in df.columns if c.lower() in ['text','title','content','news','body']), df.columns[0])
label_col  = next((c for c in df.columns if c.lower() in ['label','class','target','fake','category']), df.columns[-1])

print(f"\n[+] Using → text: '{text_col}' | label: '{label_col}'")
print(f"    Label distribution:\n{df[label_col].value_counts()}")

# ── 4. Preprocess ─────────────────────────────────────────────
df.dropna(subset=[text_col, label_col], inplace=True)
X = df[text_col].astype(str)
y = df[label_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

tfidf = TfidfVectorizer(stop_words='english', max_df=0.7, max_features=10000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

# ── 5. Train & Evaluate Multiple Models ──────────────────────
models = {
    "Passive Aggressive": PassiveAggressiveClassifier(max_iter=50),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB()
}

results = []
print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

best_model, best_acc, best_preds = None, 0, None

for name, model in models.items():
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)

    acc  = accuracy_score(y_test, preds)
    f1   = f1_score(y_test, preds, average='weighted')
    prec = precision_score(y_test, preds, average='weighted', zero_division=0)
    rec  = recall_score(y_test, preds, average='weighted')

    results.append({"Model": name, "Accuracy": round(acc,4),
                    "F1": round(f1,4), "Precision": round(prec,4), "Recall": round(rec,4)})

    print(f"\n>> {name}")
    print(f"   Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"   F1 Score  : {f1:.4f}")
    print(f"   Precision : {prec:.4f}")
    print(f"   Recall    : {rec:.4f}")
    print(f"\n   Classification Report:\n{classification_report(y_test, preds)}")

    if acc > best_acc:
        best_acc, best_model, best_preds = acc, name, preds

# ── 6. Summary Table ──────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
summary = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
print(summary.to_string(index=False))
summary.to_csv("evaluation_results.csv", index=False)
print("\n[+] Results saved to evaluation_results.csv")

# ── 7. Confusion Matrix Plot ──────────────────────────────────
cm = confusion_matrix(y_test, best_preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y_test),
            yticklabels=np.unique(y_test))
plt.title(f'Confusion Matrix — {best_model} (Best Model)')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("[+] Confusion matrix saved to confusion_matrix.png")

# ── 8. Accuracy Bar Chart ─────────────────────────────────────
plt.figure(figsize=(8,4))
colors = ['#4CAF50' if r['Accuracy'] == summary['Accuracy'].max() else '#2196F3'
          for _, r in summary.iterrows()]
bars = plt.bar(summary['Model'], summary['Accuracy'], color=colors, edgecolor='black')
plt.ylim(0, 1.1)
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
for bar, val in zip(bars, summary['Accuracy']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val*100:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=150)
print("[+] Accuracy chart saved to accuracy_comparison.png")

print("\n" + "=" * 60)
print(f"  BEST MODEL : {best_model}")
print(f"  ACCURACY   : {best_acc*100:.2f}%")
print("=" * 60)
