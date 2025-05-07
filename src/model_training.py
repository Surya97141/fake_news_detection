import os
import joblib
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE  # Import SMOTE for class balancing
import numpy as np

# Get absolute path of the script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")  # Adjust path for dataset access

# Check if dataset files exist
fake_data_path = os.path.join(DATA_DIR, "Fake.csv")
true_data_path = os.path.join(DATA_DIR, "True.csv")

if not os.path.exists(fake_data_path) or not os.path.exists(true_data_path):
    raise FileNotFoundError("❌ Missing dataset files! Ensure Fake.csv & True.csv exist in /data.")

print("🔄 Loading dataset...")

# Load the dataset
fake_data = pd.read_csv(fake_data_path).dropna(subset=['text'])
true_data = pd.read_csv(true_data_path).dropna(subset=['text'])

print("✅ Fake & True news datasets loaded successfully.")

# Add labels
fake_data['label'] = 1  # Fake news
true_data['label'] = 0  # Real news

# Class distribution check
print("📊 Class distribution before balancing:", pd.concat([fake_data, true_data])['label'].value_counts())

# Combine and shuffle dataset
data = pd.concat([fake_data[['text', 'label']], true_data[['text', 'label']]]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"✅ Combined dataset created. Total samples: {len(data)}")

# Improved text preprocessing
def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters & numbers
    text = text.lower()
    return text

data['text'] = data['text'].apply(clean_text)

print("🔄 Preprocessing text...")

# Split features & labels
X = data['text']
y = data['label']

# Vectorization (TF-IDF) with optimized parameters
vectorizer = TfidfVectorizer(stop_words='english', max_features=12000, ngram_range=(2,3), min_df=5, max_df=0.8, sublinear_tf=True, strip_accents="unicode")  
X_vectorized = vectorizer.fit_transform(X)

# Apply SMOTE to balance classes
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_vectorized, y)

# Split into training & testing sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.4, stratify=y_resampled, random_state=42)

print(f"✅ Train/Test Split Complete: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples")

# Train model with improved classification balance
model = XGBClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.005,  
    reg_alpha=4, reg_lambda=4, scale_pos_weight=0.5,  # Slightly favor fake news classification
    eval_metric="logloss",
    n_jobs=-1, verbosity=1
)

# Implement validation monitoring correctly
eval_set = [(X_train, y_train), (X_test, y_test)]
model.fit(X_train, y_train, eval_set=eval_set, verbose=True)

print("🔄 Training model... (Parallel Processing Enabled)")

# Evaluate model performance with cross-validation
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

print(f"📊 Training Accuracy: {train_acc:.2f}")
print(f"📊 Test Accuracy: {test_acc:.2f}")
print(f"📊 Cross-Validation Accuracy (avg): {cv_scores.mean():.2f}")

# Save model & vectorizer
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, os.path.join(MODEL_DIR, "fake_news_detector_model.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))

print("✅ Model training completed and saved successfully.")

# 🔍 **Check Feature Importance**
feature_names = np.array(vectorizer.get_feature_names_out())
top_n = 20
fake_class_index = np.argsort(model.feature_importances_)[-top_n:]
print("🔹 Most Influential Words for Fake News:", feature_names[fake_class_index])

# 🔄 **Test a sample prediction with probability scores**
sample_texts = [
    "Government announces new economic policy.",  # Real
    "Aliens spotted in downtown New York!",  # Fake
    "Major financial crisis strikes Europe!",  # Could be real or fake
    "NASA astronauts land on Mars successfully!",  # Real
    "BREAKING: Secret government project uncovered!",  # Fake
    "World leaders sign historic climate deal!",  # Real
    "New AI breakthrough promises cure for cancer!",  # Real
    "Massive data leak exposes billions of accounts!",  # Could be real or fake
    "Apple releases new iPhone with AI-powered features!",  # Real
    "Deepfake technology causes panic among political analysts!",  # Fake
    "Celebrity scandal shocks Hollywood insiders!",  # Fake
    "Study finds potential cure for Alzheimer's disease!",  # Real
]

transformed_texts = vectorizer.transform(sample_texts)
predictions = model.predict(transformed_texts)
prediction_probs = model.predict_proba(transformed_texts)

labels = ["Real" if pred == 0 else "Fake" for pred in predictions]

# Print detailed probabilities
for text, label, prob in zip(sample_texts, labels, prediction_probs):
    print(f"🔹 Prediction: {text} → {label} (Confidence: Real={prob[0]:.2f}, Fake={prob[1]:.2f})")