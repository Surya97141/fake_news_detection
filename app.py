from flask import Flask, request, render_template, jsonify
import joblib
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier  # Using RandomForest instead of Logistic Regression
from sklearn.model_selection import train_test_split
import re
import nltk
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')

app = Flask(__name__)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fake_news_detector_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")

# Ensure dataset files exist before training
DATA_PATH_FAKE = os.path.join(BASE_DIR, "data", "Fake.csv")
DATA_PATH_TRUE = os.path.join(BASE_DIR, "data", "True.csv")

if not os.path.exists(DATA_PATH_FAKE) or not os.path.exists(DATA_PATH_TRUE):
    print(f"❌ Missing dataset files! Expected in: {BASE_DIR}/data")
    exit(1)

# Train the model ONLY if files don't exist
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    print("🔄 Training model since saved files are missing...")

    try:
        # Load dataset
        fake_data = pd.read_csv(DATA_PATH_FAKE)
        true_data = pd.read_csv(DATA_PATH_TRUE)

        # Label data
        fake_data['label'] = 1
        true_data['label'] = 0

        # Balance dataset size
        min_size = min(len(fake_data), len(true_data))
        fake_data = fake_data.sample(min_size, random_state=42)
        true_data = true_data.sample(min_size, random_state=42)

        # Combine datasets
        data = pd.concat([fake_data[['text', 'label']], true_data[['text', 'label']]])

        # Ensure data isn't empty
        if data.empty:
            print("❌ Error: Dataset is empty!")
            exit(1)

        # Clean and preprocess text
        lemmatizer = WordNetLemmatizer()

        def clean_text(text):
            text = re.sub(r'http\S+', '', text)  # Remove links
            text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove punctuation
            text = text.lower()
            text = ' '.join([lemmatizer.lemmatize(word) for word in text.split()])
            return text

        data['text'] = data['text'].apply(clean_text)

        # Train model
        X = data['text']
        y = data['label']
        vectorizer = TfidfVectorizer(stop_words='english')
        X_vectorized = vectorizer.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Save trained model & vectorizer
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)
        
        print(f"✅ Model & vectorizer saved.")
        print(f"📊 Training Accuracy: {model.score(X_train, y_train):.2f}")
        print(f"📊 Test Accuracy: {model.score(X_test, y_test):.2f}")

    except Exception as e:
        print(f"❌ Error training model: {str(e)}")
        exit(1)

# Load trained model & vectorizer
model, vectorizer = None, None
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
except Exception as e:
    print(f"❌ Error loading model files: {str(e)}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API to get prediction from the model"""
    if not model or not vectorizer:
        return jsonify({"error": "Model or vectorizer not loaded"}), 500

    try:
        data = request.json  # Correct JSON parsing
        if not data or "text" not in data:
            return jsonify({"error": "Invalid request, send JSON with 'text' key"}), 400
        
        text = data["text"].strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        transformed_text = vectorizer.transform([text])
        result = model.predict(transformed_text)[0]
        prediction = 'Fake' if result == 1 else 'Real'

        return jsonify({"prediction": prediction}), 200

    except Exception as e:
        return jsonify({"error": f"Error processing input: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=False)