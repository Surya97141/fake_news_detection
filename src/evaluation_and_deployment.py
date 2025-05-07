# ================================
# src/evaluation_and_deployment.py
# ================================
from sklearn.metrics import classification_report, accuracy_score
import joblib

def evaluate_and_save(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("Model Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    joblib.dump(model, './models/fake_news_detector_model.pkl')
    print("Model saved as fake_news_detector_model.pkl")

def predict_news(text):
    model = joblib.load('./models/fake_news_detector_model.pkl')
    prediction = model.predict([text])
    return 'Real' if prediction[0] == 1 else 'Fake'
