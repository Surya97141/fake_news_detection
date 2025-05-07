# ================================
# main.py
# ================================

from src.data_preprocessing import load_and_preprocess
from src.model_training import train_model
from src.evaluation_and_deployment import evaluate_and_save, predict_news

# Load and Preprocess Data
X_train, X_test, y_train, y_test = load_and_preprocess()

# Train the Model
model = train_model(X_train, y_train)

# Evaluate and Save the Model
evaluate_and_save(model, X_test, y_test)

# Test Prediction
print(predict_news("The government has launched a new policy for education."))
