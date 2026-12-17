
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained Random Forest model
model = joblib.load("models/best_fraud_model.pkl")


# Home Route
@app.route('/')
def home():
    return jsonify({
        "message": "Fraud Detection API is running!"
    })


# Fraud Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    data = request.get_json()

    # Validate input
    if not data:
        return jsonify({
            "error": "No transaction data provided"
        }), 400

    if len(data) != 30:
        return jsonify({
            "error": "Exactly 30 transaction features are required"
        }), 400

    try:
        # Convert input into DataFrame
        transaction = pd.DataFrame([data])

        # Check required features
        if set(transaction.columns) != set(model.feature_names_in_):
            return jsonify({
                "error": "Invalid transaction features"
            }), 400

        transaction = transaction[model.feature_names_in_]

        # Predict fraud
        prediction = model.predict(transaction)[0]

        probability = model.predict_proba(transaction)[0][1]

        # Risk classification
        if probability < 0.30:
            risk = "Low Risk"

        elif probability < 0.70:
            risk = "Medium Risk"

        else:
            risk = "High Risk"

        return jsonify({
            "prediction": "Fraud" if prediction == 1 else "Genuine",
            "fraud_probability": round(float(probability) * 100, 2),
            "risk_level": risk
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


# Run Flask Application
if __name__ == '__main__':
    import os

    app.run(
        host='0.0.0.0',
        port=int(os.environ.get('PORT', 5000)),
        debug=False
    )
