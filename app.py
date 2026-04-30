from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "fraud_model.pkl"
FEATURES_PATH = PROJECT_ROOT / "model" / "features.json"

app = Flask(__name__)
CORS(app)

model = None
feature_columns: list[str] = []
startup_error: str | None = None


# 🔹 Load feature column order
def load_feature_columns() -> list[str]:
    with FEATURES_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict) and isinstance(data.get("feature_columns"), list):
        return data["feature_columns"]

    raise ValueError("features.json must contain a list of feature names.")


# 🔹 Load model + features
def load_artifacts():
    global model, feature_columns

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run training first.")

    if not FEATURES_PATH.exists():
        raise FileNotFoundError("features.json not found.")

    model = joblib.load(MODEL_PATH)
    feature_columns = load_feature_columns()


# Load on startup
try:
    load_artifacts()
except Exception as e:
    startup_error = str(e)


# 🔹 Home route
@app.get("/")
def home():
    return jsonify({
        "message": "Fraud detection API running",
        "model_loaded": startup_error is None,
        "feature_count": len(feature_columns),
        "error": startup_error
    })


# 🔹 Health check
@app.get("/health")
def health():
    return jsonify({
        "status": "ok" if startup_error is None else "error",
        "model_loaded": startup_error is None
    })


# 🔥 MAIN PREDICTION ROUTE (FIXED)
@app.post("/predict")
def predict():
    if startup_error is not None:
        return jsonify({
            "error": "Model not loaded",
            "details": startup_error
        }), 500

    data = request.get_json(silent=True)
    print("Incoming request:", request.get_json())

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON"}), 400

    features = data.get("features")

    # ✅ FIX: ensure it's a list
    if not isinstance(features, list):
        return jsonify({"error": "The 'features' field must be a JSON array."}), 400

    # ✅ FIX: length check
    if len(features) != len(feature_columns):
        return jsonify({
            "error": "Feature count mismatch",
            "expected": len(feature_columns),
            "received": len(features),
            "feature_order": feature_columns
        }), 400

    try:
        # Convert to float
        values = [float(x) for x in features]

        # Create DataFrame in correct order
        input_df = pd.DataFrame([values], columns=feature_columns)

        # Predict
        prediction = int(model.predict(input_df)[0])

        # Probability (important for UI)
        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(input_df)[0][1])

        return jsonify({
            "prediction": prediction,
            "probability": probability
        })

    except ValueError:
        return jsonify({"error": "All values must be numeric"}), 400

    except Exception as e:
        return jsonify({
            "error": "Prediction failed",
            "details": str(e)
        }), 500


# 🔹 Run server
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,   # ✅ fixed port
        debug=True
    )