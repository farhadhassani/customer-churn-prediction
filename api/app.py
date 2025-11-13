"""
REST API for serving churn predictions and retention recommendations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parents[2]
import sys

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src import config
from src.explainability import explain_single_customer
from src.retention_strategies import generate_retention_recommendations

app = Flask(__name__)
CORS(app)

MODELS_DIR = Path(config.MODELS_DIR)

preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
feature_metadata = joblib.load(MODELS_DIR / "feature_metadata.pkl")
primary_model = joblib.load(MODELS_DIR / f"{config.PRIMARY_MODEL_NAME}_model.pkl")

stacked_models: Dict[str, object] = {}
for name in ("logistic_regression", "random_forest", "xgboost"):
    path = MODELS_DIR / f"{name}.pkl"
    if path.exists():
        stacked_models[name] = joblib.load(path)

shap_model = stacked_models.get("xgboost", primary_model)


def _align_features(customer_df: pd.DataFrame) -> pd.DataFrame:
    expected = feature_metadata["raw_feature_names"]
    for col in expected:
        if col not in customer_df.columns:
            customer_df[col] = np.nan
    return customer_df[expected]


def _score_customer(payload: Dict, include_drivers: bool = False) -> Dict[str, object]:
    customer_df = pd.DataFrame([payload])
    aligned_df = _align_features(customer_df)
    transformed = preprocessor.transform(aligned_df)

    churn_prob = float(primary_model.predict_proba(transformed)[0, 1])

    thresholds = config.CHURN_PROB_THRESHOLDS
    if churn_prob >= thresholds["high"]:
        risk = "high"
    elif churn_prob >= thresholds["medium"]:
        risk = "medium"
    else:
        risk = "low"

    response: Dict[str, object] = {
        "churn_probability": churn_prob,
        "churn_risk_band": risk,
    }

    if include_drivers and shap_model:
        try:
            drivers = explain_single_customer(
                shap_model,
                np.asarray(transformed[0]),
                feature_metadata["preprocessed_feature_names"],
            )
            response["top_drivers"] = drivers
        except Exception:
            # Fallback silently if SHAP cannot be computed for the model type
            response["top_drivers"] = None

    return response


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "primary_model": config.PRIMARY_MODEL_NAME})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json() or {}
    if not payload:
        return jsonify({"error": "Request body is empty"}), 400

    try:
        prediction = _score_customer(payload, include_drivers=True)

        # Get SHAP drivers if available
        shap_drivers = prediction.get("top_drivers")

        # Prepare processed features for retention recommendations
        customer_df = pd.DataFrame([payload])
        aligned_df = _align_features(customer_df)
        transformed = preprocessor.transform(aligned_df)

        recommendations = generate_retention_recommendations(
            prediction["churn_probability"],
            customer_features=payload,
            shap_drivers=shap_drivers,
            model=shap_model if shap_drivers is None else None,
            x_processed=transformed[0] if shap_drivers is None else None,
            feature_names=(
                feature_metadata["preprocessed_feature_names"]
                if shap_drivers is None
                else None
            ),
        )
        prediction["retention_recommendations"] = recommendations
        return jsonify(prediction)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/recommendation", methods=["POST"])
def recommendation():
    payload = request.get_json() or {}
    customer = payload.get("customer")
    if not customer:
        return jsonify({"error": "Missing 'customer' object in payload"}), 400

    try:
        prediction = _score_customer(customer, include_drivers=True)

        # Get SHAP drivers
        shap_drivers = prediction.get("top_drivers")

        # Prepare processed features
        customer_df = pd.DataFrame([customer])
        aligned_df = _align_features(customer_df)
        transformed = preprocessor.transform(aligned_df)

        actions = generate_retention_recommendations(
            prediction["churn_probability"],
            customer_features=customer,
            shap_drivers=shap_drivers,
            model=shap_model if shap_drivers is None else None,
            x_processed=transformed[0] if shap_drivers is None else None,
            feature_names=(
                feature_metadata["preprocessed_feature_names"]
                if shap_drivers is None
                else None
            ),
        )
        return jsonify(
            {
                "churn_probability": prediction["churn_probability"],
                "churn_risk_band": prediction["churn_risk_band"],
                "retention_actions": actions,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
