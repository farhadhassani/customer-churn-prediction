"""
Retention strategy utilities that build on top of the trained models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_and_preprocess_data, load_raw_data
from src.explainability import explain_single_customer


def classify_churn_risk(churn_probability: float) -> str:
    thresholds = config.CHURN_PROB_THRESHOLDS
    if churn_probability >= thresholds["high"]:
        return "high"
    if churn_probability >= thresholds["medium"]:
        return "medium"
    return "low"


def _map_shap_to_actions(shap_drivers: Dict[str, Dict[str, float]]) -> List[str]:
    """
    Map SHAP drivers to specific retention actions.

    Args:
        shap_drivers: Dictionary with 'positive' and 'negative' contributors
            from explain_single_customer()

    Returns:
        List of recommended actions based on SHAP drivers
    """
    actions = []
    positive_drivers = shap_drivers.get("positive", {})
    negative_drivers = shap_drivers.get("negative", {})

    # Map positive contributors (risk factors) to actions
    for feature, value in positive_drivers.items():
        feature_lower = feature.lower()

        # Tenure-related risk factors
        if "tenure" in feature_lower and value > 0.1:
            actions.append("onboarding_campaign")
            actions.append("loyalty_program_intro")

        # Engagement-related risk factors
        if any(
            term in feature_lower
            for term in ["active", "engagement", "activity", "usage"]
        ):
            if "isactive" in feature_lower or "active" in feature_lower:
                actions.append("engagement_campaign")
                actions.append("product_usage_training")

        # Financial risk factors
        if any(term in feature_lower for term in ["fee", "charge", "cost", "price"]):
            actions.append("fee_waiver")
            actions.append("financial_relief_program")

        if "credit" in feature_lower and "score" in feature_lower:
            if value > 0.1:  # Low credit score driving churn
                actions.append("credit_improvement_program")
                actions.append("tailored_financial_products")

        # Balance-related
        if "balance" in feature_lower:
            if value > 0.1:  # Low balance driving churn
                actions.append("account_benefits")
                actions.append("minimum_balance_waiver")

        # Product-related
        if "product" in feature_lower or "service" in feature_lower:
            if value > 0.1:  # Few products driving churn
                actions.append("product_bundle_offer")
                actions.append("cross_sell_campaign")

    # Map negative contributors (protective factors) - reinforce these
    for feature, value in negative_drivers.items():
        feature_lower = feature.lower()

        if "tenure" in feature_lower and value < -0.1:
            # Long tenure is protective - reinforce with loyalty rewards
            actions.append("loyalty_rewards")
            actions.append("vip_status")

        if "product" in feature_lower and value < -0.1:
            # Multiple products are protective - offer additional products
            actions.append("product_expansion_offer")

    return list(set(actions))  # Remove duplicates


def generate_retention_recommendations(
    churn_prob: float,
    customer_features: Optional[Dict] = None,
    shap_drivers: Optional[Dict[str, Dict[str, float]]] = None,
    model=None,
    x_processed: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Generate retention recommendations based on churn probability and SHAP drivers.

    Args:
        churn_prob: Predicted churn probability
        customer_features: Raw customer features (optional)
        shap_drivers: Pre-computed SHAP drivers (optional)
        model: Trained model (required if shap_drivers not provided)
        x_processed: Processed feature vector (required if shap_drivers not provided)
        feature_names: Feature names (required if shap_drivers not provided)

    Returns:
        Dictionary with risk level, recommendations, and SHAP insights
    """
    risk_level = classify_churn_risk(churn_prob)
    # Map risk level to config key (high -> high_risk, etc.)
    strategy_key = f"{risk_level}_risk"
    strategy = config.RETENTION_STRATEGIES[strategy_key]

    recommendations = {
        "risk_level": risk_level,
        "churn_probability": float(churn_prob),
        "intervention_urgency": strategy["intervention"],
        "recommended_actions": list(strategy["offers"]),
        "priority": strategy["priority"],
    }

    # Compute SHAP drivers if not provided
    if shap_drivers is None:
        if model is not None and x_processed is not None and feature_names is not None:
            try:
                shap_drivers = explain_single_customer(
                    model, x_processed, feature_names, top_n=3
                )
            except Exception as e:
                print(f"Warning: Could not compute SHAP drivers: {e}")
                shap_drivers = None
        else:
            shap_drivers = None

    # Add SHAP-based recommendations
    if shap_drivers:
        shap_actions = _map_shap_to_actions(shap_drivers)
        recommendations["recommended_actions"].extend(shap_actions)
        recommendations["shap_drivers"] = {
            "top_risk_factors": shap_drivers.get("positive", {}),
            "top_protective_factors": {
                k: abs(v) for k, v in shap_drivers.get("negative", {}).items()
            },
        }

    # Legacy feature-based recommendations
    customer_features = customer_features or {}
    if customer_features.get("IsActiveMember") == 0:
        if "engagement_campaign" not in recommendations["recommended_actions"]:
            recommendations["recommended_actions"].append("engagement_campaign")
    if customer_features.get("NumOfProducts", 2) < 2:
        if "product_bundle_offer" not in recommendations["recommended_actions"]:
            recommendations["recommended_actions"].append("product_bundle_offer")
    if customer_features.get("Balance", 1001) < 1000:
        if "account_benefits" not in recommendations["recommended_actions"]:
            recommendations["recommended_actions"].append("account_benefits")

    # Remove duplicates while preserving order
    seen = set()
    unique_actions = []
    for action in recommendations["recommended_actions"]:
        if action not in seen:
            seen.add(action)
            unique_actions.append(action)
    recommendations["recommended_actions"] = unique_actions

    return recommendations


def analyze_customer_segments(
    df: pd.DataFrame, predictions_df: pd.DataFrame
) -> Dict[str, object]:
    analysis_df = df.join(
        predictions_df.set_index("customer_index"),
        how="inner",
    )

    segment_analysis: Dict[str, object] = {}

    if "IsActiveMember" in analysis_df.columns:
        active_seg = (
            analysis_df.groupby("IsActiveMember")
            .agg(
                churn_probability_mean=("churn_probability", "mean"),
                count=("churn_probability", "size"),
                high_risk=("risk_level", lambda x: (x == "high").sum()),
            )
            .to_dict(orient="index")
        )
        segment_analysis["by_active_member"] = {
            str(int(k)): {
                "avg_churn_prob": float(v["churn_probability_mean"]),
                "count": int(v["count"]),
                "high_risk_count": int(v["high_risk"]),
            }
            for k, v in active_seg.items()
        }

    if "NumOfProducts" in analysis_df.columns:
        product_seg = (
            analysis_df.groupby("NumOfProducts")
            .agg(
                avg_churn_prob=("churn_probability", "mean"),
                count=("churn_probability", "size"),
            )
            .to_dict(orient="index")
        )
        segment_analysis["by_products"] = {
            str(int(k)): {
                "avg_churn_prob": float(v["avg_churn_prob"]),
                "count": int(v["count"]),
            }
            for k, v in product_seg.items()
        }

    return segment_analysis


def calculate_business_value(
    df: pd.DataFrame, predictions_df: pd.DataFrame
) -> Dict[str, float]:
    analysis_df = df.join(
        predictions_df.set_index("customer_index"),
        how="inner",
    )

    avg_salary = analysis_df.get("EstimatedSalary", pd.Series([10000])).mean()
    annual_value = float(avg_salary * 0.10)

    counts = analysis_df["risk_level"].value_counts()
    high = int(counts.get("high", 0))
    medium = int(counts.get("medium", 0))
    low = int(counts.get("low", 0))

    high_value = high * annual_value
    medium_value = medium * annual_value
    saved_value = high_value * 0.5 + medium_value * 0.3
    engaged_customers = max(high + medium, 1)

    return {
        "total_customers": int(len(analysis_df)),
        "high_risk_customers": high,
        "medium_risk_customers": medium,
        "low_risk_customers": low,
        "annual_value_per_customer": annual_value,
        "high_risk_total_value": high_value,
        "medium_risk_total_value": medium_value,
        "potential_saved_value": saved_value,
        "retention_roi": saved_value / engaged_customers * 10,
    }


def convert_to_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    return obj


def main() -> None:
    print("=" * 80)
    print("Retention Strategy Analysis")
    print("=" * 80)

    dataset = load_and_preprocess_data()
    raw_df = load_raw_data()

    X_all_raw = pd.concat(
        [dataset.raw_splits.X_train, dataset.raw_splits.X_test],
        axis=0,
    ).sort_index()
    raw_df = raw_df.loc[X_all_raw.index]
    meta = joblib.load(Path(config.MODELS_DIR) / "feature_metadata.pkl")
    align_cols = meta["raw_feature_names"]
    for col in align_cols:
        if col not in X_all_raw.columns:
            X_all_raw[col] = np.nan
    X_all_raw = X_all_raw[align_cols]

    preprocessor = joblib.load(Path(config.MODELS_DIR) / "preprocessor.pkl")
    primary_model = joblib.load(
        Path(config.MODELS_DIR) / f"{config.PRIMARY_MODEL_NAME}_model.pkl"
    )

    X_all_processed = preprocessor.transform(X_all_raw)
    churn_probs = primary_model.predict_proba(X_all_processed)[:, 1]

    predictions_df = pd.DataFrame(
        {
            "customer_index": X_all_raw.index,
            "churn_probability": churn_probs,
            "risk_level": [classify_churn_risk(p) for p in churn_probs],
        }
    )

    high_risk = predictions_df[predictions_df["risk_level"] == "high"].head(10)
    recommendations = []
    for _, row in high_risk.iterrows():
        rec = generate_retention_recommendations(row["churn_probability"])
        rec["customer_index"] = int(row["customer_index"])
        recommendations.append(rec)

    segment_analysis = analyze_customer_segments(raw_df, predictions_df)
    business_value = calculate_business_value(raw_df, predictions_df)

    results_dir = Path(config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)

    predictions_df.to_csv(results_dir / "churn_predictions.csv", index=False)
    with open(
        results_dir / "retention_recommendations.json", "w", encoding="utf-8"
    ) as fp:
        json.dump(convert_to_serializable(recommendations), fp, indent=2)
    with open(results_dir / "segment_analysis.json", "w", encoding="utf-8") as fp:
        json.dump(convert_to_serializable(segment_analysis), fp, indent=2)
    with open(results_dir / "business_value.json", "w", encoding="utf-8") as fp:
        json.dump(convert_to_serializable(business_value), fp, indent=2)

    print("High risk customers analysed:", business_value["high_risk_customers"])
    print("Potential saved value:", business_value["potential_saved_value"])
    print("=" * 80)


if __name__ == "__main__":
    main()
