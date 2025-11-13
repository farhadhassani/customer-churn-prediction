"""
Training workflow for churn prediction models with stacking ensemble.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.data_loader import (
    apply_smote,
    load_and_preprocess_data,
    summarize_class_balance,
)
from src.models import (
    get_logreg_model,
    get_stacking_model,
    get_xgb_model,
    get_rf_model,
    tune_model,
)


def ensure_directories() -> None:
    Path(config.MODELS_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.RESULTS_DIR).mkdir(parents=True, exist_ok=True)


def evaluate_on_holdout(
    model, X_test: np.ndarray, y_test: np.ndarray
) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "recall_churn": recall_score(y_test, y_pred),
        "precision_churn": precision_score(y_test, y_pred),
        "f1_churn": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    return metrics


def main() -> None:
    ensure_directories()

    print("=" * 80)
    print("Customer Churn Prediction – Training Pipeline")
    print("=" * 80)

    dataset = load_and_preprocess_data()
    print(
        f"Training samples: {dataset.X_train.shape[0]}, Test samples: {dataset.X_test.shape[0]}"
    )
    print("Class balance (train):", summarize_class_balance(dataset.y_train))

    X_train_res, y_train_res = apply_smote(dataset.X_train, dataset.y_train)
    if config.USE_SMOTE:
        print("Class balance (train + SMOTE):", summarize_class_balance(y_train_res))

    logreg_model = get_logreg_model()
    logreg_model.fit(X_train_res, y_train_res)

    print("\nTuning Random Forest...")
    tuned_rf, rf_params = tune_model("random_forest", X_train_res, y_train_res)

    print("\nTuning XGBoost...")
    tuned_xgb, xgb_params = tune_model("xgboost", X_train_res, y_train_res)

    rf_final = get_rf_model().set_params(**rf_params)
    rf_final.fit(X_train_res, y_train_res)

    xgb_final = get_xgb_model().set_params(**xgb_params)
    xgb_final.fit(X_train_res, y_train_res)

    stacking_base_estimators = {
        "logreg": get_logreg_model(),
        "random_forest": get_rf_model().set_params(**rf_params),
        "xgboost": get_xgb_model().set_params(**xgb_params),
    }
    stacking_model = get_stacking_model(stacking_base_estimators)
    stacking_model.fit(X_train_res, y_train_res)

    metrics_summary: Dict[str, Dict[str, float]] = {
        "logistic_regression": evaluate_on_holdout(
            logreg_model, dataset.X_test, dataset.y_test
        ),
        "random_forest": evaluate_on_holdout(rf_final, dataset.X_test, dataset.y_test),
        "xgboost": evaluate_on_holdout(xgb_final, dataset.X_test, dataset.y_test),
        config.PRIMARY_MODEL_NAME: evaluate_on_holdout(
            stacking_model, dataset.X_test, dataset.y_test
        ),
    }

    print("\nHoldout Performance (focus on churn=1):")
    for name, metrics in metrics_summary.items():
        print(
            f"  {name}: Recall={metrics['recall_churn']:.3f}, F1={metrics['f1_churn']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}"
        )

    artifact_paths = {
        "logistic_regression": Path(config.MODELS_DIR) / "logistic_regression.pkl",
        "random_forest": Path(config.MODELS_DIR) / "random_forest.pkl",
        "xgboost": Path(config.MODELS_DIR) / "xgboost.pkl",
        config.PRIMARY_MODEL_NAME: Path(config.MODELS_DIR)
        / f"{config.PRIMARY_MODEL_NAME}_model.pkl",
        "preprocessor": Path(config.MODELS_DIR) / "preprocessor.pkl",
        "feature_metadata": Path(config.MODELS_DIR) / "feature_metadata.pkl",
    }

    joblib.dump(logreg_model, artifact_paths["logistic_regression"])
    joblib.dump(rf_final, artifact_paths["random_forest"])
    joblib.dump(xgb_final, artifact_paths["xgboost"])
    joblib.dump(stacking_model, artifact_paths[config.PRIMARY_MODEL_NAME])
    joblib.dump(dataset.preprocessor, artifact_paths["preprocessor"])

    feature_metadata = {
        "raw_feature_names": dataset.raw_splits.X_train.columns.tolist(),
        "preprocessed_feature_names": list(dataset.feature_names),
        "target_column": dataset.raw_splits.target_col,
    }
    joblib.dump(feature_metadata, artifact_paths["feature_metadata"])

    training_report = {
        "rf_best_params": rf_params,
        "xgb_best_params": xgb_params,
        "metrics": metrics_summary,
        "use_smote": config.USE_SMOTE,
    }
    with open(
        Path(config.RESULTS_DIR) / "training_summary.json", "w", encoding="utf-8"
    ) as fp:
        json.dump(training_report, fp, indent=2)

    print("\nTraining summary saved to results/training_summary.json")
    print(f"Primary model saved to {artifact_paths[config.PRIMARY_MODEL_NAME]}")
    print("=" * 80)


if __name__ == "__main__":
    main()
