"""
Evaluation pipeline for the trained churn models and stacking ensemble.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.calibration import (
    assess_calibration_quality,
    calibrate_model,
    plot_calibration_curve,
    print_calibration_summary,
)
from src.data_loader import load_and_preprocess_data
from src.explainability import compute_global_shap, compute_segment_shap
from src.feature_selection import compute_feature_importance_comparison
from src.fairness import compute_fairness_summary
from src.visualize import (
    plot_tenure_hist_by_churn,
    plot_category_stacked_100,
    plot_churn_rate_by_category,
    plot_churn_reason_distribution,
)


def _ensure_results_dir() -> Path:
    results_dir = Path(config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def _load_artifacts() -> Tuple[object, Dict[str, object], Dict[str, object]]:
    """Load preprocessor, primary model, and supporting models from disk."""
    models_dir = Path(config.MODELS_DIR)

    preprocessor = joblib.load(models_dir / "preprocessor.pkl")
    feature_metadata = joblib.load(models_dir / "feature_metadata.pkl")

    primary_model_path = models_dir / f"{config.PRIMARY_MODEL_NAME}_model.pkl"
    if not primary_model_path.exists():
        raise FileNotFoundError(f"Primary model not found at {primary_model_path}")
    primary_model = joblib.load(primary_model_path)

    individual_models = {}
    for name in ("logistic_regression", "random_forest", "xgboost"):
        path = models_dir / f"{name}.pkl"
        if path.exists():
            individual_models[name] = joblib.load(path)

    return (
        preprocessor,
        feature_metadata,
        {"primary": primary_model, **individual_models},
    )


def _prepare_test_data(
    preprocessor, feature_metadata
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    dataset = load_and_preprocess_data()
    X_test_raw = dataset.raw_splits.X_test.copy()
    y_test = dataset.y_test

    # Align columns (handle missing inputs gracefully)
    expected_columns = feature_metadata["raw_feature_names"]
    missing_cols = set(expected_columns) - set(X_test_raw.columns)
    for col in missing_cols:
        X_test_raw[col] = np.nan
    X_test_raw = X_test_raw[expected_columns]

    X_test_processed = preprocessor.transform(X_test_raw)
    return X_test_processed, y_test, X_test_raw


def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall_churn": recall_score(y_true, y_pred),
        "precision_churn": precision_score(y_true, y_pred),
        "f1_churn": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def _plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    classes = ["Retained", "Churn"]
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_curves(y_true: np.ndarray, y_prob: np.ndarray, results_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, label=f"ROC AUC = {roc_auc_score(y_true, y_prob):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "roc_curve.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        recall,
        precision,
        label=f"PR AUC = {average_precision_score(y_true, y_prob):.3f}",
    )
    ax.set_title("Precision-Recall Curve (Churn=1)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "pr_curve.png")
    plt.close(fig)


def _compute_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c_fn: float = config.COST_FALSE_NEGATIVE,
    c_fp: float = config.COST_FALSE_POSITIVE,
) -> float:
    """
    Compute expected cost per customer using cost matrix.

    Cost = C_FN * FN + C_FP * FP
    where FN = False Negatives (missed churners)
          FP = False Positives (false alarms)

    Args:
        y_true: True labels
        y_pred: Predicted labels
        c_fn: Cost per false negative (missed churner)
        c_fp: Cost per false positive (false alarm)

    Returns:
        Expected cost per customer
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total_cost = c_fn * fn + c_fp * fp
    cost_per_customer = total_cost / len(y_true)
    return cost_per_customer


def _sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray = None,
    c_fn: float = None,
    c_fp: float = None,
) -> pd.DataFrame:
    """
    Sweep probability thresholds and compute metrics at each threshold.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities for churn=1
        thresholds: Array of thresholds to evaluate (default: 0.1 to 0.9)
        c_fn: Cost per false negative (default: from config)
        c_fp: Cost per false positive (default: from config)

    Returns:
        DataFrame with columns: threshold, recall, precision, f1, cost_per_customer
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.05)

    if c_fn is None:
        c_fn = config.COST_FALSE_NEGATIVE
    if c_fp is None:
        c_fp = config.COST_FALSE_POSITIVE

    results = []
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        recall = recall_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        cost = _compute_cost(y_true, y_pred, c_fn, c_fp)

        results.append(
            {
                "threshold": threshold,
                "recall": recall,
                "precision": precision,
                "f1": f1,
                "cost_per_customer": cost,
            }
        )

    return pd.DataFrame(results)


def _find_optimal_thresholds(
    threshold_df: pd.DataFrame,
) -> Dict[str, float]:
    """
    Find optimal thresholds for F1 and cost minimization.

    Returns:
        Dictionary with 'best_f1_threshold' and 'best_cost_threshold'
    """
    best_f1_idx = threshold_df["f1"].idxmax()
    best_cost_idx = threshold_df["cost_per_customer"].idxmin()

    return {
        "best_f1_threshold": float(threshold_df.loc[best_f1_idx, "threshold"]),
        "best_cost_threshold": float(threshold_df.loc[best_cost_idx, "threshold"]),
        "best_f1_value": float(threshold_df.loc[best_f1_idx, "f1"]),
        "best_f1_recall": float(threshold_df.loc[best_f1_idx, "recall"]),
        "best_f1_precision": float(threshold_df.loc[best_f1_idx, "precision"]),
        "best_cost_value": float(threshold_df.loc[best_cost_idx, "cost_per_customer"]),
        "best_cost_recall": float(threshold_df.loc[best_cost_idx, "recall"]),
        "best_cost_precision": float(threshold_df.loc[best_cost_idx, "precision"]),
        "best_cost_f1": float(threshold_df.loc[best_cost_idx, "f1"]),
    }


def _plot_threshold_analysis(
    threshold_df: pd.DataFrame, optimal_thresholds: Dict[str, float], results_dir: Path
) -> None:
    """Plot threshold vs metrics (recall, precision, F1, cost)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    thresholds = threshold_df["threshold"]

    # Recall
    axes[0, 0].plot(thresholds, threshold_df["recall"], label="Recall", color="blue")
    axes[0, 0].axvline(
        optimal_thresholds["best_f1_threshold"],
        color="green",
        linestyle="--",
        label=f"Best F1 ({optimal_thresholds['best_f1_threshold']:.2f})",
    )
    axes[0, 0].axvline(
        optimal_thresholds["best_cost_threshold"],
        color="red",
        linestyle="--",
        label=f"Best Cost ({optimal_thresholds['best_cost_threshold']:.2f})",
    )
    axes[0, 0].set_xlabel("Threshold")
    axes[0, 0].set_ylabel("Recall")
    axes[0, 0].set_title("Recall vs Threshold")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Precision
    axes[0, 1].plot(
        thresholds, threshold_df["precision"], label="Precision", color="orange"
    )
    axes[0, 1].axvline(
        optimal_thresholds["best_f1_threshold"],
        color="green",
        linestyle="--",
        label=f"Best F1 ({optimal_thresholds['best_f1_threshold']:.2f})",
    )
    axes[0, 1].axvline(
        optimal_thresholds["best_cost_threshold"],
        color="red",
        linestyle="--",
        label=f"Best Cost ({optimal_thresholds['best_cost_threshold']:.2f})",
    )
    axes[0, 1].set_xlabel("Threshold")
    axes[0, 1].set_ylabel("Precision")
    axes[0, 1].set_title("Precision vs Threshold")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # F1
    axes[1, 0].plot(thresholds, threshold_df["f1"], label="F1", color="green")
    axes[1, 0].axvline(
        optimal_thresholds["best_f1_threshold"],
        color="green",
        linestyle="--",
        label=f"Best F1 ({optimal_thresholds['best_f1_threshold']:.2f})",
    )
    axes[1, 0].axvline(
        optimal_thresholds["best_cost_threshold"],
        color="red",
        linestyle="--",
        label=f"Best Cost ({optimal_thresholds['best_cost_threshold']:.2f})",
    )
    axes[1, 0].set_xlabel("Threshold")
    axes[1, 0].set_ylabel("F1 Score")
    axes[1, 0].set_title("F1 Score vs Threshold")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Cost
    axes[1, 1].plot(
        thresholds,
        threshold_df["cost_per_customer"],
        label="Cost per Customer",
        color="red",
    )
    axes[1, 1].axvline(
        optimal_thresholds["best_f1_threshold"],
        color="green",
        linestyle="--",
        label=f"Best F1 ({optimal_thresholds['best_f1_threshold']:.2f})",
    )
    axes[1, 1].axvline(
        optimal_thresholds["best_cost_threshold"],
        color="red",
        linestyle="--",
        label=f"Best Cost ({optimal_thresholds['best_cost_threshold']:.2f})",
    )
    axes[1, 1].set_xlabel("Threshold")
    axes[1, 1].set_ylabel("Expected Cost per Customer")
    axes[1, 1].set_title("Cost vs Threshold")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("Threshold Analysis: Metrics vs Decision Threshold", fontsize=14)
    fig.tight_layout()
    fig.savefig(results_dir / "threshold_vs_metrics.png", dpi=150)
    plt.close(fig)


def _create_customer_segments(
    X_test_raw: pd.DataFrame,
) -> pd.Series:
    """
    Create customer segments based on value and tenure.

    Segments:
    - Customer Value: Low, Medium, High (based on Balance + CreditScore + Products)
    - Tenure: <1y, 1-5y, >5y

    Returns:
        Series with segment labels
    """
    segments = pd.Series(index=X_test_raw.index, dtype=str)

    # Create customer value proxy
    # Normalize features to 0-1 scale for combination
    value_score = 0.0

    if "Balance" in X_test_raw.columns:
        balance = pd.to_numeric(X_test_raw["Balance"], errors="coerce").fillna(0)
        balance_norm = (balance - balance.min()) / (
            balance.max() - balance.min() + 1e-6
        )
        value_score += balance_norm * 0.4

    if "CreditScore" in X_test_raw.columns:
        credit = pd.to_numeric(X_test_raw["CreditScore"], errors="coerce").fillna(600)
        credit_norm = (credit - credit.min()) / (credit.max() - credit.min() + 1e-6)
        value_score += credit_norm * 0.3

    if "NumOfProducts" in X_test_raw.columns:
        products = pd.to_numeric(X_test_raw["NumOfProducts"], errors="coerce").fillna(1)
        products_norm = (products - products.min()) / (
            products.max() - products.min() + 1e-6
        )
        value_score += products_norm * 0.3

    # Categorize value
    value_segment = pd.cut(
        value_score,
        bins=[-np.inf, 0.33, 0.67, np.inf],
        labels=["Low Value", "Medium Value", "High Value"],
    )

    # Create tenure buckets
    tenure_segment = "Unknown Tenure"
    if "Tenure" in X_test_raw.columns:
        tenure = pd.to_numeric(X_test_raw["Tenure"], errors="coerce").fillna(0)
        tenure_segment = pd.cut(
            tenure,
            bins=[-np.inf, 12, 60, np.inf],
            labels=["<1y", "1-5y", ">5y"],
        )
    elif "TenureYears" in X_test_raw.columns:
        tenure_years = pd.to_numeric(X_test_raw["TenureYears"], errors="coerce").fillna(
            0
        )
        tenure_segment = pd.cut(
            tenure_years,
            bins=[-np.inf, 1, 5, np.inf],
            labels=["<1y", "1-5y", ">5y"],
        )

    # Combine segments
    segments = value_segment.astype(str) + " | " + tenure_segment.astype(str)

    return segments


def _compute_segment_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    segments: pd.Series,
    threshold: float = None,
) -> pd.DataFrame:
    """
    Compute churn prediction metrics for each customer segment.

    Args:
        y_true: True labels
        y_pred: Predicted labels (or None to compute from y_prob and threshold)
        y_prob: Predicted probabilities
        segments: Segment labels for each sample
        threshold: Decision threshold (if y_pred is None)

    Returns:
        DataFrame with segment metrics
    """
    if y_pred is None:
        if threshold is None:
            threshold = 0.5
        y_pred = (y_prob >= threshold).astype(int)

    segment_metrics = []

    for segment in segments.unique():
        mask = segments == segment
        if mask.sum() == 0:
            continue

        y_true_seg = y_true[mask]
        y_pred_seg = y_pred[mask]

        # Compute metrics
        segment_size = mask.sum()
        churn_count = y_true_seg.sum()
        churn_rate = churn_count / segment_size if segment_size > 0 else 0.0

        if segment_size > 0:
            recall = recall_score(y_true_seg, y_pred_seg, zero_division=0.0)
            precision = precision_score(y_true_seg, y_pred_seg, zero_division=0.0)
            f1 = f1_score(y_true_seg, y_pred_seg, zero_division=0.0)

            # Confusion matrix components
            cm = confusion_matrix(y_true_seg, y_pred_seg)
            if cm.size == 4:
                tn, fp, fn, tp = cm.ravel()
            else:
                # Handle edge case where only one class present
                if y_true_seg.sum() == 0:
                    tn, fp, fn, tp = (
                        segment_size - y_pred_seg.sum(),
                        y_pred_seg.sum(),
                        0,
                        0,
                    )
                else:
                    tn, fp, fn, tp = (
                        0,
                        0,
                        y_true_seg.sum() - y_pred_seg.sum(),
                        y_pred_seg.sum(),
                    )

            segment_metrics.append(
                {
                    "segment": segment,
                    "segment_size": int(segment_size),
                    "churn_count": int(churn_count),
                    "churn_rate": float(churn_rate),
                    "recall_churn": float(recall),
                    "precision_churn": float(precision),
                    "f1_churn": float(f1),
                    "true_positives": int(tp),
                    "false_positives": int(fp),
                    "false_negatives": int(fn),
                    "true_negatives": int(tn),
                }
            )

    return pd.DataFrame(segment_metrics)


def _print_segment_summary(segment_df: pd.DataFrame) -> None:
    """
    Print segment-level evaluation summary highlighting poor performance and blind spots.

    Args:
        segment_df: DataFrame with segment metrics
    """
    print("\n" + "=" * 80)
    print("Segment-Level Performance Analysis")
    print("=" * 80)

    if segment_df.empty:
        print("No segments found. Skipping segment analysis.")
        return

    # Overall summary
    print(f"\nTotal segments analyzed: {len(segment_df)}")
    print(f"Total customers: {segment_df['segment_size'].sum()}")

    # Identify poor performance segments (low recall or low precision)
    poor_recall_threshold = 0.5
    poor_precision_threshold = 0.3

    poor_recall_segments = segment_df[
        segment_df["recall_churn"] < poor_recall_threshold
    ].sort_values("recall_churn")
    poor_precision_segments = segment_df[
        segment_df["precision_churn"] < poor_precision_threshold
    ].sort_values("precision_churn")

    # Blind spots: segments with low recall (missing churners)
    print("\n" + "-" * 80)
    print("⚠️  BLIND SPOTS: Segments with Low Recall (< 50%)")
    print("-" * 80)
    if not poor_recall_segments.empty:
        for _, row in poor_recall_segments.iterrows():
            print(
                f"  {row['segment']}:"
                f"\n    Recall: {row['recall_churn']:.1%} | "
                f"Precision: {row['precision_churn']:.1%} | "
                f"F1: {row['f1_churn']:.1%} | "
                f"Size: {row['segment_size']} | "
                f"Churn Rate: {row['churn_rate']:.1%}"
            )
            print(
                f"    ⚠️  Missing {row['false_negatives']:.0f} out of "
                f"{row['churn_count']:.0f} churners in this segment!"
            )
    else:
        print("  ✅ No major blind spots detected.")

    # Poor precision segments (too many false alarms)
    print("\n" + "-" * 80)
    print("⚠️  FALSE ALARM RISK: Segments with Low Precision (< 30%)")
    print("-" * 80)
    if not poor_precision_segments.empty:
        for _, row in poor_precision_segments.iterrows():
            print(
                f"  {row['segment']}:"
                f"\n    Precision: {row['precision_churn']:.1%} | "
                f"Recall: {row['recall_churn']:.1%} | "
                f"F1: {row['f1_churn']:.1%} | "
                f"Size: {row['segment_size']} | "
                f"Churn Rate: {row['churn_rate']:.1%}"
            )
            print(
                f"    ⚠️  {row['false_positives']:.0f} false alarms "
                f"out of {row['true_positives'] + row['false_positives']:.0f} predictions"
            )
    else:
        print("  ✅ Precision acceptable across all segments.")

    # High-value customer segments (critical for retention)
    high_value_segments = segment_df[
        segment_df["segment"].str.contains("High Value", na=False)
    ]
    print("\n" + "-" * 80)
    print("💰 HIGH-VALUE CUSTOMER SEGMENTS (Critical for Retention)")
    print("-" * 80)
    if not high_value_segments.empty:
        for _, row in high_value_segments.iterrows():
            status = "✅" if row["recall_churn"] >= 0.7 else "⚠️"
            print(
                f"  {status} {row['segment']}:"
                f"\n    Recall: {row['recall_churn']:.1%} | "
                f"Precision: {row['precision_churn']:.1%} | "
                f"F1: {row['f1_churn']:.1%} | "
                f"Churn Rate: {row['churn_rate']:.1%} | "
                f"Size: {row['segment_size']}"
            )
    else:
        print("  No high-value segments found in test set.")

    # Long-tenure segments (loyal customers)
    long_tenure_segments = segment_df[
        segment_df["segment"].str.contains(">5y", na=False)
    ]
    print("\n" + "-" * 80)
    print("👥 LONG-TENURE CUSTOMERS (>5 years)")
    print("-" * 80)
    if not long_tenure_segments.empty:
        for _, row in long_tenure_segments.iterrows():
            status = "✅" if row["recall_churn"] >= 0.7 else "⚠️"
            print(
                f"  {status} {row['segment']}:"
                f"\n    Recall: {row['recall_churn']:.1%} | "
                f"Precision: {row['precision_churn']:.1%} | "
                f"F1: {row['f1_churn']:.1%} | "
                f"Churn Rate: {row['churn_rate']:.1%} | "
                f"Size: {row['segment_size']}"
            )
    else:
        print("  No long-tenure segments found in test set.")

    print("\n" + "=" * 80)


def main() -> None:
    results_dir = _ensure_results_dir()
    preprocessor, feature_metadata, models = _load_artifacts()
    X_test, y_test, X_test_raw = _prepare_test_data(preprocessor, feature_metadata)

    metrics_by_model: Dict[str, Dict[str, float]] = {}
    y_prob_primary = None
    y_pred_primary = None

    for name, model in models.items():
        if name == "primary":
            key = config.PRIMARY_MODEL_NAME
        else:
            key = name

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= config.CHURN_PROB_THRESHOLDS["medium"]).astype(int)
        metrics_by_model[key] = _compute_metrics(y_test, y_pred, y_prob)

        if key == config.PRIMARY_MODEL_NAME:
            y_prob_primary = y_prob
            y_pred_primary = y_pred

    if y_prob_primary is None or y_pred_primary is None:
        raise RuntimeError("Primary model predictions could not be generated.")

    cm = confusion_matrix(y_test, y_pred_primary)
    _plot_confusion_matrix(cm, results_dir / "confusion_matrix.png")
    _plot_curves(y_test, y_prob_primary, results_dir)

    # Cost-sensitive threshold analysis
    print("\n" + "=" * 80)
    print("Cost-Sensitive Threshold Analysis")
    print("=" * 80)
    threshold_df = _sweep_thresholds(y_test, y_prob_primary)
    optimal_thresholds = _find_optimal_thresholds(threshold_df)
    _plot_threshold_analysis(threshold_df, optimal_thresholds, results_dir)

    # Save threshold analysis results
    threshold_df.to_csv(results_dir / "threshold_analysis.csv", index=False)

    # Probability calibration assessment
    print("\n" + "=" * 80)
    print("Probability Calibration Assessment")
    print("=" * 80)
    calibration_metrics = plot_calibration_curve(
        y_test,
        y_prob_primary,
        config.PRIMARY_MODEL_NAME,
        results_dir / "calibration_curve.png",
    )
    print_calibration_summary(y_test, y_prob_primary, config.PRIMARY_MODEL_NAME)

    # Optionally calibrate if calibration is poor
    calibration_applied = False
    calibrated_model = None
    y_prob_calibrated = None
    calibrated_metrics = None

    quality, interpretation = assess_calibration_quality(y_test, y_prob_primary)

    # Print calibration summary statement
    # Sample a probability bin to show empirical rate
    sample_prob = 0.5
    tolerance = 0.15
    mask = (y_prob_primary >= sample_prob - tolerance) & (
        y_prob_primary <= sample_prob + tolerance
    )
    if mask.sum() > 0:
        empirical_rate = y_test[mask].mean()
        print(
            f"\n📊 Calibration Summary: Probabilities are {quality} calibrated. "
            f"Predicted ~{sample_prob:.1f} risk actually churns ~{empirical_rate:.1%} "
            f"of the time (n={mask.sum()} samples)."
        )
    else:
        print(
            f"\n📊 Calibration Summary: Probabilities are {quality} calibrated "
            f"(Brier={calibration_metrics['brier_score']:.4f}, "
            f"ECE={calibration_metrics['ece']:.4f})."
        )

    if quality == "poorly" or interpretation == "poor":
        print(
            f"\n⚠️  Calibration is {interpretation}. "
            f"Attempting to improve with CalibratedClassifierCV..."
        )

        # Load training data for calibration
        dataset = load_and_preprocess_data()
        X_train = dataset.X_train
        y_train = dataset.y_train

        # Get the primary model (uncalibrated)
        primary_model = models["primary"]

        # Calibrate using isotonic regression (better for non-sigmoid distributions)
        try:
            calibrated_model = calibrate_model(
                primary_model, X_train, y_train, method="isotonic"
            )
            y_prob_calibrated = calibrated_model.predict_proba(X_test)[:, 1]

            # Assess calibrated probabilities
            calibrated_calibration_metrics = plot_calibration_curve(
                y_test,
                y_prob_calibrated,
                f"{config.PRIMARY_MODEL_NAME} (Calibrated)",
                results_dir / "calibration_curve_calibrated.png",
            )

            # Compare metrics at optimal threshold
            t_cost = optimal_thresholds["best_cost_threshold"]
            y_pred_calibrated = (y_prob_calibrated >= t_cost).astype(int)

            calibrated_metrics = {
                "brier_score": calibrated_calibration_metrics["brier_score"],
                "ece": calibrated_calibration_metrics["ece"],
                "recall_churn": recall_score(y_test, y_pred_calibrated),
                "precision_churn": precision_score(y_test, y_pred_calibrated),
                "f1_churn": f1_score(y_test, y_pred_calibrated),
                "pr_auc": average_precision_score(y_test, y_prob_calibrated),
            }

            # Get primary metrics for comparison
            primary_metrics_for_calib = metrics_by_model[config.PRIMARY_MODEL_NAME]

            print("\n" + "-" * 80)
            print("Calibration Improvement Comparison")
            print("-" * 80)
            print(
                f"Brier Score: {calibration_metrics['brier_score']:.4f} → "
                f"{calibrated_metrics['brier_score']:.4f}"
            )
            print(
                f"ECE: {calibration_metrics['ece']:.4f} → "
                f"{calibrated_metrics['ece']:.4f}"
            )
            print(f"\nAt threshold {t_cost:.3f}:")
            print(
                f"  Recall: {primary_metrics_for_calib['recall_churn']:.3f} → "
                f"{calibrated_metrics['recall_churn']:.3f}"
            )
            print(
                f"  Precision: {primary_metrics_for_calib['precision_churn']:.3f} → "
                f"{calibrated_metrics['precision_churn']:.3f}"
            )
            print(
                f"  F1: {primary_metrics_for_calib['f1_churn']:.3f} → "
                f"{calibrated_metrics['f1_churn']:.3f}"
            )
            print(
                f"  PR-AUC: {primary_metrics_for_calib['pr_auc']:.3f} → "
                f"{calibrated_metrics['pr_auc']:.3f}"
            )

            calibration_applied = True
            print_calibration_summary(
                y_test, y_prob_calibrated, f"{config.PRIMARY_MODEL_NAME} (Calibrated)"
            )

        except Exception as e:
            print(f"⚠️  Calibration failed: {e}")
            print("Continuing with uncalibrated model...")

    # Segment-level evaluation
    print("\n" + "=" * 80)
    print("Segment-Level Evaluation")
    print("=" * 80)
    segments = _create_customer_segments(X_test_raw)

    # Use optimal cost threshold for segment evaluation
    segment_threshold = optimal_thresholds["best_cost_threshold"]
    y_pred_segments = (y_prob_primary >= segment_threshold).astype(int)

    # Convert y_test to numpy array if it's a Series
    y_test_array = y_test.values if hasattr(y_test, 'values') else y_test
    
    segment_metrics_df = _compute_segment_metrics(
        y_test_array,
        y_pred_segments,
        y_prob_primary,
        segments,
        threshold=segment_threshold,
    )

    # Save segment metrics
    segment_metrics_dict = segment_metrics_df.to_dict(orient="records")
    with open(results_dir / "segment_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "threshold_used": float(segment_threshold),
                "segments": segment_metrics_dict,
            },
            fp,
            indent=2,
        )

    # Save CSV
    segment_metrics_df.to_csv(results_dir / "segment_metrics.csv", index=False)

    # Print segment summary
    _print_segment_summary(segment_metrics_df)

    # Segment-wise SHAP analysis for high-value customers
    print("\n" + "=" * 80)
    print("Segment-Wise SHAP Analysis")
    print("=" * 80)
    high_value_mask = segments.str.contains("High Value", na=False).values
    if high_value_mask.sum() > 0:
        print(f"\nComputing SHAP for High-Value Customers segment ({high_value_mask.sum()} customers)...")
        try:
            shap_model = models.get("xgboost", models["primary"])
            high_value_shap_df = compute_segment_shap(
                shap_model,
                X_test,
                feature_metadata["preprocessed_feature_names"],
                high_value_mask,
                "high_value",
                results_dir,
            )
            print(f"✅ High-value customer SHAP analysis saved to results/shap_summary_high_value.png")
            print(f"   Top drivers: {', '.join(high_value_shap_df.head(5)['feature'].tolist())}")
        except Exception as e:
            print(f"⚠️  Could not compute segment SHAP: {e}")
    else:
        print("No high-value customers found in test set for SHAP analysis.")

    # Add calibration metrics
    calibration_info = {
        "brier_score": calibration_metrics["brier_score"],
        "ece": calibration_metrics["ece"],
        "calibration_quality": interpretation,
        "calibration_applied": calibration_applied,
    }
    if calibrated_metrics is not None:
        calibration_info["calibrated_metrics"] = calibrated_metrics

    metrics_payload = {
        "primary_model": config.PRIMARY_MODEL_NAME,
        "metrics": metrics_by_model,
        "classification_report": classification_report(
            y_test, y_pred_primary, target_names=["Retained", "Churn"], output_dict=True
        ),
        "optimal_thresholds": optimal_thresholds,
        "cost_matrix": {
            "cost_false_negative": config.COST_FALSE_NEGATIVE,
            "cost_false_positive": config.COST_FALSE_POSITIVE,
        },
        "calibration": calibration_info,
        "segment_analysis": {
            "threshold_used": float(segment_threshold),
            "total_segments": int(len(segment_metrics_df)),
            "total_customers": int(segment_metrics_df["segment_size"].sum()),
            "segments": segment_metrics_dict,
        },
    }

    with open(results_dir / "metrics.json", "w", encoding="utf-8") as fp:
        json.dump(metrics_payload, fp, indent=2)

    primary_metrics = metrics_by_model[config.PRIMARY_MODEL_NAME]
    print("\n" + "=" * 80)
    print("Model Performance Summary")
    print("=" * 80)
    print(f"Primary model: {config.PRIMARY_MODEL_NAME}")
    print(f"Recall (churn=1): {primary_metrics['recall_churn']:.3f}")
    print(f"Precision (churn=1): {primary_metrics['precision_churn']:.3f}")
    print(f"F1 (churn=1): {primary_metrics['f1_churn']:.3f}")
    print(f"ROC-AUC: {primary_metrics['roc_auc']:.3f}")
    print(f"PR-AUC: {primary_metrics['pr_auc']:.3f}")

    single_model_metrics = {
        k: v for k, v in metrics_by_model.items() if k != config.PRIMARY_MODEL_NAME
    }
    if single_model_metrics:
        best_single = max(
            single_model_metrics.items(), key=lambda item: item[1]["recall_churn"]
        )
        stacks_beats = primary_metrics["recall_churn"] >= best_single[1]["recall_churn"]
        comparison_msg = "beats" if stacks_beats else "does NOT beat"
        print(
            f"\nPrimary model {comparison_msg} the best single model "
            f"({best_single[0]}) on recall."
        )

    print("\n" + "=" * 80)
    print("Optimal Threshold Recommendations")
    print("=" * 80)
    t_f1 = optimal_thresholds["best_f1_threshold"]
    print(
        f"\nAt threshold T_F1 = {t_f1:.3f}:"
        f"\n  Recall = {optimal_thresholds['best_f1_recall']:.3f}, "
        f"Precision = {optimal_thresholds['best_f1_precision']:.3f}, "
        f"F1 = {optimal_thresholds['best_f1_value']:.3f} for churn=1"
    )

    t_cost = optimal_thresholds["best_cost_threshold"]
    cost_per_1k = optimal_thresholds["best_cost_value"] * 1000
    print(
        f"\nAt threshold T_cost = {t_cost:.3f}:"
        f"\n  Expected cost per 1k customers = {cost_per_1k:.2f}"
        f"\n  Recall = {optimal_thresholds['best_cost_recall']:.3f}, "
        f"Precision = {optimal_thresholds['best_cost_precision']:.3f}, "
        f"F1 = {optimal_thresholds['best_cost_f1']:.3f} for churn=1"
    )

    print("\n" + "-" * 80)
    print("Business Recommendation:")
    print("-" * 80)
    if (
        optimal_thresholds["best_cost_threshold"]
        < optimal_thresholds["best_f1_threshold"]
    ):
        print(
            f"For banking churn prediction, T_cost ({t_cost:.3f}) is recommended "
            f"over T_F1 ({t_f1:.3f}) because:\n"
            f"  - Lower threshold prioritizes recall (catching churners)\n"
            f"  - False negatives (missed churners) cost {config.COST_FALSE_NEGATIVE:.0f}x "
            f"more than false positives\n"
            f"  - Minimizes expected cost: ${cost_per_1k:.2f} per 1,000 customers\n"
            f"  - Catches {optimal_thresholds['best_cost_recall']*100:.1f}% of churners "
            f"vs {optimal_thresholds['best_f1_recall']*100:.1f}% at T_F1"
        )
    else:
        print(
            f"For banking churn prediction, T_F1 ({t_f1:.3f}) provides a balanced "
            f"trade-off:\n"
            f"  - Good recall ({optimal_thresholds['best_f1_recall']*100:.1f}%) "
            f"for catching churners\n"
            f"  - Reasonable precision ({optimal_thresholds['best_f1_precision']*100:.1f}%) "
            f"to limit false alarms\n"
            f"  - Cost at T_F1: ${optimal_thresholds['best_f1_value']*1000:.2f} per 1k customers"
        )
    print("=" * 80)

    print("\nClassification report (primary model, default threshold=0.5):")
    print(
        classification_report(
            y_test, y_pred_primary, target_names=["Retained", "Churn"]
        )
    )

    # SHAP explainability using tuned XGBoost if available, otherwise primary model
    shap_model = models.get("xgboost", models["primary"])
    sample_size = min(500, X_test.shape[0])
    sample_indices = np.random.RandomState(config.RANDOM_STATE).choice(
        X_test.shape[0], sample_size, replace=False
    )
    compute_global_shap(
        shap_model,
        X_test[sample_indices],
        feature_metadata["preprocessed_feature_names"],
        output_dir=results_dir,
    )

    # Lightweight EDA visuals aligned with business insights (conditionally, if features exist)
    try:
        eda_df = X_test_raw.copy()
        eda_df["Churn"] = y_test_array

        # Tenure vs churn histogram
        for tenure_col in ["Tenure", "TenureYears"]:
            if tenure_col in eda_df.columns:
                plot_tenure_hist_by_churn(
                    eda_df.rename(columns={"Churn": "Churn Label"}),
                    tenure_col,
                    "Churn Label",
                    results_dir / f"tenure_churn_hist_{tenure_col}.png",
                )
                break

        # Geography churn (bar of churn rates with counts)
        if "Geography" in eda_df.columns:
            plot_churn_rate_by_category(
                eda_df.rename(columns={"Churn": "Churn Label"}),
                "Geography",
                "Churn Label",
                results_dir / "churn_by_geography.png",
                min_count=20,
            )

        # Gender stacked 100% chart (if available)
        if "Gender" in eda_df.columns:
            plot_category_stacked_100(
                eda_df.rename(columns={"Churn": "Churn Label"}),
                "Gender",
                "Churn Label",
                results_dir / "churn_by_gender_100pct.png",
            )

        # Account features
        if "IsActiveMember" in eda_df.columns:
            plot_category_stacked_100(
                eda_df.rename(columns={"Churn": "Churn Label"}),
                "IsActiveMember",
                "Churn Label",
                results_dir / "churn_by_active_member_100pct.png",
            )
        if "HasCrCard" in eda_df.columns:
            plot_category_stacked_100(
                eda_df.rename(columns={"Churn": "Churn Label"}),
                "HasCrCard",
                "Churn Label",
                results_dir / "churn_by_has_cr_card_100pct.png",
            )

        # Churn reasons (if dataset has it)
        for reason_col in ["Churn Reason", "ChurnReason"]:
            if reason_col in eda_df.columns:
                plot_churn_reason_distribution(
                    eda_df,
                    reason_col,
                    results_dir / "churn_reasons.png",
                )
                break
    except Exception as e:
        print(f"⚠️  EDA visualization failed: {e}")

    # Feature selection / importance comparison (train set provides more stable signal)
    try:
        dataset_train = load_and_preprocess_data()
        compute_feature_importance_comparison(
            dataset_train.X_train,
            dataset_train.y_train,
            feature_metadata["preprocessed_feature_names"],
            top_k=20,
            output_dir=results_dir,
        )
        print("\nSaved feature importance comparison to results/feature_importance_comparison.csv and feature_importance_heatmap.png")
    except Exception as e:
        print(f"⚠️  Feature importance comparison failed: {e}")

    # Fairness / demographic disparity summary on raw test features
    try:
        candidate_cats = [
            # Common categorical columns in this banking dataset; only included if present
            "Gender",
            "Geography",
            "IsActiveMember",
            "HasCrCard",
        ]
        present = [c for c in candidate_cats if c in X_test_raw.columns]
        if present:
            compute_fairness_summary(
                X_test_raw,
                y_test_array,
                present,
                output_dir=results_dir,
                min_count=10,
            )
            print("\nSaved fairness artifacts to results/fairness_summary.json/.csv and per-feature plots.")
        else:
            print("\nNo configured categorical columns found for fairness summary; skipping.")
    except Exception as e:
        print(f"⚠️  Fairness analysis failed: {e}")

    print(f"\nEvaluation artifacts saved to {results_dir}")


if __name__ == "__main__":
    main()
