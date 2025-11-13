"""
Explainability utilities leveraging SHAP for churn models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def compute_global_shap(
    model,
    X_sample: np.ndarray,
    feature_names: Iterable[str],
    output_dir: Path | str = "results",
) -> pd.DataFrame:
    """
    Compute global SHAP feature importance and generate summary plots.

    Args:
        model: Tree-based estimator (e.g., XGBoost, RandomForest).
        X_sample: Sample of processed features.
        feature_names: Names corresponding to processed features.
        output_dir: Directory to persist plots and feature importances.

    Returns:
        DataFrame with mean absolute SHAP value per feature.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Handle models that return list (e.g., XGBoost binary)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False,
    )
    shap_plot_path = output_path / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(shap_plot_path)
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(output_path / "shap_feature_importance.csv", index=False)

    return shap_df


def explain_single_customer(
    model,
    x_row: np.ndarray,
    feature_names: Iterable[str],
    top_n: int = 3,
) -> Dict[str, Dict[str, float]]:
    """
    Return top positive and negative SHAP contributions for a single customer.

    Positive contributors increase churn probability (risk factors).
    Negative contributors decrease churn probability (protective factors).

    Args:
        model: Trained model with predict_proba
        x_row: Single customer feature vector (1D array)
        feature_names: Names of features
        top_n: Number of top contributors to return (default: 3)

    Returns:
        Dictionary with 'positive' and 'negative' contributors:
        {
            'positive': {'feature1': 0.15, 'feature2': 0.12, ...},
            'negative': {'feature3': -0.08, 'feature4': -0.05, ...}
        }
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_row.reshape(1, -1))

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    contributions = dict(zip(feature_names, shap_values[0]))
    sorted_contrib = dict(
        sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    )

    # Top positive contributors (increase churn risk)
    positive_items = [(k, float(v)) for k, v in sorted_contrib.items() if v > 0][:top_n]
    positive = dict(positive_items) if positive_items else {}

    # Top negative contributors (decrease churn risk)
    negative_items = [(k, float(v)) for k, v in sorted_contrib.items() if v < 0][
        -top_n:
    ]
    negative = dict(reversed(negative_items)) if negative_items else {}

    return {"positive": positive, "negative": negative}


def compute_segment_shap(
    model,
    X_sample: np.ndarray,
    feature_names: Iterable[str],
    segment_mask: np.ndarray,
    segment_name: str,
    output_dir: Path | str = "results",
) -> pd.DataFrame:
    """
    Compute SHAP values for a specific customer segment.

    Useful for understanding what drives churn in specific segments
    (e.g., high-value customers, long-tenure customers).

    Args:
        model: Tree-based estimator
        X_sample: Full sample of processed features
        feature_names: Names corresponding to processed features
        segment_mask: Boolean mask indicating which samples belong to segment
        segment_name: Name of segment for labeling
        output_dir: Directory to save plots

    Returns:
        DataFrame with mean absolute SHAP value per feature for segment
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Filter to segment
    X_segment = X_sample[segment_mask]
    if X_segment.shape[0] == 0:
        print(f"Warning: No samples in segment '{segment_name}'")
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_segment)

    # Handle models that return list (e.g., XGBoost binary)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # Generate segment-specific summary plot
    shap.summary_plot(
        shap_values,
        X_segment,
        feature_names=feature_names,
        show=False,
    )
    segment_plot_path = (
        output_path / f"shap_summary_{segment_name.lower().replace(' ', '_')}.png"
    )
    plt.tight_layout()
    plt.savefig(segment_plot_path, dpi=150)
    plt.close()

    # Compute mean absolute SHAP per feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)

    return shap_df
