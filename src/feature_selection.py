"""
Feature selection and importance comparison utilities.

This module computes several feature relevance measures on the preprocessed
numeric feature matrix:
- Point-biserial correlation with the binary target (absolute Pearson)
- Mutual Information (mutual_info_classif)
- ANOVA F-score (f_classif)
- Random Forest feature importance

It then normalizes these scores, aggregates them, and produces:
- CSV table of all features with raw and normalized scores
- Heatmap visualization for the top-K features across methods
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif

from src import config


def _normalize_series(values: np.ndarray) -> np.ndarray:
    min_v = np.nanmin(values)
    max_v = np.nanmax(values)
    denom = (max_v - min_v) if (max_v - min_v) != 0 else 1.0
    return (values - min_v) / denom


def compute_feature_importance_comparison(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Iterable[str],
    top_k: int = 20,
    output_dir: Path | str = "results",
) -> pd.DataFrame:
    """
    Compute and compare multiple feature importance metrics and save artifacts.

    Args:
        X: Preprocessed numeric feature matrix (n_samples, n_features)
        y: Binary target vector (n_samples,)
        feature_names: Names for each column in X
        top_k: Number of top features to visualize in heatmap
        output_dir: Directory to save artifacts

    Returns:
        DataFrame with columns:
        ['Feature', 'Correlation', 'Mutual_Info', 'F_Score', 'RF_Importance',
         'Correlation_Norm', 'Mutual_Info_Norm', 'F_Score_Norm', 'RF_Importance_Norm',
         'Average_Score'] sorted by 'Average_Score' desc.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    feature_names = list(feature_names)
    n_features = len(feature_names)

    # Ensure y is 1D np array
    y_arr = np.asarray(y).ravel()
    X_arr = np.asarray(X)

    # 1) Point-biserial correlation (absolute Pearson with binary y)
    # Build DataFrame to compute correlations efficiently
    df = pd.DataFrame(X_arr, columns=feature_names)
    df_target = pd.Series(y_arr, name="__target__")
    corr = df.apply(lambda col: col.corr(df_target)).fillna(0.0).abs().values

    # 2) Mutual Information
    mi = mutual_info_classif(X_arr, y_arr, random_state=config.RANDOM_STATE)
    mi = np.nan_to_num(mi, nan=0.0)

    # 3) ANOVA F-score
    f_vals, _ = f_classif(X_arr, y_arr)
    f_vals = np.nan_to_num(f_vals, nan=0.0)

    # 4) Random Forest feature importance
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
        class_weight="balanced" if getattr(config, "USE_CLASS_WEIGHTS", True) else None,
    )
    rf.fit(X_arr, y_arr)
    rf_imp = rf.feature_importances_

    # Normalize each metric to [0,1]
    corr_n = _normalize_series(corr)
    mi_n = _normalize_series(mi)
    f_n = _normalize_series(f_vals)
    rf_n = _normalize_series(rf_imp)

    avg_score = np.vstack([corr_n, mi_n, f_n, rf_n]).mean(axis=0)

    comparison_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Correlation": corr,
            "Mutual_Info": mi,
            "F_Score": f_vals,
            "RF_Importance": rf_imp,
            "Correlation_Norm": corr_n,
            "Mutual_Info_Norm": mi_n,
            "F_Score_Norm": f_n,
            "RF_Importance_Norm": rf_n,
            "Average_Score": avg_score,
        }
    ).sort_values("Average_Score", ascending=False, ignore_index=True)

    # Save CSV
    comparison_df.to_csv(output_path / "feature_importance_comparison.csv", index=False, encoding="utf-8")

    # Heatmap for top_k features across normalized metrics
    top = comparison_df.head(top_k).copy()
    heatmap_data = top[
        ["Correlation_Norm", "Mutual_Info_Norm", "F_Score_Norm", "RF_Importance_Norm"]
    ].T
    heatmap_data.index = ["Correlation", "Mutual Info", "F-Score", "RF Importance"]
    heatmap_data.columns = top["Feature"].tolist()

    plt.figure(figsize=(min(18, 2 + 0.8 * len(top)), 6))
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=1,
        vmin=0,
        vmax=1,
        cbar_kws={"shrink": 0.8},
    )
    plt.title(
        f"Top {len(top)} Features - Normalized Scores Across Methods",
        fontweight="bold",
        fontsize=13,
        pad=12,
    )
    plt.ylabel("Method", fontweight="bold")
    plt.xlabel("Feature", fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path / "feature_importance_heatmap.png", dpi=150)
    plt.close()

    return comparison_df


