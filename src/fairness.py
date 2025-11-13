"""
Fairness and demographic disparity analysis utilities.

This module computes:
- Churn rate per category for selected categorical features
- Disparity ratio (max_rate / min_rate) per feature
- Representation stats per category

Artifacts:
- results/fairness_summary.json
- results/fairness_summary.csv
- Per-feature churn rate bar plots saved to results/fairness_<feature>.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _compute_feature_disparity(
    df: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    feature: str,
    min_count: int = 10,
) -> Dict:
    """
    Compute churn rate and disparity stats for a single categorical feature.
    """
    if feature not in df.columns:
        return {
            "feature": feature,
            "present": False,
            "message": "Feature not in dataset",
        }

    y_series = pd.Series(y_true).reset_index(drop=True)
    x_series = pd.Series(df[feature]).astype("category")
    frame = pd.DataFrame({"feature": x_series, "y": y_series})

    grouped = frame.groupby("feature")["y"].agg(
        Total="count", Churned="sum", Churn_Rate="mean"
    ).reset_index()

    # Filter out tiny categories for disparity calc reliability
    grouped["Include"] = grouped["Total"] >= min_count
    included = grouped[grouped["Include"]]

    if included.empty:
        disparity_ratio = float("nan")
        biased = "Unknown"
    else:
        max_rate = included["Churn_Rate"].max()
        min_rate = included["Churn_Rate"].min()
        disparity_ratio = float(max_rate / min_rate) if min_rate > 0 else float("inf")
        biased = "Yes" if disparity_ratio > 1.25 else "No"

    return {
        "feature": feature,
        "present": True,
        "disparity_ratio": disparity_ratio,
        "biased": biased,
        "categories": grouped.sort_values("Churn_Rate", ascending=False)
        .assign(Churn_Rate_Pct=lambda d: d["Churn_Rate"] * 100)
        .to_dict(orient="records"),
    }


def compute_fairness_summary(
    X_raw: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    categorical_features: Iterable[str],
    output_dir: Path | str = "results",
    min_count: int = 10,
) -> Dict:
    """
    Compute fairness metrics and save artifacts.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary = []
    plots: List[Tuple[str, pd.DataFrame]] = []

    for feat in categorical_features:
        stats = _compute_feature_disparity(X_raw, y_true, feat, min_count=min_count)
        summary.append(stats)

        # Prepare plot data if available
        if stats.get("present") and "categories" in stats:
            df_plot = pd.DataFrame(stats["categories"])
            df_plot["feature"] = df_plot["feature"].astype(str)
            plots.append((feat, df_plot))

    # Save JSON
    with open(out / "fairness_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    # Save flat CSV
    flat_rows = []
    for s in summary:
        feat = s["feature"]
        present = s.get("present", False)
        disparity_ratio = s.get("disparity_ratio", None)
        biased = s.get("biased", None)
        if present and "categories" in s:
            for r in s["categories"]:
                flat_rows.append(
                    {
                        "feature": feat,
                        "category": str(r["feature"]),
                        "total": int(r["Total"]),
                        "churned": int(r["Churned"]),
                        "churn_rate": float(r["Churn_Rate"]),
                        "churn_rate_pct": float(r["Churn_Rate_Pct"]),
                        "feature_disparity_ratio": disparity_ratio,
                        "feature_biased": biased,
                    }
                )
        else:
            flat_rows.append(
                {
                    "feature": feat,
                    "category": "",
                    "total": 0,
                    "churned": 0,
                    "churn_rate": np.nan,
                    "churn_rate_pct": np.nan,
                    "feature_disparity_ratio": disparity_ratio,
                    "feature_biased": biased,
                }
            )

    pd.DataFrame(flat_rows).to_csv(out / "fairness_summary.csv", index=False, encoding="utf-8")

    # Generate per-feature bar plots (churn rate by category)
    for feat, dfp in plots:
        # Show top categories by total count
        dfp_sorted = dfp.sort_values(["Total", "Churn_Rate_Pct"], ascending=[False, False]).head(20)
        plt.figure(figsize=(10, max(4, 0.4 * len(dfp_sorted))))
        plt.barh(dfp_sorted["feature"], dfp_sorted["Churn_Rate_Pct"], color="#e74c3c", alpha=0.8)
        plt.xlabel("Churn Rate (%)", fontweight="bold")
        plt.ylabel(f"{feat}", fontweight="bold")
        plt.title(f"Churn Rate by {feat} (Top categories)", fontweight="bold")
        plt.gca().invert_yaxis()
        for i, (cat, rate, total) in enumerate(
            zip(dfp_sorted["feature"], dfp_sorted["Churn_Rate_Pct"], dfp_sorted["Total"])
        ):
            plt.text(rate + 0.5, i, f"{rate:.1f}% (n={int(total)})", va="center")
        plt.tight_layout()
        plt.savefig(out / f"fairness_{feat}.png", dpi=150)
        plt.close()

    return {
        "summary": summary,
        "csv": str(out / "fairness_summary.csv"),
        "json": str(out / "fairness_summary.json"),
    }


