"""
Probability calibration utilities for churn prediction models.

Calibration ensures that predicted probabilities are trustworthy:
- A model predicting 0.7 churn probability should actually see ~70% churn rate
- Important for risk scoring where absolute probabilities matter, not just ranking
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

from src import config


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Compute Brier score (mean squared error of probabilities).

    Lower is better. Perfect calibration = 0.0
    Random baseline = 0.25 for balanced classes

    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities for positive class

    Returns:
        Brier score
    """
    return brier_score_loss(y_true, y_prob)


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    output_path: Path,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Plot reliability curve (calibration plot) showing predicted vs actual frequency.

    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities for positive class
        model_name: Name of model for labeling
        output_path: Path to save plot
        n_bins: Number of bins for probability discretization

    Returns:
        Dictionary with calibration metrics (brier_score, ece)
    """
    # Compute calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )

    # Compute Brier score
    brier = compute_brier_score(y_true, y_prob)

    # Compute Expected Calibration Error (ECE)
    # ECE = weighted average of |predicted - actual| across bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    # Create plot
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot calibration curve
    ax.plot(
        mean_predicted_value,
        fraction_of_positives,
        "s-",
        label=f"{model_name} (Brier={brier:.4f}, ECE={ece:.4f})",
        color="blue",
        linewidth=2,
        markersize=8,
    )

    # Plot perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=2)

    ax.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax.set_ylabel("Fraction of Positives", fontsize=12)
    ax.set_title(f"Calibration Curve: {model_name}", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    # Add text box with interpretation
    textstr = f"Brier Score: {brier:.4f}\nECE: {ece:.4f}"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    ax.text(
        0.05,
        0.95,
        textstr,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=props,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return {"brier_score": brier, "ece": ece}


def calibrate_model(
    model, X_train: np.ndarray, y_train: np.ndarray, method: str = "isotonic"
) -> CalibratedClassifierCV:
    """
    Wrap a model with probability calibration.

    Args:
        model: Base classifier (must have predict_proba)
        X_train: Training features
        y_train: Training labels
        method: 'isotonic' (non-parametric) or 'sigmoid' (Platt scaling)

    Returns:
        CalibratedClassifierCV wrapper
    """
    calibrated = CalibratedClassifierCV(
        model, method=method, cv=config.N_FOLDS, n_jobs=-1
    )
    calibrated.fit(X_train, y_train)
    return calibrated


def assess_calibration_quality(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[str, str]:
    """
    Assess calibration quality based on Brier score and ECE.

    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities

    Returns:
        Tuple of (quality_label, interpretation)
    """
    brier = compute_brier_score(y_true, y_prob)

    # Compute ECE
    n_bins = 10
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    # Thresholds for quality assessment
    # Brier score: < 0.1 excellent, < 0.15 good, < 0.25 acceptable
    # ECE: < 0.05 excellent, < 0.1 good, < 0.2 acceptable

    if brier < 0.1 and ece < 0.05:
        quality = "well"
        interpretation = "excellent"
    elif brier < 0.15 and ece < 0.1:
        quality = "well"
        interpretation = "good"
    elif brier < 0.25 and ece < 0.2:
        quality = "moderately"
        interpretation = "acceptable"
    else:
        quality = "poorly"
        interpretation = "poor"

    return quality, interpretation


def print_calibration_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    sample_bins: list = [0.3, 0.5, 0.7],
) -> None:
    """
    Print a human-readable calibration summary.

    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        model_name: Name of model
        sample_bins: List of probability thresholds to analyze
    """
    brier = compute_brier_score(y_true, y_prob)
    quality, interpretation = assess_calibration_quality(y_true, y_prob)

    print(f"\n{'='*80}")
    print(f"Probability Calibration Assessment: {model_name}")
    print(f"{'='*80}")
    print(f"Brier Score: {brier:.4f} (lower is better, perfect=0.0)")
    print(f"Calibration Quality: {interpretation.upper()} ({quality} calibrated)")

    # Show empirical frequencies at sample probability bins
    print("\nEmpirical Churn Rates at Predicted Probabilities:")
    for prob_threshold in sample_bins:
        # Find samples with predicted probability near this threshold
        tolerance = 0.1
        mask = (y_prob >= prob_threshold - tolerance) & (
            y_prob <= prob_threshold + tolerance
        )
        if mask.sum() > 0:
            empirical_rate = y_true[mask].mean()
            count = mask.sum()
            print(
                f"  Predicted ~{prob_threshold:.1f}: "
                f"{empirical_rate:.1%} actually churned "
                f"(n={count} samples)"
            )

    print(f"{'='*80}")
