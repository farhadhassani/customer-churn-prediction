"""
Model factory utilities and hyperparameter tuning for churn prediction.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import xgboost as xgb
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config


def get_logreg_model(cfg=config) -> LogisticRegression:
    """Instantiate a logistic regression model using configuration defaults."""
    return LogisticRegression(**cfg.LOGISTIC_REGRESSION_PARAMS)


def get_rf_model(cfg=config) -> RandomForestClassifier:
    """Instantiate a random forest model using configuration defaults."""
    params = cfg.RANDOM_FOREST_PARAMS.copy()
    params.setdefault("n_jobs", -1)
    return RandomForestClassifier(**params)


def get_xgb_model(cfg=config) -> xgb.XGBClassifier:
    """Instantiate an XGBoost classifier using configuration defaults."""
    params = cfg.XGBOOST_PARAMS.copy()
    params.setdefault("n_jobs", -1)
    return xgb.XGBClassifier(**params)


def _update_scale_pos_weight(
    estimator: xgb.XGBClassifier, y: np.ndarray
) -> xgb.XGBClassifier:
    """Update the XGBoost scale_pos_weight parameter using class distribution."""
    positives = np.sum(y == 1)
    negatives = np.sum(y == 0)
    if positives > 0:
        scale = negatives / positives
        estimator.set_params(scale_pos_weight=scale)
    return estimator


def get_stacking_model(
    base_estimators: Dict[str, object],
    cfg=config,
) -> StackingClassifier:
    """
    Create a stacking ensemble with the provided base estimators.

    Args:
        base_estimators: Mapping of estimator name -> unfitted estimator instance.
        cfg: Configuration module (optional override for testing).
    """
    estimators = [
        (name, clone(estimator)) for name, estimator in base_estimators.items()
    ]
    meta_estimator = LogisticRegression(**cfg.STACKING_META_PARAMS)

    return StackingClassifier(
        estimators=estimators,
        final_estimator=meta_estimator,
        stack_method="predict_proba",
        cv=cfg.N_FOLDS,
        passthrough=False,
        n_jobs=cfg.RANDOM_SEARCH_N_JOBS,
    )


def _get_param_grid(model_name: str, cfg=config) -> Dict[str, Iterable]:
    if model_name == "random_forest":
        return cfg.RANDOM_FOREST_PARAM_GRID
    if model_name == "xgboost":
        return cfg.XGBOOST_PARAM_GRID
    raise ValueError(f"No parameter grid configured for model '{model_name}'.")


def _get_base_estimator(model_name: str, cfg=config):
    if model_name == "random_forest":
        return get_rf_model(cfg)
    if model_name == "xgboost":
        return get_xgb_model(cfg)
    raise ValueError(f"Unsupported model for tuning: {model_name}")


def tune_model(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg=config,
) -> Tuple[object, Dict[str, object]]:
    """
    Tune hyperparameters for a model using RandomizedSearchCV.

    CRITICAL: Uses recall scorer for churn=1 to prioritize catching churners.
    This addresses the business requirement where false negatives (missed churners)
    are more expensive than false positives (unnecessary interventions).

    Returns:
        best_estimator, best_params
    """
    estimator = _get_base_estimator(model_name, cfg)
    if model_name == "xgboost":
        estimator = _update_scale_pos_weight(estimator, y)

    param_grid = _get_param_grid(model_name, cfg)
    cv = StratifiedKFold(
        n_splits=cfg.N_FOLDS,
        shuffle=True,
        random_state=cfg.RANDOM_STATE,
    )

    # Create recall scorer targeting churn=1 (positive class)
    # This ensures hyperparameter tuning optimizes for catching churners
    recall_scorer = make_scorer(recall_score, pos_label=1)

    # Use recall scorer if config specifies it, otherwise fall back to string
    scoring = (
        recall_scorer
        if cfg.HYPERPARAM_TUNING_SCORING == "recall"
        else cfg.HYPERPARAM_TUNING_SCORING
    )

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_grid,
        n_iter=cfg.RANDOM_SEARCH_ITERATIONS,
        scoring=scoring,
        n_jobs=cfg.RANDOM_SEARCH_N_JOBS,
        cv=cv,
        refit=True,
        verbose=1,
        random_state=cfg.RANDOM_STATE,
    )

    search.fit(X, y)
    best_estimator = search.best_estimator_
    if model_name == "xgboost":
        best_estimator = _update_scale_pos_weight(best_estimator, y)

    return best_estimator, search.best_params_
