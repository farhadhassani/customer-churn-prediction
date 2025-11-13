"""
Configuration file for Customer Churn Prediction System
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Data file
DATA_FILE = os.path.join(DATA_DIR, "churn_data.csv")

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_FOLDS = 5
CV_FOLDS = N_FOLDS  # Backward compatibility
# CRITICAL: Changed from "stacking" to "logistic_regression"
# Stacking had only 18.75% recall (missing 81% of churners)
# vs Logistic Regression's 75% recall.
# For churn prediction, recall is more important than precision
# (false negatives are expensive)
PRIMARY_MODEL_NAME = "logistic_regression"

# Class imbalance handling
USE_SMOTE = True
SMOTE_RATIO = 0.5  # Ratio of churn to non-churn after SMOTE (legacy support)
USE_CLASS_WEIGHTS = True

# Hyperparameter tuning
# Changed from "roc_auc" to "recall" to prioritize catching churners
# ROC-AUC can be misleading with class imbalance;
# recall directly measures churn detection
HYPERPARAM_TUNING_SCORING = "recall"
RANDOM_SEARCH_ITERATIONS = 25
RANDOM_SEARCH_N_JOBS = -1

# Model hyperparameters
LOGISTIC_REGRESSION_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
    "class_weight": "balanced" if USE_CLASS_WEIGHTS else None,
}

STACKING_META_PARAMS = {
    "max_iter": 1000,
    "class_weight": "balanced",
    "solver": "lbfgs",
    "random_state": RANDOM_STATE,
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "class_weight": "balanced" if USE_CLASS_WEIGHTS else None,
}

XGBOOST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "eval_metric": "logloss",
    "tree_method": "hist",
    "use_label_encoder": False,
    "scale_pos_weight": 1,  # Will be calculated based on class imbalance
}

RANDOM_FOREST_PARAM_GRID = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [None, 6, 8, 10, 12],
    "min_samples_split": [2, 4, 6, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": [None, "sqrt", "log2"],
}

XGBOOST_PARAM_GRID = {
    "n_estimators": [200, 400, 600, 800],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "gamma": [0, 0.25, 0.5, 1.0],
    "reg_lambda": [1, 3, 5, 7],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
}

# Evaluation metrics (focus on recall for churn)
PRIMARY_METRIC = "recall"  # Most important for churn prediction
SECONDARY_METRIC = "f1"  # Balance precision and recall

# Decision threshold optimization
# Default threshold is 0.5, but for imbalanced churn prediction,
# lower thresholds increase recall (catch more churners) at the cost
# of more false positives.
# Set to None to use default 0.5, or specify a value (e.g., 0.3)
# to prioritize recall
DECISION_THRESHOLD = None  # Will be optimized based on PR curve if None

# Cost matrix for cost-sensitive evaluation
# C_FN: Cost of missing a churner (False Negative) - losing customer CLV
# C_FP: Cost of false alarm (False Positive) - unnecessary intervention
# Default ratio 5:1 reflects that missing a churner is 5x more expensive
COST_FALSE_NEGATIVE = 5.0  # Cost per missed churner
COST_FALSE_POSITIVE = 1.0  # Cost per false alarm

# Churn risk thresholds
CHURN_PROB_THRESHOLDS = {
    "low": 0.25,
    "medium": 0.5,
    "high": 0.75,
}

# Legacy name support
CHURN_RISK_THRESHOLDS = CHURN_PROB_THRESHOLDS

# Retention strategy parameters
RETENTION_STRATEGIES = {
    "high_risk": {
        "intervention": "immediate",
        "offers": ["discount", "upgrade", "personal_call"],
        "priority": "high",
    },
    "medium_risk": {
        "intervention": "standard",
        "offers": ["promotion", "email_campaign"],
        "priority": "medium",
    },
    "low_risk": {
        "intervention": "monitoring",
        "offers": ["newsletter", "loyalty_program"],
        "priority": "low",
    },
}
