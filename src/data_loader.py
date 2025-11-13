"""
Reusable data loading, preprocessing, and resampling utilities.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import config


@dataclass
class DatasetSplits:
    """Container for raw dataset splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    target_col: str


@dataclass
class PreprocessedData:
    """Container for fully preprocessed dataset objects."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: Iterable[str]
    raw_splits: DatasetSplits


def load_raw_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """Load the churn dataset from disk."""
    data_path = file_path or config.DATA_FILE
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Please provide a valid file or generate synthetic data."
        )

    df = pd.read_csv(data_path)
    return df


def infer_target_column(df: pd.DataFrame) -> str:
    """Infer the churn target column name."""
    candidate_columns = ["Churn", "churn", "Exited", "exited", "Churned", "churn_flag"]
    for column in candidate_columns:
        if column in df.columns:
            return column
    raise ValueError(
        "Unable to identify target column. Expected one of: "
        f"{', '.join(candidate_columns)}."
    )


def _create_engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create basic engagement features based on banking-style churn datasets."""
    engineered = df.copy()

    if "Balance" in engineered.columns:
        engineered["HasBalance"] = (engineered["Balance"] > 0).astype(int)
        engineered["BalanceToSalaryRatio"] = engineered["Balance"] / (
            engineered["EstimatedSalary"] + 1e-6
        )

    if "NumOfProducts" in engineered.columns:
        engineered["MultiProduct"] = (engineered["NumOfProducts"] > 1).astype(int)

    if "Tenure" in engineered.columns:
        engineered["TenureYears"] = engineered["Tenure"] / 12.0

    if "IsActiveMember" in engineered.columns and "NumOfProducts" in engineered.columns:
        engineered["ActiveProductMix"] = (
            engineered["IsActiveMember"] * engineered["NumOfProducts"]
        )

    return engineered


def _separate_features_and_target(
    df: pd.DataFrame, target_col: str
) -> Tuple[pd.DataFrame, pd.Series]:
    y = df[target_col]
    if y.dtype == object:
        y = y.str.lower().isin(["yes", "true", "1", "churn", "churned"]).astype(int)
    else:
        y = y.astype(int)

    exclude_cols = {target_col, "RowNumber", "CustomerId", "customer_id", "Surname"}
    X = df.drop(columns=[col for col in exclude_cols if col in df.columns])
    return X, y


def split_dataset(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    *,
    test_size: float,
    random_state: int,
) -> DatasetSplits:
    """Split the dataset into stratified train/test partitions."""
    inferred_target = target_col or infer_target_column(df)
    features, target = _separate_features_and_target(df, inferred_target)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    return DatasetSplits(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        target_col=inferred_target,
    )


def build_preprocessing_pipeline(X_train: pd.DataFrame) -> ColumnTransformer:
    """Construct a preprocessing pipeline for numeric and categorical features."""
    numeric_columns = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [col for col in X_train.columns if col not in numeric_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )

    return preprocessor


def preprocess_splits(
    splits: DatasetSplits,
) -> PreprocessedData:
    """Fit the preprocessing pipeline on training data and transform both splits."""
    preprocessor = build_preprocessing_pipeline(splits.X_train)
    X_train_processed = preprocessor.fit_transform(splits.X_train)
    X_test_processed = preprocessor.transform(splits.X_test)

    feature_names = preprocessor.get_feature_names_out()

    return PreprocessedData(
        X_train=X_train_processed,
        X_test=X_test_processed,
        y_train=splits.y_train.to_numpy(),
        y_test=splits.y_test.to_numpy(),
        preprocessor=preprocessor,
        feature_names=feature_names,
        raw_splits=splits,
    )


def load_and_preprocess_data(
    cfg=config,
) -> PreprocessedData:
    """Primary entry-point for loading, splitting, and preprocessing the churn data."""
    raw_df = load_raw_data(cfg.DATA_FILE)
    raw_df = _create_engagement_features(raw_df)
    splits = split_dataset(
        raw_df,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
    )
    preprocessed = preprocess_splits(splits)
    return preprocessed


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg=config,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE oversampling to the training split."""
    if not cfg.USE_SMOTE:
        return X_train, y_train

    smote = SMOTE(random_state=cfg.RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


def summarize_class_balance(y: np.ndarray) -> Dict[str, int]:
    """Utility to summarise class counts."""
    unique, counts = np.unique(y, return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(unique, counts)}


if __name__ == "__main__":
    dataset = load_and_preprocess_data()
    original_balance = summarize_class_balance(dataset.y_train)
    print("Training class counts:", original_balance)
    if config.USE_SMOTE:
        X_res, y_res = apply_smote(dataset.X_train, dataset.y_train)
        print("Post-SMOTE class counts:", summarize_class_balance(y_res))
