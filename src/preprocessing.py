"""Shared data validation, feature preparation, and model preprocessing."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "cnt"
DATE_COLUMN = "dteday"
IDENTIFIER_COLUMN = "sample_id"

RAW_FEATURE_COLUMNS = (
    DATE_COLUMN,
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)

CATEGORICAL_FEATURES = (
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
)
NUMERIC_FEATURES = (
    "date_day",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)


def validate_dataset(
    frame: pd.DataFrame,
    *,
    dataset_name: str,
    require_target: bool,
) -> None:
    """Raise a clear error if required predictors or target are missing."""
    missing_features = sorted(set(RAW_FEATURE_COLUMNS) - set(frame.columns))
    if missing_features:
        raise ValueError(
            f"{dataset_name} is missing required feature columns: "
            f"{missing_features}"
        )

    if require_target and TARGET_COLUMN not in frame.columns:
        raise ValueError(
            f"{dataset_name} must contain target column {TARGET_COLUMN!r}."
        )
    if require_target and frame[TARGET_COLUMN].isna().any():
        missing_targets = int(frame[TARGET_COLUMN].isna().sum())
        raise ValueError(
            f"{dataset_name} contains {missing_targets} missing "
            f"{TARGET_COLUMN!r} values."
        )


def prepare_features(frame: pd.DataFrame, *, dataset_name: str) -> pd.DataFrame:
    """Prepare predictors and exclude the identifier, raw date, and target."""
    validate_dataset(frame, dataset_name=dataset_name, require_target=False)

    dates = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    invalid_dates = dates.isna()
    if invalid_dates.any():
        examples = frame.loc[invalid_dates, DATE_COLUMN].head(5).tolist()
        raise ValueError(
            f"{dataset_name} contains {int(invalid_dates.sum())} invalid "
            f"{DATE_COLUMN!r} values; examples: {examples}"
        )

    features = frame.loc[:, RAW_FEATURE_COLUMNS].drop(columns=[DATE_COLUMN]).copy()
    features["date_day"] = dates.dt.day

    if IDENTIFIER_COLUMN in features.columns or TARGET_COLUMN in features.columns:
        raise RuntimeError("Identifier or target unexpectedly included as a feature.")

    return features.loc[:, [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]]


def build_preprocessing_pipeline(estimator) -> Pipeline:
    """Build the same imputation, scaling, and encoding stages for each model."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
