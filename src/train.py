"""Compare regression models using the supplied training and validation data."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

if __package__:
    from .preprocessing import (
        TARGET_COLUMN,
        build_preprocessing_pipeline,
        prepare_features,
        validate_dataset,
    )
else:
    from preprocessing import (
        TARGET_COLUMN,
        build_preprocessing_pipeline,
        prepare_features,
        validate_dataset,
    )


def candidate_models() -> dict[str, object]:
    """Return reproducible candidates for validation comparison."""
    return {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            random_state=42,
        ),
    }


def compare_models(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Fit candidates on training rows and rank them by validation MAE."""
    validate_dataset(
        train_frame,
        dataset_name="Training data",
        require_target=True,
    )
    validate_dataset(
        validation_frame,
        dataset_name="Validation data",
        require_target=True,
    )

    x_train = prepare_features(train_frame, dataset_name="Training data")
    x_validation = prepare_features(
        validation_frame,
        dataset_name="Validation data",
    )
    y_train = train_frame[TARGET_COLUMN]
    y_validation = validation_frame[TARGET_COLUMN]

    results: list[dict[str, float | str]] = []
    for model_name, estimator in candidate_models().items():
        pipeline = build_preprocessing_pipeline(estimator)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_validation)

        results.append(
            {
                "model": model_name,
                "validation_mae": mean_absolute_error(y_validation, predictions),
                "validation_rmse": np.sqrt(
                    mean_squared_error(y_validation, predictions)
                ),
                "validation_r2": r2_score(y_validation, predictions),
            }
        )

    comparison = pd.DataFrame(results).sort_values(
        ["validation_mae", "validation_rmse"],
        ascending=[True, True],
        ignore_index=True,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(output_path, index=False)

    return comparison


def fit_final_model(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    model_path: Path,
) -> Pipeline:
    """Refit the validation-selected model on all labeled development rows."""
    validate_dataset(
        train_frame,
        dataset_name="Training data",
        require_target=True,
    )
    validate_dataset(
        validation_frame,
        dataset_name="Validation data",
        require_target=True,
    )

    combined = pd.concat(
        [train_frame, validation_frame],
        ignore_index=True,
    )
    x_combined = prepare_features(
        combined,
        dataset_name="Combined training and validation data",
    )
    y_combined = combined[TARGET_COLUMN]

    pipeline = build_preprocessing_pipeline(
        HistGradientBoostingRegressor(random_state=42)
    )
    pipeline.fit(x_combined, y_combined)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return pipeline


def project_root() -> Path:
    """Resolve the repository root from this source file."""
    return Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and save the final bike-sharing demand model."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root(),
        help="Project root containing data/ and outputs/ (defaults to this repository).",
    )
    args = parser.parse_args()

    data_dir = args.project_root / "data"
    train_frame = pd.read_csv(data_dir / "bike_train.csv")
    validation_frame = pd.read_csv(data_dir / "bike_validation.csv")
    model_path = args.project_root / "models" / "bike_model.joblib"
    fit_final_model(
        train_frame,
        validation_frame,
        model_path=model_path,
    )
    print(
        "Trained HistGradientBoostingRegressor on "
        f"{len(train_frame) + len(validation_frame)} labeled rows."
    )
    print(f"Saved final pipeline to: {model_path}")
    print("Only training and validation data were loaded.")


if __name__ == "__main__":
    main()
