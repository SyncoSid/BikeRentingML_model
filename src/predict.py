"""Generate bike-demand predictions for the unlabeled test inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .preprocessing import (
        IDENTIFIER_COLUMN,
        prepare_features,
        validate_dataset,
    )
else:
    from preprocessing import (
        IDENTIFIER_COLUMN,
        prepare_features,
        validate_dataset,
    )

PREDICTION_COLUMN = "predicted_cnt"
OUTPUT_COLUMNS = [IDENTIFIER_COLUMN, PREDICTION_COLUMN]


def generate_predictions(
    *,
    model_path: Path,
    test_input_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Load a trained pipeline and save predictions aligned to test input rows."""
    test_inputs = pd.read_csv(test_input_path)
    validate_dataset(
        test_inputs,
        dataset_name="Test inputs",
        require_target=False,
    )
    if IDENTIFIER_COLUMN not in test_inputs.columns:
        raise ValueError(
            f"Test inputs must contain identifier column {IDENTIFIER_COLUMN!r}."
        )

    pipeline = joblib.load(model_path)
    features = prepare_features(test_inputs, dataset_name="Test inputs")
    values = np.asarray(pipeline.predict(features))

    if values.ndim != 1:
        raise ValueError(
            f"Expected one prediction per row, received shape {values.shape}."
        )
    if len(values) != len(test_inputs):
        raise ValueError(
            f"Prediction count ({len(values)}) does not match test input row "
            f"count ({len(test_inputs)})."
        )
    if not np.isfinite(values).all():
        raise ValueError("Predictions contain non-finite values.")

    predictions = pd.DataFrame(
        {
            IDENTIFIER_COLUMN: test_inputs[IDENTIFIER_COLUMN].to_numpy(),
            PREDICTION_COLUMN: values,
        },
        columns=OUTPUT_COLUMNS,
    )
    if list(predictions.columns) != OUTPUT_COLUMNS:
        raise RuntimeError("Prediction output columns do not match the required schema.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)

    saved_predictions = pd.read_csv(output_path)
    if list(saved_predictions.columns) != OUTPUT_COLUMNS:
        raise RuntimeError("Saved prediction file has an unexpected column schema.")
    if len(saved_predictions) != len(test_inputs):
        raise RuntimeError(
            f"Saved prediction row count ({len(saved_predictions)}) does not "
            f"match test input row count ({len(test_inputs)})."
        )
    if not np.isfinite(saved_predictions[PREDICTION_COLUMN].to_numpy()).all():
        raise RuntimeError("Saved prediction file contains non-finite values.")

    return saved_predictions


def project_root() -> Path:
    """Resolve the repository root from this source file."""
    return Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict bike rental demand for the unlabeled test inputs."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root(),
        help="Project root containing data/, models/, and outputs/.",
    )
    args = parser.parse_args()

    predictions = generate_predictions(
        model_path=args.project_root / "models" / "bike_model.joblib",
        test_input_path=args.project_root / "data" / "bike_test_inputs.csv",
        output_path=args.project_root / "outputs" / "predictions.csv",
    )
    print(f"Saved {len(predictions)} predictions.")
    print(
        "Output columns: "
        + ", ".join(predictions.columns.tolist())
    )
    print("The test file has no cnt target, so test accuracy was not calculated.")


if __name__ == "__main__":
    main()
