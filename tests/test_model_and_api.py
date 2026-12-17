from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src import app as app_module
from src.predict import generate_predictions
from src.preprocessing import prepare_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "bike_model.joblib"
TEST_INPUT_PATH = PROJECT_ROOT / "data" / "bike_test_inputs.csv"


@pytest.fixture(scope="module")
def test_inputs() -> pd.DataFrame:
    return pd.read_csv(TEST_INPUT_PATH)


@pytest.fixture(scope="module")
def client():
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_preprocessing_matches_saved_pipeline_schema(
    test_inputs: pd.DataFrame,
) -> None:
    model = joblib.load(MODEL_PATH)
    features = prepare_features(
        test_inputs.iloc[[0]],
        dataset_name="API test row",
    )

    assert tuple(features.columns) == tuple(
        model.named_steps["preprocessor"].feature_names_in_
    )
    assert "sample_id" not in features.columns
    assert "cnt" not in features.columns
    assert "dteday" not in features.columns
    assert features.iloc[0]["date_day"] == 7


def test_preprocessing_rejects_invalid_date(test_inputs: pd.DataFrame) -> None:
    invalid_row = test_inputs.iloc[[0]].copy()
    invalid_row.loc[:, "dteday"] = "not-a-date"

    with pytest.raises(ValueError, match="invalid 'dteday' values"):
        prepare_features(invalid_row, dataset_name="Invalid test row")


def test_saved_model_loads_as_hist_gradient_boosting_pipeline(
    client: TestClient,
) -> None:
    pipeline = app_module.app.state.pipeline

    assert isinstance(pipeline, Pipeline)
    assert isinstance(
        pipeline.named_steps["model"],
        HistGradientBoostingRegressor,
    )
    assert app_module.app.state.expected_features


def test_prediction_output_has_one_row_per_test_input(
    test_inputs: pd.DataFrame,
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "predictions.csv"
    predictions = generate_predictions(
        model_path=MODEL_PATH,
        test_input_path=TEST_INPUT_PATH,
        output_path=output_path,
    )

    assert list(predictions.columns) == ["sample_id", "predicted_cnt"]
    assert len(predictions) == len(test_inputs)
    assert np.isfinite(predictions["predicted_cnt"].to_numpy()).all()
    assert pd.read_csv(output_path).shape == (len(test_inputs), 2)


def test_health_endpoint_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_prediction_endpoint_returns_predicted_count(
    client: TestClient,
    test_inputs: pd.DataFrame,
) -> None:
    payload = test_inputs.iloc[0].drop(labels=["sample_id"]).to_dict()

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert list(response.json()) == ["predicted_cnt"]
    assert np.isfinite(response.json()["predicted_cnt"])


@pytest.mark.parametrize(
    "change, remove_field",
    [
        ({"dteday": "not-a-date"}, None),
        ({"sample_id": "test-00001"}, None),
        ({"cnt": 10}, None),
        ({}, "hr"),
        ({"season": "not-an-integer"}, None),
    ],
)
def test_prediction_endpoint_rejects_invalid_input(
    client: TestClient,
    test_inputs: pd.DataFrame,
    change: dict[str, object],
    remove_field: str | None,
) -> None:
    payload = test_inputs.iloc[0].drop(labels=["sample_id"]).to_dict()
    if remove_field is not None:
        payload.pop(remove_field)
    payload.update(change)

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_model_has_actionable_startup_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing_model = tmp_path / "missing-bike-model.joblib"
    monkeypatch.setattr(app_module, "MODEL_PATH", missing_model)

    with pytest.raises(FileNotFoundError, match="Trained model not found"):
        with TestClient(app_module.app):
            pass
