"""Local FastAPI service for bike rental demand predictions."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

if __package__:
    from .preprocessing import RAW_FEATURE_COLUMNS, prepare_features
else:
    from preprocessing import RAW_FEATURE_COLUMNS, prepare_features

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "bike_model.joblib"


class PredictionRequest(BaseModel):
    """Raw predictor values; identifier and target fields are not accepted."""

    model_config = ConfigDict(extra="forbid")

    dteday: date
    season: int
    yr: int
    mnth: int
    hr: int
    holiday: int
    weekday: int
    workingday: int
    weathersit: int
    temp: float = Field(allow_inf_nan=False)
    atemp: float = Field(allow_inf_nan=False)
    hum: float = Field(allow_inf_nan=False)
    windspeed: float = Field(allow_inf_nan=False)


class PredictionResponse(BaseModel):
    """A single predicted rental count."""

    predicted_cnt: float


if set(PredictionRequest.model_fields) != set(RAW_FEATURE_COLUMNS):
    raise RuntimeError(
        "PredictionRequest fields must match RAW_FEATURE_COLUMNS in "
        "src/preprocessing.py."
    )


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the fitted pipeline once when the API process starts."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `python src\\train.py` from the project root first."
        )

    pipeline = joblib.load(MODEL_PATH)
    named_steps = getattr(pipeline, "named_steps", None)
    preprocessor = named_steps.get("preprocessor") if named_steps is not None else None
    expected_features = getattr(preprocessor, "feature_names_in_", None)
    if expected_features is None:
        raise RuntimeError(
            f"The saved model at {MODEL_PATH} does not expose a fitted "
            "preprocessing schema."
        )

    application.state.pipeline = pipeline
    application.state.expected_features = tuple(expected_features)
    yield


app = FastAPI(
    title="Bike Sharing Demand Prediction API",
    description="Predict hourly bike rental demand from the project feature schema.",
    lifespan=lifespan,
)


@app.get("/")
def read_root() -> dict[str, str]:
    """Describe the local API and link to its interactive documentation."""
    return {
        "message": "Bike Sharing Demand Prediction API",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
def health(request: Request) -> dict[str, str | bool]:
    """Report whether the saved model was loaded during startup."""
    return {
        "status": "ok",
        "model_loaded": hasattr(request.app.state, "pipeline"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    request: Request,
) -> PredictionResponse:
    """Return one demand estimate using the saved preprocessing pipeline."""
    raw_features = pd.DataFrame([payload.model_dump()])
    features = prepare_features(raw_features, dataset_name="API request")

    expected_features = request.app.state.expected_features
    if tuple(features.columns) != expected_features:
        raise HTTPException(
            status_code=500,
            detail=(
                "The request feature schema does not match the saved model's "
                "preprocessing schema."
            ),
        )

    value = float(request.app.state.pipeline.predict(features)[0])
    if not np.isfinite(value):
        raise HTTPException(
            status_code=500,
            detail="The saved model returned a non-finite predicted count.",
        )
    return PredictionResponse(predicted_cnt=value)
