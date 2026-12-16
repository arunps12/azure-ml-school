from pathlib import Path

import joblib
import pandas as pd
import pytest

from azure_ml_school.common.data import split_features_target
from azure_ml_school.inference.model import Model
from azure_ml_school.pipelines.training import (
    build_training_pipeline,
    train_model,
)


@pytest.fixture
def model_path(
    training_data: pd.DataFrame,
    tmp_path: Path,
) -> Path:
    """Train and save a temporary model for inference tests."""

    X, y = split_features_target(training_data)

    pipeline = build_training_pipeline()

    model = train_model(pipeline, X, y)

    path = tmp_path / "model.joblib"

    joblib.dump(model, path)

    return path


@pytest.fixture
def inference_model(
    model_path: Path,
) -> Model:
    """Return a loaded inference model."""

    return Model(model_path=model_path)


@pytest.fixture
def sample_input() -> dict:
    """Return a single valid prediction request."""

    return {
        "island": "Torgersen",
        "culmen_length_mm": 39.1,
        "culmen_depth_mm": 18.7,
        "flipper_length_mm": 181.0,
        "body_mass_g": 3750.0,
        "sex": "MALE",
    }


@pytest.fixture
def batch_input(
    sample_input: dict,
) -> list[dict]:
    """Return multiple valid prediction requests."""

    return [
        sample_input,
        {
            "island": "Dream",
            "culmen_length_mm": 46.5,
            "culmen_depth_mm": 17.9,
            "flipper_length_mm": 192.0,
            "body_mass_g": 3500.0,
            "sex": "FEMALE",
        },
        {
            "island": "Biscoe",
            "culmen_length_mm": 49.2,
            "culmen_depth_mm": 15.2,
            "flipper_length_mm": 215.0,
            "body_mass_g": 5000.0,
            "sex": "MALE",
        },
    ]
