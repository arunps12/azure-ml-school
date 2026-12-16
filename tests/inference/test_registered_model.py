import json
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from azure_ml_school.common.config import Settings
from azure_ml_school.common.registry import ModelRegistry
from azure_ml_school.inference.model import Model
from azure_ml_school.inference.registered_model import RegisteredModel, main


def test_load_by_version(
    registry_settings,
    registered_training,
):
    model = RegisteredModel(
        settings=registry_settings,
        version="1",
    )

    assert model.model_uri == (f"models:/{registry_settings.model_name}/1")


def test_load_by_alias(
    registry_settings,
    registered_training,
):
    model = RegisteredModel(
        settings=registry_settings,
        alias="candidate",
    )

    assert model.model_uri == (f"models:/{registry_settings.model_name}@candidate")


def test_missing_version_and_alias(
    registry_settings,
):
    with pytest.raises(ValueError):
        RegisteredModel(
            settings=registry_settings,
        )


def test_version_and_alias_together(
    registry_settings,
):
    with pytest.raises(ValueError):
        RegisteredModel(
            settings=registry_settings,
            version="1",
            alias="candidate",
        )


def test_registered_model_prediction(
    registry_settings,
    registered_training,
    sample_input,
):
    model = RegisteredModel(
        settings=registry_settings,
        alias="candidate",
    )

    predictions = model.predict(sample_input)

    assert isinstance(predictions, pd.DataFrame)
    assert len(predictions) == 1

    assert predictions.iloc[0]["prediction"] in {
        "Adelie",
        "Chinstrap",
        "Gentoo",
    }

    assert 0.0 <= predictions.iloc[0]["confidence"] <= 1.0


def test_registered_model_batch_prediction(
    registry_settings,
    registered_training,
    batch_input,
):
    model = RegisteredModel(
        settings=registry_settings,
        alias="candidate",
    )

    predictions = model.predict(batch_input)

    assert len(predictions) == len(batch_input)

    probability_columns = [
        column for column in predictions.columns if column.startswith("probability_")
    ]

    assert len(probability_columns) == 3

    np.testing.assert_allclose(
        predictions[probability_columns].sum(axis=1),
        1.0,
    )


def test_registered_model_empty_input(
    registry_settings,
    registered_training,
):
    model = RegisteredModel(
        settings=registry_settings,
        alias="candidate",
    )

    predictions = model.predict([])

    assert predictions.empty
    assert "prediction" in predictions.columns


def test_registered_model_consistency(
    registry_settings,
    registered_training,
    tmp_path,
    batch_input,
):
    local_model = Model(model_path=(tmp_path / "artifacts" / "model.joblib"))

    registered_model = RegisteredModel(
        settings=registry_settings,
        alias="candidate",
    )

    local_predictions = local_model.predict(batch_input)

    registered_predictions = registered_model.predict(batch_input)

    assert registered_predictions["prediction"].tolist() == [
        result.prediction for result in local_predictions
    ]

    np.testing.assert_allclose(
        registered_predictions["confidence"],
        [result.confidence for result in local_predictions],
    )


def test_champion_model_prediction(
    registry_settings,
    registered_training,
    sample_input,
):
    registry = ModelRegistry(registry_settings)

    registry.promote_model()

    model = RegisteredModel(
        settings=registry_settings,
        alias="champion",
    )

    predictions = model.predict(sample_input)

    assert len(predictions) == 1


@pytest.fixture
def mock_registered_prediction(monkeypatch):
    """Mock registered model loading and prediction."""

    settings = Settings(
        app_env="test",
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_experiment_name="test-penguins",
        model_name="test-penguins-classifier",
        model_backend_database="data/test.db",
        model_min_accuracy=0.70,
        model_candidate_alias="candidate",
    )

    predictions = pd.DataFrame(
        [
            {
                "prediction": "Adelie",
                "confidence": 0.95,
                "probability_Adelie": 0.95,
                "probability_Chinstrap": 0.03,
                "probability_Gentoo": 0.02,
            }
        ]
    )

    model = Mock()
    model.predict.return_value = predictions

    model_class = Mock(return_value=model)

    monkeypatch.setattr(
        "azure_ml_school.inference.registered_model.load_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "azure_ml_school.inference.registered_model.RegisteredModel",
        model_class,
    )

    return settings, model_class, model, predictions


@pytest.fixture
def prediction_input_file(tmp_path, sample_input):
    """Create a temporary JSON file for CLI prediction."""

    input_file = tmp_path / "predict.json"

    input_file.write_text(
        json.dumps([sample_input]),
        encoding="utf-8",
    )

    return input_file


def test_cli_predict_by_version(
    monkeypatch,
    mock_registered_prediction,
    prediction_input_file,
    sample_input,
    capsys,
):
    """Verify registered prediction using a model version."""

    settings, model_class, model, predictions = mock_registered_prediction

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-predict-registered",
            "--version",
            "1",
            "--input",
            str(prediction_input_file),
        ],
    )

    main()

    model_class.assert_called_once_with(
        settings=settings,
        version="1",
        alias=None,
    )

    model.predict.assert_called_once_with([sample_input])

    output = capsys.readouterr().out

    assert json.loads(output) == predictions.to_dict(orient="records")


@pytest.mark.parametrize(
    "alias",
    ["candidate", "champion"],
)
def test_cli_predict_by_alias(
    monkeypatch,
    mock_registered_prediction,
    prediction_input_file,
    sample_input,
    capsys,
    alias,
):
    """Verify registered prediction using a model alias."""

    settings, model_class, model, predictions = mock_registered_prediction

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-predict-registered",
            "--alias",
            alias,
            "--input",
            str(prediction_input_file),
        ],
    )

    main()

    model_class.assert_called_once_with(
        settings=settings,
        version=None,
        alias=alias,
    )

    model.predict.assert_called_once_with([sample_input])

    output = capsys.readouterr().out

    assert json.loads(output) == predictions.to_dict(orient="records")


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--version", "1"],
        ["--alias", "candidate"],
        ["--input", "predict.json"],
        [
            "--version",
            "1",
            "--alias",
            "candidate",
            "--input",
            "predict.json",
        ],
    ],
)
def test_cli_invalid_arguments(
    monkeypatch,
    mock_registered_prediction,
    arguments,
):
    """Verify that invalid prediction arguments are rejected."""

    _, model_class, _, _ = mock_registered_prediction

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-predict-registered",
            *arguments,
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 2

    model_class.assert_not_called()


def test_cli_missing_input_file(
    monkeypatch,
    mock_registered_prediction,
    tmp_path,
):
    """Verify that a missing input file raises an error."""

    input_file = tmp_path / "missing.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-predict-registered",
            "--version",
            "1",
            "--input",
            str(input_file),
        ],
    )

    with pytest.raises(FileNotFoundError):
        main()


def test_cli_invalid_json(
    monkeypatch,
    mock_registered_prediction,
    tmp_path,
):
    """Verify that invalid JSON input raises an error."""

    input_file = tmp_path / "invalid.json"

    input_file.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-predict-registered",
            "--version",
            "1",
            "--input",
            str(input_file),
        ],
    )

    with pytest.raises(json.JSONDecodeError):
        main()


def test_cli_help(
    monkeypatch,
    capsys,
):
    """Verify that prediction CLI help is available."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-predict-registered",
            "--help",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 0

    output = capsys.readouterr().out

    assert "--version" in output
    assert "--alias" in output
    assert "--input" in output
