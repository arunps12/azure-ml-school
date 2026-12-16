import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from azure_ml_school.common.data import FEATURES
from azure_ml_school.inference.backend import Local
from azure_ml_school.inference.model import (
    Input,
    Model,
    Output,
    main,
)
from azure_ml_school.pipelines.training import (
    build_training_pipeline,
)


def test_valid_input(sample_input):
    observation = Input.model_validate(sample_input)

    assert observation.island == "Torgersen"
    assert observation.body_mass_g == 3750.0


@pytest.mark.parametrize(
    "value",
    ["invalid", float("inf"), float("-inf"), float("nan")],
)
def test_invalid_numeric_input(sample_input, value):
    sample_input["body_mass_g"] = value

    with pytest.raises(ValidationError):
        Input.model_validate(sample_input)


def test_unexpected_input_field(sample_input):
    sample_input["unexpected"] = 100

    with pytest.raises(ValidationError):
        Input.model_validate(sample_input)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"island": None, "sex": None},
        {"island": "", "sex": "."},
    ],
)
def test_empty_observation(payload):
    with pytest.raises(
        ValidationError,
        match="At least one feature",
    ):
        Input.model_validate(payload)


def test_load_model(model_path):
    model = Model(model_path=model_path)

    assert hasattr(model.model, "predict")
    assert hasattr(model.model, "predict_proba")


def test_missing_model(tmp_path):
    with pytest.raises(
        FileNotFoundError,
        match="Model not found",
    ):
        Model(model_path=tmp_path / "missing.joblib")


def test_invalid_model_type(tmp_path):
    path = tmp_path / "invalid.joblib"

    joblib.dump(LogisticRegression(), path)

    with pytest.raises(
        TypeError,
        match="scikit-learn Pipeline",
    ):
        Model(model_path=path)


def test_unfitted_model(tmp_path):
    path = tmp_path / "unfitted.joblib"

    joblib.dump(
        build_training_pipeline(),
        path,
    )

    with pytest.raises(NotFittedError):
        Model(model_path=path)


def test_process_input(
    inference_model,
    sample_input,
):
    observation = Input.model_validate(sample_input)

    data = inference_model.process_input([observation])

    assert data.shape == (1, 6)
    assert list(data.columns) == FEATURES


def test_single_prediction(
    inference_model,
    sample_input,
):
    results = inference_model.predict(sample_input)

    assert len(results) == 1
    assert isinstance(results[0], Output)

    assert results[0].prediction in {
        "Adelie",
        "Chinstrap",
        "Gentoo",
    }


def test_pydantic_prediction(
    inference_model,
    sample_input,
):
    observation = Input.model_validate(sample_input)

    results = inference_model.predict(observation)

    assert len(results) == 1


def test_batch_prediction(
    inference_model,
    batch_input,
):
    results = inference_model.predict(batch_input)

    assert len(results) == len(batch_input)

    assert all(isinstance(result, Output) for result in results)


def test_empty_batch(inference_model):
    assert inference_model.predict([]) == []


def test_prediction_probabilities(
    inference_model,
    sample_input,
):
    result = inference_model.predict(sample_input)[0]

    assert set(result.probabilities) == {
        "Adelie",
        "Chinstrap",
        "Gentoo",
    }

    assert all(0 <= value <= 1 for value in result.probabilities.values())

    assert sum(result.probabilities.values()) == pytest.approx(1.0)

    assert result.confidence == pytest.approx(result.probabilities[result.prediction])

    assert result.confidence == pytest.approx(max(result.probabilities.values()))


@pytest.mark.parametrize(
    "field",
    FEATURES,
)
def test_missing_feature(
    inference_model,
    sample_input,
    field,
):
    sample_input[field] = None

    result = inference_model.predict(sample_input)[0]

    assert np.isfinite(result.confidence)


def test_missing_numerical_features(
    inference_model,
):
    result = inference_model.predict(
        {
            "island": "Torgersen",
            "sex": "MALE",
        }
    )[0]

    assert np.isfinite(result.confidence)


def test_missing_categorical_features(
    inference_model,
    sample_input,
):
    sample_input["island"] = None
    sample_input["sex"] = None

    result = inference_model.predict(sample_input)[0]

    assert np.isfinite(result.confidence)


@pytest.mark.parametrize("field", ["island", "sex"])
def test_unknown_category(
    inference_model,
    sample_input,
    field,
):
    sample_input[field] = "Unknown"

    result = inference_model.predict(sample_input)[0]

    assert np.isfinite(result.confidence)


def test_prediction_consistency(
    inference_model,
    sample_input,
):
    first = inference_model.predict(sample_input)
    second = inference_model.predict(sample_input)

    assert first == second


def test_batch_single_consistency(
    inference_model,
    batch_input,
):
    batch_results = inference_model.predict(batch_input)

    single_results = [inference_model.predict(sample)[0] for sample in batch_input]

    for batch, single in zip(
        batch_results,
        single_results,
        strict=True,
    ):
        assert batch.prediction == single.prediction

        assert batch.probabilities == pytest.approx(single.probabilities)


def test_prediction_does_not_modify_input(
    inference_model,
    sample_input,
):
    original = sample_input.copy()

    inference_model.predict(sample_input)

    assert sample_input == original


def test_prediction_with_backend(
    model_path,
    batch_input,
    tmp_path,
):
    backend = Local(database=tmp_path / "predictions.db")

    model = Model(
        model_path=model_path,
        backend=backend,
    )

    predictions = model.predict(batch_input)

    stored = backend.load()

    assert len(stored) == len(predictions)

    assert stored["target"].isna().all()

    assert set(stored["prediction"]) == {result.prediction for result in predictions}


@pytest.mark.parametrize(
    "use_backend",
    [False, True],
)
def test_inference_cli(
    model_path: Path,
    sample_input,
    tmp_path: Path,
    monkeypatch,
    capsys,
    use_backend,
):
    input_path = tmp_path / "request.json"
    database = tmp_path / "predictions.db"

    input_path.write_text(
        json.dumps(sample_input),
        encoding="utf-8",
    )

    arguments = [
        "predict",
        "--model",
        str(model_path),
        "--input",
        str(input_path),
    ]

    if use_backend:
        arguments.extend(["--database", str(database)])

    monkeypatch.setattr(
        "sys.argv",
        arguments,
    )

    main()

    output = json.loads(capsys.readouterr().out)

    assert len(output) == 1
    assert "prediction" in output[0]
    assert "confidence" in output[0]
    assert "probabilities" in output[0]

    assert database.exists() == use_backend
