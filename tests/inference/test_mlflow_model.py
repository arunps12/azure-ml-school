from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from azure_ml_school.inference.mlflow_model import MLflowModel
from azure_ml_school.inference.model import Model


@pytest.fixture
def wrapper(model_path):
    model = MLflowModel()

    context = SimpleNamespace(
        artifacts={
            "model": str(model_path),
        }
    )

    model.load_context(context)

    return model


def test_load_context(wrapper):
    assert isinstance(
        wrapper.model,
        Model,
    )


def test_single_prediction(
    wrapper,
    sample_input,
):
    data = pd.DataFrame([sample_input])

    results = wrapper.predict(
        context=None,
        model_input=data,
    )

    assert results.shape == (1, 5)

    assert list(results.columns) == [
        "prediction",
        "confidence",
        "probability_Adelie",
        "probability_Chinstrap",
        "probability_Gentoo",
    ]


def test_batch_prediction(
    wrapper,
    batch_input,
):
    results = wrapper.predict(
        context=None,
        model_input=pd.DataFrame(batch_input),
    )

    assert len(results) == len(batch_input)


def test_probability_sum(
    wrapper,
    batch_input,
):
    results = wrapper.predict(
        context=None,
        model_input=pd.DataFrame(batch_input),
    )

    probabilities = results[
        [
            "probability_Adelie",
            "probability_Chinstrap",
            "probability_Gentoo",
        ]
    ]

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-7,
    )


def test_missing_values(
    wrapper,
    sample_input,
):
    sample_input["body_mass_g"] = np.nan
    sample_input["sex"] = None

    results = wrapper.predict(
        context=None,
        model_input=pd.DataFrame([sample_input]),
    )

    assert len(results) == 1

    assert np.isfinite(results["confidence"].iloc[0])


def test_consistency_with_local_model(
    wrapper,
    model_path,
    batch_input,
):
    local_model = Model(
        model_path=model_path,
    )

    local_results = local_model.predict(batch_input)

    mlflow_results = wrapper.predict(
        context=None,
        model_input=pd.DataFrame(batch_input),
    )

    for index, local_result in enumerate(local_results):
        row = mlflow_results.iloc[index]

        assert row["prediction"] == local_result.prediction

        assert row["confidence"] == pytest.approx(local_result.confidence)

        for label, probability in local_result.probabilities.items():
            assert row[f"probability_{label}"] == pytest.approx(probability)


def test_empty_input(wrapper):
    results = wrapper.predict(
        context=None,
        model_input=pd.DataFrame(),
    )

    assert results.empty

    assert len(results.columns) == 5
