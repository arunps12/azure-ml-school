import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from azure_ml_school.inference.backend import (
    Backend,
    Local,
)


@pytest.fixture
def backend(tmp_path):
    return Local(database=tmp_path / "predictions.db")


@pytest.fixture
def model_input(batch_input):
    return pd.DataFrame(batch_input)


@pytest.fixture
def model_output():
    return [
        {
            "prediction": "Adelie",
            "confidence": 0.95,
        },
        {
            "prediction": "Chinstrap",
            "confidence": 0.92,
        },
        {
            "prediction": "Gentoo",
            "confidence": 0.98,
        },
    ]


def test_backend_interface(backend):
    assert isinstance(backend, Backend)


def test_save_creates_database(
    backend,
    model_input,
    model_output,
):
    backend.save(
        model_input,
        model_output,
    )

    assert backend.database.is_file()


def test_save_and_load(
    backend,
    model_input,
    model_output,
):
    backend.save(
        model_input,
        model_output,
    )

    data = backend.load()

    assert len(data) == 3

    assert set(data["prediction"]) == {
        "Adelie",
        "Chinstrap",
        "Gentoo",
    }

    assert "confidence" in data.columns
    assert "date" in data.columns
    assert "uuid" in data.columns
    assert "target" in data.columns


def test_unique_identifiers(
    backend,
    model_input,
    model_output,
):
    backend.save(model_input, model_output)
    backend.save(model_input, model_output)

    data = backend.load()

    assert len(data) == 6
    assert data["uuid"].is_unique


def test_unlabelled_targets(
    backend,
    model_input,
    model_output,
):
    backend.save(model_input, model_output)

    data = backend.load()

    assert data["target"].isna().all()


def test_load_limit(
    backend,
    model_input,
    model_output,
):
    backend.save(model_input, model_output)

    data = backend.load(limit=2)

    assert len(data) == 2


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit(backend, limit):
    with pytest.raises(
        ValueError,
        match="limit must be at least 1",
    ):
        backend.load(limit=limit)


def test_load_missing_database(backend):
    data = backend.load()

    assert isinstance(data, pd.DataFrame)
    assert data.empty


def test_load_empty_database(backend):
    with closing(sqlite3.connect(backend.database)):
        pass

    assert backend.load().empty


def test_mismatched_input_output(
    backend,
    model_input,
    model_output,
):
    with pytest.raises(
        ValueError,
        match="lengths must match",
    ):
        backend.save(
            model_input,
            model_output[:1],
        )


def test_save_empty_data(backend):
    backend.save(
        pd.DataFrame(),
        [],
    )

    assert not backend.database.exists()


def test_save_does_not_modify_input(
    backend,
    model_input,
    model_output,
):
    original = model_input.copy()

    backend.save(
        model_input,
        model_output,
    )

    pd.testing.assert_frame_equal(
        model_input,
        original,
    )
