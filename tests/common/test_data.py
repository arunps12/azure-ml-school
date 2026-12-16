from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from azure_ml_school.common.data import (
    FEATURES,
    NUMERICAL_FEATURES,
    TARGET,
    load_dataset,
    split_features_target,
)


def test_load_dataset(sample_csv: Path):
    """Verify that a valid dataset can be loaded."""

    data = load_dataset(sample_csv)

    assert isinstance(data, pd.DataFrame)
    assert data.shape == (6, 7)
    assert set(FEATURES + [TARGET]).issubset(data.columns)


def test_load_dataset_missing_file(tmp_path: Path):
    """Verify that a missing file raises an exception."""

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "missing.csv")


@pytest.mark.parametrize("column", FEATURES + [TARGET])
def test_load_dataset_missing_columns(
    tmp_path: Path,
    sample_data: pd.DataFrame,
    column: str,
):
    """Verify that every required column is validated."""

    data = sample_data.drop(columns=column)

    path = tmp_path / "invalid.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_dataset(path)


def test_load_dataset_empty(
    tmp_path: Path,
    sample_data: pd.DataFrame,
):
    """Verify that a dataset without observations is rejected."""

    path = tmp_path / "empty.csv"
    sample_data.iloc[:0].to_csv(path, index=False)

    with pytest.raises(ValueError, match="Dataset is empty"):
        load_dataset(path)


def test_load_dataset_ambiguous_sex(
    tmp_path: Path,
    sample_data: pd.DataFrame,
):
    """Verify that ambiguous sex values become missing values."""

    sample_data.loc[0, "sex"] = "."

    path = tmp_path / "ambiguous.csv"
    sample_data.to_csv(path, index=False)

    data = load_dataset(path)

    assert pd.isna(data.loc[0, "sex"])
    assert len(data) == len(sample_data)


def test_load_dataset_missing_target(
    tmp_path: Path,
    sample_data: pd.DataFrame,
):
    """Verify that missing target labels are rejected."""

    sample_data.loc[0, TARGET] = np.nan

    path = tmp_path / "missing_target.csv"
    sample_data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing target labels"):
        load_dataset(path)


def test_load_dataset_invalid_target(
    tmp_path: Path,
    sample_data: pd.DataFrame,
):
    """Verify that unexpected target labels are rejected."""

    sample_data.loc[0, TARGET] = "Unknown"

    path = tmp_path / "invalid_target.csv"
    sample_data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Unexpected target classes"):
        load_dataset(path)


@pytest.mark.parametrize("column", NUMERICAL_FEATURES)
def test_load_dataset_invalid_numeric_value(
    tmp_path: Path,
    sample_data: pd.DataFrame,
    column: str,
):
    """Verify that invalid numerical values are rejected."""

    sample_data[column] = sample_data[column].astype(object)
    sample_data.loc[0, column] = "invalid"

    path = tmp_path / "invalid_numeric.csv"
    sample_data.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_split_features_target(sample_data: pd.DataFrame):
    """Verify that features and target are separated correctly."""

    X, y = split_features_target(sample_data)

    assert X.shape == (6, 6)
    assert y.shape == (6,)
    assert list(X.columns) == FEATURES
    assert TARGET not in X.columns
    assert y.name == TARGET

    pd.testing.assert_series_equal(y, sample_data[TARGET])


def test_split_features_target_returns_copies(
    sample_data: pd.DataFrame,
):
    """Verify that modifying outputs does not change input data."""

    original = sample_data.copy(deep=True)

    X, y = split_features_target(sample_data)

    X.loc[0, "body_mass_g"] = 9999
    y.iloc[0] = "Gentoo"

    pd.testing.assert_frame_equal(sample_data, original)
