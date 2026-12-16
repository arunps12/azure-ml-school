import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse
from sklearn.compose import ColumnTransformer

from azure_ml_school.common.data import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    split_features_target,
)
from azure_ml_school.common.preprocessing import (
    build_features_transformer,
)


def to_dense(data):
    """Convert sparse transformer output to a dense array."""

    return data.toarray() if issparse(data) else np.asarray(data)


def test_build_features_transformer():
    """Verify that the transformer is constructed correctly."""

    transformer = build_features_transformer()

    assert isinstance(transformer, ColumnTransformer)


def test_transform_output_shape(sample_data: pd.DataFrame):
    """Verify the number of transformed features."""

    X, _ = split_features_target(sample_data)

    transformer = build_features_transformer()
    transformed = transformer.fit_transform(X)

    assert transformed.shape == (6, 9)
    assert len(transformer.get_feature_names_out()) == 9


def test_transform_missing_values(
    sample_data_with_missing: pd.DataFrame,
):
    """Verify that numerical and categorical missing values are handled."""

    X, _ = split_features_target(sample_data_with_missing)

    transformer = build_features_transformer()
    transformed = to_dense(transformer.fit_transform(X))

    assert transformed.shape[0] == len(X)
    assert np.isfinite(transformed).all()


def test_numerical_scaling(sample_data: pd.DataFrame):
    """Verify that numerical features are standardized."""

    X, _ = split_features_target(sample_data)

    transformer = build_features_transformer()
    transformed = to_dense(transformer.fit_transform(X))

    numeric = transformed[:, : len(NUMERICAL_FEATURES)]

    np.testing.assert_allclose(
        numeric.mean(axis=0),
        0.0,
        atol=1e-7,
    )

    np.testing.assert_allclose(
        numeric.std(axis=0),
        1.0,
        atol=1e-7,
    )


def test_numerical_imputation(
    sample_data_with_missing: pd.DataFrame,
):
    """Verify that numerical imputation uses column means."""

    X, _ = split_features_target(sample_data_with_missing)

    transformer = build_features_transformer()
    transformer.fit(X)

    imputer = transformer.named_transformers_["numeric"].named_steps["imputer"]

    expected_means = X[NUMERICAL_FEATURES].mean().to_numpy()

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_means,
    )


def test_categorical_imputation(
    sample_data_with_missing: pd.DataFrame,
):
    """Verify that categorical imputation uses frequent values."""

    X, _ = split_features_target(sample_data_with_missing)

    transformer = build_features_transformer()
    transformer.fit(X)

    imputer = transformer.named_transformers_["categorical"].named_steps["imputer"]

    expected_modes = [X[column].mode().iloc[0] for column in CATEGORICAL_FEATURES]

    np.testing.assert_array_equal(
        imputer.statistics_,
        expected_modes,
    )


def test_categorical_encoding(sample_data: pd.DataFrame):
    """Verify that categorical features are one-hot encoded."""

    X, _ = split_features_target(sample_data)

    transformer = build_features_transformer()
    transformed = to_dense(transformer.fit_transform(X))

    categorical = transformed[:, len(NUMERICAL_FEATURES) :]

    assert np.isin(categorical, [0, 1]).all()

    # Each observation has one island and one sex category.
    np.testing.assert_array_equal(
        categorical.sum(axis=1),
        np.full(len(X), 2),
    )


@pytest.mark.parametrize("column", CATEGORICAL_FEATURES)
def test_unknown_categories(
    sample_data: pd.DataFrame,
    column: str,
):
    """Verify that unseen categories are handled during inference."""

    X, _ = split_features_target(sample_data)

    transformer = build_features_transformer()
    transformer.fit(X)

    new_data = X.iloc[[0]].copy()
    new_data[column] = "Unknown"

    transformed = to_dense(transformer.transform(new_data))

    feature_names = transformer.get_feature_names_out()

    category_mask = np.array(
        [name.startswith(f"categorical__{column}_") for name in feature_names]
    )

    assert transformed.shape == (1, 9)
    assert category_mask.any()
    assert np.isfinite(transformed).all()
    assert np.all(transformed[:, category_mask] == 0)


def test_transform_does_not_refit(sample_data: pd.DataFrame):
    """Verify that inference does not change fitted statistics."""

    X, _ = split_features_target(sample_data)

    transformer = build_features_transformer()
    transformer.fit(X)

    scaler = transformer.named_transformers_["numeric"].named_steps["scaler"]

    original_mean = scaler.mean_.copy()

    new_data = X.copy()
    new_data["body_mass_g"] += 10000

    transformer.transform(new_data)

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean,
    )


def test_transform_preserves_input(sample_data: pd.DataFrame):
    """Verify that preprocessing does not modify input data."""

    X, _ = split_features_target(sample_data)
    original = X.copy(deep=True)

    transformer = build_features_transformer()
    transformer.fit_transform(X)

    pd.testing.assert_frame_equal(X, original)


def test_transformer_excludes_target(sample_data: pd.DataFrame):
    """Verify that the target is excluded from transformed features."""

    transformer = build_features_transformer()
    transformer.fit(sample_data)

    feature_names = transformer.get_feature_names_out()

    assert not any("species" in name for name in feature_names)
