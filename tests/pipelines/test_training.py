import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from azure_ml_school.common.data import split_features_target
from azure_ml_school.pipelines.training import (
    SCORING,
    build_model,
    build_training_pipeline,
    evaluate_model,
    main,
    run_training,
    save_artifacts,
    train_model,
)


@pytest.fixture
def fitted_model(
    training_data: pd.DataFrame,
) -> Pipeline:
    """Return a fitted training pipeline."""

    X, y = split_features_target(training_data)

    pipeline = build_training_pipeline()

    return train_model(pipeline, X, y)


def test_build_model():
    """Verify classifier construction."""

    model = build_model(random_state=42)

    assert isinstance(model, LogisticRegression)
    assert model.max_iter == 1000
    assert model.random_state == 42


def test_build_training_pipeline():
    """Verify that preprocessing and classification are combined."""

    pipeline = build_training_pipeline()

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps) == [
        "preprocessing",
        "classifier",
    ]

    assert isinstance(
        pipeline.named_steps["classifier"],
        LogisticRegression,
    )


def test_evaluate_model(training_data: pd.DataFrame):
    """Verify that cross-validation returns valid metrics."""

    X, y = split_features_target(training_data)

    pipeline = build_training_pipeline()

    metrics = evaluate_model(pipeline, X, y)

    expected_keys = {
        f"cv_{metric}_{statistic}"
        for metric in SCORING
        for statistic in ["mean", "std"]
    }

    assert set(metrics) == expected_keys

    assert all(np.isfinite(value) for value in metrics.values())

    for metric in ["accuracy", "precision", "recall", "f1"]:
        assert 0 <= metrics[f"cv_{metric}_mean"] <= 1

    assert metrics["cv_log_loss_mean"] >= 0

    assert all(metrics[f"cv_{metric}_std"] >= 0 for metric in SCORING)


def test_evaluate_model_reproducibility(
    training_data: pd.DataFrame,
):
    """Verify deterministic cross-validation results."""

    X, y = split_features_target(training_data)

    metrics_1 = evaluate_model(
        build_training_pipeline(random_state=42),
        X,
        y,
        random_state=42,
    )

    metrics_2 = evaluate_model(
        build_training_pipeline(random_state=42),
        X,
        y,
        random_state=42,
    )

    assert metrics_1 == pytest.approx(metrics_2)


def test_evaluation_does_not_fit_original_pipeline(
    training_data: pd.DataFrame,
):
    """Verify that cross-validation uses cloned estimators."""

    X, y = split_features_target(training_data)

    pipeline = build_training_pipeline()

    evaluate_model(pipeline, X, y)

    classifier = pipeline.named_steps["classifier"]

    assert not hasattr(classifier, "classes_")


@pytest.mark.parametrize("n_splits", [0, 1])
def test_invalid_number_of_folds(
    training_data: pd.DataFrame,
    n_splits: int,
):
    """Verify that invalid fold counts are rejected."""

    X, y = split_features_target(training_data)

    with pytest.raises(ValueError, match="at least 2"):
        evaluate_model(
            build_training_pipeline(),
            X,
            y,
            n_splits=n_splits,
        )


def test_insufficient_samples_per_class(
    sample_data: pd.DataFrame,
):
    """Verify that insufficient class observations are rejected."""

    X, y = split_features_target(sample_data)

    with pytest.raises(
        ValueError,
        match="Each target class",
    ):
        evaluate_model(
            build_training_pipeline(),
            X,
            y,
            n_splits=5,
        )


def test_single_target_class(
    training_data: pd.DataFrame,
):
    """Verify that single-class training data are rejected."""

    data = training_data[training_data["species"] == "Adelie"]

    X, y = split_features_target(data)

    with pytest.raises(
        ValueError,
        match="At least two target classes",
    ):
        evaluate_model(
            build_training_pipeline(),
            X,
            y,
        )


def test_train_model(training_data: pd.DataFrame):
    """Verify that the final model is fitted."""

    X, y = split_features_target(training_data)

    pipeline = build_training_pipeline()

    model = train_model(pipeline, X, y)

    classifier = model.named_steps["classifier"]

    assert hasattr(classifier, "classes_")

    assert set(classifier.classes_) == {
        "Adelie",
        "Chinstrap",
        "Gentoo",
    }


def test_model_predictions(
    fitted_model: Pipeline,
    training_data: pd.DataFrame,
):
    """Verify that predictions contain valid species labels."""

    X, y = split_features_target(training_data)

    predictions = fitted_model.predict(X)

    assert predictions.shape == (len(X),)
    assert set(predictions).issubset(set(y))


def test_prediction_probabilities(
    fitted_model: Pipeline,
    training_data: pd.DataFrame,
):
    """Verify that predicted probabilities are valid."""

    X, _ = split_features_target(training_data)

    probabilities = fitted_model.predict_proba(X)

    assert probabilities.shape == (len(X), 3)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-7,
    )


def test_save_artifacts(
    fitted_model: Pipeline,
    tmp_path: Path,
):
    """Verify that model and metrics files are created."""

    metrics = {"cv_accuracy_mean": 0.95}

    model_path, metrics_path = save_artifacts(
        model=fitted_model,
        metrics=metrics,
        output_dir=tmp_path / "artifacts",
    )

    assert model_path.is_file()
    assert metrics_path.is_file()

    assert model_path.name == "model.joblib"
    assert metrics_path.name == "metrics.json"

    with metrics_path.open(encoding="utf-8") as file:
        saved_metrics = json.load(file)

    assert saved_metrics == metrics


def test_saved_model_predictions(
    fitted_model: Pipeline,
    training_data: pd.DataFrame,
    tmp_path: Path,
):
    """Verify that serialization preserves predictions."""

    X, _ = split_features_target(training_data)

    original_predictions = fitted_model.predict(X)
    original_probabilities = fitted_model.predict_proba(X)

    model_path, _ = save_artifacts(
        model=fitted_model,
        metrics={},
        output_dir=tmp_path,
    )

    loaded_model = joblib.load(model_path)

    np.testing.assert_array_equal(
        loaded_model.predict(X),
        original_predictions,
    )

    np.testing.assert_allclose(
        loaded_model.predict_proba(X),
        original_probabilities,
    )


def test_run_training(
    training_csv: Path,
    tmp_path: Path,
):
    """Verify the complete training workflow."""

    output_dir = tmp_path / "outputs"

    metrics = run_training(
        dataset_path=training_csv,
        output_dir=output_dir,
        n_splits=5,
        random_state=42,
    )

    assert (output_dir / "model.joblib").is_file()
    assert (output_dir / "metrics.json").is_file()

    assert "cv_accuracy_mean" in metrics
    assert "cv_f1_mean" in metrics

    with (output_dir / "metrics.json").open(encoding="utf-8") as file:
        saved_metrics = json.load(file)

    assert saved_metrics == metrics


def test_training_cli(
    training_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify the command-line training entry point."""

    output_dir = tmp_path / "cli_outputs"

    monkeypatch.setattr(
        "sys.argv",
        [
            "training",
            "--dataset",
            str(training_csv),
            "--output-dir",
            str(output_dir),
            "--n-splits",
            "5",
            "--random-state",
            "42",
        ],
    )

    main()

    assert (output_dir / "model.joblib").is_file()
    assert (output_dir / "metrics.json").is_file()
