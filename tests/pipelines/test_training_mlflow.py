import json

import mlflow
import numpy as np
import pytest

from azure_ml_school.common.config import load_settings
from azure_ml_school.common.data import (
    split_features_target,
)
from azure_ml_school.inference.model import Model
from azure_ml_school.pipelines.training import (
    run_training,
)


@pytest.fixture
def tracked_training(
    mlflow_client,
    training_csv,
    tmp_path,
):
    """Execute a complete tracked training run."""

    output_dir = tmp_path / "outputs"

    metrics = run_training(
        dataset_path=training_csv,
        output_dir=output_dir,
        n_splits=3,
        random_state=42,
        track_mlflow=True,
        run_name="integration-test",
    )

    settings = load_settings()

    experiment = mlflow_client.get_experiment_by_name(settings.mlflow_experiment_name)

    runs = mlflow_client.search_runs(
        experiment_ids=[experiment.experiment_id],
    )

    parent = next(run for run in runs if run.info.run_name == "integration-test")

    children = [
        run
        for run in runs
        if run.data.tags.get("mlflow.parentRunId") == parent.info.run_id
    ]

    return {
        "parent": parent,
        "children": children,
        "metrics": metrics,
        "output_dir": output_dir,
    }


def test_tracked_training_runs(
    tracked_training,
):
    parent = tracked_training["parent"]
    children = tracked_training["children"]

    assert parent.info.status == "FINISHED"

    assert len(children) == 3

    assert all(child.info.status == "FINISHED" for child in children)

    assert parent.data.params["model_type"] == "LogisticRegression"

    assert parent.data.params["n_splits"] == "3"


def test_aggregated_metrics(
    tracked_training,
):
    parent = tracked_training["parent"]

    metrics = tracked_training["metrics"]

    for name, value in metrics.items():
        assert parent.data.metrics[name] == pytest.approx(value)


def test_fold_metrics(
    tracked_training,
):
    children = tracked_training["children"]

    parent = tracked_training["parent"]

    fold_accuracies = [child.data.metrics["test_accuracy"] for child in children]

    assert parent.data.metrics["cv_accuracy_mean"] == pytest.approx(
        np.mean(fold_accuracies)
    )

    assert parent.data.metrics["cv_accuracy_std"] == pytest.approx(
        np.std(fold_accuracies)
    )

    for child in children:
        assert "test_precision" in child.data.metrics
        assert "test_recall" in child.data.metrics
        assert "test_f1" in child.data.metrics
        assert "test_log_loss" in child.data.metrics


def test_local_artifacts_preserved(
    tracked_training,
):
    output_dir = tracked_training["output_dir"]

    assert (output_dir / "model.joblib").is_file()

    assert (output_dir / "metrics.json").is_file()

    with (output_dir / "metrics.json").open(encoding="utf-8") as file:
        saved_metrics = json.load(file)

    assert saved_metrics == tracked_training["metrics"]


def test_mlflow_artifacts(
    mlflow_client,
    tracked_training,
):
    parent = tracked_training["parent"]

    artifacts = mlflow_client.list_artifacts(
        parent.info.run_id,
        path="evaluation",
    )

    assert any(artifact.path == "evaluation/metrics.json" for artifact in artifacts)


def test_load_logged_model(
    tracked_training,
    training_data,
):
    parent = tracked_training["parent"]

    model_uri = parent.data.tags["model_uri"]

    model = mlflow.pyfunc.load_model(model_uri)

    X, _ = split_features_target(training_data)

    sample = X.head(3)

    predictions = model.predict(sample)

    assert len(predictions) == 3

    assert "prediction" in predictions.columns

    assert "confidence" in predictions.columns

    assert model.metadata.signature is not None


def test_logged_model_consistency(
    tracked_training,
    training_data,
):
    parent = tracked_training["parent"]

    output_dir = tracked_training["output_dir"]

    logged_model = mlflow.pyfunc.load_model(parent.data.tags["model_uri"])

    local_model = Model(
        model_path=output_dir / "model.joblib",
    )

    X, _ = split_features_target(training_data)

    sample = X.head(3)

    logged_results = logged_model.predict(sample)

    local_results = local_model.predict(sample.to_dict(orient="records"))

    assert list(logged_results["prediction"]) == [
        result.prediction for result in local_results
    ]

    np.testing.assert_allclose(
        logged_results["confidence"],
        [result.confidence for result in local_results],
    )


def test_tracking_does_not_change_metrics(
    tracked_training,
    training_csv,
    tmp_path,
):
    untracked_metrics = run_training(
        dataset_path=training_csv,
        output_dir=tmp_path / "untracked",
        n_splits=3,
        random_state=42,
        track_mlflow=False,
    )

    assert tracked_training["metrics"] == pytest.approx(untracked_metrics)


def test_registration_requires_tracking(
    training_csv,
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="registration requires MLflow tracking",
    ):
        run_training(
            dataset_path=training_csv,
            output_dir=tmp_path / "artifacts",
            track_mlflow=False,
            register_model=True,
        )


def test_training_without_registration(
    mlflow_client,
    training_csv,
    tmp_path,
    registry_settings,
):
    from azure_ml_school.common.registry import (
        ModelRegistry,
    )

    run_training(
        dataset_path=training_csv,
        output_dir=tmp_path / "artifacts",
        n_splits=3,
        track_mlflow=True,
        register_model=False,
    )

    registry = ModelRegistry(registry_settings)

    assert registry.list_versions() == []


def test_training_with_registration(
    registry_settings,
    registered_training,
):
    from azure_ml_school.common.registry import (
        ModelRegistry,
    )

    registry = ModelRegistry(registry_settings)

    versions = registry.list_versions()

    assert len(versions) == 1

    assert (
        registered_training["cv_accuracy_mean"] >= registry_settings.model_min_accuracy
    )


def test_training_registration_quality_gate(
    mlflow_client,
    training_csv,
    tmp_path,
    monkeypatch,
):
    from azure_ml_school.common.config import (
        load_settings,
    )
    from azure_ml_school.common.registry import (
        ModelRegistry,
    )

    monkeypatch.setenv(
        "MODEL_MIN_ACCURACY",
        "0.99",
    )

    # Force the quality gate to reject the model.
    monkeypatch.setattr(
        ModelRegistry,
        "passes_quality_gate",
        lambda self, accuracy: False,
    )

    run_training(
        dataset_path=training_csv,
        output_dir=tmp_path / "artifacts",
        n_splits=3,
        track_mlflow=True,
        register_model=True,
    )

    registry = ModelRegistry(load_settings())

    assert registry.list_versions() == []

    assert (tmp_path / "artifacts" / "model.joblib").is_file()

    assert (tmp_path / "artifacts" / "metrics.json").is_file()


def test_registration_run_tags(
    mlflow_client,
    registered_training,
):
    experiment = mlflow_client.get_experiment_by_name("test-penguins")

    runs = mlflow_client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.model_registered = 'true'",
    )

    assert len(runs) == 1

    tags = runs[0].data.tags

    assert tags["registered_model_version"] == "1"

    assert tags["registered_model_name"] == "test-penguins-classifier"
