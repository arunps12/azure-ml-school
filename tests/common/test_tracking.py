import hashlib

import mlflow
import pytest

from azure_ml_school.common.config import load_settings
from azure_ml_school.common.tracking import (
    configure_tracking,
    fold_run,
    get_model_requirements,
    log_dataset_metadata,
    training_run,
)


def test_configure_tracking(mlflow_client):
    settings = load_settings()

    configure_tracking(settings)

    assert mlflow.get_tracking_uri() == settings.mlflow_tracking_uri

    experiment = mlflow_client.get_experiment_by_name(settings.mlflow_experiment_name)

    assert experiment is not None


def test_training_run(mlflow_client):
    settings = load_settings()

    with training_run(
        settings,
        run_name="test-training",
    ) as run_id:
        assert mlflow.active_run() is not None

        mlflow.log_metric(
            "accuracy",
            0.95,
        )

    run = mlflow_client.get_run(run_id)

    assert run.info.status == "FINISHED"

    assert run.info.run_name == "test-training"

    assert run.data.metrics["accuracy"] == pytest.approx(0.95)

    assert run.data.tags["app_env"] == "test"

    assert run.data.tags["pipeline"] == "training"

    assert mlflow.active_run() is None


def test_failed_training_run(mlflow_client):
    settings = load_settings()

    with pytest.raises(
        RuntimeError,
        match="Training failed",
    ):
        with training_run(settings) as run_id:
            raise RuntimeError("Training failed")

    run = mlflow_client.get_run(run_id)

    assert run.info.status == "FAILED"

    assert mlflow.active_run() is None


def test_nested_fold_run(mlflow_client):
    settings = load_settings()

    with training_run(settings) as parent_id:
        with fold_run(
            fold=1,
            train_size=48,
            validation_size=12,
            enabled=True,
        ):
            active = mlflow.active_run()

            assert active is not None

            child_id = active.info.run_id

            mlflow.log_metric(
                "test_accuracy",
                0.9,
            )

        active = mlflow.active_run()

        assert active is not None

        assert active.info.run_id == parent_id

    child = mlflow_client.get_run(child_id)

    assert child.info.status == "FINISHED"

    assert child.data.tags["mlflow.parentRunId"] == parent_id

    assert child.data.params["fold"] == "1"

    assert child.data.params["train_size"] == "48"

    assert child.data.metrics["test_accuracy"] == pytest.approx(0.9)


def test_disabled_fold_tracking():
    with fold_run(
        fold=1,
        train_size=48,
        validation_size=12,
        enabled=False,
    ):
        assert mlflow.active_run() is None


def test_dataset_metadata(
    mlflow_client,
    training_csv,
    training_data,
):
    settings = load_settings()

    with training_run(settings) as run_id:
        log_dataset_metadata(
            dataset_path=training_csv,
            data=training_data,
        )

    run = mlflow_client.get_run(run_id)

    params = run.data.params

    expected_hash = hashlib.sha256(training_csv.read_bytes()).hexdigest()

    assert params["dataset_sha256"] == expected_hash

    assert params["dataset_rows"] == str(len(training_data))

    assert params["dataset_columns"] == str(len(training_data.columns))


def test_model_requirements():
    requirements = get_model_requirements()

    assert all("==" in requirement for requirement in requirements)

    assert any(requirement.startswith("mlflow==") for requirement in requirements)

    assert any(requirement.startswith("scikit-learn==") for requirement in requirements)
