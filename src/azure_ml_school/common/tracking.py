import hashlib
import logging
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Iterator

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from azure_ml_school.common.config import Settings
from azure_ml_school.inference.mlflow_model import MLflowModel
from azure_ml_school.inference.model import Model

logger = logging.getLogger(__name__)


def configure_tracking(settings: Settings) -> None:
    """Configure the MLflow tracking server and experiment."""

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    mlflow.set_experiment(settings.mlflow_experiment_name)

    logger.info(
        "MLflow tracking URI: %s",
        settings.mlflow_tracking_uri,
    )

    logger.info(
        "MLflow experiment: %s",
        settings.mlflow_experiment_name,
    )


@contextmanager
def training_run(
    settings: Settings,
    run_name: str = "penguins-training",
) -> Iterator[str]:
    """Create the parent MLflow training run."""

    configure_tracking(settings)

    with mlflow.start_run(
        run_name=run_name,
    ) as run:
        mlflow.set_tags(
            {
                "app_env": settings.app_env,
                "pipeline": "training",
                "model_name": settings.model_name,
                "task": "multiclass-classification",
            }
        )

        logger.info(
            "MLflow run ID: %s",
            run.info.run_id,
        )

        yield run.info.run_id


@contextmanager
def fold_run(
    fold: int,
    train_size: int,
    validation_size: int,
    enabled: bool = False,
) -> Iterator[None]:
    """Optionally create a nested cross-validation run."""

    if not enabled:
        yield
        return

    with mlflow.start_run(
        run_name=f"cross-validation-fold-{fold}",
        nested=True,
    ):
        mlflow.log_params(
            {
                "fold": fold,
                "train_size": train_size,
                "validation_size": validation_size,
            }
        )

        mlflow.set_tag(
            "run_type",
            "cross-validation",
        )

        yield


def log_dataset_metadata(
    dataset_path: str | Path,
    data: pd.DataFrame,
) -> None:
    """Log information identifying the training dataset."""

    path = Path(dataset_path)

    checksum = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            checksum.update(chunk)

    mlflow.log_params(
        {
            "dataset_name": path.name,
            "dataset_sha256": checksum.hexdigest(),
            "dataset_rows": len(data),
            "dataset_columns": len(data.columns),
        }
    )


def get_model_requirements() -> list[str]:
    """Return pinned dependencies for model inference."""

    packages = [
        "mlflow",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "joblib",
        "pydantic",
        "cloudpickle",
    ]

    return [f"{package}=={version(package)}" for package in packages]


def log_model(
    model_path: str | Path,
    input_example: pd.DataFrame,
) -> str:
    """Package and log the final model to MLflow."""

    model_path = Path(model_path).resolve()

    # Use the existing inference implementation to
    # generate example predictions.
    model = Model(model_path=model_path)

    wrapper = MLflowModel()
    wrapper.model = model

    output_example = wrapper.predict(
        context=None,
        model_input=input_example,
    )

    signature = infer_signature(
        input_example,
        output_example,
    )

    package_path = Path(__file__).resolve().parents[1]

    model_info = mlflow.pyfunc.log_model(
        name="model",
        python_model=MLflowModel(),
        artifacts={
            "model": str(model_path),
        },
        code_paths=[
            str(package_path),
        ],
        signature=signature,
        input_example=input_example,
        pip_requirements=get_model_requirements(),
    )

    logger.info(
        "MLflow model URI: %s",
        model_info.model_uri,
    )

    return str(model_info.model_uri)


def log_training_results(
    metrics: dict[str, float],
    model_path: str | Path,
    metrics_path: str | Path,
    input_example: pd.DataFrame,
) -> str:
    """Log final training metrics and model artifacts."""

    mlflow.log_metrics(metrics)

    mlflow.log_artifact(
        str(metrics_path),
        artifact_path="evaluation",
    )

    model_uri = log_model(
        model_path=model_path,
        input_example=input_example,
    )

    mlflow.set_tag(
        "model_uri",
        model_uri,
    )

    return model_uri
