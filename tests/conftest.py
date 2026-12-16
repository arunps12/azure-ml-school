from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Return a small synthetic Penguins dataset."""

    return pd.DataFrame(
        {
            "species": [
                "Adelie",
                "Adelie",
                "Chinstrap",
                "Chinstrap",
                "Gentoo",
                "Gentoo",
            ],
            "island": [
                "Torgersen",
                "Torgersen",
                "Dream",
                "Dream",
                "Biscoe",
                "Biscoe",
            ],
            "culmen_length_mm": [39.1, 40.2, 46.5, 48.7, 49.2, 50.1],
            "culmen_depth_mm": [18.7, 17.9, 17.9, 18.5, 15.2, 15.8],
            "flipper_length_mm": [181, 190, 192, 198, 215, 220],
            "body_mass_g": [3750, 3800, 3500, 3900, 5000, 5200],
            "sex": [
                "MALE",
                "FEMALE",
                "FEMALE",
                "MALE",
                "MALE",
                "FEMALE",
            ],
        }
    )


@pytest.fixture
def sample_data_with_missing(
    sample_data: pd.DataFrame,
) -> pd.DataFrame:
    """Return synthetic data containing missing values."""

    data = sample_data.copy()

    data.loc[0, "culmen_length_mm"] = np.nan
    data.loc[1, "culmen_depth_mm"] = np.nan
    data.loc[2, "flipper_length_mm"] = np.nan
    data.loc[3, "body_mass_g"] = np.nan
    data.loc[4, "sex"] = np.nan
    data.loc[5, "island"] = np.nan

    return data


@pytest.fixture
def sample_csv(
    tmp_path: Path,
    sample_data: pd.DataFrame,
) -> Path:
    """Create a temporary CSV file for testing."""

    path = tmp_path / "penguins.csv"
    sample_data.to_csv(path, index=False)

    return path


@pytest.fixture
def training_data(
    sample_data: pd.DataFrame,
) -> pd.DataFrame:
    """Return a larger synthetic dataset for training tests."""

    rng = np.random.default_rng(seed=42)

    data = pd.concat(
        [sample_data.copy() for _ in range(10)],
        ignore_index=True,
    )

    numerical_columns = [
        "culmen_length_mm",
        "culmen_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ]

    for column in numerical_columns:
        data[column] = data[column].astype(float)

        noise = rng.normal(
            loc=0,
            scale=data[column].std() * 0.05,
            size=len(data),
        )

        data[column] += noise

    return data


@pytest.fixture
def training_csv(
    tmp_path: Path,
    training_data: pd.DataFrame,
) -> Path:
    """Create a temporary dataset for training tests."""

    path = tmp_path / "training_penguins.csv"
    training_data.to_csv(path, index=False)

    return path


@pytest.fixture
def mlflow_client(
    tmp_path,
    monkeypatch,
):
    """Provide an isolated MLflow tracking and registry database."""

    previous_uri = mlflow.get_tracking_uri()
    previous_registry_uri = mlflow.get_registry_uri()

    tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"

    experiment_name = "test-penguins"

    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        tracking_uri,
    )

    monkeypatch.setenv(
        "MLFLOW_EXPERIMENT_NAME",
        experiment_name,
    )

    monkeypatch.setenv(
        "APP_ENV",
        "test",
    )

    monkeypatch.setenv(
        "MODEL_NAME",
        "test-penguins-classifier",
    )

    monkeypatch.setenv(
        "MODEL_BACKEND_DATABASE",
        str(tmp_path / "predictions.db"),
    )

    monkeypatch.setenv(
        "MODEL_MIN_ACCURACY",
        "0.70",
    )

    monkeypatch.setenv(
        "MODEL_CANDIDATE_ALIAS",
        "candidate",
    )

    monkeypatch.setattr(
        "azure_ml_school.common.config.load_dotenv",
        lambda *args, **kwargs: False,
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )

    client.create_experiment(
        name=experiment_name,
        artifact_location=(tmp_path / "mlflow-artifacts").as_uri(),
    )

    try:
        yield client

    finally:
        while mlflow.active_run() is not None:
            mlflow.end_run()

        try:
            mlflow.set_experiment(experiment_id="0")

        finally:
            mlflow.set_tracking_uri(previous_uri)
            mlflow.set_registry_uri(previous_registry_uri)


@pytest.fixture
def registry_settings(mlflow_client):
    """Provide isolated registry configuration."""

    from azure_ml_school.common.config import load_settings

    return load_settings()


@pytest.fixture
def registered_training(
    mlflow_client,
    training_csv,
    tmp_path,
):
    """Train and register a model for integration tests."""

    from azure_ml_school.pipelines.training import run_training

    return run_training(
        dataset_path=training_csv,
        output_dir=tmp_path / "artifacts",
        n_splits=3,
        random_state=42,
        track_mlflow=True,
        run_name="registry-test-training",
        register_model=True,
    )
