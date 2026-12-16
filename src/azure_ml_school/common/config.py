import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Application configuration."""

    app_env: str
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    model_name: str
    model_backend_database: str


def load_settings() -> Settings:
    """Load application settings from environment variables."""

    load_dotenv(override=False)

    return Settings(
        app_env=os.environ["APP_ENV"],
        mlflow_tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
        mlflow_experiment_name=os.environ["MLFLOW_EXPERIMENT_NAME"],
        model_name=os.environ["MODEL_NAME"],
        model_backend_database=os.environ["MODEL_BACKEND_DATABASE"],
    )
