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
    model_min_accuracy: float
    model_candidate_alias: str

    def __post_init__(self) -> None:
        """Validate application configuration."""

        if not 0.0 <= self.model_min_accuracy <= 1.0:
            raise ValueError("MODEL_MIN_ACCURACY must be between 0 and 1.")

        if not self.model_candidate_alias.strip():
            raise ValueError("MODEL_CANDIDATE_ALIAS cannot be empty.")


def load_settings() -> Settings:
    """Load application settings from environment variables."""

    load_dotenv(override=False)

    return Settings(
        app_env=os.environ["APP_ENV"],
        mlflow_tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
        mlflow_experiment_name=os.environ["MLFLOW_EXPERIMENT_NAME"],
        model_name=os.environ["MODEL_NAME"],
        model_backend_database=os.environ["MODEL_BACKEND_DATABASE"],
        model_min_accuracy=float(os.environ["MODEL_MIN_ACCURACY"]),
        model_candidate_alias=os.environ["MODEL_CANDIDATE_ALIAS"],
    )
