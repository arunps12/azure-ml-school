import logging
import math
from dataclasses import dataclass

import mlflow
from mlflow.tracking import MlflowClient

from azure_ml_school.common.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegistrationResult:
    """Result of a model registration attempt."""

    registered: bool
    model_name: str
    accuracy: float
    threshold: float
    version: str | None = None
    model_uri: str | None = None
    reason: str | None = None


class ModelRegistry:
    """Manage models in the MLflow Model Registry."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        self.client = MlflowClient(
            tracking_uri=settings.mlflow_tracking_uri,
            registry_uri=settings.mlflow_tracking_uri,
        )

    def passes_quality_gate(self, accuracy: float) -> bool:
        """Check whether a model satisfies the quality gate."""

        if not math.isfinite(accuracy):
            raise ValueError("Accuracy must be finite.")

        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("Accuracy must be between 0 and 1.")

        return accuracy >= self.settings.model_min_accuracy

    def register_model(
        self,
        model_uri: str,
        metrics: dict[str, float],
        run_id: str | None = None,
    ) -> RegistrationResult:
        """Register a model if it passes the quality gate."""

        accuracy = metrics["cv_accuracy_mean"]
        threshold = self.settings.model_min_accuracy
        model_name = self.settings.model_name

        if not self.passes_quality_gate(accuracy):
            logger.warning(
                "Registration skipped: accuracy %.4f is below threshold %.4f.",
                accuracy,
                threshold,
            )

            return RegistrationResult(
                registered=False,
                model_name=model_name,
                accuracy=accuracy,
                threshold=threshold,
                reason="Model did not pass the quality gate.",
            )

        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)

        mlflow.set_registry_uri(self.settings.mlflow_tracking_uri)

        tags = {
            "app_env": self.settings.app_env,
            "model_type": "LogisticRegression",
            "quality_gate": "passed",
            "minimum_accuracy": str(threshold),
        }

        tags.update({name: str(value) for name, value in metrics.items()})

        if run_id is not None:
            tags["training_run_id"] = run_id

        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
            await_registration_for=300,
            tags=tags,
        )

        version = str(model_version.version)

        if model_version.status != "READY":
            raise RuntimeError(
                f"Model version {version} is not ready: {model_version.status}"
            )

        self.client.update_model_version(
            name=model_name,
            version=version,
            description=(
                "Penguin species classification model. "
                f"Cross-validation accuracy: {accuracy:.4f}. "
                f"Minimum required accuracy: {threshold:.4f}."
            ),
        )

        self.set_alias(
            alias=self.settings.model_candidate_alias,
            version=version,
        )

        registered_uri = f"models:/{model_name}/{version}"

        logger.info(
            "Registered model %s version %s",
            model_name,
            version,
        )

        return RegistrationResult(
            registered=True,
            model_name=model_name,
            accuracy=accuracy,
            threshold=threshold,
            version=version,
            model_uri=registered_uri,
        )

    def list_versions(self) -> list[dict[str, object]]:
        """List all registered versions of the configured model."""

        versions = self.client.search_model_versions(
            filter_string=f"name = '{self.settings.model_name}'"
        )

        results: list[dict[str, object]] = [
            {
                "name": version.name,
                "version": str(version.version),
                "status": version.status,
                "run_id": version.run_id,
                "aliases": list(version.aliases or []),
                "tags": dict(version.tags or {}),
            }
            for version in versions
        ]

        return sorted(
            results,
            key=lambda item: int(str(item["version"])),
            reverse=True,
        )

    def set_alias(
        self,
        alias: str,
        version: str,
    ) -> None:
        """Assign an alias to a registered model version."""

        self.client.set_registered_model_alias(
            name=self.settings.model_name,
            alias=alias,
            version=version,
        )

        logger.info(
            "Alias %s assigned to model version %s",
            alias,
            version,
        )

    def get_version_by_alias(self, alias: str) -> str:
        """Resolve an alias to a model version."""

        model_version = self.client.get_model_version_by_alias(
            name=self.settings.model_name,
            alias=alias,
        )

        return str(model_version.version)

    def promote_model(
        self,
        source_alias: str = "candidate",
        target_alias: str = "champion",
    ) -> str:
        """Promote a model by assigning another alias."""

        version = self.get_version_by_alias(source_alias)

        self.set_alias(
            alias=target_alias,
            version=version,
        )

        logger.info(
            "Promoted model version %s from %s to %s",
            version,
            source_alias,
            target_alias,
        )

        return version
