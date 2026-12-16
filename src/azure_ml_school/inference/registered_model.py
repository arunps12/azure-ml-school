import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from azure_ml_school.common.config import (
    Settings,
    load_settings,
)
from azure_ml_school.inference.model import Input


class RegisteredModel:
    """Load and use a registered MLflow model."""

    def __init__(
        self,
        settings: Settings,
        version: str | None = None,
        alias: str | None = None,
    ) -> None:

        if (version is None) == (alias is None):
            raise ValueError("Specify either a model version or an alias.")

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        mlflow.set_registry_uri(settings.mlflow_tracking_uri)

        if version is not None:
            self.model_uri = f"models:/{settings.model_name}/{version}"

        else:
            self.model_uri = f"models:/{settings.model_name}@{alias}"

        self.model = mlflow.pyfunc.load_model(self.model_uri)

    def predict(
        self,
        payload: (Input | dict[str, Any] | list[Input | dict[str, Any]]),
    ) -> pd.DataFrame:
        """Generate predictions using a registered model."""

        samples = payload if isinstance(payload, list) else [payload]

        if not samples:
            return pd.DataFrame(
                columns=[
                    "prediction",
                    "confidence",
                    "probability_Adelie",
                    "probability_Chinstrap",
                    "probability_Gentoo",
                ]
            )

        validated = [
            sample if isinstance(sample, Input) else Input.model_validate(sample)
            for sample in samples
        ]

        model_input = pd.DataFrame([sample.model_dump() for sample in validated])

        predictions = self.model.predict(model_input)

        if not isinstance(predictions, pd.DataFrame):
            raise TypeError("Expected predictions as a pandas DataFrame.")

        return predictions


def main() -> None:
    """Run inference using a registered model."""

    parser = argparse.ArgumentParser(
        description="Predict using a registered MLflow model."
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the input JSON file.",
    )

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument(
        "--version",
        type=str,
        help="Registered model version.",
    )

    group.add_argument(
        "--alias",
        type=str,
        help="Registered model alias.",
    )

    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as file:
        payload = json.load(file)

    settings = load_settings()

    model = RegisteredModel(
        settings=settings,
        version=args.version,
        alias=args.alias,
    )

    predictions = model.predict(payload)

    print(
        predictions.to_json(
            orient="records",
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
