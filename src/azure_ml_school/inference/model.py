import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from azure_ml_school.common.data import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERICAL_FEATURES,
)
from azure_ml_school.inference.backend import (
    Backend,
    Local,
)

logger = logging.getLogger(__name__)


class Input(BaseModel):
    """Schema for a single penguin observation."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    island: str | None = None
    culmen_length_mm: float | None = None
    culmen_depth_mm: float | None = None
    flipper_length_mm: float | None = None
    body_mass_g: float | None = None
    sex: str | None = None

    @model_validator(mode="after")
    def validate_observation(self) -> "Input":
        """Reject observations without usable features."""

        values = self.model_dump()

        if all(
            value is None or (isinstance(value, str) and value.strip() in {"", "."})
            for value in values.values()
        ):
            raise ValueError("At least one feature must be provided.")

        return self


class Output(BaseModel):
    """Schema for a prediction response."""

    prediction: str

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    probabilities: dict[str, float]


class Model:
    """Reusable inference model for penguin classification."""

    def __init__(
        self,
        model_path: str | Path,
        backend: Backend | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.backend = backend
        self.model = self.load_model()

    def load_model(self) -> Pipeline:
        """Load and validate the trained model artifact."""

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        # Only load trusted Joblib artifacts.
        model = joblib.load(self.model_path)

        if not isinstance(model, Pipeline):
            raise TypeError("Expected a scikit-learn Pipeline.")

        check_is_fitted(model)

        if not hasattr(model, "predict_proba"):
            raise TypeError("Model must support predict_proba.")

        logger.info(
            "Model loaded from: %s",
            self.model_path,
        )

        return model

    def process_input(
        self,
        payload: list[Input],
    ) -> pd.DataFrame:
        """Convert validated observations into model features."""

        data = pd.DataFrame(
            [sample.model_dump() for sample in payload],
            columns=FEATURES,
        )

        # Explicit numeric conversion also handles columns
        # containing only missing values.
        for column in NUMERICAL_FEATURES:
            data[column] = pd.to_numeric(
                data[column],
                errors="raise",
            ).astype(float)

        # Match the missing-value convention used in training.
        for column in CATEGORICAL_FEATURES:
            data[column] = (
                data[column]
                .astype(object)
                .replace(
                    ["", ".", None],
                    float("nan"),
                )
            )

        return data

    def process_output(
        self,
        predictions: Any,
        probabilities: Any,
    ) -> list[Output]:
        """Convert model outputs into readable responses."""

        classes = [str(label) for label in self.model.classes_]

        results = []

        for prediction, probability in zip(
            predictions,
            probabilities,
            strict=True,
        ):
            class_probabilities = {
                label: float(value)
                for label, value in zip(
                    classes,
                    probability,
                    strict=True,
                )
            }

            label = str(prediction)

            results.append(
                Output(
                    prediction=label,
                    confidence=class_probabilities[label],
                    probabilities=class_probabilities,
                )
            )

        return results

    def predict(
        self,
        payload: Input | dict[str, Any] | list[Input | dict[str, Any]],
    ) -> list[Output]:
        """Generate predictions for one or more observations."""

        samples = payload if isinstance(payload, list) else [payload]

        if not samples:
            return []

        validated = [
            sample if isinstance(sample, Input) else Input.model_validate(sample)
            for sample in samples
        ]

        model_input = self.process_input(validated)

        predictions = self.model.predict(model_input)

        probabilities = self.model.predict_proba(model_input)

        results = self.process_output(
            predictions,
            probabilities,
        )

        if self.backend is not None:
            self.backend.save(
                model_input,
                [result.model_dump() for result in results],
            )

        logger.info(
            "Generated %d predictions",
            len(results),
        )

        return results


def main() -> None:
    """Command-line interface for local inference."""

    parser = argparse.ArgumentParser(description="Predict penguin species.")

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/model.joblib"),
        help="Path to the trained model.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a JSON prediction request.",
    )

    parser.add_argument(
        "--database",
        type=Path,
        default=None,
        help="Optional SQLite prediction database.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    with args.input.open(encoding="utf-8") as file:
        payload = json.load(file)

    backend = Local(database=args.database) if args.database is not None else None

    model = Model(
        model_path=args.model,
        backend=backend,
    )

    predictions = model.predict(payload)

    print(
        json.dumps(
            [prediction.model_dump() for prediction in predictions],
            indent=4,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
