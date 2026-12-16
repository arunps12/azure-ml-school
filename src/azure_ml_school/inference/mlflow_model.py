from typing import Any

import pandas as pd
from mlflow.pyfunc import PythonModel

from azure_ml_school.inference.model import Model


class MLflowModel(PythonModel):
    """MLflow wrapper around the existing inference model."""

    def load_context(
        self,
        context: Any,
    ) -> None:
        """Load the packaged model artifact."""

        self.model = Model(
            model_path=context.artifacts["model"],
        )

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Generate predictions using the existing model."""

        # Convert Pandas missing values into Python None
        # before Pydantic input validation.
        data = model_input.astype(object)

        data = data.where(
            pd.notna(data),
            None,
        )

        payload = data.to_dict(orient="records")

        predictions = self.model.predict(payload)

        records = []

        for result in predictions:
            record = {
                "prediction": result.prediction,
                "confidence": result.confidence,
            }

            for label, probability in result.probabilities.items():
                record[f"probability_{label}"] = probability

            records.append(record)

        return pd.DataFrame(
            records,
            columns=[
                "prediction",
                "confidence",
                "probability_Adelie",
                "probability_Chinstrap",
                "probability_Gentoo",
            ],
        )
