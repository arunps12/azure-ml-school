import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from azure_ml_school.common.data import (
    load_dataset,
    split_features_target,
)
from azure_ml_school.common.preprocessing import (
    build_features_transformer,
)

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
N_SPLITS = 5

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro",
    "log_loss": "neg_log_loss",
}


def build_model(
    random_state: int = RANDOM_STATE,
) -> LogisticRegression:
    """Build the classification model."""

    return LogisticRegression(
        max_iter=1000,
        random_state=random_state,
    )


def build_training_pipeline(
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Combine feature preprocessing and classification."""

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_features_transformer(),
            ),
            (
                "classifier",
                build_model(random_state=random_state),
            ),
        ]
    )


def evaluate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Evaluate the model using stratified cross-validation."""

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    class_counts = y.value_counts()

    if len(class_counts) < 2:
        raise ValueError("At least two target classes are required.")

    if class_counts.min() < n_splits:
        raise ValueError(
            "Each target class must contain at least n_splits observations."
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    scores = cross_validate(
        estimator=pipeline,
        X=X,
        y=y,
        cv=cv,
        scoring=SCORING,
        return_train_score=False,
        error_score="raise",
        n_jobs=1,
    )

    metrics: dict[str, float] = {}

    for metric in SCORING:
        values = scores[f"test_{metric}"]

        # Scikit-learn returns negative log loss.
        if metric == "log_loss":
            values = -values

        metrics[f"cv_{metric}_mean"] = float(np.mean(values))

        metrics[f"cv_{metric}_std"] = float(np.std(values))

    return metrics


def train_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> Pipeline:
    """Fit the final model on the supplied training dataset."""

    pipeline.fit(X, y)

    return pipeline


def save_artifacts(
    model: Pipeline,
    metrics: dict[str, float],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save the trained model and evaluation metrics."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"

    joblib.dump(model, model_path)

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False,
        )

    return model_path, metrics_path


def run_training(
    dataset_path: str | Path,
    output_dir: str | Path,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Execute the complete local training workflow."""

    logger.info("Loading dataset: %s", dataset_path)

    data = load_dataset(dataset_path)
    X, y = split_features_target(data)

    logger.info("Loaded %d observations", len(data))

    pipeline = build_training_pipeline(
        random_state=random_state,
    )

    logger.info(
        "Running %d-fold cross-validation",
        n_splits,
    )

    metrics = evaluate_model(
        pipeline=pipeline,
        X=X,
        y=y,
        n_splits=n_splits,
        random_state=random_state,
    )

    for name, value in metrics.items():
        logger.info("%s: %.4f", name, value)

    logger.info("Training final model")

    model = train_model(
        pipeline=pipeline,
        X=X,
        y=y,
    )

    model_path, metrics_path = save_artifacts(
        model=model,
        metrics=metrics,
        output_dir=output_dir,
    )

    logger.info("Model saved to: %s", model_path)
    logger.info("Metrics saved to: %s", metrics_path)

    return metrics


def main() -> None:
    """Command-line entry point for model training."""

    parser = argparse.ArgumentParser(
        description="Train the Penguins classification model."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/penguins.csv"),
        help="Path to the training dataset.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for training outputs.",
    )

    parser.add_argument(
        "--n-splits",
        type=int,
        default=N_SPLITS,
        help="Number of cross-validation folds.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    run_training(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
