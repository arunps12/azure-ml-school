import argparse
import json
import logging
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from azure_ml_school.common.config import Settings, load_settings
from azure_ml_school.common.data import (
    load_dataset,
    split_features_target,
)
from azure_ml_school.common.preprocessing import (
    build_features_transformer,
)
from azure_ml_school.common.registry import ModelRegistry
from azure_ml_school.common.tracking import (
    fold_run,
    log_dataset_metadata,
    log_training_results,
    training_run,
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
    """Combine preprocessing and classification."""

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
    track_mlflow: bool = False,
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

    fold_scores: dict[str, list[float]] = {metric: [] for metric in SCORING}

    for fold, (train_indices, test_indices) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        logger.info(
            "Training cross-validation fold %d/%d",
            fold,
            n_splits,
        )

        X_train = X.iloc[train_indices]
        X_test = X.iloc[test_indices]

        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        with fold_run(
            fold=fold,
            train_size=len(X_train),
            validation_size=len(X_test),
            enabled=track_mlflow,
        ):
            # Each fold must have an independent model
            # and independently fitted preprocessing.
            fold_model = clone(pipeline)

            fold_model.fit(
                X_train,
                y_train,
            )

            metrics = {}

            for metric, scorer_name in SCORING.items():
                scorer = get_scorer(scorer_name)

                value = float(
                    scorer(
                        fold_model,
                        X_test,
                        y_test,
                    )
                )

                if metric == "log_loss":
                    value = -value

                fold_scores[metric].append(value)

                metrics[f"test_{metric}"] = value

            if track_mlflow:
                mlflow.log_metrics(metrics)

            logger.info(
                "Fold %d accuracy: %.4f",
                fold,
                metrics["test_accuracy"],
            )

    results: dict[str, float] = {}

    for metric, values in fold_scores.items():
        results[f"cv_{metric}_mean"] = float(np.mean(values))

        results[f"cv_{metric}_std"] = float(np.std(values))

    return results


def train_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> Pipeline:
    """Fit the final model on the supplied dataset."""

    pipeline.fit(X, y)

    return pipeline


def save_artifacts(
    model: Pipeline,
    metrics: dict[str, float],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save the trained model and evaluation metrics."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"

    joblib.dump(
        model,
        model_path,
    )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False,
        )

    return model_path, metrics_path


def _execute_training(
    dataset_path: str | Path,
    output_dir: str | Path,
    n_splits: int,
    random_state: int,
    track_mlflow: bool,
    register_model: bool = False,
    settings: Settings | None = None,
) -> dict[str, float]:
    """Execute the core training workflow."""

    logger.info(
        "Loading dataset: %s",
        dataset_path,
    )

    data = load_dataset(dataset_path)

    X, y = split_features_target(data)

    logger.info(
        "Loaded %d observations",
        len(data),
    )

    pipeline = build_training_pipeline(
        random_state=random_state,
    )

    # Log training parameters and dataset metadata.
    if track_mlflow:
        classifier = pipeline.named_steps["classifier"]

        mlflow.log_params(
            {
                "model_type": type(classifier).__name__,
                "random_state": random_state,
                "n_splits": n_splits,
                "max_iter": classifier.max_iter,
                "C": classifier.C,
                "solver": classifier.solver,
                "cv_strategy": "StratifiedKFold",
                "n_features": X.shape[1],
                "n_classes": y.nunique(),
            }
        )

        log_dataset_metadata(
            dataset_path=dataset_path,
            data=data,
        )

    # Evaluate the model using cross-validation.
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
        track_mlflow=track_mlflow,
    )

    for name, value in metrics.items():
        logger.info(
            "%s: %.4f",
            name,
            value,
        )

    # Train the final model on the complete dataset.
    logger.info("Training final model")

    model = train_model(
        pipeline=pipeline,
        X=X,
        y=y,
    )

    # Save local model and evaluation artifacts.
    model_path, metrics_path = save_artifacts(
        model=model,
        metrics=metrics,
        output_dir=output_dir,
    )

    logger.info(
        "Model saved to: %s",
        model_path,
    )

    logger.info(
        "Metrics saved to: %s",
        metrics_path,
    )

    # Log the trained model and evaluation results to MLflow.
    if track_mlflow:
        # Select representative observations for
        # the MLflow model input example.
        input_example = (
            X.groupby(
                y,
                sort=False,
            )
            .head(1)
            .copy()
        )

        # Include a missing-value example so the
        # signature can represent optional inputs.
        missing_example = input_example.iloc[[0]].copy()

        for column in missing_example.columns:
            missing_example[column] = None

        missing_example["island"] = input_example["island"].iloc[0]

        input_example = pd.concat(
            [
                input_example,
                missing_example,
            ],
            ignore_index=True,
        )

        model_uri = log_training_results(
            metrics=metrics,
            model_path=model_path,
            metrics_path=metrics_path,
            input_example=input_example,
        )

        # Register the logged model if registration is enabled.
        if register_model:
            if settings is None:
                raise ValueError("Registration requires application settings.")

            registry = ModelRegistry(settings)

            active_run = mlflow.active_run()

            run_id = active_run.info.run_id if active_run is not None else None

            registration = registry.register_model(
                model_uri=model_uri,
                metrics=metrics,
                run_id=run_id,
            )

            # Record the registration outcome in the training run.
            mlflow.set_tag(
                "model_registered",
                str(registration.registered).lower(),
            )

            if registration.registered:
                mlflow.set_tag(
                    "registered_model_name",
                    registration.model_name,
                )

                mlflow.set_tag(
                    "registered_model_version",
                    registration.version,
                )

                mlflow.set_tag(
                    "registered_model_uri",
                    registration.model_uri,
                )

            else:
                mlflow.set_tag(
                    "registration_reason",
                    registration.reason,
                )

    return metrics


def run_training(
    dataset_path: str | Path,
    output_dir: str | Path,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    track_mlflow: bool = False,
    run_name: str = "penguins-training",
    register_model: bool = False,
) -> dict[str, float]:
    """Run training with optional MLflow tracking and registration."""

    # Model registration requires MLflow experiment tracking.
    if register_model and not track_mlflow:
        raise ValueError("Model registration requires MLflow tracking.")

    # Execute local training without MLflow.
    if not track_mlflow:
        return _execute_training(
            dataset_path=dataset_path,
            output_dir=output_dir,
            n_splits=n_splits,
            random_state=random_state,
            track_mlflow=False,
        )

    # Load application settings once.
    settings = load_settings()

    # Execute training inside the parent MLflow run.
    with training_run(
        settings=settings,
        run_name=run_name,
    ):
        return _execute_training(
            dataset_path=dataset_path,
            output_dir=output_dir,
            n_splits=n_splits,
            random_state=random_state,
            track_mlflow=True,
            register_model=register_model,
            settings=settings,
        )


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

    parser.add_argument(
        "--track-mlflow",
        action="store_true",
        help="Enable MLflow experiment tracking.",
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="penguins-training",
        help="Name of the MLflow training run.",
    )

    parser.add_argument(
        "--register-model",
        action="store_true",
        help="Register the trained model if it passes the quality gate.",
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
        track_mlflow=args.track_mlflow,
        run_name=args.run_name,
        register_model=args.register_model,
    )


if __name__ == "__main__":
    main()
