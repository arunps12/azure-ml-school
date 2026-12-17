# Phase 4 — Model training and evaluation

[Back to project README](../../README.md)

Run Bash commands from the repository root unless otherwise noted.

## Machine Learning Model

The project uses Logistic Regression for multiclass classification.

The model is implemented in:

```text
src/azure_ml_school/pipelines/training.py
```

The model is intentionally simple because the main objective is to learn MLOps.

The training pipeline combines:

```text
Input features
      |
      v
Feature preprocessing
      |
      v
Logistic Regression
      |
      v
Predicted species
```

The preprocessing and classification model are stored together in a Scikit-learn Pipeline.

This ensures that the same preprocessing operations are applied during training and inference.

### Model evaluation

The model is evaluated using stratified k-fold cross-validation.

The default number of folds is five.

Stratification helps maintain similar target class proportions across the training and validation folds.

The default random seed is 42.

### Evaluation metrics

The following metrics are calculated:

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified observations |
| Macro precision | Average precision across all species |
| Macro recall | Average recall across all species |
| Macro F1 | Average F1 score across all species |
| Log loss | Measures the quality of predicted probabilities |

The mean and standard deviation are calculated across the cross-validation folds.

The resulting metric names are:

```text
cv_accuracy_mean
cv_accuracy_std
cv_precision_mean
cv_precision_std
cv_recall_mean
cv_recall_std
cv_f1_mean
cv_f1_std
cv_log_loss_mean
cv_log_loss_std
```

## Training workflow

Load and validate the dataset, separate features and labels, construct the preprocessing/model pipeline, perform stratified cross-validation, calculate metrics, refit the final pipeline on the complete dataset, and save local artifacts.

```mermaid
flowchart TD
    A[Load and validate data] --> B[Build preprocessing and model pipeline]
    B --> C[Stratified cross-validation]
    C --> D[Calculate metrics]
    D --> E[Fit final model on all data]
    E --> F[Save model and metrics]
```

Local training is independent of MLflow. For tracked runs and registration, see [Local MLflow experiment tracking](../06-mlflow-tracking/README.md) and [Local MLflow model registry, versioning and promotion](../07-mlflow-model-registry/README.md).

## Local Model Training

Local training does not require a running MLflow server.

It does not load or register a model using MLflow.

### Train using default parameters

From the project root:

```bash
uv run azure-ml-train
```

The default settings are:

```text
Dataset: data/penguins.csv
Output directory: artifacts/
Cross-validation folds: 5
Random seed: 42
MLflow tracking: disabled
Model registration: disabled
```

### Train using explicit parameters

```bash
uv run azure-ml-train \
    --dataset data/penguins.csv \
    --output-dir artifacts \
    --n-splits 5 \
    --random-state 42
```

### Train using different parameters

For example:

```bash
uv run azure-ml-train \
    --dataset data/penguins.csv \
    --output-dir artifacts/experiment-2 \
    --n-splits 3 \
    --random-state 123
```

Using a different output directory prevents overwriting previous local artifacts.

### Training outputs

After successful training, the following files are created:

```text
artifacts/
├── model.joblib
└── metrics.json
```

Check the files:

```bash
ls -lh artifacts/
```

Display the evaluation metrics:

```bash
cat artifacts/metrics.json
```

Display formatted JSON:

```bash
uv run python -m json.tool artifacts/metrics.json
```

### Example baseline results

An earlier local training run using five-fold cross-validation produced approximately:

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.9884 | 0.0108 |
| Macro precision | 0.9892 | 0.0122 |
| Macro recall | 0.9849 | 0.0124 |
| Macro F1 | 0.9867 | 0.0116 |
| Log loss | 0.0365 | 0.0164 |

These are example cross-validation results.

Results may change depending on the dataset, dependency versions, and training configuration.

They are not results from an independent held-out test dataset.

## Training CLI reference

| Command | Purpose |
|---|---|
| `uv run azure-ml-train` | Train locally |
| `uv run azure-ml-train --track-mlflow` | Train and track the experiment |
| `uv run azure-ml-train --track-mlflow --register-model` | Train, track, and conditionally register |

Training arguments:

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `data/penguins.csv` | Training dataset |
| `--output-dir` | `artifacts` | Output directory |
| `--n-splits` | `5` | Cross-validation folds |
| `--random-state` | `42` | Random seed |
| `--track-mlflow` | Disabled | Enable experiment tracking |
| `--run-name` | `penguins-training` | MLflow run name |
| `--register-model` | Disabled | Enable model registration |

```bash
uv run azure-ml-train --help
```

## Verify training

```bash
uv run pytest tests/pipelines/test_training.py -v
```

Cross-validation estimates generalization; there is no separate held-out test set. The saved model is refitted on all available training data. A high cross-validation score is not by itself a production approval.

## References

- [Scikit-learn](https://scikit-learn.org/stable/)
- [Joblib](https://joblib.readthedocs.io/)

---

## Navigation

- Previous: [Data loading and preprocessing](../03-data-preprocessing/README.md)
- Next: [Model inference and prediction capture](../05-model-inference/README.md)
