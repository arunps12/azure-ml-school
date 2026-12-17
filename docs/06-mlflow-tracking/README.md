# Phase 6 — Local MLflow experiment tracking

[Back to project README](../../README.md)

Run Bash commands from the repository root unless otherwise noted.

## Prerequisites

Complete [Project initialization and environment setup](../01-project-setup/README.md) to create the configuration and download the dataset. Review [Model training and evaluation](../04-model-training/README.md) for training without tracking. Start the local server before using the `--track-mlflow` option.

## MLflow Experiment Tracking

MLflow is used to track machine learning experiments.

The tracking functionality is implemented in:

```text
src/azure_ml_school/common/tracking.py
```

MLflow stores:

- Experiment names.
- Training run names.
- Model parameters.
- Dataset metadata.
- Cross-validation metrics.
- Training artifacts.
- Logged models.
- Model signatures.
- Model input examples.
- Application environment information.

### Start the local MLflow server

Open a terminal in the project directory.

Start the server:

```bash
uv run mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --serve-artifacts \
    --artifacts-destination ./mlartifacts \
    --host 127.0.0.1 \
    --port 5000
```

Keep this terminal running.

The server is available at:

http://127.0.0.1:5000

Open this address in a web browser to access the MLflow user interface.

### MLflow storage

The local server uses:

```text
mlflow.db
mlartifacts/
```

`mlflow.db` stores experiment metadata, parameters, metrics, and registry information.

`mlartifacts/` stores model files and other logged artifacts.

The prediction database is separate:

```text
data/penguins.db
```

Do not confuse the MLflow metadata database with the prediction database.

### Run training with MLflow tracking

Open a second terminal.

Move to the project directory:

```bash
cd ~/projects/personal/azure-ml-school
```

Run training:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --run-name baseline-logistic-regression
```

The application automatically loads its configuration from `.env` and existing environment variables.

### Run another experiment

```bash
uv run azure-ml-train \
    --track-mlflow \
    --run-name logistic-regression-three-folds \
    --n-splits 3 \
    --random-state 123 \
    --output-dir artifacts/experiment-2
```

This creates another MLflow training run.

### Parent and nested runs

Each tracked training execution creates one parent MLflow run.

Each cross-validation fold creates a nested run.

For five-fold cross-validation:

```text
baseline-logistic-regression
├── cross-validation-fold-1
├── cross-validation-fold-2
├── cross-validation-fold-3
├── cross-validation-fold-4
└── cross-validation-fold-5
```

The parent run stores the overall evaluation metrics and final model.

The nested runs store fold-specific information and metrics.

### Logged model parameters

The training workflow logs information such as:

```text
model_type
random_state
n_splits
max_iter
C
solver
cv_strategy
n_features
n_classes
```

### Dataset metadata

The training workflow also records dataset information, including:

- Dataset filename.
- Number of rows.
- Number of columns.
- SHA-256 checksum.

The checksum helps identify whether the dataset used for training has changed.

The original dataset is not automatically uploaded as a complete versioned data asset.

### Inspect the MLflow user interface

Open:

http://127.0.0.1:5000

Select the experiment:

```text
penguins-classification
```

Inspect:

1. The parent training run.
2. Nested cross-validation runs.
3. Model parameters.
4. Evaluation metrics.
5. Dataset metadata.
6. Evaluation artifacts.
7. The logged MLflow model.
8. The model signature.
9. The model input example.

### Compare experiments

Run several experiments using different configurations.

For example:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --run-name experiment-five-folds \
    --n-splits 5
```

```bash
uv run azure-ml-train \
    --track-mlflow \
    --run-name experiment-ten-folds \
    --n-splits 10
```

Use the MLflow interface to compare their metrics and parameters.

### Stop the MLflow server

Return to the terminal running the server.

Press:

```text
Ctrl + C
```

Stopping the server does not delete existing experiments.

Restart the server using the same database and artifact directory to access previous experiments.

## MLflow model packaging

The file:

```text
src/azure_ml_school/inference/mlflow_model.py
```

provides an adapter between the core inference implementation and MLflow.

It implements the MLflow `PythonModel` interface.

Its main methods are:

```text
load_context()
predict()
```

The adapter loads the packaged Joblib model and reuses the prediction logic from `model.py`.

It does not have a separate command-line interface.

MLflow calls these methods automatically when loading and using the logged model.

The architecture is:

```text
Local inference
    |
    v
model.py
    |
    v
model.joblib
```

```text
Registered inference
    |
    v
registered_model.py
    |
    v
MLflow Model Registry
    |
    v
mlflow_model.py
    |
    v
model.py
    |
    v
Packaged model.joblib
```

This design keeps the core prediction logic separate from the MLOps platform.

Local artifact inference does not require MLflow. The MLflow adapter packages the same trained pipeline with its inference interface. Only load logged models and serialized artifacts from sources you trust.

## Verify tracking and model logging

```bash
uv run pytest tests/common/test_tracking.py tests/inference/test_mlflow_model.py tests/pipelines/test_training_mlflow.py -v
```

These tests use isolated tracking stores rather than the running development server.

## Troubleshooting

### MLflow connection refused

Make sure the MLflow server is running.

Start it:

```bash
uv run mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --serve-artifacts \
    --artifacts-destination ./mlartifacts \
    --host 127.0.0.1 \
    --port 5000
```

Check the tracking URI in `.env`:

```dotenv
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

Check whether the server responds:

```bash
curl -I http://127.0.0.1:5000
```

### Port 5000 is already in use

Check which process is listening on the port:

```bash
ss -ltnp | grep ':5000'
```

If another MLflow server is already running, use the existing server if it belongs to this project.

Alternatively, start the server on another available port:

```bash
uv run mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --serve-artifacts \
    --artifacts-destination ./mlartifacts \
    --host 127.0.0.1 \
    --port 5002
```

Update `.env` accordingly:

```dotenv
MLFLOW_TRACKING_URI=http://127.0.0.1:5002
```

## References

- [MLflow documentation](https://mlflow.org/docs/latest/)

---

## Navigation

- Previous: [Model inference and prediction capture](../05-model-inference/README.md)
- Next: [Local MLflow model registry, versioning and promotion](../07-mlflow-model-registry/README.md)
