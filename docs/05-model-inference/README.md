# Phase 5 — Model inference and prediction capture

[Back to project README](../../README.md)

Run Bash commands from the repository root unless otherwise noted.

## Local Model Inference

Local model inference is implemented in:

```text
src/azure_ml_school/inference/model.py
```

It loads the saved Scikit-learn Pipeline directly using Joblib.

MLflow is not involved in this inference mode.

### Prediction input

Example input is available in:

```text
examples/predict.json
```

The file contains observations similar to:

```json
[
    {
        "island": "Torgersen",
        "culmen_length_mm": 39.1,
        "culmen_depth_mm": 18.7,
        "flipper_length_mm": 181.0,
        "body_mass_g": 3750.0,
        "sex": "MALE"
    },
    {
        "island": "Dream",
        "culmen_length_mm": 46.5,
        "culmen_depth_mm": 17.9,
        "flipper_length_mm": 192.0,
        "body_mass_g": 3500.0,
        "sex": "FEMALE"
    },
    {
        "island": "Biscoe",
        "culmen_length_mm": 49.2,
        "culmen_depth_mm": 15.2,
        "flipper_length_mm": 215.0,
        "body_mass_g": 5000.0,
        "sex": "MALE"
    }
]
```

### Generate predictions

Train a model first:

```bash
uv run azure-ml-train
```

Generate predictions:

```bash
uv run azure-ml-predict \
    --input examples/predict.json
```

The default model location is:

```text
artifacts/model.joblib
```

The model path can also be provided explicitly:

```bash
uv run azure-ml-predict \
    --model artifacts/model.joblib \
    --input examples/predict.json
```

Use a model from a different training experiment:

```bash
uv run azure-ml-predict \
    --model artifacts/experiment-2/model.joblib \
    --input examples/predict.json
```

### Prediction output

The output contains:

- Predicted species.
- Prediction confidence.
- Probability for each species.

Example output:

```json
[
    {
        "prediction": "Adelie",
        "confidence": 0.95,
        "probabilities": {
            "Adelie": 0.95,
            "Chinstrap": 0.03,
            "Gentoo": 0.02
        }
    }
]
```

The values above are illustrative.

The actual probabilities depend on the trained model.

### Single observation

The inference interface also supports a single JSON observation.

For example:

```bash
cat > /tmp/single-penguin.json <<'EOF'
{
    "island": "Torgersen",
    "culmen_length_mm": 39.1,
    "culmen_depth_mm": 18.7,
    "flipper_length_mm": 181.0,
    "body_mass_g": 3750.0,
    "sex": "MALE"
}
EOF
```

Generate a prediction:

```bash
uv run azure-ml-predict \
    --input /tmp/single-penguin.json
```

### Input validation

Pydantic is used to validate prediction inputs.

The inference interface:

- Validates numerical and categorical input types.
- Rejects unexpected input fields.
- Rejects non-finite numerical values.
- Supports missing feature values.
- Rejects observations where all features are missing.

The preprocessing pipeline handles supported missing values and previously unseen categories.

### Local inference workflow

```text
JSON input
    |
    v
Input validation
    |
    v
Load model.joblib
    |
    v
Feature preprocessing
    |
    v
Model prediction
    |
    v
Predicted species and probabilities
```

Only load Joblib model files from trusted sources.

## Local Prediction Database

The project supports optional prediction storage using SQLite.

The backend is implemented in:

```text
src/azure_ml_school/inference/backend.py
```

Prediction storage is separate from the model inference logic.

### Generate and store predictions

```bash
uv run azure-ml-predict \
    --model artifacts/model.joblib \
    --input examples/predict.json \
    --database data/penguins.db
```

The database is created automatically if it does not exist.

The database contains prediction records with information such as:

- Unique prediction ID.
- Prediction timestamp.
- Input features.
- Predicted species.
- Prediction confidence.
- Target label placeholder.

The target label is initially empty because the actual outcome may not be known during inference.

### Read stored predictions

Use the Python backend:

```bash
uv run python - <<'PY'
from azure_ml_school.inference.backend import Local

backend = Local("data/penguins.db")

predictions = backend.load(limit=10)

print(predictions.to_string(index=False))
PY
```

### Use the configured database path

The database path is also available in application configuration.

```bash
uv run python - <<'PY'
from azure_ml_school.common.config import load_settings
from azure_ml_school.inference.backend import Local

settings = load_settings()

backend = Local(settings.model_backend_database)

print(backend.load(limit=10).to_string(index=False))
PY
```

The local prediction CLI requires the `--database` argument to enable prediction storage.

Defining `MODEL_BACKEND_DATABASE` in `.env` does not automatically enable storage for every inference command.

### Prediction without database storage

```bash
uv run azure-ml-predict \
    --input examples/predict.json
```

### Prediction with database storage

```bash
uv run azure-ml-predict \
    --input examples/predict.json \
    --database data/penguins.db
```

Captured predictions can support later monitoring. The target placeholder is not automatically populated; the prediction database is not a ground-truth dataset.

## Local prediction CLI reference

```bash
uv run azure-ml-predict --help
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `artifacts/model.joblib` | Local model path |
| `--input` | Required | JSON input file |
| `--database` | Not enabled | SQLite prediction database |

## Verify inference and storage

```bash
uv run pytest tests/inference/test_model.py tests/inference/test_backend.py -v
```

## Troubleshooting


### Model file not found

Check whether training artifacts exist:

```bash
ls -lh artifacts/
```

Train the model if required:

```bash
uv run azure-ml-train
```

Alternatively, provide the correct model path:

```bash
uv run azure-ml-predict \
    --model artifacts/v1/model.joblib \
    --input examples/predict.json
```

## References

- [Pydantic](https://docs.pydantic.dev/)
- [Joblib](https://joblib.readthedocs.io/)
- [SQLite](https://www.sqlite.org/docs.html)

---

## Navigation

- Previous: [Model training and evaluation](../04-model-training/README.md)
- Next: [Local MLflow experiment tracking](../06-mlflow-tracking/README.md)
