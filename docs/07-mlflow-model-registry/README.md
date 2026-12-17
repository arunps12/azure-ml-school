# Phase 7 — Local MLflow model registry, versioning and promotion

[Back to project README](../../README.md)

The model registry manages registered model versions and aliases. It is separate from experiment tracking: logging saves the trained model within a run, whereas registration makes it a version of a named model.

## 1. Prerequisites

Complete [Phase 1](../01-project-setup/README.md) and start the MLflow server from [Phase 6](../06-mlflow-tracking/README.md). Keep the server running and run the following commands from the project root in a second terminal.

Registry operations are implemented in `src/azure_ml_school/common/registry.py`. The CLI is in `src/azure_ml_school/scripts/registry.py`.

The relevant `.env` settings are:

```dotenv
MODEL_NAME=penguins-classifier
MODEL_MIN_ACCURACY=0.90
MODEL_CANDIDATE_ALIAS=candidate
```

The accuracy threshold above is an example; use the value appropriate for your experiment.

## 2. Train, track and register a model

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name baseline-v1 \
    --random-state 42 \
    --output-dir artifacts/v1
```

This command validates the dataset, performs cross-validation, fits the final preprocessing/model pipeline, saves local artifacts and records the run in MLflow. It logs the trained model, checks the mean cross-validation accuracy, and registers a version only if the quality gate passes. On success, the candidate alias points to the new model version.

The gate requires:

```text
cv_accuracy_mean >= MODEL_MIN_ACCURACY
```

If the gate fails, training artifacts, the logged model and run are still saved, but no new version is registered. The skip reason is recorded and existing aliases remain unchanged.

The `--register-model` flag requires `--track-mlflow`. Without tracking, registration is not supported. The local-only training command is documented in [Phase 4](../04-model-training/README.md).

### Inspect the registry

```bash
uv run azure-ml-registry list
uv run azure-ml-registry resolve --alias candidate
```

Open http://127.0.0.1:5000 and navigate to Models → penguins-classifier to review versions, tags, training run IDs and aliases.

MLflow assigns the version number automatically. A fresh registry starts with version 1; repeated runs in an existing registry can produce higher version numbers. Run names do not determine version numbers. Use the actual registered version everywhere below.

### Test quality-gate rejection

Temporarily require perfect cross-validation accuracy:

```bash
MODEL_MIN_ACCURACY=1.0 \
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name strict-quality-gate \
    --output-dir artifacts/strict-quality-gate
```

If the score is below 1.0, registration is skipped. This command does not change the `.env` file.

## 3. Registered model inference

The registered prediction CLI is implemented in `src/azure_ml_school/inference/registered_model.py`. It loads the model via MLflow, rather than a local Joblib path.

Predict using an existing version:

```bash
uv run azure-ml-predict-registered \
    --version 1 \
    --input examples/predict.json
```

Or predict using the candidate alias:

```bash
uv run azure-ml-predict-registered \
    --alias candidate \
    --input examples/predict.json
```

These correspond to the model URIs `models:/penguins-classifier/1` and `models:/penguins-classifier@candidate`. Supply either `--version` or `--alias`, not both.

Registered inference returns tabular probabilities. Example (illustrative values):

```json
[
    {
        "prediction": "Adelie",
        "confidence": 0.95,
        "probability_Adelie": 0.95,
        "probability_Chinstrap": 0.03,
        "probability_Gentoo": 0.02
    }
]
```

| Feature | Local inference | Registered inference |
|---|---|---|
| Command | `azure-ml-predict` | `azure-ml-predict-registered` |
| Model source | Local Joblib file | MLflow Model Registry |
| MLflow required | No | Yes |
| Version or alias selection | No | Yes |
| Optional SQLite prediction capture | Yes | No |
| Core prediction logic | Scikit-learn | Same Scikit-learn logic |

The adapter `inference/mlflow_model.py` implements the MLflow PythonModel interface. It loads the packaged Joblib pipeline in `load_context()` and reuses the core model's prediction logic in `predict()`. MLflow calls these methods; the adapter is not a separate CLI. See [Phase 6](../06-mlflow-tracking/README.md) for model packaging.

Only load serialized models from a trusted source.

## 4. Promote the candidate

The candidate alias identifies a model for further evaluation. The champion alias identifies the version selected for use.

After reviewing the candidate metrics, metadata and predictions:

```bash
uv run azure-ml-registry resolve --alias candidate
uv run azure-ml-registry promote
uv run azure-ml-registry resolve --alias champion

uv run azure-ml-predict-registered \
    --alias champion \
    --input examples/predict.json
```

The explicit form of promotion is:

```bash
uv run azure-ml-registry promote \
    --from-alias candidate \
    --to-alias champion
```

The candidate alias is not removed. Both aliases can point to the same version. Promotion does not deploy a model or rerun its quality evaluation.

## 5. Register another version and roll back

The following example assumes the model from Step 2 registered as version 1 and was promoted in Step 4. Substitute the actual version numbers if your registry already contains models.

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name baseline-v2 \
    --random-state 123 \
    --output-dir artifacts/v2

uv run azure-ml-registry list
uv run azure-ml-registry resolve --alias candidate
uv run azure-ml-registry resolve --alias champion
```

A successful second registration moves the candidate alias to version 2, but the champion remains version 1 until you promote it. A different random seed can change cross-validation results without necessarily changing the final fitted model.

Compare the two versions directly:

```bash
uv run azure-ml-predict-registered --version 1 --input examples/predict.json
uv run azure-ml-predict-registered --version 2 --input examples/predict.json
```

Or compare the candidate and champion aliases:

```bash
uv run azure-ml-predict-registered --alias candidate --input examples/predict.json
uv run azure-ml-predict-registered --alias champion --input examples/predict.json
```

After reviewing both models, promote the new candidate:

```bash
uv run azure-ml-registry promote
uv run azure-ml-registry resolve --alias champion
```

If version 2 is unsuitable, roll back to version 1:

```bash
uv run azure-ml-registry set-alias --alias champion --version 1
uv run azure-ml-registry resolve --alias champion
uv run azure-ml-predict-registered --alias champion --input examples/predict.json
```

| Operation | Candidate | Champion |
|---|---:|---:|
| Register and promote first model | 1 | 1 |
| Register second model | 2 | 1 |
| Promote second model | 2 | 2 |
| Roll back champion | 2 | 1 |

Rollback does not retrain the previous model. Any running inference service must reload the model or restart to use the changed alias.

## 6. Optional: local HTTP model serving

Unlike the prediction CLI, an HTTP inference service remains running and responds to requests. This is an optional MLflow capability; the HTTP serving procedure is not covered by the verified project test suite.

Keep the tracking server running in terminal 1 (port 5000). In terminal 2, ensure that a champion exists, then start inference on port 5001:

```bash
uv run --env-file .env mlflow models serve \
    --model-uri "models:/penguins-classifier@champion" \
    --host 127.0.0.1 \
    --port 5001 \
    --env-manager local
```

The `--env-file` option is necessary to supply the local configuration to the MLflow CLI, which does not call the application's configuration loader. The local environment contains the required dependencies.

In terminal 3, check the service and send a request:

```bash
curl http://127.0.0.1:5001/ping

curl -X POST \
    http://127.0.0.1:5001/invocations \
    -H "Content-Type: application/json" \
    -d '{
        "dataframe_records": [
            {
                "island": "Torgersen",
                "culmen_length_mm": 39.1,
                "culmen_depth_mm": 18.7,
                "flipper_length_mm": 181.0,
                "body_mass_g": 3750.0,
                "sex": "MALE"
            }
        ]
    }'
```

To send the existing example file, convert it to the MLflow request format:

```bash
uv run python - <<'PYREQUEST'
import json
from pathlib import Path

data = json.loads(Path("examples/predict.json").read_text())
request = {"dataframe_records": data}
Path("/tmp/mlflow-request.json").write_text(json.dumps(request, indent=4))
PYREQUEST

curl -X POST \
    http://127.0.0.1:5001/invocations \
    -H "Content-Type: application/json" \
    --data-binary @/tmp/mlflow-request.json
```

Stop only the inference server with Ctrl+C in terminal 2. The tracking server can keep running. This server is for local development, not production.

## 7. CLI reference and tests

| Command | Purpose |
|---|---|
| `azure-ml-train --track-mlflow --register-model` | Train, track and conditionally register |
| `azure-ml-registry list` | List configured model versions |
| `azure-ml-registry resolve --alias candidate` | Resolve an alias to a version |
| `azure-ml-registry promote` | Set champion to candidate |
| `azure-ml-registry set-alias --alias champion --version 1` | Assign champion to an existing version |
| `azure-ml-predict-registered --alias champion --input examples/predict.json` | Predict with an alias |

Run all commands using `uv run`. Discover arguments with:

```bash
uv run azure-ml-registry --help
uv run azure-ml-registry list --help
uv run azure-ml-registry resolve --help
uv run azure-ml-registry set-alias --help
uv run azure-ml-registry promote --help
uv run azure-ml-predict-registered --help
```

Run the registry, CLI, inference and tracked-training tests:

```bash
uv run pytest tests/common/test_registry.py tests/scripts/test_registry.py -v
uv run pytest tests/inference/test_registered_model.py -v
uv run pytest tests/inference/test_registered_model.py -k "cli" -v
uv run pytest tests/pipelines/test_training_mlflow.py -v
```

For full quality checks and coverage, see [Phase 8](../08-continuous-integration/README.md).

## 8. Operational notes and troubleshooting

- If a model is not registered, check the training command flags and mean cross-validation accuracy.
- If an alias cannot be resolved, list versions and review the MLflow UI; assign the alias to an existing validated version. The version-list API may not always populate aliases, so verify with the resolve command.
- If Mypy flags a dictionary type mismatch in version listing, ensure the result collection is explicitly typed, such as `results: list[dict[str, object]]`, and rerun `uv run mypy src/`.
- The accuracy gate is not an independent held-out test or an automatic comparison to the champion. Manual assignment of an alias does not evaluate the new version.
- Registered inference does not capture predictions into the local SQLite database. The logged model signature may also require the island feature even when core inference can handle missing values.
- Keep the same tracking database and artifact directory when restarting MLflow so registered versions remain accessible.

## References

- [MLflow documentation](https://mlflow.org/docs/latest/)

---

Previous: [Phase 6 — Local MLflow experiment tracking](../06-mlflow-tracking/README.md)

Next: [Phase 8 — Continuous integration with GitHub Actions](../08-continuous-integration/README.md)
