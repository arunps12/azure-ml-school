# Phase 1 — Project initialization and environment setup

[Back to project README](../../README.md)

This guide prepares a fresh local development environment. Commands use Bash and run from the repository root unless noted.

## 1. Prerequisites

Use Python 3.12, Git, uv and a code editor. The reference environment is Windows 11 with Ubuntu 24.04 in WSL; Linux and macOS users can use a compatible Python environment directly. A GPU, Docker and an Azure subscription are not required for the local workflow.

### Windows: install WSL if needed

From PowerShell:

```powershell
wsl --install -d Ubuntu-24.04
wsl --list --verbose
```

Restart if requested, open Ubuntu and complete initial user setup. On a managed computer, contact IT if administrator permission is required.

### Check Git, Python and uv

From Ubuntu or another compatible terminal:

```bash
python3 --version
git --version
```

If Git or curl is missing and you have package installation permission on Ubuntu:

```bash
sudo apt update
sudo apt install -y git curl
```

If uv is missing:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the terminal or run `source "$HOME/.local/bin/env"` if that file exists. Verify and install a compatible Python version:

```bash
uv --version
uv python install 3.12
uv python list
```

### Configure Git and GitHub access

If Git is not already configured:

```bash
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
git config --global --list
```

If the repository is private, authenticate using your authorized account. With GitHub CLI installed:

```bash
gh auth login
gh auth status
```

## 2. Clone the repository and install dependencies

```bash
mkdir -p ~/projects/personal
cd ~/projects/personal
git clone https://github.com/arunps12/azure-ml-school.git
cd azure-ml-school
uv sync --locked --dev
```

Alternatively, use `gh repo clone arunps12/azure-ml-school` instead of the git clone command.

The `pyproject.toml` file defines dependencies; `uv.lock` pins resolved versions. The sync command creates `.venv/`, installs the package and installs development dependencies. Do not reinstall individual packages when reproducing a fresh clone.

Verify the environment:

```bash
uv run python --version
uv pip list
uv tree
uv run pytest --version
uv run ruff --version
uv run mypy --version
uv run mlflow --version
```

Check the application's command-line entry points:

```bash
uv run azure-ml-train --help
uv run azure-ml-predict --help
uv run azure-ml-registry --help
uv run azure-ml-predict-registered --help
```

Use `uv run` for commands; manual activation is optional.

```bash
source .venv/bin/activate
deactivate
```

### VS Code

Install VS Code and the Python, Jupyter and Ruff extensions. Windows users should also install WSL. From the WSL terminal in the project root:

```bash
code .
```

Open the Command Palette with Ctrl+Shift+P, choose Python: Select Interpreter, and select `.venv/bin/python`.

## 3. Environment configuration

The project loads required configuration through `src/azure_ml_school/common/config.py` and `python-dotenv`.

If `.env` does not exist, create it from the committed example:

```bash
cp .env.example .env
code .env
```

Use the repository's `.env.example` as the source of truth for variable names and initial values. The following is an example with a configurable 90% registration threshold:

```dotenv
APP_ENV=development
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=penguins-classification
MODEL_NAME=penguins-classifier
MODEL_BACKEND_DATABASE=data/penguins.db
MODEL_MIN_ACCURACY=0.90
MODEL_CANDIDATE_ALIAS=candidate
```

| Variable | Purpose |
|---|---|
| `APP_ENV` | Environment label: development, staging or production |
| `MLFLOW_TRACKING_URI` | Tracking server address |
| `MLFLOW_EXPERIMENT_NAME` | Experiment name |
| `MODEL_NAME` | Registered model name |
| `MODEL_BACKEND_DATABASE` | Local prediction database path |
| `MODEL_MIN_ACCURACY` | Required mean cross-validation accuracy for registration; between 0 and 1 |
| `MODEL_CANDIDATE_ALIAS` | Alias assigned to a successfully registered model |

Existing operating system variables take priority over `.env` because `load_dotenv(override=False)` is used. For example, override a value temporarily for a tracked run (with the MLflow server running):

```bash
APP_ENV=staging uv run azure-ml-train --track-mlflow
```

Changing `APP_ENV` does not create or switch Azure workspaces. All required variables must be available when `load_settings()` is called. Local untracked training and the isolated tests do not require a running MLflow server.

Never commit the real `.env` or credentials; commit only example values in `.env.example`. The VS Code terminal environment injection warning can be left alone because the application loads its own configuration.

## 4. Download and verify the dataset

The expected file is `data/penguins.csv`. The CSV is sourced from ML School.

```bash
mkdir -p data
curl -fL \
    https://raw.githubusercontent.com/arunps12/ml.school/main/data/penguins.csv \
    -o data/penguins.csv
```

If the source dataset is already available in a sibling clone, use this instead:

```bash
cp ../ml.school/data/penguins.csv data/penguins.csv
```

Verify the file:

```bash
ls -lh data/penguins.csv
head -n 5 data/penguins.csv
uv run python - <<'PYDATA'
import pandas as pd

data = pd.read_csv("data/penguins.csv")
print("Dataset shape:", data.shape)
print("Columns:", data.columns.tolist())
data.info()
PYDATA
```

Expect 344 observations and seven columns. The dataset and exploratory analysis are described in [Phase 2](../02-exploratory-data-analysis/README.md).

## 5. Dependency management

For a reproducible installation, use `uv sync --locked --dev`. Developers can intentionally add or remove dependencies:

```bash
uv add package-name
uv add --dev package-name
uv remove package-name
uv remove --dev package-name
```

Replace `package-name` with the actual package. For an intentional dependency upgrade:

```bash
uv lock --upgrade
uv sync --locked --dev
```

Run the complete test suite and commit changes to both `pyproject.toml` and `uv.lock` when applicable.

## 6. Git and generated files

Keep source code, tests, docs, `.env.example`, `pyproject.toml` and `uv.lock` in Git. Ignore local and generated files:

- `.venv/`, `__pycache__/`, Python and notebook caches.
- `.env` and other private environment files.
- `data/`, `artifacts/`, `mlruns/`, `mlartifacts/` and local SQLite database files.
- `.coverage`, `htmlcov/`, `coverage.xml`, `reports/`, and test/linter/type-checker caches.

```bash
git status
git check-ignore .env data/penguins.csv artifacts/model.joblib .coverage
```

See [Phase 8](../08-continuous-integration/README.md) for Git branches, pull requests and quality checks.

## 7. Verify and troubleshoot

Check automated configuration tests:

```bash
uv run pytest tests/common/test_config.py -v
```

If configuration raises a KeyError, check the required variables in `.env`. Inspect non-sensitive settings:

```bash
uv run python - <<'PYCONFIG'
from azure_ml_school.common.config import load_settings

settings = load_settings()
print("Environment:", settings.app_env)
print("Tracking URI:", settings.mlflow_tracking_uri)
print("Experiment:", settings.mlflow_experiment_name)
print("Model name:", settings.model_name)
print("Minimum accuracy:", settings.model_min_accuracy)
print("Candidate alias:", settings.model_candidate_alias)
PYCONFIG
```

A minimum accuracy outside 0–1, NaN, infinity or a non-numerical value is invalid. If a project command is missing, run `uv sync --locked --dev` and check its entry point in `pyproject.toml`. If the dataset is missing, repeat the download step. If a file created with `touch` is not visible, verify it with `ls -l path/to/file` and refresh the VS Code Explorer.

## References

- [Python](https://docs.python.org/3/)
- [uv](https://docs.astral.sh/uv/)
- [Git](https://git-scm.com/doc)
- [VS Code](https://code.visualstudio.com/docs)
- [WSL](https://learn.microsoft.com/en-us/windows/wsl/)

---

Next: [Phase 2 — Exploratory data analysis](../02-exploratory-data-analysis/README.md)
