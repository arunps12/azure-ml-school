
# Azure ML School

[![Continuous Integration](https://github.com/arunps12/azure-ml-school/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/arunps12/azure-ml-school/actions/workflows/ci.yaml)

An end-to-end Machine Learning and MLOps learning project using Python, MLflow, Azure Machine Learning, GitHub Actions, and Infrastructure as Code.

The main goal is to develop, test, track, register, deploy, and monitor machine learning models using Azure Machine Learning and modern MLOps practices.

We use a simple Penguin species classification problem so that we can focus more on software engineering, machine learning workflows, cloud infrastructure, and MLOps rather than complex machine learning algorithms.

The project is developed step by step. New features, documentation, and tests will be added as the project progresses.

> **Project status:** Under active development. Local machine learning workflows, MLflow experiment tracking, and MLflow model registry functionality have been implemented. Azure cloud integration and CI/CD will be implemented in upcoming phases.

---

## Table of Contents

1. [Project Objectives](#1-project-objectives)
2. [Project Roadmap](#2-project-roadmap)
3. [Technologies](#3-technologies)
4. [Project Structure](#4-project-structure)
5. [Prerequisites](#5-prerequisites)
6. [Installation](#6-installation)
7. [Environment Configuration](#7-environment-configuration)
8. [Dataset](#8-dataset)
9. [Exploratory Data Analysis](#9-exploratory-data-analysis)
10. [Data Preparation](#10-data-preparation)
11. [Machine Learning Model](#11-machine-learning-model)
12. [Training Workflow](#12-training-workflow)
13. [Local Model Training](#13-local-model-training)
14. [Local Model Inference](#14-local-model-inference)
15. [Local Prediction Database](#15-local-prediction-database)
16. [MLflow Experiment Tracking](#16-mlflow-experiment-tracking)
17. [MLflow Model Registry](#17-mlflow-model-registry)
18. [Registered Model Inference](#18-registered-model-inference)
19. [Model Promotion](#19-model-promotion)
20. [Model Versioning and Rollback](#20-model-versioning-and-rollback)
21. [MLflow Model Serving](#21-mlflow-model-serving)
22. [Command-Line Reference](#22-command-line-reference)
23. [Testing](#23-testing)
24. [Code Quality](#24-code-quality)
25. [Reproducibility](#25-reproducibility)
26. [Git and Version Control](#26-git-and-version-control)
27. [Troubleshooting](#27-troubleshooting)
28. [Current Limitations](#28-current-limitations)
29. [Future Development](#29-future-development)
30. [References](#30-references)

---

## 1. Project Objectives

The main objectives of this project are to learn how to:

- Organize a machine learning project using standard software engineering practices.
- Manage Python dependencies and virtual environments using uv.
- Explore and prepare data for machine learning.
- Build reusable data preprocessing pipelines.
- Train and evaluate machine learning models.
- Save and load trained models.
- Generate predictions using trained models.
- Store predictions in a database.
- Track machine learning experiments using MLflow.
- Log model parameters, metrics, and artifacts.
- Register trained models using a model registry.
- Manage model versions and aliases.
- Implement model quality gates.
- Promote and roll back model versions.
- Write unit and integration tests.
- Maintain code quality using Ruff and Mypy.
- Implement continuous integration using GitHub Actions.
- Create Azure infrastructure using Bicep.
- Run machine learning jobs and pipelines on Azure.
- Deploy models to Azure Machine Learning endpoints.
- Manage development, staging, and production environments.
- Monitor deployed models and support continuous training.

The project starts with local development before moving to Azure.

An Azure subscription is not required for the currently implemented local workflows.

---

## 2. Project Roadmap

The project is divided into the following phases.

| Phase | Description | Status |
|---|---|---|
| 1 | Project initialization and environment setup | Completed |
| 2 | Exploratory data analysis | Completed |
| 3 | Data loading and preprocessing | Completed |
| 4 | Model training and evaluation | Completed |
| 5 | Model inference and local prediction capture | Completed |
| 6 | MLflow experiment tracking | Completed |
| 7 | MLflow model registry, versioning and promotion | Completed |
| 8 | Continuous Integration with GitHub Actions | Completed |
| 9 | Infrastructure as Code using Bicep | Planned |
| 10 | Azure ML workspaces and compute resources | Planned |
| 11 | Azure ML data and environment assets | Planned |
| 12 | Azure ML experiment tracking and model registration | Planned |
| 13 | Azure ML jobs and reusable components | Planned |
| 14 | Azure ML pipeline orchestration | Planned |
| 15 | Model deployment and online endpoints | Planned |
| 16 | Continuous Deployment with GitHub Actions | Planned |
| 17 | Development, staging and production environments | Planned |
| 18 | Model monitoring and continuous training | Planned |


---

## 3. Technologies

### Programming and development

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| uv | Dependency and virtual environment management |
| Git | Version control |
| GitHub | Source code repository |
| VS Code | Code development |
| Jupyter Notebook | Exploratory data analysis |
| WSL | Linux development environment on Windows |

### Machine learning and data processing

| Technology | Purpose |
|---|---|
| NumPy | Numerical operations |
| Pandas | Data processing |
| SciPy | Scientific computing and testing |
| Scikit-learn | Preprocessing, training, and evaluation |
| Joblib | Saving and loading trained models |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Pydantic | Input and output validation |

### MLOps and configuration

| Technology | Purpose |
|---|---|
| MLflow | Experiment tracking and model management |
| MLflow Model Registry | Model registration, versioning, and aliases |
| SQLite | Local experiment metadata and prediction storage |
| python-dotenv | Loading environment variables |
| PyYAML | YAML configuration support |

### Testing and code quality

| Technology | Purpose |
|---|---|
| Pytest | Unit and integration testing |
| pytest-cov | Test coverage |
| Ruff | Code linting and formatting |
| Mypy | Static type checking |

### Cloud and automation

The following technologies are intended for upcoming phases.

| Technology | Purpose |
|---|---|
| Azure Machine Learning | Cloud-based machine learning |
| Azure AI ML SDK | Managing Azure ML resources using Python |
| Azure Identity | Azure authentication |
| Azure MLflow | MLflow integration with Azure |
| Bicep | Infrastructure as Code |
| GitHub Actions | CI/CD |
| Docker | Containerized environments |

Some Azure dependencies are already installed, but the current workflows do not require Azure resources.

---

## 4. Project Structure

The current project follows a src-based Python package structure.

```text
azure-ml-school/
├── .env
├── .env.example
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
│
├── data/
│   ├── penguins.csv
│   └── penguins.db
│
├── notebooks/
│   └── eda.ipynb
│
├── examples/
│   └── predict.json
│
├── artifacts/
│   ├── model.joblib
│   └── metrics.json
│
├── src/
│   └── azure_ml_school/
│       ├── __init__.py
│       │
│       ├── common/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── data.py
│       │   ├── preprocessing.py
│       │   ├── tracking.py
│       │   └── registry.py
│       │
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── backend.py
│       │   ├── model.py
│       │   ├── mlflow_model.py
│       │   └── registered_model.py
│       │
│       ├── pipelines/
│       │   ├── __init__.py
│       │   └── training.py
│       │
│       └── scripts/
│           ├── __init__.py
│           └── registry.py
│
├── tests/
│   ├── conftest.py
│   │
│   ├── common/
│   │   ├── test_config.py
│   │   ├── test_data.py
│   │   ├── test_preprocessing.py
│   │   ├── test_tracking.py
│   │   └── test_registry.py
│   │
│   ├── inference/
│   │   ├── conftest.py
│   │   ├── test_backend.py
│   │   ├── test_model.py
│   │   ├── test_mlflow_model.py
│   │   └── test_registered_model.py
│   │
│   ├── pipelines/
│   │   ├── test_training.py
│   │   └── test_training_mlflow.py
│   │
│   └── scripts/
│       └── test_registry.py
│
├── mlflow.db
└── mlartifacts/
```

Some files and directories are generated automatically when training, inference, or MLflow operations are executed.

Generated files such as model artifacts, databases, virtual environments, and local configuration files are not intended to be committed to GitHub.

### 4.1 Common modules

| File | Description |
|---|---|
| `config.py` | Loads and validates application configuration |
| `data.py` | Loads and validates the dataset |
| `preprocessing.py` | Builds the feature preprocessing pipeline |
| `tracking.py` | Manages MLflow experiment tracking and model logging |
| `registry.py` | Manages model registration, quality gates, versions, and aliases |

### 4.2 Inference modules

| File | Description |
|---|---|
| `model.py` | Loads a local model and generates predictions |
| `backend.py` | Stores and retrieves prediction records |
| `mlflow_model.py` | Connects the core inference logic to MLflow |
| `registered_model.py` | Loads registered MLflow models and generates predictions |

### 4.3 Pipeline modules

| File | Description |
|---|---|
| `training.py` | Runs data loading, cross-validation, training, artifact saving, experiment tracking, and model registration |

### 4.4 Scripts

| File | Description |
|---|---|
| `scripts/registry.py` | Provides command-line operations for the model registry |

### 4.5 Tests

The test directory follows the structure of the source code.

Unit tests verify individual functions and classes.

Integration tests verify that multiple components work together.

CLI tests verify command-line arguments, input files, output formatting, and calls to application functions.

---

## 5. Prerequisites

The project was developed using the following environment:

- Windows 11
- Windows Subsystem for Linux (WSL)
- Ubuntu 24.04 LTS
- Python 3.12
- Git
- uv
- VS Code

The current local workflows can also be used on Linux and macOS with compatible Python dependencies.

The commands in this README use Bash syntax.

Windows users are recommended to run these commands inside WSL rather than PowerShell.

A GPU is not required.

Docker and an Azure subscription are not required for the currently implemented phases.

### 5.1 Install WSL on Windows

If WSL is not already installed, open PowerShell and run:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart the computer if requested.

Open Ubuntu and complete the initial user account setup.

Check the installed WSL distributions from PowerShell:

```powershell
wsl --list --verbose
```

On a managed corporate computer, contact your IT department if installation requires administrator permission.

### 5.2 Check Python and Git

Inside Ubuntu or another Linux terminal, run:

```bash
python3 --version
git --version
```

Python 3.12 is recommended for reproducing the development environment.

If Git is not installed and you have permission to install packages:

```bash
sudo apt update
sudo apt install -y git curl
```

### 5.3 Install uv

Install uv using the official installation script:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the terminal or update the shell environment:

```bash
source "$HOME/.local/bin/env"
```

Check the installation:

```bash
uv --version
```

### 5.4 Install Python 3.12 using uv

If a compatible Python version is not available:

```bash
uv python install 3.12
```

List available Python installations:

```bash
uv python list
```

### 5.5 Install VS Code

Download and install VS Code:

https://code.visualstudio.com/

For Windows users working with WSL, install the following VS Code extensions:

- WSL
- Python
- Jupyter
- Ruff

The Dev Containers and Docker extensions may be useful in later phases.

---

## 6. Installation

### 6.1 Clone the repository

Create a directory for your projects:

```bash
mkdir -p ~/projects/personal
cd ~/projects/personal
```

Clone the repository:

```bash
git clone https://github.com/arunps12/azure-ml-school.git
```

Move into the project directory:

```bash
cd azure-ml-school
```

The repository may require GitHub access if it is private.

If GitHub CLI is installed, authenticate using:

```bash
gh auth login
```

Check authentication:

```bash
gh auth status
```

Clone using GitHub CLI if preferred:

```bash
gh repo clone arunps12/azure-ml-school
```

Use either the Git clone command or the GitHub CLI clone command, not both.

### 6.2 Install project dependencies

The project uses `pyproject.toml` to define dependencies and `uv.lock` to lock dependency versions.

Install the dependencies:

```bash
uv sync --locked
```

This command:

- Creates a virtual environment if required.
- Installs the required Python dependencies.
- Installs development dependencies.
- Installs the local Python package.
- Uses the dependency versions defined in `uv.lock`.

The virtual environment is created in:

```text
.venv/
```

### 6.3 Activate the virtual environment

Activation is optional when using `uv run`.

To activate the environment manually:

```bash
source .venv/bin/activate
```

To deactivate it:

```bash
deactivate
```

The recommended approach is to use `uv run` for project commands.

### 6.4 Verify the installation

Check Python:

```bash
uv run python --version
```

Check the installed packages:

```bash
uv pip list
```

Check the dependency tree:

```bash
uv tree
```

Check the development tools:

```bash
uv run pytest --version
uv run ruff --version
uv run mypy --version
uv run mlflow --version
```

Check that the project commands are available:

```bash
uv run azure-ml-train --help
uv run azure-ml-predict --help
uv run azure-ml-registry --help
uv run azure-ml-predict-registered --help
```

### 6.5 Open the project in VS Code

From the project root:

```bash
code .
```

For Windows users, this should open VS Code connected to WSL.

Select the Python interpreter from:

```text
.venv/bin/python
```

In VS Code:

1. Open the Command Palette using `Ctrl + Shift + P`.
2. Select `Python: Select Interpreter`.
3. Select the project's `.venv` interpreter.

### 6.6 Managing dependencies

Users reproducing the project should normally use:

```bash
uv sync --locked
```

It is not necessary to install each dependency manually.

For developers who want to add new dependencies, use:

```bash
uv add package-name
```

For development dependencies:

```bash
uv add --dev package-name
```

For example:

```bash
uv add python-dotenv
uv add --dev scipy
```

Remove a dependency:

```bash
uv remove package-name
```

Remove a development dependency:

```bash
uv remove --dev package-name
```

Update dependencies intentionally:

```bash
uv lock --upgrade
uv sync --locked
```

After updating dependencies, run the complete test suite.

Commit both `pyproject.toml` and `uv.lock` whenever dependency definitions change.

---

## 7. Environment Configuration

The project uses environment variables for application configuration.

Configuration is managed by:

```text
src/azure_ml_school/common/config.py
```

The project uses `python-dotenv` to load values from a local `.env` file.

### 7.1 Create the environment file

Copy the example configuration:

```bash
cp .env.example .env
```

Open the file:

```bash
code .env
```

The configuration should contain:

```dotenv
APP_ENV=development
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=penguins-classification
MODEL_NAME=penguins-classifier
MODEL_BACKEND_DATABASE=data/penguins.db
MODEL_MIN_ACCURACY=0.70
MODEL_CANDIDATE_ALIAS=candidate
```

### 7.2 Configuration variables

| Variable | Description |
|---|---|
| `APP_ENV` | Application environment |
| `MLFLOW_TRACKING_URI` | Address of the MLflow tracking server |
| `MLFLOW_EXPERIMENT_NAME` | Name of the MLflow experiment |
| `MODEL_NAME` | Name of the registered model |
| `MODEL_BACKEND_DATABASE` | Path to the local prediction database |
| `MODEL_MIN_ACCURACY` | Minimum cross-validation accuracy required for registration |
| `MODEL_CANDIDATE_ALIAS` | Alias assigned to newly registered models |

### 7.3 Application environments

The `APP_ENV` variable identifies the application environment.

Possible values include:

```dotenv
APP_ENV=development
```

```dotenv
APP_ENV=staging
```

```dotenv
APP_ENV=production
```

Currently, this value is used as application configuration and MLflow metadata.

Separate Azure infrastructure for these environments will be implemented in later phases.

Changing this variable alone does not create or switch Azure workspaces.

### 7.4 Configuration priority

Configuration is loaded using the following priority:

1. Existing operating system environment variables.
2. Values from the `.env` file.

Existing environment variables take priority because the project uses:

```python
load_dotenv(override=False)
```

For example:

```bash
APP_ENV=staging uv run azure-ml-train --track-mlflow
```

This temporarily overrides the value from `.env` for the current command.

All required configuration variables must be available when `load_settings()` is called.

There are no hidden default values for these required variables.

### 7.5 Security

The `.env` file is intended for local configuration.

Do not commit `.env` to GitHub.

The `.env.example` file should contain example values only and can be committed.

Do not store real passwords, access tokens, Azure credentials, or other secrets in `.env.example`.

Future Azure authentication will use appropriate identity and secret management mechanisms.

---

## 8. Dataset

The project uses the Penguins dataset.

The dataset contains physical measurements and other information about penguins from three different species.

### 8.1 Dataset location

The dataset should be available at:

```text
data/penguins.csv
```

Create the directory if required:

```bash
mkdir -p data
```

If the dataset is not included in the repository, download the version used by the original ML School project:

```bash
curl -fL \
    https://raw.githubusercontent.com/arunps12/ml.school/main/data/penguins.csv \
    -o data/penguins.csv
```

Alternatively, if the original ML School repository is already cloned next to this project:

```bash
cp ../ml.school/data/penguins.csv data/penguins.csv
```

Use one of these methods.

Verify the dataset:

```bash
ls -lh data/penguins.csv
head -n 5 data/penguins.csv
```

Check the dataset dimensions and column names:

```bash
uv run python - <<'PY'
import pandas as pd

data = pd.read_csv("data/penguins.csv")

print("Dataset shape:", data.shape)
print("Columns:", data.columns.tolist())
print()
data.info()
PY
```

### 8.2 Dataset features

| Column | Type | Description |
|---|---|---|
| `island` | Categorical | Island where the penguin was observed |
| `culmen_length_mm` | Numerical | Length of the penguin's bill |
| `culmen_depth_mm` | Numerical | Depth of the penguin's bill |
| `flipper_length_mm` | Numerical | Length of the flipper |
| `body_mass_g` | Numerical | Body mass in grams |
| `sex` | Categorical | Sex of the penguin |
| `species` | Target | Penguin species |

### 8.3 Target classes

The model predicts one of three species:

- Adelie
- Chinstrap
- Gentoo

The original dataset contains 344 observations.

The target distribution is:

| Species | Observations |
|---|---:|
| Adelie | 152 |
| Chinstrap | 68 |
| Gentoo | 124 |
| Total | 344 |

### 8.4 Machine learning problem

This is a supervised multiclass classification problem.

The model uses six input features to predict the penguin species.

---

## 9. Exploratory Data Analysis

Exploratory data analysis is implemented in:

```text
notebooks/eda.ipynb
```

The notebook is used to understand the dataset before model development.

It includes:

- Loading the dataset.
- Checking dataset dimensions.
- Inspecting column names and data types.
- Checking missing values.
- Checking target class distribution.
- Examining numerical features.
- Examining categorical features.
- Visualizing feature distributions.
- Examining relationships between features.
- Exploring correlations between numerical features.
- Comparing features across penguin species.

### 9.1 Run the notebook

Open the project:

```bash
code .
```

Open:

```text
notebooks/eda.ipynb
```

Select the Python environment from:

```text
.venv/bin/python
```

Run all notebook cells.

If the Python kernel is not available, register it:

```bash
uv run python -m ipykernel install \
    --user \
    --name azure-ml-school \
    --display-name "Python (Azure ML School)"
```

The notebook is intended for exploration only.

The production preprocessing logic is implemented separately in the Python package.

The notebook does not permanently modify the original dataset.

---

## 10. Data Preparation

Data loading and validation are implemented in:

```text
src/azure_ml_school/common/data.py
```

### 10.1 Data loading

The data loading function performs the following operations:

- Checks whether the dataset exists.
- Loads the CSV file.
- Checks whether required columns are available.
- Checks whether the dataset is empty.
- Replaces invalid sex values represented by a dot with missing values.
- Validates numerical columns.
- Checks for missing target labels.
- Checks for unknown target classes.

The dataset is then separated into:

- `X`: input features.
- `y`: target labels.

### 10.2 Data preprocessing

Preprocessing is implemented in:

```text
src/azure_ml_school/common/preprocessing.py
```

The numerical features are:

```text
culmen_length_mm
culmen_depth_mm
flipper_length_mm
body_mass_g
```

The categorical features are:

```text
island
sex
```

Numerical preprocessing includes:

1. Missing-value imputation using the mean.
2. Feature standardization using StandardScaler.

Categorical preprocessing includes:

1. Missing-value imputation using the most frequent value.
2. One-hot encoding.
3. Handling previously unseen categories.

The numerical and categorical transformations are combined using a Scikit-learn `ColumnTransformer`.

### 10.3 Preventing data leakage

The preprocessing pipeline is fitted separately within each cross-validation fold.

The validation data is transformed using preprocessing parameters learned only from the training data.

This prevents information from the validation data from leaking into model training.

After evaluation, the final preprocessing pipeline and model are fitted on the complete dataset.

---

## 11. Machine Learning Model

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

### 11.1 Model evaluation

The model is evaluated using stratified k-fold cross-validation.

The default number of folds is five.

Stratification helps maintain similar target class proportions across the training and validation folds.

The default random seed is 42.

### 11.2 Evaluation metrics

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

---

## 12. Training Workflow

The training workflow supports three modes.

| Operation | Local | MLflow tracking | MLflow registration |
|---|---|---|---|
| Load dataset | Yes | Yes | Yes |
| Validate dataset | Yes | Yes | Yes |
| Build preprocessing pipeline | Yes | Yes | Yes |
| Cross-validation | Yes | Yes | Yes |
| Train final model | Yes | Yes | Yes |
| Save local artifacts | Yes | Yes | Yes |
| Track experiment | No | Yes | Yes |
| Log model parameters | No | Yes | Yes |
| Log fold-level metrics | No | Yes | Yes |
| Log MLflow model | No | Yes | Yes |
| Apply registration quality gate | No | No | Yes |
| Register model | No | No | If quality gate passes |
| Assign candidate alias | No | No | If registered |

The workflow is:

```mermaid
flowchart TD
    A[Load dataset] --> B[Validate dataset]
    B --> C[Separate features and target]
    C --> D[Build training pipeline]
    D --> E[Stratified cross-validation]
    E --> F[Calculate evaluation metrics]
    F --> G[Train final model]
    G --> H[Save local artifacts]
    H --> I{MLflow tracking enabled?}
    I -->|No| J[Finish training]
    I -->|Yes| K[Log model and metrics]
    K --> L{Registration enabled?}
    L -->|No| J
    L -->|Yes| M{Quality gate passed?}
    M -->|No| N[Skip registration]
    M -->|Yes| O[Register new model version]
    O --> P[Assign candidate alias]
    N --> J
    P --> J
```

MLflow parameters and fold-level metrics are logged during training when tracking is enabled.

---

## 13. Local Model Training

Local training does not require a running MLflow server.

It does not load or register a model using MLflow.

### 13.1 Train using default parameters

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

### 13.2 Train using explicit parameters

```bash
uv run azure-ml-train \
    --dataset data/penguins.csv \
    --output-dir artifacts \
    --n-splits 5 \
    --random-state 42
```

### 13.3 Train using different parameters

For example:

```bash
uv run azure-ml-train \
    --dataset data/penguins.csv \
    --output-dir artifacts/experiment-2 \
    --n-splits 3 \
    --random-state 123
```

Using a different output directory prevents overwriting previous local artifacts.

### 13.4 Training outputs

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

### 13.5 Example baseline results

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

---

## 14. Local Model Inference

Local model inference is implemented in:

```text
src/azure_ml_school/inference/model.py
```

It loads the saved Scikit-learn Pipeline directly using Joblib.

MLflow is not involved in this inference mode.

### 14.1 Prediction input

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

### 14.2 Generate predictions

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

### 14.3 Prediction output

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

### 14.4 Single observation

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

### 14.5 Input validation

Pydantic is used to validate prediction inputs.

The inference interface:

- Validates numerical and categorical input types.
- Rejects unexpected input fields.
- Rejects non-finite numerical values.
- Supports missing feature values.
- Rejects observations where all features are missing.

The preprocessing pipeline handles supported missing values and previously unseen categories.

### 14.6 Local inference workflow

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

---

## 15. Local Prediction Database

The project supports optional prediction storage using SQLite.

The backend is implemented in:

```text
src/azure_ml_school/inference/backend.py
```

Prediction storage is separate from the model inference logic.

### 15.1 Generate and store predictions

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

### 15.2 Read stored predictions

Use the Python backend:

```bash
uv run python - <<'PY'
from azure_ml_school.inference.backend import Local

backend = Local("data/penguins.db")

predictions = backend.load(limit=10)

print(predictions.to_string(index=False))
PY
```

### 15.3 Use the configured database path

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

### 15.4 Prediction without database storage

```bash
uv run azure-ml-predict \
    --input examples/predict.json
```

### 15.5 Prediction with database storage

```bash
uv run azure-ml-predict \
    --input examples/predict.json \
    --database data/penguins.db
```

Prediction storage is useful for future monitoring and evaluation.

Automatic model monitoring and target-label collection are not implemented yet.

---

## 16. MLflow Experiment Tracking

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

### 16.1 Start the local MLflow server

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

### 16.2 MLflow storage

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

### 16.3 Run training with MLflow tracking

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

### 16.4 Run another experiment

```bash
uv run azure-ml-train \
    --track-mlflow \
    --run-name logistic-regression-three-folds \
    --n-splits 3 \
    --random-state 123 \
    --output-dir artifacts/experiment-2
```

This creates another MLflow training run.

### 16.5 Parent and nested runs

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

### 16.6 Logged model parameters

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

### 16.7 Dataset metadata

The training workflow also records dataset information, including:

- Dataset filename.
- Number of rows.
- Number of columns.
- SHA-256 checksum.

The checksum helps identify whether the dataset used for training has changed.

The original dataset is not automatically uploaded as a complete versioned data asset.

### 16.8 Inspect the MLflow user interface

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

### 16.9 Compare experiments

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

### 16.10 Stop the MLflow server

Return to the terminal running the server.

Press:

```text
Ctrl + C
```

Stopping the server does not delete existing experiments.

Restart the server using the same database and artifact directory to access previous experiments.

---

## 17. MLflow Model Registry

The MLflow Model Registry is used to manage trained models.

Registry functionality is implemented in:

```text
src/azure_ml_school/common/registry.py
```

The registry supports:

- Model registration.
- Model versioning.
- Model quality gates.
- Model metadata.
- Model aliases.
- Model promotion.
- Model rollback.

### 17.1 Model logging versus model registration

Model logging saves a trained model as part of an MLflow experiment.

Model registration adds a logged model to a named model registry entry.

A registered model can have multiple versions.

Logging a model does not automatically register it in this project.

### 17.2 Model quality gate

The minimum required accuracy is defined in `.env`:

```dotenv
MODEL_MIN_ACCURACY=0.70
```

The quality gate checks:

```text
cv_accuracy_mean >= MODEL_MIN_ACCURACY
```

If the model passes the quality gate, it can be registered.

If the model fails the quality gate:

- Local artifacts are still saved.
- The MLflow experiment is still recorded.
- The model is still logged to MLflow.
- The model is not registered.
- The reason for skipping registration is recorded.

The quality gate is based on mean cross-validation accuracy.

### 17.3 Start the MLflow server

If the server is not already running:

```bash
uv run mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --serve-artifacts \
    --artifacts-destination ./mlartifacts \
    --host 127.0.0.1 \
    --port 5000
```

### 17.4 Train and register a model

In another terminal:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name baseline-v1
```

This command:

1. Loads and validates the dataset.
2. Builds the training pipeline.
3. Evaluates the model using cross-validation.
4. Trains the final model.
5. Saves local artifacts.
6. Logs the experiment to MLflow.
7. Logs the trained model to MLflow.
8. Checks the quality gate.
9. Registers the model if the quality gate passes.
10. Assigns the candidate alias to the registered version.

The registered model name is defined in `.env`:

```dotenv
MODEL_NAME=penguins-classifier
```

### 17.5 Model versions

If the model is registered for the first time in an empty registry, MLflow creates version 1.

Additional successful registrations create additional versions.

For example:

```text
penguins-classifier
├── Version 1
├── Version 2
└── Version 3
```

Model version numbers are assigned automatically by MLflow.

The training run name does not determine the registered model version.

### 17.6 List registered models

```bash
uv run azure-ml-registry list
```

This command lists the versions of the configured registered model.

The output includes information such as:

- Model name.
- Model version.
- Registration status.
- Training run ID.
- Model aliases.
- Model tags.

### 17.7 Inspect the model registry

Open:

http://127.0.0.1:5000

Navigate to the Models section.

Select:

```text
penguins-classifier
```

Inspect the registered versions, metadata, tags, aliases, and model details.

### 17.8 Test the quality gate

Temporarily require perfect cross-validation accuracy:

```bash
MODEL_MIN_ACCURACY=1.0 \
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name strict-quality-gate \
    --output-dir artifacts/strict-quality-gate
```

If the model accuracy is below 1.0, registration is skipped.

The existing candidate and champion aliases are not changed by a rejected model.

The original `.env` value remains unchanged.

### 17.9 Invalid registration command

The following command is not supported:

```bash
uv run azure-ml-train --register-model
```

In this implementation, model registration requires MLflow tracking.

Use:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model
```

---

## 18. Registered Model Inference

Registered model inference is implemented in:

```text
src/azure_ml_school/inference/registered_model.py
```

Unlike local inference, this interface loads a model from the MLflow Model Registry.

### 18.1 Predict using a model version

Make sure the MLflow server is running.

List available versions:

```bash
uv run azure-ml-registry list
```

Load version 1, if it exists:

```bash
uv run azure-ml-predict-registered \
    --version 1 \
    --input examples/predict.json
```

The model URI is:

```text
models:/penguins-classifier/1
```

Replace `1` with the required registered version.

### 18.2 Predict using the candidate alias

```bash
uv run azure-ml-predict-registered \
    --alias candidate \
    --input examples/predict.json
```

The model URI is:

```text
models:/penguins-classifier@candidate
```

The candidate alias must already exist.

### 18.3 Predict using the champion alias

After promoting a model to champion:

```bash
uv run azure-ml-predict-registered \
    --alias champion \
    --input examples/predict.json
```

The model URI is:

```text
models:/penguins-classifier@champion
```

### 18.4 Registered prediction output

The registered model returns a tabular prediction format.

Example:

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

The values above are illustrative.

The probabilities are represented as separate columns to support MLflow model signatures and tabular model serving.

### 18.5 Local versus registered inference

| Feature | Local inference | Registered inference |
|---|---|---|
| Command | `azure-ml-predict` | `azure-ml-predict-registered` |
| Model source | Local Joblib file | MLflow Model Registry |
| MLflow required | No | Yes |
| Running local MLflow server required | No | Yes |
| Model version selection | No registry versions | Yes |
| Model alias selection | No | Yes |
| Optional SQLite prediction storage | Yes | Not currently implemented |
| Core prediction logic | Scikit-learn | Same Scikit-learn logic |

### 18.6 Role of mlflow_model.py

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

---

## 19. Model Promotion

Model aliases provide readable names for registered model versions.

The project uses two main aliases:

```text
candidate
champion
```

### 19.1 Candidate alias

A newly registered model that passes the quality gate is assigned the configured candidate alias.

The default candidate alias is:

```dotenv
MODEL_CANDIDATE_ALIAS=candidate
```

A candidate is a model that is available for further evaluation.

It is not automatically promoted to champion.

### 19.2 Champion alias

The champion alias identifies the model selected for use.

In the current local implementation, promotion is a manual operation.

It does not automatically deploy a model to a cloud endpoint.

### 19.3 Resolve the candidate version

```bash
uv run azure-ml-registry resolve \
    --alias candidate
```

### 19.4 Evaluate candidate predictions

```bash
uv run azure-ml-predict-registered \
    --alias candidate \
    --input examples/predict.json
```

Review the model metrics, metadata, and predictions before promotion.

### 19.5 Promote the candidate

```bash
uv run azure-ml-registry promote
```

This assigns the champion alias to the version referenced by the configured candidate alias.

The candidate alias is not removed.

The same model version can have both aliases.

The command can also be written explicitly:

```bash
uv run azure-ml-registry promote \
    --from-alias candidate \
    --to-alias champion
```

### 19.6 Verify the champion

```bash
uv run azure-ml-registry resolve \
    --alias champion
```

Generate predictions:

```bash
uv run azure-ml-predict-registered \
    --alias champion \
    --input examples/predict.json
```

### 19.7 Assign an alias manually

For example:

```bash
uv run azure-ml-registry set-alias \
    --alias champion \
    --version 1
```

The selected version must exist.

Manual alias assignment does not perform a new quality evaluation.

---

## 20. Model Versioning and Rollback

Model versioning allows multiple trained models to be stored under the same registered model name.

### 20.1 Register the first model

For an empty registry:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name baseline-v1 \
    --random-state 42 \
    --output-dir artifacts/v1
```

Promote the candidate:

```bash
uv run azure-ml-registry promote
```

Example registry state:

```text
Version 1: candidate, champion
```

### 20.2 Register another model

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name baseline-v2 \
    --random-state 123 \
    --output-dir artifacts/v2
```

If registration succeeds, the candidate alias moves to the new version.

Example registry state:

```text
Version 1: champion
Version 2: candidate
```

The champion alias remains unchanged until a manual promotion or alias update.

Changing the random seed may change the cross-validation results without necessarily changing the final fitted model.

This example demonstrates the model versioning workflow.

### 20.3 Compare the models

Generate predictions from version 1:

```bash
uv run azure-ml-predict-registered \
    --version 1 \
    --input examples/predict.json
```

Generate predictions from version 2:

```bash
uv run azure-ml-predict-registered \
    --version 2 \
    --input examples/predict.json
```

Alternatively, compare the candidate and champion:

```bash
uv run azure-ml-predict-registered \
    --alias candidate \
    --input examples/predict.json
```

```bash
uv run azure-ml-predict-registered \
    --alias champion \
    --input examples/predict.json
```

### 20.4 Promote the new candidate

```bash
uv run azure-ml-registry promote
```

Example registry state:

```text
Version 1: no alias
Version 2: candidate, champion
```

### 20.5 Roll back to an earlier version

If version 2 is not suitable, assign the champion alias back to version 1:

```bash
uv run azure-ml-registry set-alias \
    --alias champion \
    --version 1
```

Example registry state:

```text
Version 1: champion
Version 2: candidate
```

Verify the rollback:

```bash
uv run azure-ml-registry resolve \
    --alias champion
```

Generate predictions:

```bash
uv run azure-ml-predict-registered \
    --alias champion \
    --input examples/predict.json
```

The older model does not need to be retrained.

Changing an alias does not automatically reload a model that is already loaded into a running inference service.

Such a service must reload the model or be restarted.

---

## 21. MLflow Model Serving

MLflow provides a built-in command for serving logged and registered models through an HTTP API.

This is different from the prediction CLI.

The prediction CLI loads a model, generates predictions, and exits.

A model-serving process remains running and accepts HTTP requests.

> This section describes an optional local MLflow capability. HTTP model serving has not yet been included in the verified project test suite.

### 21.1 Start the tracking server

Terminal 1:

```bash
uv run mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --serve-artifacts \
    --artifacts-destination ./mlartifacts \
    --host 127.0.0.1 \
    --port 5000
```

### 21.2 Register and promote a model

Terminal 2:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name serving-example
```

```bash
uv run azure-ml-registry promote
```

### 21.3 Start the inference server

Terminal 2:

```bash
uv run --env-file .env mlflow models serve \
    --model-uri "models:/penguins-classifier@champion" \
    --host 127.0.0.1 \
    --port 5001 \
    --env-manager local
```

The `--env-file` option is used because the MLflow CLI does not call the project's `load_settings()` function.

The local environment is used because the required dependencies are already installed.

The two services use different ports:

| Service | Port |
|---|---:|
| MLflow tracking and registry server | 5000 |
| MLflow inference server | 5001 |

### 21.4 Check the inference server

Open a third terminal:

```bash
curl http://127.0.0.1:5001/ping
```

### 21.5 Send an HTTP prediction request

```bash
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

The server should return a JSON response containing predictions.

### 21.6 Send the example JSON file

Convert the existing prediction input into the MLflow request format:

```bash
uv run python - <<'PY'
import json
from pathlib import Path

data = json.loads(
    Path("examples/predict.json").read_text()
)

request = {"dataframe_records": data}

Path("/tmp/mlflow-request.json").write_text(
    json.dumps(request, indent=4)
)
PY
```

Send the request:

```bash
curl -X POST \
    http://127.0.0.1:5001/invocations \
    -H "Content-Type: application/json" \
    --data-binary @/tmp/mlflow-request.json
```

### 21.7 Stop the inference server

Press `Ctrl + C` in the inference server terminal.

The MLflow tracking server can continue running.

---

## 22. Command-Line Reference

The project defines command-line entry points in `pyproject.toml`.

```toml
[project.scripts]
azure-ml-school = "azure_ml_school:main"
azure-ml-train = "azure_ml_school.pipelines.training:main"
azure-ml-predict = "azure_ml_school.inference.model:main"
azure-ml-registry = "azure_ml_school.scripts.registry:main"
azure-ml-predict-registered = "azure_ml_school.inference.registered_model:main"
```

### 22.1 Training commands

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

### 22.2 Local prediction commands

```bash
uv run azure-ml-predict --help
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `artifacts/model.joblib` | Local model path |
| `--input` | Required | JSON input file |
| `--database` | Not enabled | SQLite prediction database |

### 22.3 Registry commands

List versions:

```bash
uv run azure-ml-registry list
```

Resolve an alias:

```bash
uv run azure-ml-registry resolve --alias candidate
```

Assign an alias:

```bash
uv run azure-ml-registry set-alias \
    --alias champion \
    --version 1
```

Promote a model:

```bash
uv run azure-ml-registry promote
```

Promote between explicit aliases:

```bash
uv run azure-ml-registry promote \
    --from-alias candidate \
    --to-alias champion
```

### 22.4 Registered prediction commands

Predict using a version:

```bash
uv run azure-ml-predict-registered \
    --version 1 \
    --input examples/predict.json
```

Predict using an alias:

```bash
uv run azure-ml-predict-registered \
    --alias candidate \
    --input examples/predict.json
```

Either `--version` or `--alias` must be provided.

Both cannot be provided together.

### 22.5 Command help

```bash
uv run azure-ml-train --help
uv run azure-ml-predict --help
uv run azure-ml-registry --help
uv run azure-ml-predict-registered --help
```

Help for registry subcommands:

```bash
uv run azure-ml-registry list --help
uv run azure-ml-registry resolve --help
uv run azure-ml-registry set-alias --help
uv run azure-ml-registry promote --help
```

---

## 23. Testing

The project uses Pytest for automated testing.

Tests are implemented together with the source code.

The objective is to identify problems before code is deployed.

### 23.1 Unit tests

Unit tests verify individual functions and classes.

Examples include:

- Dataset validation.
- Missing-value handling.
- Feature preprocessing.
- Model construction.
- Configuration loading.
- Quality gate validation.
- Prediction input validation.
- Command-line argument validation.

### 23.2 Integration tests

Integration tests verify that multiple components work together.

Examples include:

- Complete model training.
- Saving and loading trained models.
- Prediction consistency.
- SQLite prediction storage.
- MLflow experiment tracking.
- Nested MLflow runs.
- MLflow model logging.
- Model registration.
- Model versioning.
- Model alias management.
- Registered model inference.

### 23.3 CLI tests

CLI tests verify:

- Command-line argument parsing.
- Registry commands.
- Model version selection.
- Model alias selection.
- JSON input and output.
- Missing input files.
- Invalid JSON files.
- Invalid command-line arguments.
- Help messages.

Mocks are used for selected CLI tests to avoid repeating expensive model training and MLflow operations.

Actual MLflow functionality is tested separately through integration tests.

### 23.4 Test fixtures

Shared test fixtures are defined in:

```text
tests/conftest.py
tests/inference/conftest.py
```

The tests use:

- Synthetic datasets.
- Temporary directories.
- Temporary model artifacts.
- Temporary SQLite databases.
- Isolated MLflow tracking stores.
- Test-specific environment variables.
- Mocked dependencies.

The tests do not require the original Penguins dataset or a running external MLflow server.

### 23.5 Pytest configuration

The following configuration is used in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --strict-config --import-mode=importlib"
```

The `importlib` import mode allows test files in different directories to have the same filename.

For example:

```text
tests/common/test_registry.py
tests/scripts/test_registry.py
```

### 23.6 Run all tests

```bash
uv run pytest
```

Run with detailed output:

```bash
uv run pytest -v
```

### 23.7 Run tests by module

Configuration tests:

```bash
uv run pytest tests/common/test_config.py -v
```

Data loading tests:

```bash
uv run pytest tests/common/test_data.py -v
```

Preprocessing tests:

```bash
uv run pytest tests/common/test_preprocessing.py -v
```

MLflow tracking tests:

```bash
uv run pytest tests/common/test_tracking.py -v
```

Model registry tests:

```bash
uv run pytest tests/common/test_registry.py -v
```

Local inference tests:

```bash
uv run pytest tests/inference/test_model.py -v
```

Prediction backend tests:

```bash
uv run pytest tests/inference/test_backend.py -v
```

MLflow model adapter tests:

```bash
uv run pytest tests/inference/test_mlflow_model.py -v
```

Registered inference tests:

```bash
uv run pytest tests/inference/test_registered_model.py -v
```

Training tests:

```bash
uv run pytest tests/pipelines/test_training.py -v
```

MLflow training integration tests:

```bash
uv run pytest tests/pipelines/test_training_mlflow.py -v
```

Registry CLI tests:

```bash
uv run pytest tests/scripts/test_registry.py -v
```

Registered prediction CLI tests only:

```bash
uv run pytest tests/inference/test_registered_model.py \
    -k "cli" -v
```

### 23.8 Run a specific test

For example:

```bash
uv run pytest \
    tests/common/test_config.py::test_load_settings \
    -v
```

### 23.9 Stop after the first failure

```bash
uv run pytest -x
```

### 23.10 Rerun previously failed tests

```bash
uv run pytest --lf
```

### 23.11 Test coverage

Run tests with coverage:

```bash
uv run pytest \
    --cov=azure_ml_school \
    --cov-report=term-missing
```

This displays:

- Number of statements.
- Missing statements.
- Branch coverage.
- Overall coverage.
- Untested source code lines.

Generate an HTML coverage report:

```bash
uv run pytest \
    --cov=azure_ml_school \
    --cov-report=html
```

The report is available at:

```text
htmlcov/index.html
```

Generate a coverage XML report:

```bash
uv run pytest \
    --cov=azure_ml_school \
    --cov-report=xml
```

The generated file is:

```text
coverage.xml
```

These reports will be useful for future CI workflows.

### 23.12 Test coverage configuration

The coverage configuration in `pyproject.toml` is:

```toml
[tool.coverage.run]
source = ["azure_ml_school"]
branch = true

[tool.coverage.report]
show_missing = true
skip_covered = true
```

### 23.13 Current test status

| Development phase | Verified tests | Coverage |
|---|---:|---:|
| Data preparation and preprocessing | 31 | 98% |
| Model training and evaluation | 47 | 98% |
| Local inference and backend | 95 | 98% |
| MLflow experiment tracking | 127 | 98% |
| MLflow model registry | 172 | 89% |

An additional 26 CLI test cases have been implemented.

All 15 registry CLI tests and all 11 registered prediction CLI tests passed when executed separately.

The expected complete test suite contains 198 test cases.

Final combined test execution and updated coverage are pending verification after resolving a duplicate test module naming conflict.

### 23.14 Dependency warnings

Some MLflow integration tests may produce dependency deprecation warnings related to:

- SQLAlchemy.
- Pandas.

These warnings originate from third-party libraries.

They should be monitored when dependencies are updated.

They are not currently treated as test failures.

---

## 24. Code Quality

The project uses Ruff for linting and formatting and Mypy for static type checking.

### 24.1 Ruff linting

Check the source code and tests:

```bash
uv run ruff check src/ tests/
```

Automatically fix supported linting issues:

```bash
uv run ruff check src/ tests/ --fix
```

### 24.2 Ruff formatting

Format source code and tests:

```bash
uv run ruff format src/ tests/
```

Check formatting without changing files:

```bash
uv run ruff format --check src/ tests/
```

### 24.3 Ruff configuration

```toml
[tool.ruff]
line-length = 88
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I"]

[tool.ruff.format]
quote-style = "double"
indent-style = "space"
```

### 24.4 Mypy type checking

```bash
uv run mypy src/
```

Mypy checks whether the source code uses compatible Python types.

It helps identify problems before the application is executed.

### 24.5 Mypy configuration

```toml
[tool.mypy]
python_version = "3.12"
warn_return_any = true
warn_unused_configs = true
ignore_missing_imports = true
```

### 24.6 Standard development verification

After implementing or modifying any feature, run the following six commands:

```bash
uv run ruff check src/ tests/ --fix
uv run ruff format src/ tests/
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run mypy src/
uv run pytest --cov=azure_ml_school --cov-report=term-missing
```

The first two commands can modify source code.

The remaining four commands verify code quality and functionality.

### 24.7 Future continuous integration

In the upcoming CI phase, GitHub Actions will automatically run:

```bash
uv sync --locked
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run mypy src/
uv run pytest --cov=azure_ml_school --cov-report=term-missing
```

The CI workflow will verify code without automatically modifying it.

A minimum coverage requirement may be introduced after the full test suite has been verified.

---

## 25. Reproducibility

The project supports reproducibility through:

- Version-controlled source code.
- Locked Python dependencies.
- Explicit configuration.
- Fixed random seeds.
- Dataset validation.
- Dataset checksums.
- Reusable preprocessing pipelines.
- Logged training parameters.
- Logged evaluation metrics.
- Saved model artifacts.
- Registered model versions.
- Automated tests.

### 25.1 Reproduce the local baseline

From a fresh clone:

```bash
uv sync --locked
cp .env.example .env
mkdir -p data
```

Download the dataset if it is not already available:

```bash
curl -fL \
    https://raw.githubusercontent.com/arunps12/ml.school/main/data/penguins.csv \
    -o data/penguins.csv
```

Train the model:

```bash
uv run azure-ml-train \
    --dataset data/penguins.csv \
    --output-dir artifacts \
    --n-splits 5 \
    --random-state 42
```

Inspect metrics:

```bash
cat artifacts/metrics.json
```

Generate predictions:

```bash
uv run azure-ml-predict \
    --model artifacts/model.joblib \
    --input examples/predict.json
```

Run tests:

```bash
uv run pytest --cov=azure_ml_school --cov-report=term-missing
```

### 25.2 Reproduce the complete local MLOps workflow

Terminal 1:

```bash
uv run mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --serve-artifacts \
    --artifacts-destination ./mlartifacts \
    --host 127.0.0.1 \
    --port 5000
```

Terminal 2:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model \
    --run-name reproducible-baseline \
    --n-splits 5 \
    --random-state 42
```

List registered versions:

```bash
uv run azure-ml-registry list
```

Resolve the candidate:

```bash
uv run azure-ml-registry resolve \
    --alias candidate
```

Generate candidate predictions:

```bash
uv run azure-ml-predict-registered \
    --alias candidate \
    --input examples/predict.json
```

After reviewing the candidate, promote it:

```bash
uv run azure-ml-registry promote
```

Verify the champion:

```bash
uv run azure-ml-registry resolve \
    --alias champion
```

Generate champion predictions:

```bash
uv run azure-ml-predict-registered \
    --alias champion \
    --input examples/predict.json
```

This completes the currently implemented local model lifecycle.

Exact reproduction also requires the same dataset contents, Python environment, and compatible system dependencies.

---

## 26. Git and Version Control

Git is used to manage source code changes.

GitHub is used to store the project repository.

### 26.1 Configure Git

If Git has not been configured:

```bash
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
```

Check the configuration:

```bash
git config --global --list
```

### 26.2 Check repository status

```bash
git status
```

### 26.3 Check remote repository

```bash
git remote -v
```

### 26.4 Check changes

```bash
git diff
```

Check staged changes:

```bash
git diff --staged
```

### 26.5 Create a development branch

```bash
git switch -c feature/my-new-feature
```

Implement the feature and run all verification commands.

### 26.6 Stage and commit changes

```bash
git add .
```

Review staged files:

```bash
git status
git diff --staged
```

Commit the changes:

```bash
git commit -m "Implement and test new functionality"
```

Push the development branch:

```bash
git push -u origin feature/my-new-feature
```

Create a pull request on GitHub.

### 26.7 Update the local main branch

```bash
git switch main
git pull origin main
uv sync --locked
```

### 26.8 Example Phase 7 commit

After completing all Phase 7 verification:

```bash
git status
git add .
git commit -m "Implement MLflow model registry, versioning, aliases and CLI tests"
git push origin main
```

Use the direct main-branch workflow only if it is allowed by the repository's development policy.

### 26.9 Files excluded from version control

The `.gitignore` file should exclude local and generated files.

Relevant entries include:

```gitignore
# Python
__pycache__/
*.py[cod]

# Virtual environment
.venv/

# Local configuration
.env
.env.*
!.env.example

# Local training artifacts
/artifacts/

# MLflow
/mlruns/
/mlartifacts/
/mlflow.db
/mlflow.db-journal
/mlflow.db-wal
/mlflow.db-shm

# Prediction databases
/data/*.db
/data/*.db-journal
/data/*.db-wal
/data/*.db-shm

# Testing and coverage
.pytest_cache/
.coverage
.coverage.*
htmlcov/
coverage.xml

# Development tools
.ruff_cache/
.mypy_cache/

# Jupyter
.ipynb_checkpoints/
```

If the dataset is managed separately, it can also be excluded:

```gitignore
/data/penguins.csv
```

The dataset download instructions must remain available if the dataset is not committed.

Do not exclude `uv.lock`, `pyproject.toml`, `.env.example`, source code, or tests.

---

## 27. Troubleshooting

### 27.1 uv command not found

Check whether uv is installed:

```bash
uv --version
```

If it is installed but not available in the current shell:

```bash
source "$HOME/.local/bin/env"
```

Alternatively, restart the terminal.

### 27.2 Project command not found

For example, if `azure-ml-train` is not available:

```bash
uv sync --locked
```

Check the command:

```bash
uv run azure-ml-train --help
```

Make sure the command is defined in `pyproject.toml`.

### 27.3 Dataset not found

Check the dataset location:

```bash
ls -lh data/penguins.csv
```

Download it if required:

```bash
mkdir -p data
```

```bash
curl -fL \
    https://raw.githubusercontent.com/arunps12/ml.school/main/data/penguins.csv \
    -o data/penguins.csv
```

### 27.4 Missing environment variable

If the application raises a `KeyError` for a required configuration variable, check `.env`.

Create the file if necessary:

```bash
cp .env.example .env
```

Verify that configuration can be loaded:

```bash
uv run python - <<'PY'
from azure_ml_school.common.config import load_settings

settings = load_settings()

print("Environment:", settings.app_env)
print("Tracking URI:", settings.mlflow_tracking_uri)
print("Experiment:", settings.mlflow_experiment_name)
print("Model name:", settings.model_name)
print("Minimum accuracy:", settings.model_min_accuracy)
print("Candidate alias:", settings.model_candidate_alias)
PY
```

Do not print sensitive configuration values.

### 27.5 Invalid minimum accuracy

The minimum accuracy must be a number between 0 and 1.

Valid examples:

```dotenv
MODEL_MIN_ACCURACY=0.70
```

```dotenv
MODEL_MIN_ACCURACY=0.95
```

Invalid examples include negative numbers, values above 1, non-numerical values, NaN, and infinity.

### 27.6 MLflow connection refused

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

### 27.7 Port 5000 is already in use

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

### 27.8 Model file not found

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

### 27.9 Model is not registered

Check that training was executed with both flags:

```bash
uv run azure-ml-train \
    --track-mlflow \
    --register-model
```

Check whether the model passed the quality gate.

Inspect the training run in MLflow.

### 27.10 Model alias not found

List the registered model versions:

```bash
uv run azure-ml-registry list
```

If the champion alias does not exist, review and promote the candidate:

```bash
uv run azure-ml-registry promote
```

Alternatively, assign an alias to an existing version:

```bash
uv run azure-ml-registry set-alias \
    --alias champion \
    --version 1
```

Replace the version number with an existing version.

### 27.11 Pytest import file mismatch

The project contains test files with identical names in different directories.

For example:

```text
tests/common/test_registry.py
tests/scripts/test_registry.py
```

If Pytest reports an import file mismatch, check the configuration in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --strict-config --import-mode=importlib"
```

Optionally remove old test caches:

```bash
find tests/ -type d -name "__pycache__" -exec rm -rf {} +
rm -rf .pytest_cache
```

Run the complete test suite:

```bash
uv run pytest
```

An alternative solution is to rename one of the test files:

```bash
mv tests/scripts/test_registry.py \
    tests/scripts/test_registry_cli.py
```

The preferred project configuration is to use `importlib` mode.

### 27.12 Ruff reports formatting or linting errors

Run:

```bash
uv run ruff check src/ tests/ --fix
uv run ruff format src/ tests/
```

Verify again:

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
```

### 27.13 Mypy reports a dictionary type mismatch

For registry version listing, explicitly annotate the result collection:

```python
results: list[dict[str, object]] = [
    # Model version dictionaries
]
```

This prevents incompatible inferred dictionary value types.

Run Mypy again:

```bash
uv run mypy src/
```

### 27.14 VS Code environment file warning

VS Code may display a warning that an environment file is configured but terminal environment injection is disabled.

The project loads `.env` using `python-dotenv`.

Therefore, automatic terminal environment injection is not required.

Leaving it disabled also helps prevent local configuration from interfering with isolated tests.

### 27.15 Generated file not visible

The `touch` command creates an empty file without displaying output.

For example:

```bash
touch tests/scripts/test_registry.py
```

Verify the file:

```bash
ls -l tests/scripts/test_registry.py
```

Open it:

```bash
code tests/scripts/test_registry.py
```

Refresh the VS Code Explorer if necessary.

### 27.16 Dependency warnings during tests

Warnings from MLflow, Pandas, or SQLAlchemy may appear during integration tests.

Check whether the tests actually failed.

Do not automatically downgrade dependencies or suppress all warnings.

Review compatibility before updating the locked dependency versions.

---

## 28. Current Limitations

The project currently has the following limitations:

- The main machine learning workflow runs locally.
- Azure ML cloud resources are not yet configured.
- GitHub Actions CI/CD workflows are not yet implemented.
- Model evaluation uses cross-validation without a separate independent test dataset.
- The model registration quality gate uses mean cross-validation accuracy.
- Candidate models are not automatically compared against the champion model.
- Model promotion is manual.
- Model aliases do not automatically deploy models.
- Registered model inference does not currently store predictions in the local prediction database.
- Local and registered prediction outputs use different probability formats.
- The MLflow model signature may require the island feature even though the core inference interface supports missing feature values.
- Local prediction storage does not currently collect actual target labels automatically.
- Automatic model monitoring and retraining are not implemented.
- The original dataset is not yet managed as a versioned Azure data asset.
- The local MLflow server is intended for development, not production use.
- HTTP model serving requires additional verification.
- The complete 198-test suite and updated coverage require final combined verification.

These limitations will be addressed where appropriate in future development phases.

---

## 29. Future Development

The next phase is continuous integration using GitHub Actions.

### 29.1 Continuous integration

The CI workflow will automatically:

- Install the Python environment.
- Install locked dependencies.
- Check source code linting.
- Check code formatting.
- Run static type checking.
- Run unit and integration tests.
- Generate test coverage reports.

The initial CI workflow will not require Azure resources.

### 29.2 Azure infrastructure

Azure resources will be defined using Bicep.

The planned infrastructure includes:

- Azure resource groups.
- Azure Machine Learning workspaces.
- Compute resources.
- Storage resources.
- Container registries.
- Identity and access configuration.

### 29.3 Azure Machine Learning

Future phases will include:

- Azure ML authentication.
- Data asset registration.
- Environment registration.
- Experiment tracking.
- Model registration.
- Training jobs.
- Reusable pipeline components.
- Azure ML pipeline orchestration.
- Online model endpoints.

### 29.4 Continuous deployment

GitHub Actions will be used to automate selected deployment operations.

The planned workflow will include validation, deployment, endpoint testing, and controlled model promotion.

### 29.5 Environment management

Separate development, staging, and production environments are planned.

The exact Azure resource and registry architecture will be defined during the infrastructure phases.

### 29.6 Model monitoring

Future monitoring functionality may include:

- Prediction data collection.
- Ground-truth label collection.
- Data quality monitoring.
- Data drift detection.
- Model performance monitoring.
- Candidate and champion comparison.
- Continuous training.
- Controlled model replacement.

---

## 30. References

### Original project

- [Machine Learning School](https://github.com/arunps12/ml.school)
- [ML School website](https://www.ml.school/)

### Dataset

- [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/)
- [Dataset used by ML School](https://github.com/arunps12/ml.school/blob/main/data/penguins.csv)

### Python and development

- [Python documentation](https://docs.python.org/3/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Git documentation](https://git-scm.com/doc)
- [VS Code documentation](https://code.visualstudio.com/docs)
- [WSL documentation](https://learn.microsoft.com/en-us/windows/wsl/)

### Machine learning

- [Scikit-learn documentation](https://scikit-learn.org/stable/)
- [Pandas documentation](https://pandas.pydata.org/docs/)
- [NumPy documentation](https://numpy.org/doc/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Joblib documentation](https://joblib.readthedocs.io/)

### MLOps

- [MLflow documentation](https://mlflow.org/docs/latest/)
- [Azure Machine Learning documentation](https://learn.microsoft.com/en-us/azure/machine-learning/)
- [Azure Bicep documentation](https://learn.microsoft.com/en-us/azure/azure-resource-manager/bicep/)
- [GitHub Actions documentation](https://docs.github.com/en/actions)

### Testing and code quality

- [Pytest documentation](https://docs.pytest.org/)
- [pytest-cov documentation](https://pytest-cov.readthedocs.io/)
- [Ruff documentation](https://docs.astral.sh/ruff/)
- [Mypy documentation](https://mypy.readthedocs.io/)

---

## Author

Arun Prakash Singh

GitHub: https://github.com/arunps12

---

## Project Status

This project is under active development.

The README will be updated as new phases are implemented, tested, and verified.
