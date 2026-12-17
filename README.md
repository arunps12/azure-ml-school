# Azure ML School

[![Continuous Integration](https://github.com/arunps12/azure-ml-school/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/arunps12/azure-ml-school/actions/workflows/ci.yaml)

An end-to-end machine learning and MLOps project for learning Azure Machine Learning using Python, uv, MLflow, Bicep and GitHub Actions.

The project uses penguin species classification to focus on reproducible machine learning workflows, software engineering, cloud infrastructure and the model lifecycle rather than complex algorithms.

## Objectives

- Build reusable data preparation, training and inference pipelines.
- Track experiments, register models, manage versions and evaluate model quality.
- Test code and automate integration and deployment with GitHub Actions.
- Provision Azure resources with Bicep and orchestrate workflows in Azure Machine Learning.
- Manage development, staging and production environments, monitor models and support continuous training.

## Dataset

The model predicts **Adelie**, **Chinstrap** or **Gentoo** penguin species using six physical and categorical features. The dataset contains 344 observations.

- [Palmer Penguins dataset](https://allisonhorst.github.io/palmerpenguins/)
- CSV source: [Penguins dataset from ML School](https://github.com/arunps12/ml.school/blob/main/data/penguins.csv)

Dataset download and verification instructions are in Phase 1.

## Technology stack

| Area | Tools |
|---|---|
| Development | Python 3.12, uv, Git, GitHub, VS Code, Jupyter |
| Data and modeling | Pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn, Joblib, Pydantic |
| Configuration and storage | python-dotenv, PyYAML, SQLite |
| Experiment tracking and registry | MLflow, Azure ML |
| Testing and quality | Pytest, pytest-cov, Ruff, Mypy |
| Infrastructure and automation | Azure ML SDK, Azure Identity, Bicep, Docker, GitHub Actions |

## Getting started

Use Python 3.12, Git and uv. On Windows, use Ubuntu through WSL. A GPU or Azure subscription is not required for the local workflow.

See [Phase 1 — Project initialization and environment setup](docs/01-project-setup/README.md) for installation, configuration and dataset instructions.

## Project phases

Work through the documentation in order.

| Phase | Documentation |
|---:|---|
| 01 | [Project initialization and environment setup](docs/01-project-setup/README.md) |
| 02 | [Exploratory data analysis](docs/02-exploratory-data-analysis/README.md) |
| 03 | [Data loading and preprocessing](docs/03-data-preprocessing/README.md) |
| 04 | [Model training and evaluation](docs/04-model-training/README.md) |
| 05 | [Model inference and prediction capture](docs/05-model-inference/README.md) |
| 06 | [Local MLflow experiment tracking](docs/06-mlflow-tracking/README.md) |
| 07 | [Local MLflow model registry, versioning and promotion](docs/07-mlflow-model-registry/README.md) |
| 08 | [Continuous integration with GitHub Actions](docs/08-continuous-integration/README.md) |
| 09 | [Infrastructure as Code with Bicep](docs/09-infrastructure-as-code/README.md) |
| 10 | [Azure ML workspaces and compute resources](docs/10-azure-ml-workspaces-compute/README.md) |
| 11 | [Azure ML data and environment assets](docs/11-azure-ml-data-environments/README.md) |
| 12 | [Azure ML experiment tracking and model registration](docs/12-azure-ml-tracking-registry/README.md) |
| 13 | [Azure ML jobs and reusable components](docs/13-azure-ml-jobs-components/README.md) |
| 14 | [Azure ML pipeline orchestration](docs/14-azure-ml-pipelines/README.md) |
| 15 | [Model deployment and online endpoints](docs/15-model-deployment/README.md) |
| 16 | [Continuous deployment with GitHub Actions](docs/16-continuous-deployment/README.md) |
| 17 | [Development, staging and production environments](docs/17-environment-management/README.md) |
| 18 | [Model monitoring and continuous training](docs/18-monitoring-continuous-training/README.md) |

## Author

Arun Prakash Singh — [GitHub](https://github.com/arunps12)
