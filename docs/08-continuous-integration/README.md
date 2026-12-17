# Phase 8 — Continuous integration with GitHub Actions

[Back to project README](../../README.md)

Run Bash commands from the repository root unless otherwise noted.

## What continuous integration does

GitHub Actions runs the same quality checks and tests as the local development environment. It verifies the repository before a change is merged, without creating Azure resources, training a production model or deploying an endpoint.

Workflow file: `.github/workflows/ci.yaml`.

### Triggers

| Event | When CI runs |
|---|---|
| `pull_request` targeting `main` | Opening or updating a pull request, including pushes to its source branch |
| `push` to `main` | Direct pushes and merges to the main branch |
| `workflow_dispatch` | Manual runs from GitHub Actions |

A push to a feature branch with no pull request does not match the push-to-main trigger. After a pull request is opened, pushing additional commits to that branch updates the pull request and starts a new run. Merging into main triggers another run for the resulting main-branch commit.

### Workflow steps

The workflow uses an Ubuntu 24.04 GitHub-hosted runner and Python 3.12. It checks out the repository, sets up uv with dependency caching, installs locked dependencies and runs linting, formatting checks, type checking and tests. The timeout is 20 minutes, repository permissions are read-only, and outdated runs in the same concurrency group are cancelled.

The actual action versions and configuration are defined in `.github/workflows/ci.yaml`. Use that file rather than copying potentially outdated action version numbers from documentation.

### Reproduce CI locally

```bash
uv sync --locked --dev
uv run --locked ruff check src/ tests/
uv run --locked ruff format --check src/ tests/
uv run --locked mypy src/
mkdir -p reports
uv run --locked pytest \
    --cov=azure_ml_school \
    --cov-report=term-missing \
    --cov-report=xml:reports/coverage.xml \
    --cov-report=html:reports/htmlcov \
    --junitxml=reports/pytest.xml
```

The coverage threshold is 90% as configured in `pyproject.toml`. CI fails if any required check fails or coverage falls below the threshold. It checks formatting rather than changing files.

The tests use synthetic data, temporary model artifacts, SQLite databases and isolated MLflow stores. No original dataset, running MLflow server, private `.env` file or Azure credentials are required in CI.

### Test report artifacts

The job uploads the `reports/` directory as the artifact **test-and-coverage-reports**, with a retention period of 14 days. It attempts to upload reports even when an earlier step fails, if the report files exist.

- JUnit results: `reports/pytest.xml`
- XML coverage: `reports/coverage.xml`
- HTML coverage: `reports/htmlcov/index.html`

To download an artifact from a run, use the GitHub Actions web interface, or:

```bash
gh run list --workflow ci.yaml
gh run download RUN_ID -n test-and-coverage-reports -D reports
```

Replace `RUN_ID` with the run ID shown by `gh run list`. The coverage database `.coverage` and output directories are generated files, not source files. Keep them untracked.

## Code Quality

The project uses Ruff for linting and formatting and Mypy for static type checking.

### Ruff linting

Check the source code and tests:

```bash
uv run ruff check src/ tests/
```

Automatically fix supported linting issues:

```bash
uv run ruff check src/ tests/ --fix
```

### Ruff formatting

Format source code and tests:

```bash
uv run ruff format src/ tests/
```

Check formatting without changing files:

```bash
uv run ruff format --check src/ tests/
```

### Ruff configuration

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

### Mypy type checking

```bash
uv run mypy src/
```

Mypy checks whether the source code uses compatible Python types.

It helps identify problems before the application is executed.

### Mypy configuration

```toml
[tool.mypy]
python_version = "3.12"
warn_return_any = true
warn_unused_configs = true
ignore_missing_imports = true
```

### Standard development verification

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

## Testing

The project uses Pytest for automated testing.

Tests are implemented together with the source code.

The objective is to identify problems before code is deployed.

### Unit tests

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

### Integration tests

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

### CLI tests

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

### Test fixtures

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

### Pytest configuration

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

### Run all tests

```bash
uv run pytest
```

Run with detailed output:

```bash
uv run pytest -v
```

### Run a specific test

For example:

```bash
uv run pytest \
    tests/common/test_config.py::test_load_settings \
    -v
```

### Stop after the first failure

```bash
uv run pytest -x
```

### Rerun previously failed tests

```bash
uv run pytest --lf
```

### Test coverage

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

CI publishes test and coverage reports as workflow artifacts.

### Test coverage configuration

The coverage configuration in `pyproject.toml` is:

```toml
[tool.coverage.run]
source = ["azure_ml_school"]
branch = true

[tool.coverage.report]
show_missing = true
skip_covered = true
fail_under = 90
```

### Dependency warnings

Some MLflow integration tests may produce dependency deprecation warnings related to:

- SQLAlchemy.
- Pandas.

These warnings originate from third-party libraries.

They should be monitored when dependencies are updated.

These warnings are distinct from failed tests; review dependency compatibility when upgrading.

## Git branch and pull request workflow

The following example assumes the repository has been cloned and GitHub CLI is authenticated (see Phase 1).

### Create a feature branch

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/my-new-feature
```

Make the intended changes and run the standard local checks below.

### Review, stage and commit

```bash
git status
git diff
git add src/ tests/
git diff --cached
git commit -m "Implement and test new functionality"
git push -u origin feature/my-new-feature
```

Stage the files that you actually changed; include `pyproject.toml`, `uv.lock` or workflow files only when relevant.

### Open a pull request and watch CI

```bash
gh pr create \
    --base main \
    --head feature/my-new-feature \
    --title "Implement new functionality" \
    --body "Describe the changes and validation."
gh pr checks --watch
```

A pull request proposes changes to main; pushing a branch alone does not merge it.

If CI fails, inspect the failed checks and fix the issue on the same feature branch:

```bash
gh run list --branch feature/my-new-feature
gh run view RUN_ID --log-failed
# Fix the relevant files, run local checks, and then:
git add path/to/changed-file
git commit -m "Fix CI failure"
git push
gh pr checks --watch
```

Replace the run ID and file path with the actual values. You do not need to create another pull request.

### Merge after reviewing the changes

```bash
gh pr merge --squash --delete-branch
git status
```

When run from the checked-out pull request branch, this command can switch back to main and update it automatically. If necessary, synchronize manually:

```bash
git switch main
git pull --ff-only origin main
uv sync --locked --dev
```

Check the run triggered by the merge:

```bash
gh run list --branch main --workflow ci.yaml
```

A pull request workflow is recommended for feature development. A direct push can be used for small changes only if repository policy permits it. Configure branch protection or required status checks on GitHub if you want to enforce review and passing CI before merge.

### GitHub Actions and WSL troubleshooting

- If an action cannot be resolved, check that its specified tag exists. The initial `astral-sh/setup-uv@v10` reference failed because GitHub could not resolve that version; use a valid action reference in the workflow.
- If `gh pr view --web` cannot find a browser in WSL, run `gh pr view --json url --jq .url` and open the printed URL in your Windows browser.
- Press Ctrl+C to exit the interactive run selector or `gh pr checks --watch`.
- Press `q` to leave the pager used by commands such as `git diff --cached`.

## Troubleshooting tests and quality checks

### Pytest import file mismatch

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

### Ruff reports formatting or linting errors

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

### Dependency warnings during tests

Warnings from MLflow, Pandas, or SQLAlchemy may appear during integration tests.

Check whether the tests actually failed.

Do not automatically downgrade dependencies or suppress all warnings.

Review compatibility before updating the locked dependency versions.

## References

- [GitHub Actions](https://docs.github.com/en/actions)
- [GitHub CLI](https://cli.github.com/manual/)
- [Pytest](https://docs.pytest.org/)
- [pytest-cov](https://pytest-cov.readthedocs.io/)
- [Ruff](https://docs.astral.sh/ruff/)
- [Mypy](https://mypy.readthedocs.io/)

---

## Navigation

- Previous: [Local MLflow model registry, versioning and promotion](../07-mlflow-model-registry/README.md)
- Next: [Infrastructure as Code with Bicep](../09-infrastructure-as-code/README.md)
