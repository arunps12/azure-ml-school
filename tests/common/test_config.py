import pytest

from azure_ml_school.common.config import Settings, load_settings

ENVIRONMENT_VARIABLES = {
    "APP_ENV": "development",
    "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    "MLFLOW_EXPERIMENT_NAME": "test-penguins",
    "MODEL_NAME": "test-classifier",
    "MODEL_BACKEND_DATABASE": "data/test.db",
    "MODEL_MIN_ACCURACY": "0.70",
    "MODEL_CANDIDATE_ALIAS": "candidate",
}


@pytest.fixture
def clean_environment(monkeypatch):
    """Isolate configuration tests from the real environment."""

    for variable in ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(variable, raising=False)

    # Prevent loading the actual project .env file.
    monkeypatch.setattr(
        "azure_ml_school.common.config.load_dotenv",
        lambda *args, **kwargs: False,
    )


@pytest.fixture
def configured_environment(clean_environment, monkeypatch):
    """Provide explicit test configuration."""

    for variable, value in ENVIRONMENT_VARIABLES.items():
        monkeypatch.setenv(variable, value)


def test_load_settings(configured_environment):
    settings = load_settings()

    assert settings == Settings(
        app_env="development",
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_experiment_name="test-penguins",
        model_name="test-classifier",
        model_backend_database="data/test.db",
        model_min_accuracy=0.70,
        model_candidate_alias="candidate",
    )


def test_environment_overrides(configured_environment, monkeypatch):
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5001",
    )

    settings = load_settings()

    assert settings.app_env == "staging"
    assert settings.mlflow_tracking_uri == "http://localhost:5001"


def test_settings_are_loaded_dynamically(
    configured_environment,
    monkeypatch,
):
    first = load_settings()

    monkeypatch.setenv("APP_ENV", "production")

    second = load_settings()

    assert first.app_env == "development"
    assert second.app_env == "production"


@pytest.mark.parametrize(
    "variable",
    list(ENVIRONMENT_VARIABLES),
)
def test_missing_required_variable(
    configured_environment,
    monkeypatch,
    variable,
):
    monkeypatch.delenv(variable)

    with pytest.raises(KeyError, match=variable):
        load_settings()


def test_load_dotenv_file(clean_environment, monkeypatch, tmp_path):
    """Verify that configuration can be loaded from a .env file."""

    from dotenv import load_dotenv

    env_file = tmp_path / ".env"

    env_file.write_text(
        "\n".join(f"{key}={value}" for key, value in ENVIRONMENT_VARIABLES.items()),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "azure_ml_school.common.config.load_dotenv",
        lambda **kwargs: load_dotenv(
            dotenv_path=env_file,
            **kwargs,
        ),
    )

    settings = load_settings()

    assert settings.app_env == "development"
    assert settings.model_name == "test-classifier"


def test_environment_takes_priority(
    clean_environment,
    monkeypatch,
    tmp_path,
):
    """Existing environment variables must override .env values."""

    from dotenv import load_dotenv

    env_file = tmp_path / ".env"

    env_file.write_text(
        "\n".join(f"{key}={value}" for key, value in ENVIRONMENT_VARIABLES.items()),
        encoding="utf-8",
    )

    monkeypatch.setenv("APP_ENV", "production")

    monkeypatch.setattr(
        "azure_ml_school.common.config.load_dotenv",
        lambda **kwargs: load_dotenv(
            dotenv_path=env_file,
            **kwargs,
        ),
    )

    settings = load_settings()

    assert settings.app_env == "production"


@pytest.mark.parametrize(
    "value",
    ["-0.1", "1.1", "nan", "inf", "invalid"],
)
def test_invalid_minimum_accuracy(
    configured_environment,
    monkeypatch,
    value,
):
    monkeypatch.setenv(
        "MODEL_MIN_ACCURACY",
        value,
    )

    with pytest.raises(ValueError):
        load_settings()


@pytest.mark.parametrize(
    "value",
    ["0.0", "0.70", "1.0"],
)
def test_valid_minimum_accuracy(
    configured_environment,
    monkeypatch,
    value,
):
    monkeypatch.setenv(
        "MODEL_MIN_ACCURACY",
        value,
    )

    settings = load_settings()

    assert settings.model_min_accuracy == float(value)


def test_empty_candidate_alias(
    configured_environment,
    monkeypatch,
):
    monkeypatch.setenv(
        "MODEL_CANDIDATE_ALIAS",
        "",
    )

    with pytest.raises(
        ValueError,
        match="MODEL_CANDIDATE_ALIAS",
    ):
        load_settings()
