from dataclasses import replace

import pytest

from azure_ml_school.common.registry import ModelRegistry


@pytest.mark.parametrize(
    "accuracy,expected",
    [
        (0.0, False),
        (0.69, False),
        (0.70, True),
        (0.71, True),
        (0.99, True),
        (1.0, True),
    ],
)
def test_quality_gate(
    registry_settings,
    accuracy,
    expected,
):
    registry = ModelRegistry(registry_settings)

    assert registry.passes_quality_gate(accuracy) is expected


@pytest.mark.parametrize(
    "accuracy",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_accuracy(
    registry_settings,
    accuracy,
):
    registry = ModelRegistry(registry_settings)

    with pytest.raises(ValueError):
        registry.passes_quality_gate(accuracy)


def test_registration_skipped(
    registry_settings,
):
    registry = ModelRegistry(registry_settings)

    result = registry.register_model(
        model_uri="models:/unused-model",
        metrics={"cv_accuracy_mean": 0.50},
    )

    assert result.registered is False
    assert result.version is None
    assert result.model_uri is None
    assert result.reason is not None
    assert registry.list_versions() == []


def test_custom_threshold(
    registry_settings,
):
    settings = replace(
        registry_settings,
        model_min_accuracy=0.95,
    )

    registry = ModelRegistry(settings)

    assert not registry.passes_quality_gate(0.90)
    assert registry.passes_quality_gate(0.95)


def test_missing_accuracy_metric(
    registry_settings,
):
    registry = ModelRegistry(registry_settings)

    with pytest.raises(KeyError):
        registry.register_model(
            model_uri="models:/unused-model",
            metrics={},
        )


def test_registered_model_version(
    registry_settings,
    registered_training,
):
    registry = ModelRegistry(registry_settings)

    versions = registry.list_versions()

    assert len(versions) == 1
    assert versions[0]["version"] == "1"
    assert versions[0]["status"] == "READY"


def test_candidate_alias(
    registry_settings,
    registered_training,
):
    registry = ModelRegistry(registry_settings)

    version = registry.get_version_by_alias("candidate")

    assert version == "1"


def test_registered_model_tags(
    registry_settings,
    registered_training,
):
    registry = ModelRegistry(registry_settings)

    version = registry.client.get_model_version(
        name=registry_settings.model_name,
        version="1",
    )

    assert version.tags["quality_gate"] == "passed"
    assert version.tags["app_env"] == "test"
    assert "cv_accuracy_mean" in version.tags
    assert "training_run_id" in version.tags


def test_model_version_description(
    registry_settings,
    registered_training,
):
    registry = ModelRegistry(registry_settings)

    version = registry.client.get_model_version(
        name=registry_settings.model_name,
        version="1",
    )

    assert version.description is not None

    assert "Cross-validation accuracy" in version.description


def test_set_alias(
    registry_settings,
    registered_training,
):
    registry = ModelRegistry(registry_settings)

    registry.set_alias(
        alias="validation",
        version="1",
    )

    assert registry.get_version_by_alias("validation") == "1"


def test_promote_model(
    registry_settings,
    registered_training,
):
    registry = ModelRegistry(registry_settings)

    version = registry.promote_model(
        source_alias="candidate",
        target_alias="champion",
    )

    assert version == "1"

    assert registry.get_version_by_alias("champion") == "1"

    assert registry.get_version_by_alias("candidate") == "1"


def test_model_version_increment(
    registry_settings,
    registered_training,
    training_csv,
    tmp_path,
):
    from azure_ml_school.pipelines.training import (
        run_training,
    )

    registry = ModelRegistry(registry_settings)

    registry.promote_model()

    run_training(
        dataset_path=training_csv,
        output_dir=tmp_path / "second-artifacts",
        n_splits=3,
        random_state=42,
        track_mlflow=True,
        register_model=True,
    )

    versions = registry.list_versions()

    assert len(versions) == 2

    assert versions[0]["version"] == "2"
    assert versions[1]["version"] == "1"

    assert registry.get_version_by_alias("candidate") == "2"

    assert registry.get_version_by_alias("champion") == "1"
