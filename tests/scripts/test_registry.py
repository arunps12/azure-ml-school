import json
import sys
from unittest.mock import Mock

import pytest

from azure_ml_school.common.config import Settings
from azure_ml_school.scripts.registry import main


@pytest.fixture
def settings():
    """Provide isolated configuration for registry CLI tests."""

    return Settings(
        app_env="test",
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_experiment_name="test-penguins",
        model_name="test-penguins-classifier",
        model_backend_database="data/test.db",
        model_min_accuracy=0.70,
        model_candidate_alias="candidate",
    )


@pytest.fixture
def mock_registry(monkeypatch, settings):
    """Replace MLflow registry operations with a mock."""

    registry = Mock()

    monkeypatch.setattr(
        "azure_ml_school.scripts.registry.load_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "azure_ml_school.scripts.registry.ModelRegistry",
        lambda settings: registry,
    )

    return registry


def test_list_versions(
    monkeypatch,
    mock_registry,
    capsys,
):
    """Verify that registered versions are printed as JSON."""

    versions = [
        {
            "name": "test-penguins-classifier",
            "version": "2",
            "status": "READY",
            "aliases": ["candidate"],
        },
        {
            "name": "test-penguins-classifier",
            "version": "1",
            "status": "READY",
            "aliases": ["champion"],
        },
    ]

    mock_registry.list_versions.return_value = versions

    monkeypatch.setattr(
        sys,
        "argv",
        ["azure-ml-registry", "list"],
    )

    main()

    output = capsys.readouterr().out

    assert json.loads(output) == versions

    mock_registry.list_versions.assert_called_once_with()


def test_list_empty_registry(
    monkeypatch,
    mock_registry,
    capsys,
):
    """Verify that an empty registry returns an empty JSON list."""

    mock_registry.list_versions.return_value = []

    monkeypatch.setattr(
        sys,
        "argv",
        ["azure-ml-registry", "list"],
    )

    main()

    output = capsys.readouterr().out

    assert json.loads(output) == []

    mock_registry.list_versions.assert_called_once_with()


@pytest.mark.parametrize(
    "alias, version",
    [
        ("candidate", "2"),
        ("champion", "1"),
    ],
)
def test_resolve_alias(
    monkeypatch,
    mock_registry,
    capsys,
    alias,
    version,
):
    """Verify that an alias resolves to its model version."""

    mock_registry.get_version_by_alias.return_value = version

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-registry",
            "resolve",
            "--alias",
            alias,
        ],
    )

    main()

    output = capsys.readouterr().out

    assert output.strip() == version

    mock_registry.get_version_by_alias.assert_called_once()

    args, kwargs = mock_registry.get_version_by_alias.call_args

    actual_alias = kwargs.get(
        "alias",
        args[0] if args else None,
    )

    assert actual_alias == alias


def test_set_alias(
    monkeypatch,
    mock_registry,
):
    """Verify that an alias can be assigned to a model version."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-registry",
            "set-alias",
            "--alias",
            "champion",
            "--version",
            "2",
        ],
    )

    main()

    mock_registry.set_alias.assert_called_once()

    args, kwargs = mock_registry.set_alias.call_args

    alias = kwargs.get(
        "alias",
        args[0] if args else None,
    )

    version = kwargs.get(
        "version",
        args[1] if len(args) > 1 else None,
    )

    assert alias == "champion"
    assert version == "2"


def test_promote_default_aliases(
    monkeypatch,
    mock_registry,
    capsys,
):
    """Verify promotion from candidate to champion."""

    mock_registry.promote_model.return_value = "2"

    monkeypatch.setattr(
        sys,
        "argv",
        ["azure-ml-registry", "promote"],
    )

    main()

    mock_registry.promote_model.assert_called_once()

    args, kwargs = mock_registry.promote_model.call_args

    source_alias = kwargs.get(
        "source_alias",
        args[0] if args else None,
    )

    target_alias = kwargs.get(
        "target_alias",
        args[1] if len(args) > 1 else None,
    )

    assert source_alias == "candidate"
    assert target_alias == "champion"

    output = capsys.readouterr().out

    assert "2" in output


def test_promote_custom_aliases(
    monkeypatch,
    mock_registry,
):
    """Verify promotion between explicitly selected aliases."""

    mock_registry.promote_model.return_value = "3"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "azure-ml-registry",
            "promote",
            "--from-alias",
            "validated",
            "--to-alias",
            "production",
        ],
    )

    main()

    mock_registry.promote_model.assert_called_once()

    args, kwargs = mock_registry.promote_model.call_args

    source_alias = kwargs.get(
        "source_alias",
        args[0] if args else None,
    )

    target_alias = kwargs.get(
        "target_alias",
        args[1] if len(args) > 1 else None,
    )

    assert source_alias == "validated"
    assert target_alias == "production"


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["unknown-command"],
        ["resolve"],
        ["set-alias"],
        ["set-alias", "--alias", "candidate"],
        ["set-alias", "--version", "1"],
        ["promote", "--unknown-option"],
    ],
)
def test_invalid_cli_arguments(
    monkeypatch,
    mock_registry,
    arguments,
):
    """Verify that invalid CLI arguments are rejected."""

    monkeypatch.setattr(
        sys,
        "argv",
        ["azure-ml-registry", *arguments],
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 2

    mock_registry.list_versions.assert_not_called()
    mock_registry.set_alias.assert_not_called()
    mock_registry.get_version_by_alias.assert_not_called()
    mock_registry.promote_model.assert_not_called()


def test_help(
    monkeypatch,
    capsys,
):
    """Verify that CLI help is available."""

    monkeypatch.setattr(
        sys,
        "argv",
        ["azure-ml-registry", "--help"],
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 0

    output = capsys.readouterr().out

    assert "list" in output
    assert "resolve" in output
    assert "set-alias" in output
    assert "promote" in output
