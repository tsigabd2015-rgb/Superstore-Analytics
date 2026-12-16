"""Tests for path resolution and environment loading."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.config import ConfigurationError, Settings, load_env_file


def test_default_paths_resolve_under_project_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "SUPERSTORE_RAW_DATA_DIR",
        "SUPERSTORE_PROCESSED_DATA_DIR",
        "SUPERSTORE_FEATURES_DIR",
        "SUPERSTORE_REPORTS_DIR",
        "SUPERSTORE_SQL_DIR",
        "SUPERSTORE_DB_PATH",
        "SUPERSTORE_LOG_LEVEL",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings.from_env(load_env_file_enabled=False)

    assert settings.raw_data_dir == settings.project_root / "data" / "raw"
    assert settings.processed_data_dir == settings.project_root / "data" / "processed"
    assert settings.features_dir == settings.project_root / "data" / "features"
    assert settings.reports_dir == settings.project_root / "reports"
    assert settings.sql_dir == settings.project_root / "sql"
    assert settings.database_path == settings.project_root / "data" / "superstore.db"
    assert settings.log_level == "INFO"
    settings.validate()


def test_relative_env_path_is_resolved_from_project_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERSTORE_RAW_DATA_DIR", "custom/raw")
    settings = Settings.from_env(load_env_file_enabled=False)
    assert settings.raw_data_dir == (settings.project_root / "custom" / "raw").resolve()


def test_absolute_env_path_is_preserved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SUPERSTORE_REPORTS_DIR", str(tmp_path))
    settings = Settings.from_env(load_env_file_enabled=False)
    assert settings.reports_dir == tmp_path


def test_validate_reports_missing_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing-raw"
    monkeypatch.setenv("SUPERSTORE_RAW_DATA_DIR", str(missing))
    settings = Settings.from_env(load_env_file_enabled=False)
    with pytest.raises(ConfigurationError, match="Required directories"):
        settings.validate()


def test_validate_allows_missing_optional_features_and_sql_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    for path in (raw, processed, reports):
        path.mkdir()
    monkeypatch.setenv("SUPERSTORE_RAW_DATA_DIR", str(raw))
    monkeypatch.setenv("SUPERSTORE_PROCESSED_DATA_DIR", str(processed))
    monkeypatch.setenv("SUPERSTORE_REPORTS_DIR", str(reports))
    monkeypatch.setenv("SUPERSTORE_FEATURES_DIR", str(tmp_path / "absent-features"))
    monkeypatch.setenv("SUPERSTORE_SQL_DIR", str(tmp_path / "absent-sql"))
    monkeypatch.setenv("SUPERSTORE_DB_PATH", str(processed / "superstore.db"))
    settings = Settings.from_env(load_env_file_enabled=False)
    settings.validate()


def test_validate_rejects_directory_as_database_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SUPERSTORE_DB_PATH", str(tmp_path))
    settings = Settings.from_env(load_env_file_enabled=False)
    with pytest.raises(ConfigurationError, match="file path"):
        settings.validate()


def test_load_env_file_does_not_override_existing_variables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment",
                "SUPERSTORE_LOG_LEVEL=DEBUG",
                "export SUPERSTORE_SQL_DIR='sql/custom'",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SUPERSTORE_LOG_LEVEL", "WARNING")
    monkeypatch.delenv("SUPERSTORE_SQL_DIR", raising=False)

    load_env_file(env_file)

    assert os.environ["SUPERSTORE_LOG_LEVEL"] == "WARNING"
    assert os.environ["SUPERSTORE_SQL_DIR"] == "sql/custom"


def test_load_env_file_rejects_malformed_line(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("NOT_A_PAIR\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="KEY=VALUE"):
        load_env_file(env_file)


def test_missing_env_file_is_ignored(tmp_path: Path) -> None:
    load_env_file(tmp_path / "absent.env")
