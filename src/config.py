"""Filesystem paths, environment loading, and logging configuration.

Values come from the process environment. A local ``.env`` file is optional
and never overrides variables that are already set. Dataset files are not
created or modified here.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGGER_NAME = "superstore"
_DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

_PATH_ENV_VARS = {
    "raw_data_dir": "SUPERSTORE_RAW_DATA_DIR",
    "processed_data_dir": "SUPERSTORE_PROCESSED_DATA_DIR",
    "features_dir": "SUPERSTORE_FEATURES_DIR",
    "reports_dir": "SUPERSTORE_REPORTS_DIR",
    "sql_dir": "SUPERSTORE_SQL_DIR",
    "database_path": "SUPERSTORE_DB_PATH",
}

_PATH_DEFAULTS = {
    "raw_data_dir": Path("data/raw"),
    "processed_data_dir": Path("data/processed"),
    "features_dir": Path("data/features"),
    "reports_dir": Path("reports"),
    "sql_dir": Path("sql"),
    "database_path": Path("data/superstore.db"),
}


class ConfigurationError(ValueError):
    """Raised when environment or path configuration is invalid."""


def load_env_file(path: Path, *, override: bool = False) -> None:
    """Load ``KEY=VALUE`` pairs from ``path`` into the process environment.

    Blank lines and ``#`` comments are ignored. Existing variables are left
    unchanged unless ``override`` is true. A missing file is ignored so local
    defaults still work before a ``.env`` file exists.

    Args:
        path: Env file to read.
        override: When true, values in the file replace existing variables.

    Raises:
        ConfigurationError: A non-comment line does not contain ``=``.
        OSError: The file exists but cannot be read.
    """
    if not path.is_file():
        return

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise OSError(f"Could not read environment file: {path}") from exc

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, separator, value = line.partition("=")
        if separator == "":
            raise ConfigurationError(
                f"Invalid line {line_number} in {path}: expected KEY=VALUE"
            )
        key = key.strip()
        if not key:
            raise ConfigurationError(
                f"Invalid line {line_number} in {path}: missing variable name"
            )
        value = _unquote(value.strip())
        if override or key not in os.environ:
            os.environ[key] = value


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure the project logger and return it.

    The root logger is left unchanged. Repeated calls update the level and
    do not add another handler.

    Args:
        level: Logging level name such as ``INFO`` or ``DEBUG``.

    Returns:
        The configured ``superstore`` logger.

    Raises:
        ConfigurationError: ``level`` is not a recognised logging level.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ConfigurationError(f"Invalid log level: {level!r}")

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(numeric_level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
        logger.addHandler(handler)
    else:
        logger.handlers[0].setLevel(numeric_level)
    logger.propagate = False
    return logger


@dataclass(frozen=True)
class Settings:
    """Resolved project paths and runtime settings."""

    project_root: Path
    raw_data_dir: Path
    processed_data_dir: Path
    features_dir: Path
    reports_dir: Path
    sql_dir: Path
    database_path: Path
    log_level: str

    @classmethod
    def from_env(
        cls,
        *,
        env_file: Path | None = None,
        load_env_file_enabled: bool = True,
    ) -> Settings:
        """Build settings from the environment.

        Args:
            env_file: File to load. Defaults to ``.env`` in the project root.
            load_env_file_enabled: When false, only the current process
                environment is used.

        Returns:
            Frozen settings with absolute paths.
        """
        if load_env_file_enabled:
            load_env_file(env_file if env_file is not None else _DEFAULT_ENV_FILE)

        resolved = {
            name: _resolve_path(_env_path(env_name, _PATH_DEFAULTS[name]))
            for name, env_name in _PATH_ENV_VARS.items()
        }
        return cls(
            project_root=PROJECT_ROOT,
            log_level=_env_text("SUPERSTORE_LOG_LEVEL", "INFO"),
            **resolved,
        )

    def validate(self) -> None:
        """Check that required scaffold directories exist and the database path is a file path.

        Raw dataset files are not required. Required directories are the data
        raw/processed folders and reports — enough for the public dashboard and
        optional Sample Superstore preparation scripts. ``features_dir`` and
        ``sql_dir`` are optional tooling paths (feature exports; retained SQL
        scripts) and are not required for Streamlit Path A.

        Raises:
            ConfigurationError: A required directory is missing or the database
                path is not a file path.
        """
        required_directories = (
            self.raw_data_dir,
            self.processed_data_dir,
            self.reports_dir,
        )
        missing = [str(path) for path in required_directories if not path.is_dir()]
        if missing:
            joined = ", ".join(missing)
            raise ConfigurationError(f"Required directories do not exist: {joined}")
        if self.database_path.exists() and self.database_path.is_dir():
            raise ConfigurationError(
                "Database path must be a file path, not a directory: "
                f"{self.database_path}"
            )
        parent = self.database_path.parent
        if not parent.is_dir():
            raise ConfigurationError(
                f"Database directory does not exist: {parent}"
            )


def _env_text(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return Path(value.strip())


def _resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value
