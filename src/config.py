"""Project configuration and environment management for AlloyScope.

This module centralises filesystem paths, Phase 1 crystallographic defaults,
and future Materials Project API key loading via environment variables.
Phase 1 runs completely offline and never requires an API key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
STRUCTURES_DIR: Path = DATA_DIR / "structures"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"

DOCS_DIR: Path = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

ENV_FILE: Path = PROJECT_ROOT / ".env"
ENV_EXAMPLE_FILE: Path = PROJECT_ROOT / ".env.example"

MP_API_KEY_ENV_VAR: str = "MP_API_KEY"
_PLACEHOLDER_API_KEY: str = "your_materials_project_api_key_here"

# Illustrative lattice parameter (in angstroms) used in Phase 1 to compare
# SC, BCC, and FCC geometry on an equal footing.
DEFAULT_ILLUSTRATIVE_LATTICE_PARAMETER: float = 4.0


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable snapshot of core AlloyScope directories and settings."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    raw_data_dir: Path = RAW_DATA_DIR
    processed_data_dir: Path = PROCESSED_DATA_DIR
    structures_dir: Path = STRUCTURES_DIR
    outputs_dir: Path = OUTPUTS_DIR
    figures_dir: Path = FIGURES_DIR
    tables_dir: Path = TABLES_DIR
    default_lattice_parameter: float = DEFAULT_ILLUSTRATIVE_LATTICE_PARAMETER
    mp_api_key_configured: bool = False


def load_environment(env_path: Path | None = None) -> bool:
    """Load environment variables from a local `.env` file if it exists.

    Existing process environment variables are preserved (`override=False`).
    Returns `True` when a `.env` file was found and loaded, `False` otherwise.
    """
    target_path = env_path if env_path is not None else ENV_FILE
    if not target_path.exists():
        return False
    return bool(load_dotenv(dotenv_path=target_path, override=False))


def get_mp_api_key(
    required: bool = False,
    env_path: Path | None = None,
) -> str | None:
    """Retrieve the Materials Project API key from the `MP_API_KEY` variable.

    Parameters
    ----------
    required:
        Set to `False` (default) during offline Phase 1 work so the project
        operates smoothly without credentials. Set to `True` in Phase 2+
        when an API request actually needs authentication.
    env_path:
        Optional custom path to a `.env` file (useful during testing).

    Returns
    -------
    str | None
        The configured API key string, or `None` if unset/placeholder when
        `required=False`.

    Raises
    ------
    ValueError
        If `required=True` and `MP_API_KEY` is missing, blank, or still set
        to the template placeholder from `.env.example`.
    """
    load_environment(env_path=env_path)
    raw_value = os.getenv(MP_API_KEY_ENV_VAR, "").strip()

    if not raw_value or raw_value == _PLACEHOLDER_API_KEY:
        if required:
            raise ValueError(
                f"{MP_API_KEY_ENV_VAR} is not configured. Copy `.env.example` to "
                "`.env` and set your Materials Project API key before running "
                "online queries."
            )
        return None

    return raw_value


def get_project_config(env_path: Path | None = None) -> ProjectConfig:
    """Build a `ProjectConfig` instance reflecting current environment state."""
    api_key = get_mp_api_key(required=False, env_path=env_path)
    return ProjectConfig(mp_api_key_configured=api_key is not None)


if __name__ == "__main__":
    config = get_project_config()
    print(f"AlloyScope Root          : {config.project_root}")
    print(f"Default Lattice Constant : {config.default_lattice_parameter:.2f} A")
    print(f"MP API Key Configured    : {config.mp_api_key_configured}")
