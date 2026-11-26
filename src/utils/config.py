"""Load the project YAML configuration from the workspace root."""

from pathlib import Path
from typing import Any

import yaml


def load_simulation_config() -> dict[str, Any]:
    """Load and validate the top-level shape of ``config/simulation_config.yaml``."""
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "config" / "simulation_config.yaml"
    with config_path.open("r", encoding="utf-8") as config_file:
        configuration = yaml.safe_load(config_file)
    if not isinstance(configuration, dict):
        raise ValueError(f"simulation config must be a YAML mapping: {config_path}")
    return configuration
