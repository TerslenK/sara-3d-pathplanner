"""Loaders for YAML/JSON vehicle, rules, sensor, and mission configs + JSON Schema export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from sara_sim.config.schemas import (
    CompetitionRulesConfig,
    MissionConfig,
    SensorSuiteConfig,
    VehicleConfig,
)


def _read_structured_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported config format '{suffix}' for {file_path}")
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {file_path}")
    return data


def load_vehicle_config(path: str | Path) -> VehicleConfig:
    """Load and validate a modular SARA vehicle configuration from YAML or JSON."""
    return VehicleConfig.model_validate(_read_structured_file(path))


def load_competition_rules(path: str | Path) -> CompetitionRulesConfig:
    """Load and validate a TEKNOFEST 2027 arena & competition rules preset."""
    return CompetitionRulesConfig.model_validate(_read_structured_file(path))


def load_sensor_suite_config(path: str | Path) -> SensorSuiteConfig:
    """Load and validate a modular sensor suite configuration."""
    return SensorSuiteConfig.model_validate(_read_structured_file(path))


def load_mission_config(path: str | Path) -> MissionConfig:
    """Load and validate a mission JSON/YAML configuration."""
    return MissionConfig.model_validate(_read_structured_file(path))


def export_json_schemas(output_dir: str | Path) -> dict[str, Path]:
    """Export JSON Schemas for all top-level configuration contracts."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    models = {
        "vehicle.schema.json": VehicleConfig,
        "competition_rules.schema.json": CompetitionRulesConfig,
        "sensor_suite.schema.json": SensorSuiteConfig,
        "mission.schema.json": MissionConfig,
    }
    written: dict[str, Path] = {}
    for filename, model in models.items():
        schema_path = out_path / filename
        schema_path.write_text(
            json.dumps(model.model_json_schema(), indent=2),
            encoding="utf-8",
        )
        written[filename] = schema_path
    return written
