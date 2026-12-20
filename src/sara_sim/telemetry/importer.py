"""Real SD-card and canonical CSV telemetry importer with YAML/JSON column-mapping adapter."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sara_sim.telemetry.logger import CANONICAL_COLUMNS, TelemetryRow

_UNIT_CONVERSIONS: dict[str, float] = {
    "rad_to_deg": 180.0 / math.pi,
    "deg_to_rad": math.pi / 180.0,
    "mm_to_m": 1e-3,
    "cm_to_m": 1e-2,
    "ms_to_s": 1e-3,
    "none": 1.0,
}

_INT_FIELDS = {
    "meas_leak",
    "meas_hatch_open_sw",
    "meas_rocket_sep_sw",
    "cmd_hatch_open",
    "cmd_rocket_release",
    "cmd_emergency_cutoff",
    "fin_saturated",
    "rocket_attached",
    "hatch_collision",
    "rocket_impacted",
}
_STR_FIELDS = {"fsm_state", "active_fault"}


@dataclass(slots=True)
class ColumnRule:
    """Mapping from one external CSV column onto a canonical TelemetryRow field."""

    source: str
    scale: float = 1.0
    offset: float = 0.0
    unit_convert: str = "none"


@dataclass(slots=True)
class ImportedTelemetry:
    """Loaded canonical or adapted real SD-card telemetry log."""

    source_path: Path
    metadata: dict[str, str]
    rows: list[TelemetryRow]
    mapped_fields: set[str]


def _load_mapping_adapter(
    mapping_path: str | Path,
) -> tuple[str, str, dict[str, ColumnRule]]:
    path = Path(mapping_path)
    if not path.exists():
        raise FileNotFoundError(f"Column mapping adapter not found: {path}")
    text = path.read_text(encoding="utf-8")
    raw = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(raw, dict) or "columns" not in raw:
        raise ValueError(f"Invalid mapping adapter schema in {path}")

    delimiter = str(raw.get("delimiter", ","))
    comment_prefix = str(raw.get("comment_prefix", "#"))
    rules: dict[str, ColumnRule] = {}
    for canonical_col, spec in raw["columns"].items():
        if canonical_col not in CANONICAL_COLUMNS:
            raise ValueError(
                f"Mapping adapter target '{canonical_col}' is not a canonical telemetry column."
            )
        if isinstance(spec, str):
            rules[canonical_col] = ColumnRule(source=spec)
        elif isinstance(spec, dict):
            unit_conv = str(spec.get("unit_convert", "none"))
            if unit_conv not in _UNIT_CONVERSIONS:
                raise ValueError(f"Unsupported unit_convert '{unit_conv}' for '{canonical_col}'.")
            rules[canonical_col] = ColumnRule(
                source=str(spec["source"]),
                scale=float(spec.get("scale", 1.0)),
                offset=float(spec.get("offset", 0.0)),
                unit_convert=unit_conv,
            )
        else:
            raise ValueError(f"Invalid mapping entry for '{canonical_col}'.")
    return (delimiter, comment_prefix, rules)


def _default_field_value(field_name: str) -> Any:
    if field_name in _STR_FIELDS:
        return "UNKNOWN" if field_name == "fsm_state" else "NONE"
    if field_name in _INT_FIELDS:
        return 1 if field_name == "rocket_attached" else 0
    return float("nan")


def _parse_float(raw_val: str) -> float:
    text = raw_val.strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return float("nan")
    return float(text)


def load_telemetry_csv(
    csv_path: str | Path,
    mapping_path: str | Path | None = None,
) -> ImportedTelemetry:
    """Load canonical SIL CSV or external SD-card log using an optional column-mapping adapter."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry CSV file not found: {path}")

    if mapping_path is not None:
        delimiter, comment_prefix, rules = _load_mapping_adapter(mapping_path)
    else:
        delimiter = ","
        comment_prefix = "#"
        rules = {col: ColumnRule(source=col) for col in CANONICAL_COLUMNS}

    metadata: dict[str, str] = {}
    data_lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if comment_prefix and stripped.startswith(comment_prefix):
            meta_body = stripped[len(comment_prefix) :].strip()
            if ":" in meta_body:
                k, v = meta_body.split(":", 1)
                metadata[k.strip()] = v.strip()
        else:
            data_lines.append(line)

    if not data_lines:
        return ImportedTelemetry(source_path=path, metadata=metadata, rows=[], mapped_fields=set())

    reader = csv.DictReader(data_lines, delimiter=delimiter)
    source_headers = set(reader.fieldnames or [])
    active_rules = {
        canonical: rule for canonical, rule in rules.items() if rule.source in source_headers
    }

    rows: list[TelemetryRow] = []
    for raw_row in reader:
        kwargs: dict[str, Any] = {col: _default_field_value(col) for col in CANONICAL_COLUMNS}
        for canonical, rule in active_rules.items():
            raw_val = raw_row.get(rule.source, "")
            if canonical in _STR_FIELDS:
                kwargs[canonical] = raw_val.strip() or kwargs[canonical]
            elif canonical in _INT_FIELDS:
                v_num = _parse_float(raw_val)
                kwargs[canonical] = 0 if math.isnan(v_num) else round(v_num)
            else:
                v_num = _parse_float(raw_val)
                if not math.isnan(v_num):
                    conv = _UNIT_CONVERSIONS[rule.unit_convert]
                    kwargs[canonical] = (v_num * conv * rule.scale) + rule.offset
                else:
                    kwargs[canonical] = float("nan")

        # Require valid timestamp
        if math.isnan(kwargs["time_s"]):
            kwargs["time_s"] = float(len(rows)) * 0.02
        rows.append(TelemetryRow(**kwargs))

    return ImportedTelemetry(
        source_path=path,
        metadata=metadata,
        rows=rows,
        mapped_fields=set(active_rules.keys()),
    )
