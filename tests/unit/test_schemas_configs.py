"""Unit tests for Pydantic v2 schemas, TEKNOFEST limits, config loading, and plugin registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from sara_sim.config import (
    export_json_schemas,
    load_competition_rules,
    load_vehicle_config,
)
from sara_sim.core.frames import GRAVITY_MPS2
from sara_sim.core.registry import PluginRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_default_sara_yaml_and_buoyancy() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    assert veh.vehicle_id == "default_sara"
    assert veh.geometry.length_m <= 1.20
    assert veh.geometry.enclosing_diameter_m <= 0.20
    assert veh.mass_properties.total_mass_kg <= 25.0
    assert veh.limits.u_max_mps == pytest.approx(3.0)

    # Check seawater positive net buoyancy (~+3.0 N, within spec's 0 to +10 N recommendation)
    buoyancy_n = 1025.0 * GRAVITY_MPS2 * veh.geometry.displaced_volume_m3
    weight_n = veh.mass_properties.total_mass_kg * GRAVITY_MPS2
    f_net = buoyancy_n - weight_n
    assert 2.5 <= f_net <= 3.5


def test_load_competition_rules_presets() -> None:
    sea = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    pool = load_competition_rules(REPO_ROOT / "configs/competition_rules/test_pool.json")

    assert sea.strict_literal_table is False
    assert sea.arena.water_density_kg_m3 == pytest.approx(1025.0)
    assert sea.arena.seabed_depth_m == pytest.approx(8.0)
    assert sea.t1.max_points == 300
    assert sea.t2.max_points == 300
    # Verify edge-case band configs for T1.1/T2.1, T1.3, T1.5, T2.2, T2.5 exist
    assert sea.common_start.partial_depth_range_shallow_m == (1.0, 1.5)
    assert sea.t1.return_heading_dev_bands_deg.full_range_continuous_deg == (0.0, 10.0)
    assert sea.t1.return_heading_dev_bands_deg.full_range_literal_deg == (5.0, 10.0)
    assert sea.t2.outbound_dive_start.partial1_abs_ez_continuous_m == (0.5, 1.25)
    assert sea.t2.ascent_time_s.continuous_bands_s[0].ranges == [(0.0, 3.5)]
    assert sea.t2.ascent_time_s.literal_bands_s[0].ranges == [(1.5, 2.5)]

    assert pool.arena.water_density_kg_m3 == pytest.approx(1000.0)
    assert pool.arena.seabed_depth_m == pytest.approx(4.0)


def test_vehicle_schema_enforces_teknofest_constraints() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    raw = veh.model_dump()

    bad_len = json.loads(json.dumps(raw))
    bad_len["geometry"]["length_m"] = 1.25
    with pytest.raises(ValidationError, match="length_m"):
        type(veh).model_validate(bad_len)

    bad_mass = json.loads(json.dumps(raw))
    bad_mass["mass_properties"]["dry_mass_kg"] = 26.0
    with pytest.raises(ValidationError, match="total mass"):
        type(veh).model_validate(bad_mass)

    bad_inertia = json.loads(json.dumps(raw))
    bad_inertia["mass_properties"]["inertia_tensor_kg_m2"][0][1] = 0.5
    with pytest.raises(ValidationError, match="symmetric"):
        type(veh).model_validate(bad_inertia)

    # Disabling TEKNOFEST envelope allows custom experimental vehicles
    custom_len = json.loads(json.dumps(raw))
    custom_len["enforce_teknofest_envelope"] = False
    custom_len["geometry"]["length_m"] = 1.50
    parsed = type(veh).model_validate(custom_len)
    assert parsed.geometry.length_m == pytest.approx(1.50)


def test_export_json_schemas_and_plugin_registry(tmp_path: Path) -> None:
    written = export_json_schemas(tmp_path)
    assert set(written.keys()) == {
        "vehicle.schema.json",
        "competition_rules.schema.json",
        "sensor_suite.schema.json",
        "mission.schema.json",
    }
    for path in written.values():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert "properties" in loaded

    local_reg = PluginRegistry()
    local_reg.register("hydrodynamics", "dummy", object)
    assert local_reg.resolve("hydrodynamics", "dummy") is object
    resolved = local_reg.resolve(
        "hydrodynamics", "sara_sim.physics.hydrodynamics:MyringRemusHydrodynamics"
    )
    assert resolved.__name__ == "MyringRemusHydrodynamics"
