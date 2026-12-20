"""Unit tests for 3D cubic splines, feasibility checks, turn mirroring, and event markers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sara_sim.config import (
    EventMarkerConfig,
    MissionConfig,
    Waypoint3DConfig,
    load_competition_rules,
    load_mission_config,
    load_vehicle_config,
)
from sara_sim.planning import CubicSpline3D, MissionPlan, mirror_mission_turn_direction

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_spline3d_straight_line_and_quarter_circle_curvature() -> None:
    # Straight 20 m path descending from z=0 to z=2 m
    wps_line = [
        Waypoint3DConfig(x_m=0.0, y_m=0.0, z_m=0.0, heading_deg=0.0, pitch_deg=-5.7106),
        Waypoint3DConfig(x_m=20.0, y_m=0.0, z_m=2.0, heading_deg=0.0, pitch_deg=-5.7106),
    ]
    sp_line = CubicSpline3D(wps_line)
    expected_len = math.hypot(20.0, 2.0)
    assert sp_line.total_length_m == pytest.approx(expected_len, rel=1e-3)
    mid = sp_line.sample_at_s(0.5 * sp_line.total_length_m)
    assert mid.pos_ned_m[0] == pytest.approx(10.0, abs=0.05)
    assert mid.pos_ned_m[2] == pytest.approx(1.0, abs=0.02)

    # Quarter circle of radius R=5 m: optimal cubic Bezier handle scale = 3 * 0.55228 * R = 8.284 m
    r = 5.0
    h = 3.0 * 0.55228475 * r
    wps_arc = [
        Waypoint3DConfig(
            x_m=0.0, y_m=0.0, z_m=2.0, heading_deg=0.0, tangent_out_scale_m=h, tangent_in_scale_m=h
        ),
        Waypoint3DConfig(
            x_m=r, y_m=r, z_m=2.0, heading_deg=90.0, tangent_out_scale_m=h, tangent_in_scale_m=h
        ),
    ]
    sp_arc = CubicSpline3D(wps_arc)
    assert sp_arc.total_length_m == pytest.approx(0.5 * math.pi * r, rel=5e-3)
    mid_arc = sp_arc.sample_at_s(0.5 * sp_arc.total_length_m)
    assert mid_arc.curvature_1_m == pytest.approx(1.0 / r, rel=3e-2)
    assert math.degrees(mid_arc.heading_rad) == pytest.approx(45.0, abs=1.0)


def test_default_t1_and_t2_missions_pass_feasibility_validation() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")

    for name in ("t1_basic_nav.json", "t2_basic_launch.json"):
        m_cfg = load_mission_config(REPO_ROOT / "configs/missions" / name)
        spline = CubicSpline3D(m_cfg.waypoints)
        report = spline.validate_feasibility(veh.limits, arena=rules.arena)
        assert report.feasible, f"{name} infeasible: {report.violations[:3]}"
        assert report.min_turn_radius_m >= veh.limits.min_turning_radius_m
        assert report.max_abs_pitch_deg <= veh.limits.max_cruise_pitch_deg + 1e-3


def test_feasibility_validator_flags_tight_turn_steep_pitch_and_geofence() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")

    bad_wps = [
        Waypoint3DConfig(x_m=0.0, y_m=0.0, z_m=1.0, heading_deg=0.0, pitch_deg=-40.0),
        Waypoint3DConfig(x_m=2.0, y_m=1.0, z_m=7.0, heading_deg=90.0, pitch_deg=-40.0),
        Waypoint3DConfig(x_m=80.0, y_m=20.0, z_m=7.0, heading_deg=90.0, target_speed_mps=4.0),
    ]
    report = CubicSpline3D(bad_wps).validate_feasibility(veh.limits, arena=rules.arena)
    assert not report.feasible
    kinds = {v.kind for v in report.violations}
    assert {"curvature", "pitch", "depth", "speed", "geofence"}.issubset(kinds)


def test_event_markers_and_turn_mirroring() -> None:
    t1 = load_mission_config(REPO_ROOT / "configs/missions/t1_basic_nav.json")
    t1_port = mirror_mission_turn_direction(t1, "port")
    assert t1_port.turn_direction == "port"
    assert t1_port.waypoints[3].y_m == pytest.approx(-t1.waypoints[3].y_m)
    assert t1_port.waypoints[3].heading_deg == pytest.approx(-90.0)

    # Test all three event trigger modes: arc_length, sphere, plane
    m = MissionConfig(
        mission_id="ev_test",
        mission_type="CUSTOM",
        waypoints=[
            Waypoint3DConfig(x_m=0.0, y_m=0.0, z_m=2.0),
            Waypoint3DConfig(x_m=20.0, y_m=0.0, z_m=2.0),
        ],
        event_markers=[
            EventMarkerConfig(
                name="by_s", event_type="LOG_TAG", trigger_mode="arc_length", arc_length_m=5.0
            ),
            EventMarkerConfig(
                name="by_sphere",
                event_type="SET_SPEED",
                trigger_mode="sphere",
                center_ned_m=(10.0, 0.0, 2.0),
                radius_m=1.0,
                params={"speed_mps": 1.2},
            ),
            EventMarkerConfig(
                name="by_plane",
                event_type="MISSION_STOP",
                trigger_mode="plane",
                center_ned_m=(15.0, 0.0, 2.0),
                plane_normal_ned=(1.0, 0.0, 0.0),
            ),
        ],
    )
    plan = MissionPlan(m)
    fired_names: list[str] = []
    for x in np.linspace(0.0, 20.0, 41):
        res = plan.check_events(
            time_s=float(x), pos_ned_m=np.array([float(x), 0.0, 2.0]), arc_length_m=float(x)
        )
        fired_names.extend(r.marker.name for r in res)
    # Each marker fires exactly once in order
    assert fired_names == ["by_s", "by_sphere", "by_plane"]
