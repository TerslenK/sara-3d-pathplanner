"""Closed-loop 6-DOF SIL integration tests for TEKNOFEST 2027 Zorlu Gorev (Z1-A, Z1-B, Z1, Z2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sara_sim.config import (
    load_competition_rules,
    load_mission_config,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.planning import CubicSpline3D
from sara_sim.simulation import SimulationRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "mission_file",
    [
        "z1a_depth_maneuver.json",
        "z1b_figure8.json",
        "z1_chained_nav.json",
        "z2_advanced_launch.json",
    ],
)
def test_all_zorlu_presets_pass_3d_spline_feasibility(mission_file: str) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions" / mission_file)
    report = CubicSpline3D(mission.waypoints).validate_feasibility(veh.limits, arena=rules.arena)
    assert report.feasible is True, f"{mission_file} violations: {report.violations[:3]}"


def test_closed_loop_z1a_depth_maneuver_passes() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/z1a_depth_maneuver.json")

    res = SimulationRunner(veh, mission, rules, perfect_state=True, seed=42).run(
        run_id="z1a_ideal", post_complete_settle_s=2.0
    )
    assert res.evaluation is not None
    ev = res.evaluation
    assert ev.valid is True
    assert ev.aborted is False
    assert ev.passed is True
    assert ev.total_score >= 90, f"Z1-A score low ({ev.total_score}/100): {ev.criteria}"


def test_closed_loop_z1_chained_passes_both_depth_and_figure8() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/z1_chained_nav.json")

    res = SimulationRunner(veh, mission, rules, perfect_state=True, seed=42).run(
        run_id="z1_chained_ideal", post_complete_settle_s=2.0
    )
    assert res.evaluation is not None
    ev = res.evaluation
    assert ev.valid is True
    assert ev.aborted is False
    assert ev.passed is True
    assert ev.total_score >= 250, f"Z1 chained score low ({ev.total_score}/300): {ev.criteria}"
    crit = {c.code: c.points for c in ev.criteria}
    assert crit["Z1-A.2"] == 30
    assert crit["Z1-B.2"] == 30  # Both buoys encircled in opposite directions
    assert crit["Z1-B.3"] == 10  # Clean midpoint crossing


def test_closed_loop_z2_advanced_launch_passes_ideal_and_noisy_ekf() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/z2_advanced_launch.json")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    res_ideal = SimulationRunner(veh, mission, rules, perfect_state=True, seed=42).run(
        run_id="z2_ideal", post_complete_settle_s=2.0
    )
    assert res_ideal.evaluation is not None
    ev_i = res_ideal.evaluation
    assert ev_i.valid is True and ev_i.aborted is False and ev_i.passed is True
    assert ev_i.total_score >= 250, f"Z2 ideal low ({ev_i.total_score}/300): {ev_i.criteria}"
    crit = {c.code: c.points for c in ev_i.criteria}
    assert crit["Z2.3"] == 40  # 5 m dive strictly under 6 m hard limit
    assert crit["Z2.4"] == 40  # +45 deg surfacing pitch
    assert crit["Z2.5"] >= 30  # Inside target square
    assert res_ideal.final_payload.rocket_flight is not None
    assert res_ideal.final_payload.rocket_flight.impacted is True

    # Also verify noisy Error-State EKF closed-loop pass on Z2
    res_noisy = SimulationRunner(
        veh, mission, rules, perfect_state=False, sensor_suite_config=s_cfg, seed=77
    ).run(run_id="z2_noisy_ekf", post_complete_settle_s=2.0)
    assert res_noisy.evaluation is not None
    assert res_noisy.evaluation.passed is True
    assert res_noisy.evaluation.total_score >= 200
