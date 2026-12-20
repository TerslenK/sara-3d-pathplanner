"""Closed-loop 6-DOF SIL integration tests for TEKNOFEST 2027 T1 and T2 (perfect_state=True)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal

import pytest

from sara_sim.config import load_competition_rules, load_mission_config, load_vehicle_config
from sara_sim.planning import mirror_mission_turn_direction
from sara_sim.simulation import SimulationRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("layout", "turn_dir"),
    [
        ("X", "starboard"),
        ("X", "port"),
        ("+", "starboard"),
    ],
)
def test_closed_loop_t1_mission_passes_and_exports_canonical_csv(
    layout: Literal["X", "+"],
    turn_dir: Literal["port", "starboard"],
    tmp_path: Path,
) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh = veh.model_copy(update={"fins": veh.fins.model_copy(update={"layout": layout})})
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t1_basic_nav.json")
    mission = mirror_mission_turn_direction(mission, turn_dir)

    csv_path = tmp_path / f"t1_{layout}_{turn_dir}.csv"
    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        perfect_state=True,
        seed=42,
    )
    res = runner.run(run_id=f"t1_{layout}_{turn_dir}", csv_output_path=csv_path)

    assert res.evaluation is not None
    ev = res.evaluation
    assert ev.valid is True
    assert ev.aborted is False
    assert ev.timed_out is False
    assert ev.passed is True
    assert ev.total_score >= 240, f"T1 score too low ({ev.total_score}/300): {ev.criteria}"

    # Verify canonical CSV header metadata, column groups, and companion events JSON
    assert csv_path.exists()
    events_path = csv_path.with_name(f"{csv_path.stem}_events.json")
    assert events_path.exists()
    events_data = json.loads(events_path.read_text(encoding="utf-8"))
    assert len(events_data) >= 3

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    comment_lines = [ln for ln in lines if ln.startswith("#")]
    assert any("run_id:" in ln for ln in comment_lines)
    data_lines = [ln for ln in lines if not ln.startswith("#")]
    header = next(csv.reader([data_lines[0]]))
    for prefix in ("true_", "meas_", "est_", "ref_", "cmd_"):
        assert any(col.startswith(prefix) for col in header)


@pytest.mark.parametrize("layout", ["X", "+"])
def test_closed_loop_t2_mission_passes_launch_and_ballistics(layout: Literal["X", "+"]) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh = veh.model_copy(update={"fins": veh.fins.model_copy(update={"layout": layout})})
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")

    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        perfect_state=True,
        seed=42,
    )
    res = runner.run(run_id=f"t2_{layout}")

    assert res.evaluation is not None
    ev = res.evaluation
    assert ev.valid is True
    assert ev.aborted is False
    assert ev.timed_out is False
    assert ev.passed is True
    assert ev.total_score >= 240, f"T2 score too low ({ev.total_score}/300): {ev.criteria}"

    crit = {c.code: c for c in ev.criteria}
    assert crit["T2.4"].points >= 35  # Surfacing body pitch near +30 deg
    assert crit["T2.6"].points == 15  # Hatch fully open
    assert crit["T2.7"].points == 50  # Clean unobstructed separation
    assert crit["T2.8"].points >= 20  # Rocket flight distance inside target band
    assert res.final_payload.hatch_collision is False
    assert res.final_payload.rocket_flight is not None
    assert res.final_payload.rocket_flight.impacted is True
