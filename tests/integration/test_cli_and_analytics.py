"""End-to-end integration tests for TEKNOFEST E2, E5, E6 analytics and the sara-sim CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sara_sim.analysis import run_e2_verification, run_e5_sweep, run_e6_replay
from sara_sim.cli import main as cli_main
from sara_sim.config import load_competition_rules, load_mission_config, load_vehicle_config
from sara_sim.simulation import SimulationRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_e2_verification_trim_stability_and_artifacts(tmp_path: Path) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    report = run_e2_verification(
        vehicle=veh,
        output_dir=tmp_path / "e2",
        trim_speeds_mps=[1.0, 1.5, 2.5],
    )

    assert len(report.trim_points) == 3
    for tp in report.trim_points:
        assert tp.converged is True
        assert tp.residual_norm < 1e-4

    # Open-loop stability confirmed (all eigenvalues Re(lambda) < 0)
    assert report.all_open_loop_stable is True
    assert report.step_peak_pitch_deg > 2.0
    assert 2.6 <= report.t2_3dof_max_depth_m <= 3.6
    assert 20.0 <= report.t2_3dof_breach_pitch_deg <= 36.0
    assert 1.5 <= report.t2_3dof_ascent_time_s <= 4.0

    for art in report.artifacts.values():
        assert Path(art).exists() and Path(art).stat().st_size > 100


def test_e5_sensitivity_oat_and_lhs_sweep_with_artifacts(tmp_path: Path) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    # Use fast T2 mission (~20 s sim time) to keep integration test quick while exercising full SIL
    mission = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")

    report = run_e5_sweep(
        vehicle=veh,
        mission=mission,
        rules=rules,
        output_dir=tmp_path / "e5",
        parameters={
            "drag_scale": (0.85, 1.15),
            "net_buoyancy_delta_n": (-1.5, 2.0),
        },
        mode="both",
        lhs_samples=2,
        perfect_state=True,
        seed=2027,
        workers=2,
    )

    # 1 baseline + 4 OAT (2 params * 2) + 2 LHS = 7 runs
    assert report.n_runs == 7
    assert report.pass_rate >= 0.70
    assert len(report.oat_sensitivity) == 2
    assert Path(report.artifacts["results_csv"]).exists()
    assert Path(report.artifacts["summary_json"]).exists()
    assert Path(report.artifacts["tornado_png"]).exists()
    assert Path(report.artifacts["envelope_png"]).exists()


def test_e6_replay_planned_vs_sil_vs_adapted_real_csv(tmp_path: Path) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")

    sil_csv = tmp_path / "t2_sil.csv"
    res = SimulationRunner(veh, mission, rules, perfect_state=True, seed=7).run(
        run_id="e6_sil", csv_output_path=sil_csv
    )

    # Build a synthetic "real pool test CSV" matching default_sd_mapping.yaml from SIL rows + offset
    real_csv = tmp_path / "pool_real.csv"
    lines = [
        "# source: pool_test_synthetic",
        "timestamp_ms,state,fault_code,baro_depth_mm,imu_roll_rad,imu_pitch_rad,imu_yaw_rad,"
        "nav_x_m,nav_y_m,nav_z_m,nav_u_mps,thruster_rpm_cmd,batt_v,leak_flag",
    ]
    for r in res.telemetry[::5]:
        lines.append(
            f"{r.time_s * 1000.0:.1f},{r.fsm_state},{r.active_fault},"
            f"{(r.true_z_m + 0.08) * 1000.0:.1f},{math.radians(r.true_roll_deg):.4f},"
            f"{math.radians(r.true_pitch_deg):.4f},{math.radians(r.true_yaw_deg):.4f},"
            f"{r.true_x_m:.3f},{r.true_y_m + 0.15:.3f},{r.true_z_m + 0.08:.3f},"
            f"{r.true_u_mps:.3f},{r.cmd_prop_rpm:.1f},16.1,0"
        )
    real_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = run_e6_replay(
        mission=mission,
        sil_csv_path=sil_csv,
        output_dir=tmp_path / "e6",
        real_csv_path=real_csv,
        real_mapping_path=REPO_ROOT / "configs/log_mappings/default_sd_mapping.yaml",
    )
    assert report.sil_metrics.n_samples == len(res.telemetry)
    assert report.real_metrics is not None
    assert report.real_metrics.n_samples > 10
    assert report.sil_metrics.depth_mae_m < 0.8
    for art in report.artifacts.values():
        assert Path(art).exists() and Path(art).stat().st_size > 100


def test_cli_validate_export_schemas_and_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_val = cli_main(
        [
            "validate",
            "--mission",
            str(REPO_ROOT / "configs/missions/t1_basic_nav.json"),
            "--vehicle",
            str(REPO_ROOT / "configs/vehicles/default_sara.yaml"),
            "--rules",
            str(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json"),
            "--sensors",
            str(REPO_ROOT / "configs/sensors/default_suite.yaml"),
        ]
    )
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["feasible"] is True

    schema_dir = tmp_path / "schemas"
    rc_exp = cli_main(["export-schemas", "--output-dir", str(schema_dir)])
    assert rc_exp == 0
    assert (schema_dir / "mission.schema.json").exists()

    sil_out = tmp_path / "cli_t2.csv"
    rc_run = cli_main(
        [
            "run",
            "--mission",
            str(REPO_ROOT / "configs/missions/t2_basic_launch.json"),
            "--vehicle",
            str(REPO_ROOT / "configs/vehicles/default_sara.yaml"),
            "--rules",
            str(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json"),
            "--ideal",
            "--output-csv",
            str(sil_out),
        ]
    )
    assert rc_run == 0
    assert sil_out.exists()
