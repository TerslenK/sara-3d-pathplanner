"""Unit tests for canonical CSV round-trip and real SD-card column-mapping adapter import."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from sara_sim.telemetry import TelemetryRow, load_telemetry_csv, write_telemetry_csv

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_real_sd_card_column_mapping_adapter_with_unit_conversions(tmp_path: Path) -> None:
    # Simulate an external real pool/sea SD-card CSV with firmware column names & mixed units
    sd_csv = tmp_path / "pool_trial_01.csv"
    sd_csv.write_text(
        "# vehicle: SARA-Proto\n"
        "# location: ITU Pool\n"
        "timestamp_ms,state,fault_code,baro_depth_mm,imu_roll_rad,imu_pitch_rad,imu_yaw_rad,"
        "nav_x_m,nav_y_m,nav_z_m,nav_u_mps,thruster_rpm_cmd,batt_v,leak_flag\n"
        "1000,PATH_FOLLOW,NONE,2050,0.0,0.5235987756,1.5707963268,12.5,0.2,2.05,1.6,1850,16.1,0\n"
        "2000,COMPLETE,NONE,150,0.0,0.0,3.1415926536,15.0,0.3,0.15,0.0,0,16.0,0\n",
        encoding="utf-8",
    )

    imported = load_telemetry_csv(
        sd_csv, mapping_path=REPO_ROOT / "configs/log_mappings/default_sd_mapping.yaml"
    )
    assert imported.metadata["vehicle"] == "SARA-Proto"
    assert len(imported.rows) == 2

    r0 = imported.rows[0]
    assert r0.time_s == pytest.approx(1.0)
    assert r0.fsm_state == "PATH_FOLLOW"
    assert r0.meas_depth_m == pytest.approx(2.05)  # mm -> m
    assert r0.meas_pitch_deg == pytest.approx(30.0, abs=1e-4)  # rad -> deg
    assert r0.meas_yaw_deg == pytest.approx(90.0, abs=1e-4)  # rad -> deg
    assert r0.est_x_m == pytest.approx(12.5)
    assert r0.cmd_prop_rpm == pytest.approx(1850.0)
    # Missing optional columns default cleanly to NaN without crashing
    assert math.isnan(r0.true_x_m)
    assert math.isnan(r0.cmd_fin1_deg)


def test_canonical_csv_round_trip(tmp_path: Path) -> None:
    row = TelemetryRow(
        time_s=1.25,
        fsm_state="PATH_FOLLOW",
        active_fault="NONE",
        true_x_m=10.5,
        true_y_m=-0.3,
        true_z_m=2.01,
        true_roll_deg=0.5,
        true_pitch_deg=-1.2,
        true_yaw_deg=3.4,
        true_u_mps=1.8,
        true_v_mps=0.01,
        true_w_mps=-0.02,
        true_p_rad_s=0.0,
        true_q_rad_s=0.0,
        true_r_rad_s=0.0,
        meas_depth_m=2.03,
        meas_roll_deg=0.4,
        meas_pitch_deg=-1.1,
        meas_yaw_deg=3.8,
        meas_u_mps=1.78,
        meas_prop_rpm=1790.0,
        meas_leak=0,
        meas_battery_v=16.2,
        meas_hatch_open_sw=0,
        meas_rocket_sep_sw=0,
        est_x_m=10.45,
        est_y_m=-0.28,
        est_z_m=2.02,
        est_roll_deg=0.45,
        est_pitch_deg=-1.15,
        est_yaw_deg=3.5,
        est_u_mps=1.79,
        est_cov_trace=0.12,
        est_innov_norm=0.44,
        ref_x_m=10.5,
        ref_y_m=0.0,
        ref_z_m=2.0,
        ref_u_mps=1.8,
        ref_pitch_deg=0.0,
        ref_yaw_deg=0.0,
        ref_cross_track_err_m=-0.3,
        ref_depth_err_m=0.01,
        ref_path_s_m=10.6,
        cmd_prop_rpm=1800.0,
        cmd_fin1_deg=1.0,
        cmd_fin2_deg=-1.0,
        cmd_fin3_deg=-1.0,
        cmd_fin4_deg=1.0,
        cmd_hatch_open=0,
        cmd_rocket_release=0,
        cmd_emergency_cutoff=0,
        act_prop_rpm=1795.0,
        act_thrust_n=12.5,
        act_roll_torque_nm=-0.12,
        act_fin1_deg=0.95,
        act_fin2_deg=-0.95,
        act_fin3_deg=-0.95,
        act_fin4_deg=0.95,
        fin_saturated=0,
        fin_sat_ratio=0.04,
        submergence_frac=1.0,
        hatch_open_frac=0.0,
        rocket_attached=1,
        hatch_collision=0,
        rocket_impacted=0,
        rocket_mr_x_m=0.0,
        rocket_pos_x_m=float("nan"),
        rocket_pos_y_m=float("nan"),
        rocket_pos_z_m=float("nan"),
    )
    out_csv = tmp_path / "canonical.csv"
    write_telemetry_csv(out_csv, [row], metadata={"run_id": "rt_01"})
    loaded = load_telemetry_csv(out_csv)
    assert loaded.metadata["run_id"] == "rt_01"
    assert len(loaded.rows) == 1
    assert loaded.rows[0].true_x_m == pytest.approx(10.5)
    assert loaded.rows[0].est_z_m == pytest.approx(2.02)
    assert math.isnan(loaded.rows[0].rocket_pos_x_m)
