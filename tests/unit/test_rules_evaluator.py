"""Unit tests for TEKNOFEST 2027 T1 & T2 scorer and strict_literal_table edge cases."""

from __future__ import annotations

from pathlib import Path

from sara_sim.config import load_competition_rules
from sara_sim.core.types import FaultCode, FSMState
from sara_sim.simulation.rules_evaluator import (
    evaluate_t1,
    evaluate_t2,
    evaluate_z1a,
    evaluate_z1b,
    evaluate_z2,
)
from sara_sim.telemetry.logger import TelemetryRow

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_row(
    t: float,
    x: float,
    z: float,
    y: float = 0.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    fsm: FSMState = FSMState.PATH_FOLLOW,
    fault: FaultCode = FaultCode.NONE,
    ref_z: float = 2.0,
    hatch: float = 0.0,
    attached: int = 1,
    impacted: int = 0,
    mr_x: float = 0.0,
    rx: float = 0.0,
) -> TelemetryRow:
    return TelemetryRow(
        time_s=t,
        fsm_state=fsm.value,
        active_fault=fault.value,
        true_x_m=x,
        true_y_m=y,
        true_z_m=z,
        true_roll_deg=0.0,
        true_pitch_deg=pitch_deg,
        true_yaw_deg=yaw_deg,
        true_u_mps=2.0,
        true_v_mps=0.0,
        true_w_mps=0.0,
        true_p_rad_s=0.0,
        true_q_rad_s=0.0,
        true_r_rad_s=0.0,
        meas_depth_m=z,
        meas_roll_deg=0.0,
        meas_pitch_deg=pitch_deg,
        meas_yaw_deg=yaw_deg,
        meas_u_mps=2.0,
        meas_prop_rpm=1800.0,
        meas_leak=0,
        meas_battery_v=16.0,
        meas_hatch_open_sw=int(hatch >= 0.99),
        meas_rocket_sep_sw=1 - attached,
        est_x_m=x,
        est_y_m=0.0,
        est_z_m=z,
        est_roll_deg=0.0,
        est_pitch_deg=pitch_deg,
        est_yaw_deg=yaw_deg,
        est_u_mps=2.0,
        est_cov_trace=0.0,
        est_innov_norm=0.0,
        ref_x_m=x,
        ref_y_m=0.0,
        ref_z_m=ref_z,
        ref_u_mps=2.0,
        ref_pitch_deg=pitch_deg,
        ref_yaw_deg=yaw_deg,
        ref_cross_track_err_m=0.0,
        ref_depth_err_m=z - ref_z,
        ref_path_s_m=x,
        cmd_prop_rpm=1800.0,
        cmd_fin1_deg=0.0,
        cmd_fin2_deg=0.0,
        cmd_fin3_deg=0.0,
        cmd_fin4_deg=0.0,
        cmd_hatch_open=int(hatch > 0.0),
        cmd_rocket_release=1 - attached,
        cmd_emergency_cutoff=0,
        act_prop_rpm=1800.0,
        act_thrust_n=10.0,
        act_roll_torque_nm=0.0,
        act_fin1_deg=0.0,
        act_fin2_deg=0.0,
        act_fin3_deg=0.0,
        act_fin4_deg=0.0,
        fin_saturated=0,
        fin_sat_ratio=0.1,
        submergence_frac=1.0,
        hatch_open_frac=hatch,
        rocket_attached=attached,
        hatch_collision=0,
        rocket_impacted=impacted,
        rocket_mr_x_m=mr_x,
        rocket_pos_x_m=rx,
        rocket_pos_y_m=0.0,
        rocket_pos_z_m=0.0,
    )


def test_t1_strict_vs_continuous_edge_cases_and_negative_buoyancy_penalty() -> None:
    rules_cont = load_competition_rules(
        REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json"
    )
    rules_strict = rules_cont.model_copy(update={"strict_literal_table": True})

    # Synthetic T1 run testing:
    # - T1.1 shallow depth at 10 m (h=1.25 m, w=12 deg): 15 continuous, 5 strict
    # - T1.3 perfect 180 deg return (delta=0 deg): 50 continuous, 0 strict literal [5, 10]
    # - T1.5 shallow cruise depth z=1.5 m (|e_z|=0.5 m): 40 continuous, 0 strict literal
    # - T1.4 negative buoyancy penalty (-5 pts)
    rows = [
        _make_row(0.0, 0.0, 0.1, yaw_deg=12.0, fsm=FSMState.DIVE_CORRIDOR),
        _make_row(10.0, 10.0, 1.25, yaw_deg=12.0, fsm=FSMState.PATH_FOLLOW),
        _make_row(30.0, 50.0, 1.50, yaw_deg=25.0, fsm=FSMState.PATH_FOLLOW),
        _make_row(35.0, 52.0, 1.50, yaw_deg=180.0, fsm=FSMState.PATH_FOLLOW),
        _make_row(55.0, 15.0, 1.50, yaw_deg=180.0, fsm=FSMState.PATH_FOLLOW),
        _make_row(56.0, 15.0, 0.20, yaw_deg=180.0, fsm=FSMState.COMPLETE),
    ]

    ev_cont = evaluate_t1(rows, rules_cont, net_buoyancy_n=-2.0)
    ev_strict = evaluate_t1(rows, rules_strict, net_buoyancy_n=+3.0)

    c_cont = {c.code: c.points for c in ev_cont.criteria}
    c_strict = {c.code: c.points for c in ev_strict.criteria}

    # T1.1 shallow partial depth band [1.0, 1.5]
    assert c_cont["T1.1"] == 15
    assert c_strict["T1.1"] == 5
    # T1.3 delta=0 deg
    assert c_cont["T1.3"] == 50
    assert c_strict["T1.3"] == 0
    # T1.5 |e_z| = 0.5 m (mean z = 1.5 m)
    assert c_cont["T1.5"] == 40
    assert c_strict["T1.5"] == 0
    # T1.4 negative buoyancy penalty (-5 pts from 70 -> 65) vs positive (70)
    assert c_cont["T1.4"] == 65
    assert c_strict["T1.4"] == 70
    # T1.6 scored duration excludes first 10 m (56 - 10 = 46 s <= 60 s -> 25 pts)
    assert ev_cont.scored_duration_s == 46.0
    assert c_cont["T1.6"] == 25


def test_t1_validity_gate_zeros_score_when_10m_fails() -> None:
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    rows = [
        _make_row(0.0, 0.0, 0.1, yaw_deg=0.0, fsm=FSMState.DIVE_CORRIDOR),
        _make_row(5.0, 10.0, 0.4, yaw_deg=35.0, fsm=FSMState.PATH_FOLLOW),  # Failed both h & w
        _make_row(40.0, 15.0, 0.1, yaw_deg=180.0, fsm=FSMState.COMPLETE),
    ]
    ev = evaluate_t1(rows, rules)
    assert ev.valid is False
    assert ev.passed is False
    assert ev.total_score == 0


def test_t2_strict_vs_continuous_t22_gap_and_t25_fast_ascent() -> None:
    rules_cont = load_competition_rules(
        REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json"
    )
    rules_strict = rules_cont.model_copy(update={"strict_literal_table": True})

    # Synthetic T2 run testing:
    # - T2.2 depth error = 0.60 m (inside literal gap (0.5, 0.75) m) and x_dive = 28 m
    # - T2.5 fast ascent yt = 1.2 s (< 1.5 s literal minimum)
    rows = [
        _make_row(0.0, 0.0, 0.1, fsm=FSMState.DIVE_CORRIDOR),
        _make_row(5.0, 10.0, 1.55, fsm=FSMState.PATH_FOLLOW),
        _make_row(12.0, 27.0, 1.35, fsm=FSMState.PATH_FOLLOW),
        _make_row(13.0, 28.0, 1.35, ref_z=2.30, fsm=FSMState.PATH_FOLLOW),  # dive starts x=28
        _make_row(16.0, 34.0, 3.05, ref_z=3.0, fsm=FSMState.LAUNCH_ASCENT),
        _make_row(17.2, 37.0, 0.20, pitch_deg=30.0, fsm=FSMState.SURFACE_DWELL),  # yt = 1.2 s
        _make_row(17.7, 37.5, 0.15, pitch_deg=29.0, hatch=1.0, fsm=FSMState.HATCH_OPEN),
        _make_row(
            17.8, 37.6, 0.15, pitch_deg=29.0, hatch=1.0, attached=0, fsm=FSMState.ROCKET_RELEASE
        ),
        _make_row(
            18.5,
            38.0,
            0.15,
            pitch_deg=15.0,
            hatch=1.0,
            attached=0,
            impacted=1,
            mr_x=12.5,
            rx=50.1,
            fsm=FSMState.COMPLETE,
        ),
    ]

    ev_cont = evaluate_t2(rows, rules_cont)
    ev_strict = evaluate_t2(rows, rules_strict)

    c_cont = {c.code: c.points for c in ev_cont.criteria}
    c_strict = {c.code: c.points for c in ev_strict.criteria}

    # T2.2 gap (0.5, 0.75): continuous gives 30 pts; strict literal gives 0 pts
    assert c_cont["T2.2"] == 30
    assert c_strict["T2.2"] == 0

    # T2.5 fast ascent yt = 1.2 s: continuous gives 15 pts; strict literal gives 0 pts
    assert c_cont["T2.5"] == 15
    assert c_strict["T2.5"] == 0

    # Remaining T2 criteria full score
    assert c_cont["T2.1"] == 30
    assert c_cont["T2.3"] == 50
    assert c_cont["T2.4"] == 50
    assert c_cont["T2.6"] == 15
    assert c_cont["T2.7"] == 50
    assert c_cont["T2.8"] == 25
    assert c_cont["T2.9"] == 25


def test_z1a_table_cap_and_strict_literal_dive_band() -> None:
    rules_cont = load_competition_rules(
        REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json"
    )
    rules_strict = rules_cont.model_copy(update={"strict_literal_table": True})

    # z_max = 4.05 m (|e| = 0.05 m: in continuous [0, 0.75], outside literal [0.25, 0.75])
    rows = [
        _make_row(0.0, 0.0, 0.1, fsm=FSMState.DIVE_CORRIDOR),
        _make_row(5.0, 10.0, 2.0, fsm=FSMState.PATH_FOLLOW),
        _make_row(12.0, 20.0, 4.05, fsm=FSMState.PATH_FOLLOW),
        _make_row(18.0, 30.0, 2.0, fsm=FSMState.PATH_FOLLOW),
        _make_row(21.0, 32.0, 0.2, fsm=FSMState.COMPLETE),
    ]
    ev_cont = evaluate_z1a(rows, rules_cont, net_buoyancy_n=+3.0)
    ev_strict = evaluate_z1a(rows, rules_strict, net_buoyancy_n=-2.0)

    c_cont = {c.code: c.points for c in ev_cont.criteria}
    c_strict = {c.code: c.points for c in ev_strict.criteria}

    assert c_cont["Z1-A.2"] == 30
    assert c_strict["Z1-A.2"] == 0
    # Table 6.5 raw row sum 115 is capped cleanly to official 100 pts max
    assert ev_cont.total_score == 100
    assert ev_cont.passed is True
    # Negative buoyancy deducts 5 pts from ZS1-A.4 (25 -> 20)
    assert c_strict["ZS1-A.4"] == 20


def test_z1b_single_oval_around_both_buoys_cannot_score_full_figure8() -> None:
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    # Giant single oval around (40, 0) & (50, 0) without interior crossing between buoys
    oval_pts = [
        (0.0, 0.0, 0.0, 0.1, 0.0, FSMState.DIVE_CORRIDOR),
        (5.0, 10.0, 0.0, 2.0, 0.0, FSMState.PATH_FOLLOW),
        (15.0, 30.0, 0.0, 2.0, 0.0, FSMState.PATH_FOLLOW),
        (20.0, 40.0, -5.0, 2.0, 0.0, FSMState.PATH_FOLLOW),
        (25.0, 50.0, -5.0, 2.0, 0.0, FSMState.PATH_FOLLOW),
        (30.0, 55.0, 0.0, 2.0, 90.0, FSMState.PATH_FOLLOW),
        (35.0, 50.0, 5.0, 2.0, 180.0, FSMState.PATH_FOLLOW),
        (40.0, 40.0, 5.0, 2.0, 180.0, FSMState.PATH_FOLLOW),
        (45.0, 30.0, 0.0, 2.0, 180.0, FSMState.PATH_FOLLOW),
        (50.0, 20.0, 0.0, 0.2, 180.0, FSMState.COMPLETE),
    ]
    rows = [_make_row(t, x, z, y=y, yaw_deg=yaw, fsm=fsm) for t, x, y, z, yaw, fsm in oval_pts]
    ev = evaluate_z1b(rows, rules)
    c = {k.code: k.points for k in ev.criteria}
    # No interior crossing at x=45, |y|<=4 and same-direction half-loops -> cannot get full 30 or 10
    assert c["Z1-B.2"] < 30
    assert c["Z1-B.3"] == 0


def test_z2_hard_max_depth_6m_disqualifies_dive_and_target_square_bands() -> None:
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")

    def _run_z2_case(z_max: float, breach_x: float, breach_y: float) -> dict[str, int]:
        rows = [
            _make_row(0.0, 0.0, 0.1, fsm=FSMState.DIVE_CORRIDOR),
            _make_row(5.0, 10.0, 2.0, fsm=FSMState.PATH_FOLLOW),
            _make_row(14.0, 28.0, 2.0, fsm=FSMState.PATH_FOLLOW),
            _make_row(18.0, 38.0, z_max, ref_z=5.0, fsm=FSMState.LAUNCH_ASCENT),
            _make_row(21.0, breach_x, 0.2, y=breach_y, pitch_deg=45.0, fsm=FSMState.SURFACE_DWELL),
            _make_row(
                21.5,
                breach_x + 0.4,
                0.15,
                y=breach_y,
                pitch_deg=44.0,
                hatch=1.0,
                attached=0,
                impacted=1,
                mr_x=12.5,
                rx=breach_x + 12.9,
                fsm=FSMState.COMPLETE,
            ),
        ]
        ev = evaluate_z2(rows, rules)
        return {k.code: k.points for k in ev.criteria}

    # Exact 5 m dive & inside 4x4 m box around (46, 0)
    c_ok = _run_z2_case(z_max=5.1, breach_x=47.5, breach_y=1.5)
    assert c_ok["Z2.3"] == 40
    assert c_ok["Z2.5"] == 40

    # Hard max depth violation (> 6.0 m) zeroes Z2.3; 6x6 m box scores 30; outside 8x8 m scores 0
    c_deep = _run_z2_case(z_max=6.15, breach_x=48.8, breach_y=0.0)
    assert c_deep["Z2.3"] == 0
    assert c_deep["Z2.5"] == 30

    c_miss = _run_z2_case(z_max=5.0, breach_x=52.0, breach_y=0.0)
    assert c_miss["Z2.5"] == 0
