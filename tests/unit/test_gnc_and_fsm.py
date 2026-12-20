"""Unit tests for X/+ allocator priority saturation, PID anti-windup, 3D ILOS, and safety FSM."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from sara_sim.config import load_competition_rules, load_mission_config, load_vehicle_config
from sara_sim.core.types import EstimatedState, FaultCode, FSMState, SensorFrame
from sara_sim.gnc import AutonomousFSM, ControlAllocator, ILOS3DGuidance, PIDController
from sara_sim.physics import ActuatorModel
from sara_sim.planning import CubicSpline3D

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("layout", ["X", "+"])
def test_allocator_moment_equivalence_and_pitch_roll_priority(layout: Literal["X", "+"]) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh_l = veh.model_copy(update={"fins": veh.fins.model_copy(update={"layout": layout})})
    alloc = ControlAllocator(veh_l.fins)
    act = ActuatorModel(veh_l)
    nu = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Pure pitch (+0.1 rad) -> nose-up M > 0, zero K & N
    r_p = alloc.allocate(u_roll_rad=0.0, u_pitch_rad=0.10, u_yaw_rad=0.0)
    _, m_p = act.fin_wrench(nu, 1025.0, fin_deflections_override_rad=r_p.fin_deflections_cmd_rad)
    assert m_p[1] > 0.0
    assert m_p[0] == pytest.approx(0.0, abs=1e-11)
    assert m_p[2] == pytest.approx(0.0, abs=1e-11)

    # Pure yaw (+0.1 rad) -> starboard N > 0, zero K & M
    r_y = alloc.allocate(u_roll_rad=0.0, u_pitch_rad=0.0, u_yaw_rad=0.10)
    _, m_y = act.fin_wrench(nu, 1025.0, fin_deflections_override_rad=r_y.fin_deflections_cmd_rad)
    assert m_y[2] > 0.0
    assert m_y[0] == pytest.approx(0.0, abs=1e-11)
    assert m_y[1] == pytest.approx(0.0, abs=1e-11)

    # Priority saturation test in 'X': near-max pitch + large yaw must preserve pitch authority
    if layout == "X":
        max_rad = math.radians(veh_l.fins.max_deflection_deg)
        u_pitch_hi = 0.85 * max_rad / math.sqrt(0.5)
        res_sat = alloc.allocate(u_roll_rad=0.0, u_pitch_rad=u_pitch_hi, u_yaw_rad=0.5)
        assert res_sat.saturated is True
        assert res_sat.yaw_scale_applied < 1.0
        # Pitch component across fins ([-s, -s, +s, +s]) must remain intact!
        pitch_proj = float(
            np.dot(res_sat.fin_deflections_cmd_rad, np.array([-1.0, -1.0, 1.0, 1.0])) / 4.0
        )
        assert pitch_proj == pytest.approx(0.85 * max_rad, abs=1e-9)


def test_pid_back_calculation_anti_windup() -> None:
    pid = PIDController(kp=2.0, ki=5.0, kd=0.0, out_min=-1.0, out_max=1.0)
    # Drive into hard positive saturation for 2 seconds
    for _ in range(100):
        u = pid.step(error=5.0, dt_s=0.02)
        assert u == pytest.approx(1.0)
    # Reverse error: with back-calculation anti-windup, output recovers rapidly (< 0.25 s)
    recovered = False
    for _ in range(12):
        u = pid.step(error=-1.0, dt_s=0.02)
        if u < 0.0:
            recovered = True
            break
    assert recovered


def test_ilos3d_steering_sign_conventions() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    t2 = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")
    spline = CubicSpline3D(t2.waypoints)
    guid = ILOS3DGuidance(veh.limits)

    # Vehicle too deep (z=2.6 vs ref 2.0) and starboard of path (y=+1.0 vs ref 0.0)
    est = EstimatedState(
        time_s=5.0,
        pos_ned_m=np.array([15.0, 1.0, 2.6], dtype=np.float64),
        vel_body_mps=np.array([1.8, 0.0, 0.0], dtype=np.float64),
    )
    ref = guid.step_path_follow(est, spline, dt_s=0.02)
    assert ref.cross_track_err_m > 0.5
    assert ref.depth_err_m > 0.4
    # Must steer PORT (psi_d < 0) and pitch NOSE UP (theta_d > 0)
    assert ref.psi_d_rad < 0.0
    assert ref.theta_d_rad > 0.0


def test_fsm_leak_latching_and_hatch_rocket_interlock() -> None:
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    t2 = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")

    # 1) Leak latches ABORT_FAILSAFE permanently (Rule 3.5.35-3.5.38)
    fsm = AutonomousFSM(t2, rules.arena)
    fsm.reset(start_active=True)
    est = EstimatedState(pos_ned_m=np.array([12.0, 0.0, 2.0]))
    out_leak = fsm.step(
        time_s=6.0,
        sensor=SensorFrame(time_s=6.0, leak_detected=True),
        est=est,
        path_progress_s_m=12.0,
        total_path_length_m=45.0,
        triggered_markers=[],
    )
    assert out_leak.state == FSMState.ABORT_FAILSAFE
    assert out_leak.active_fault == FaultCode.LEAK_DETECTED
    assert out_leak.emergency_cutoff is True

    # Even if leak sensor later reads False, FSM MUST stay latched in ABORT_FAILSAFE
    out_after = fsm.step(
        time_s=6.5,
        sensor=SensorFrame(time_s=6.5, leak_detected=False),
        est=est,
        path_progress_s_m=12.0,
        total_path_length_m=45.0,
        triggered_markers=[],
    )
    assert out_after.state == FSMState.ABORT_FAILSAFE
    assert out_after.emergency_cutoff is True

    # 2) Hatch interlock strictly blocks rocket release until physical limit switch reads True
    fsm2 = AutonomousFSM(t2, rules.arena)
    fsm2.reset(start_active=True)
    fsm2.state = FSMState.HATCH_OPEN
    est_surf = EstimatedState(
        pos_ned_m=np.array([38.0, 0.0, 0.12]),
        euler_rad=np.array([0.0, math.radians(28.0), 0.0]),
    )
    out_wait = fsm2.step(
        time_s=20.0,
        sensor=SensorFrame(time_s=20.0, hatch_limit_switch_open=False),
        est=est_surf,
        path_progress_s_m=38.0,
        total_path_length_m=45.0,
        triggered_markers=[],
    )
    assert out_wait.state == FSMState.HATCH_OPEN
    assert out_wait.hatch_open_cmd is True
    assert out_wait.rocket_release_cmd is False

    # Once physical limit switch closes at surface + safe pitch -> rocket release fires
    out_fire = fsm2.step(
        time_s=20.4,
        sensor=SensorFrame(time_s=20.4, hatch_limit_switch_open=True),
        est=est_surf,
        path_progress_s_m=38.0,
        total_path_length_m=45.0,
        triggered_markers=[],
    )
    assert out_fire.state == FSMState.ROCKET_RELEASE
    assert out_fire.rocket_release_cmd is True
