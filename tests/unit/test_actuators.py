"""Unit tests for propeller K_T(J)/K_Q(J), roll torque, and X/+ fin signs & stall."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from sara_sim.config import load_vehicle_config
from sara_sim.core.types import ActuatorCmd
from sara_sim.physics.actuators import (
    ActuatorModel,
    compute_fin_geometries,
    symmetric_elevator_fins_rad,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_propeller_advance_ratio_and_roll_reaction_torque() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    act = ActuatorModel(veh)
    act.reset(prop_rpm=2400.0)

    t0, k0 = act.propeller_wrench(u_rel_mps=0.0, rho_kg_m3=1025.0)
    t1, k1 = act.propeller_wrench(u_rel_mps=1.5, rho_kg_m3=1025.0)
    t2, k2 = act.propeller_wrench(u_rel_mps=3.0, rho_kg_m3=1025.0)

    # Monotonic decrease with advance ratio J
    assert t0 > t1 > t2 > 0.0
    # Right-hand prop (+1) produces negative reaction roll torque (-x_b) on hull
    assert k0 < k1 < k2 < 0.0

    # Reverse thrust generates negative thrust and positive reaction torque
    act.reset(prop_rpm=-1500.0)
    t_rev, k_rev = act.propeller_wrench(u_rel_mps=0.0, rho_kg_m3=1025.0)
    assert t_rev < 0.0
    assert k_rev > 0.0

    # Left-hand propeller flips reaction roll torque sign
    veh_lh = veh.model_copy(
        update={"propulsion": veh.propulsion.model_copy(update={"handedness": -1})}
    )
    act_lh = ActuatorModel(veh_lh)
    act_lh.reset(prop_rpm=2400.0)
    t_lh, k_lh = act_lh.propeller_wrench(u_rel_mps=1.5, rho_kg_m3=1025.0)
    assert t_lh == pytest.approx(t1, rel=1e-12)
    assert k_lh == pytest.approx(-k1, rel=1e-12)


@pytest.mark.parametrize("layout", ["X", "+"])
def test_fin_geometry_indexing_and_moment_signs(layout: Literal["X", "+"]) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh_l = veh.model_copy(update={"fins": veh.fins.model_copy(update={"layout": layout})})
    geoms = compute_fin_geometries(veh_l.fins)

    # Verify clockwise azimuth ordering and orthonormal hinge/normal/x axes
    azimuths = [g.azimuth_deg for g in geoms]
    assert azimuths == sorted(azimuths)
    e_x = np.array([1.0, 0.0, 0.0])
    for g in geoms:
        assert float(np.linalg.norm(g.hinge_axis_b)) == pytest.approx(1.0)
        assert float(np.linalg.norm(g.normal_axis_b)) == pytest.approx(1.0)
        assert float(np.dot(g.hinge_axis_b, g.normal_axis_b)) == pytest.approx(0.0, abs=1e-12)
        assert np.allclose(np.cross(g.hinge_axis_b, e_x), g.normal_axis_b, atol=1e-12)

    act = ActuatorModel(veh_l)
    nu_cruise = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = math.radians(10.0)

    # 1) Pure symmetric elevator (+delta) -> nose-UP pitch (M > 0), identically zero Y, K, N
    fins_elev = symmetric_elevator_fins_rad(delta, layout)
    f_e, m_e = act.fin_wrench(nu_cruise, 1025.0, fin_deflections_override_rad=fins_elev)
    assert m_e[1] > 0.0
    assert f_e[1] == pytest.approx(0.0, abs=1e-12)
    assert m_e[0] == pytest.approx(0.0, abs=1e-12)
    assert m_e[2] == pytest.approx(0.0, abs=1e-12)

    # 2) Pure yaw rudder -> starboard yaw (N > 0), identically zero Z, K, M
    fins_yaw = (
        np.array([delta, -delta, -delta, delta])
        if layout == "X"
        else np.array([delta, 0.0, -delta, 0.0])
    )
    f_y, m_y = act.fin_wrench(nu_cruise, 1025.0, fin_deflections_override_rad=fins_yaw)
    assert m_y[2] > 0.0
    assert f_y[2] == pytest.approx(0.0, abs=1e-12)
    assert m_y[0] == pytest.approx(0.0, abs=1e-12)
    assert m_y[1] == pytest.approx(0.0, abs=1e-12)

    # 3) Pure positive roll (all fins negative) -> positive roll (K > 0), zero Y, Z, M, N
    fins_roll = np.full(4, -delta, dtype=np.float64)
    f_r, m_r = act.fin_wrench(nu_cruise, 1025.0, fin_deflections_override_rad=fins_roll)
    assert m_r[0] > 0.0
    assert f_r[1] == pytest.approx(0.0, abs=1e-12)
    assert f_r[2] == pytest.approx(0.0, abs=1e-12)
    assert m_r[1] == pytest.approx(0.0, abs=1e-12)
    assert m_r[2] == pytest.approx(0.0, abs=1e-12)


def test_fin_stall_and_servo_delay_slew_limits() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    act = ActuatorModel(veh, dt_delay_ref_s=0.005)
    nu_cruise = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Stall check: lift at 14 deg < 18 deg? Wait: beyond stall (25 deg vs 15 deg) drag jumps sharply
    f_15, m_15 = act.fin_wrench(
        nu_cruise,
        1025.0,
        fin_deflections_override_rad=symmetric_elevator_fins_rad(math.radians(15.0), "X"),
    )
    f_25, m_25 = act.fin_wrench(
        nu_cruise,
        1025.0,
        fin_deflections_override_rad=symmetric_elevator_fins_rad(math.radians(25.0), "X"),
    )
    assert abs(f_25[0]) > 1.8 * abs(f_15[0])  # Post-stall drag penalty
    # Post-stall pitch moment plateaus/drops relative to linear extrapolation
    assert m_25[1] < (25.0 / 15.0) * m_15[1] * 0.85

    # Delay + slew-rate check
    act.reset()
    cmd = ActuatorCmd(prop_rpm_cmd=2000.0, fin_deflections_cmd_rad=np.full(4, math.radians(25.0)))
    # First 3 steps (15 ms < 20 ms servo delay): fin deflection must still be zero
    for _ in range(3):
        act.step_dynamics(cmd, dt_s=0.005)
    assert np.allclose(act.fin_deflections_rad, 0.0, atol=1e-12)

    # Next step after delay expires: moves, bounded by slew_rate * dt
    prev = act.fin_deflections_rad.copy()
    max_step = math.radians(veh.fins.slew_rate_deg_s) * 0.005
    for _ in range(5):
        act.step_dynamics(cmd, dt_s=0.005)
        step_delta = np.abs(act.fin_deflections_rad - prev)
        assert np.all(step_delta <= max_step + 1e-12)
        prev = act.fin_deflections_rad.copy()
    assert np.all(act.fin_deflections_rad > 0.0)
