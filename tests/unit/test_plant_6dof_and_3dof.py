"""Unit tests for Plant6DOF, exact Plant3DOF slice match, buoyancy, stability, and roll."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from sara_sim.config import EnvironmentConfig, load_vehicle_config
from sara_sim.core.frames import euler_rad_to_quat
from sara_sim.core.types import ActuatorCmd, VehicleState, VehicleState3DOF
from sara_sim.physics.actuators import symmetric_elevator_fins_rad
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.plant_3dof import Plant3DOF
from sara_sim.physics.plant_6dof import Plant6DOF

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("layout", ["X", "+"])
def test_exact_3dof_equals_6dof_vertical_plane_slice(layout: Literal["X", "+"]) -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh_l = veh.model_copy(
        update={
            "fins": veh.fins.model_copy(update={"layout": layout}),
            "propulsion": veh.propulsion.model_copy(update={"enable_roll_reaction_torque": False}),
        }
    )
    env_cfg = EnvironmentConfig(
        water_density_kg_m3=1025.0,
        enable_current=True,
        constant_current_ned_mps=(0.15, 0.0, 0.03),
    )

    p6 = Plant6DOF(veh_l, environment=EnvironmentModel(env_cfg, seed=1))
    p3 = Plant3DOF(veh_l, environment=EnvironmentModel(env_cfg, seed=1))

    s3 = VehicleState3DOF(
        time_s=0.0,
        x_m=10.0,
        z_m=2.5,
        theta_rad=math.radians(8.0),
        u_mps=1.6,
        w_mps=0.12,
        q_rad_s=-0.05,
    )
    s6 = s3.to_6dof()

    elev_rad = math.radians(6.0)
    rpm_cmd = 1800.0
    p6.reset(prop_rpm=1500.0, fin_deflections_rad=symmetric_elevator_fins_rad(0.0, layout))
    p3.reset(prop_rpm=1500.0, elevator_rad=0.0)

    # Check exact instantaneous derivative equality
    d6, _ = p6.state_derivative(s6, include_roll_torque=False)
    d3, _ = p3.state_derivative(s3)
    assert d3[0] == pytest.approx(d6[0], abs=1e-12)  # x_dot
    assert d3[1] == pytest.approx(d6[2], abs=1e-12)  # z_dot
    assert d3[3] == pytest.approx(d6[7], abs=1e-12)  # u_dot
    assert d3[4] == pytest.approx(d6[9], abs=1e-12)  # w_dot
    assert d3[5] == pytest.approx(d6[11], abs=1e-12)  # q_dot

    # Check exact trajectory equivalence over 2.0 s RK4 integration (400 steps at 200 Hz)
    dt = 0.005
    cmd6 = ActuatorCmd(
        prop_rpm_cmd=rpm_cmd,
        fin_deflections_cmd_rad=symmetric_elevator_fins_rad(elev_rad, layout),
    )
    for _ in range(400):
        s6, _, _, _ = p6.step(s6, cmd6, dt_s=dt, include_roll_torque=False)
        s3, _, _, _ = p3.step(s3, prop_rpm_cmd=rpm_cmd, elevator_cmd_rad=elev_rad, dt_s=dt)

    # 6-DOF must remain identically in vertical plane
    assert s6.pos_ned_m[1] == pytest.approx(0.0, abs=1e-12)
    assert s6.vel_body_mps[1] == pytest.approx(0.0, abs=1e-12)
    assert s6.omega_body_rad_s[0] == pytest.approx(0.0, abs=1e-12)
    assert s6.omega_body_rad_s[2] == pytest.approx(0.0, abs=1e-12)
    assert s6.roll_rad == pytest.approx(0.0, abs=1e-12)
    assert s6.yaw_rad == pytest.approx(0.0, abs=1e-12)

    # 3-DOF trajectory matches 6-DOF slice to machine precision
    assert s3.x_m == pytest.approx(float(s6.pos_ned_m[0]), abs=1e-11)
    assert s3.z_m == pytest.approx(float(s6.pos_ned_m[2]), abs=1e-11)
    assert s3.theta_rad == pytest.approx(s6.pitch_rad, abs=1e-11)
    assert s3.u_mps == pytest.approx(float(s6.vel_body_mps[0]), abs=1e-11)
    assert s3.w_mps == pytest.approx(float(s6.vel_body_mps[2]), abs=1e-11)
    assert s3.q_rad_s == pytest.approx(float(s6.omega_body_rad_s[1]), abs=1e-11)


def test_buoyancy_equilibrium_positive_and_neutral() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")

    # 1) Positive net buoyancy (+3.0 N): released at z=1.0 m rises smoothly to surface equilibrium
    p_pos = Plant6DOF(veh)
    s = VehicleState(pos_ned_m=np.array([0.0, 0.0, 1.0], dtype=np.float64))
    cmd = ActuatorCmd()
    for _ in range(3000):  # 15 s at 200 Hz
        s, _, _, _ = p_pos.step(s, cmd, dt_s=0.005)
    # Settles near surface waterline (z ~ 0.05-0.08 m, low heave bobbing speed)
    assert -0.02 <= s.depth_m <= 0.12
    assert abs(float(s.vel_body_mps[2])) < 0.08

    # 2) Neutral buoyancy (mass == rho * V): stays stationary at z=2.0 m
    neutral_mass = 1025.0 * veh.geometry.displaced_volume_m3
    veh_neutral = veh.model_copy(
        update={
            "mass_properties": veh.mass_properties.model_copy(
                update={"dry_mass_kg": neutral_mass, "trim_mass_offset_kg": 0.0}
            )
        }
    )
    p_neut = Plant6DOF(veh_neutral)
    s_n = VehicleState(pos_ned_m=np.array([0.0, 0.0, 2.0], dtype=np.float64))
    for _ in range(400):
        s_n, _, _, _ = p_neut.step(s_n, cmd, dt_s=0.005)
    assert s_n.depth_m == pytest.approx(2.0, abs=1e-10)
    assert np.allclose(s_n.vel_body_mps, 0.0, atol=1e-10)


def test_passive_metacentric_restoring_stability() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    neutral_mass = 1025.0 * veh.geometry.displaced_volume_m3
    veh_n = veh.model_copy(
        update={
            "mass_properties": veh.mass_properties.model_copy(
                update={"dry_mass_kg": neutral_mass, "trim_mass_offset_kg": 0.0}
            )
        }
    )
    plant = Plant6DOF(veh_n)
    s = VehicleState(
        pos_ned_m=np.array([0.0, 0.0, 3.0], dtype=np.float64),
        quat_b_to_n=euler_rad_to_quat(math.radians(25.0), math.radians(20.0), 0.0),
    )
    cmd = ActuatorCmd()
    for _ in range(2000):  # 10 s passive damping
        s, _, _, _ = plant.step(s, cmd, dt_s=0.005)
    assert abs(s.roll_deg) < 5.0
    assert abs(s.pitch_deg) < 5.0


def test_propeller_roll_torque_and_active_fin_counter_control() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    neutral_mass = 1025.0 * veh.geometry.displaced_volume_m3
    veh_n = veh.model_copy(
        update={
            "mass_properties": veh.mass_properties.model_copy(
                update={"dry_mass_kg": neutral_mass, "trim_mass_offset_kg": 0.0}
            )
        }
    )

    # Without fin roll compensation, right-hand prop induces negative roll (phi < 0)
    plant_uncomp = Plant6DOF(veh_n)
    plant_uncomp.reset(prop_rpm=2200.0)
    s1 = VehicleState(
        pos_ned_m=np.array([0.0, 0.0, 3.0], dtype=np.float64),
        vel_body_mps=np.array([2.0, 0.0, 0.0], dtype=np.float64),
    )
    cmd_zero_fins = ActuatorCmd(prop_rpm_cmd=2200.0, fin_deflections_cmd_rad=np.zeros(4))
    for _ in range(600):  # 3 s
        s1, _, _, _ = plant_uncomp.step(s1, cmd_zero_fins, dt_s=0.005)
    assert s1.roll_deg < -1.0

    # Applying small negative fin deflection (positive roll torque K > 0) actively counters roll
    plant_comp = Plant6DOF(veh_n)
    plant_comp.reset(prop_rpm=2200.0)
    s2 = VehicleState(
        pos_ned_m=np.array([0.0, 0.0, 3.0], dtype=np.float64),
        vel_body_mps=np.array([2.0, 0.0, 0.0], dtype=np.float64),
    )
    roll_int = 0.0
    for _ in range(800):  # 4 s with simple PI-D roll counter-control
        roll_err = -s2.roll_rad
        roll_int = float(np.clip(roll_int + roll_err * 0.005, -0.25, 0.25))
        aileron_cmd = float(
            np.clip(
                1.2 * roll_err + 2.5 * roll_int - 0.18 * float(s2.omega_body_rad_s[0]),
                -0.25,
                0.25,
            )
        )
        cmd_roll = ActuatorCmd(
            prop_rpm_cmd=2200.0,
            fin_deflections_cmd_rad=np.full(4, -aileron_cmd, dtype=np.float64),
        )
        s2, _, _, _ = plant_comp.step(s2, cmd_roll, dt_s=0.005)
    assert abs(s2.roll_deg) < abs(s1.roll_deg) * 0.10
    assert abs(s2.roll_deg) < 0.5


def test_rk4_determinism_with_seeded_gusts() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    env_cfg = EnvironmentConfig(
        enable_current=True,
        constant_current_ned_mps=(0.2, 0.1, 0.0),
        enable_gusts=True,
        gust_sigma_ned_mps=(0.1, 0.1, 0.02),
    )
    p1 = Plant6DOF(veh, environment=EnvironmentModel(env_cfg, seed=999))
    p2 = Plant6DOF(veh, environment=EnvironmentModel(env_cfg, seed=999))
    s1 = VehicleState(pos_ned_m=np.array([0.0, 0.0, 2.0]))
    s2 = VehicleState(pos_ned_m=np.array([0.0, 0.0, 2.0]))
    cmd = ActuatorCmd(
        prop_rpm_cmd=1600.0, fin_deflections_cmd_rad=np.array([0.05, -0.05, 0.05, -0.05])
    )
    for _ in range(200):
        s1, _, _, _ = p1.step(s1, cmd, dt_s=0.005)
        s2, _, _, _ = p2.step(s2, cmd, dt_s=0.005)
    assert np.array_equal(s1.to_vector(), s2.to_vector())
