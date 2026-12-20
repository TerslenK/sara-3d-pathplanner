"""Unit tests verifying high-fidelity marine physics upgrades and 3-DOF/6-DOF equivalence."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sara_sim.config import EnvironmentConfig, SensorPluginConfig, load_vehicle_config
from sara_sim.core.frames import euler_rad_to_quat
from sara_sim.core.types import (
    ActuatorCmd,
    EnvironmentState,
    PayloadState,
    SensorFrame,
    VehicleState,
    VehicleState3DOF,
)
from sara_sim.physics import (
    ActuatorModel,
    EnvironmentModel,
    PayloadModel,
    Plant3DOF,
    Plant6DOF,
)
from sara_sim.physics.hydrodynamics import (
    MyringRemusHydrodynamics,
    effective_axial_drag_coeff_frontal,
)
from sara_sim.sensors.base import SensorContext
from sara_sim.sensors.discrete import DiscreteSafetySensors

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ittc_skin_friction_reynolds_scaling_and_psd_damping() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    cd_low = effective_axial_drag_coeff_frontal(veh, 0.35)
    cd_ref = effective_axial_drag_coeff_frontal(veh, 2.0)
    cd_high = effective_axial_drag_coeff_frontal(veh, 3.0)

    # Low Re yields higher skin friction than cruise; high Re slightly lower
    assert cd_low > cd_ref > cd_high
    assert cd_ref == pytest.approx(veh.hydrodynamics.axial_drag_coeff_frontal, abs=1e-9)

    # Full damping matrix with ITTC + shroud axial + viscous body lift remains strictly PSD
    hydro = MyringRemusHydrodynamics(veh)
    rng = np.random.default_rng(7)
    for _ in range(25):
        nu_r = rng.uniform(-2.5, 2.5, size=6)
        D = hydro.damping_matrix(nu_r, rho_kg_m3=1025.0)
        assert float(nu_r @ D @ nu_r) >= -1e-12


def test_froude_krylov_wave_acceleration_and_exact_3dof_slice() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    env_cfg = EnvironmentConfig(
        enable_waves=True,
        wave_amplitude_m=0.25,
        wave_period_s=4.0,
        wave_direction_deg=0.0,
        water_depth_m=8.0,
        wind_ned_mps=(4.0, 0.0, 0.0),
    )
    p6 = Plant6DOF(veh, environment=EnvironmentModel(env_cfg))
    p3 = Plant3DOF(veh, environment=EnvironmentModel(env_cfg))

    s3 = VehicleState3DOF(time_s=0.8, x_m=10.0, z_m=0.8, theta_rad=0.15, u_mps=1.6, w_mps=0.1)
    s6 = s3.to_6dof()

    env = p6.environment.sample(s6.pos_ned_m, s6.time_s)
    assert float(np.linalg.norm(env.wave_accel_ned_mps2)) > 0.1

    d6, m6 = p6.state_derivative(s6, env_state=env, include_roll_torque=False)
    d3, _ = p3.state_derivative(s3, env_state=env)

    # Exact vertical-plane 3-DOF == 6-DOF match even with waves, wind, suction & wave-making drag
    assert float(m6.tau_env_extra[1]) == pytest.approx(0.0, abs=1e-12)
    assert float(m6.tau_env_extra[3]) == pytest.approx(0.0, abs=1e-12)
    assert float(m6.tau_env_extra[5]) == pytest.approx(0.0, abs=1e-12)
    assert d3[3] == pytest.approx(d6[7], abs=1e-12)
    assert d3[4] == pytest.approx(d6[9], abs=1e-12)
    assert d3[5] == pytest.approx(d6[11], abs=1e-12)


def test_shallow_wave_making_drag_and_propeller_ventilation() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    plant = Plant6DOF(veh)

    s_shallow = VehicleState(
        pos_ned_m=np.array([15.0, 0.0, 0.22]),
        vel_body_mps=np.array([2.2, 0.0, 0.0]),
    )
    s_deep = VehicleState(
        pos_ned_m=np.array([15.0, 0.0, 3.5]),
        vel_body_mps=np.array([2.2, 0.0, 0.0]),
    )
    m_shallow = plant.evaluate_matrices(s_shallow)
    m_deep = plant.evaluate_matrices(s_deep)
    # Shallow run incurs extra negative axial wave-making resistance
    assert float(m_shallow.tau_env_extra[0]) < -0.5
    assert abs(float(m_deep.tau_env_extra[0])) < 1e-6

    # Smogeli propeller ventilation degrades thrust near free surface even when fully wet
    act = ActuatorModel(veh)
    t_deep, q_deep = act.propeller_wrench(
        u_rel_mps=1.5,
        rho_kg_m3=1025.0,
        prop_submergence=1.0,
        prop_depth_below_surface_m=1.5,
        prop_rpm_override=2200.0,
    )
    t_vent, q_vent = act.propeller_wrench(
        u_rel_mps=1.5,
        rho_kg_m3=1025.0,
        prop_submergence=1.0,
        prop_depth_below_surface_m=0.05,
        prop_rpm_override=2200.0,
    )
    assert 0.25 * t_deep < t_vent < 0.85 * t_deep
    assert abs(q_vent) < abs(q_deep)


def test_surface_slamming_damping_and_solid_seabed_contact() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    env_cfg = EnvironmentConfig(water_depth_m=4.0)
    plant = Plant6DOF(veh, environment=EnvironmentModel(env_cfg))

    # Dropping into surface interface generates strong upward entry slamming resistance
    s_entry = VehicleState(
        pos_ned_m=np.array([5.0, 0.0, 0.0]),
        vel_body_mps=np.array([0.0, 0.0, 1.5]),
    )
    m_entry = plant.evaluate_matrices(s_entry)
    assert float(m_entry.tau_env_extra[2]) < -5.0

    # Diving into 4.0 m seabed stops hull cleanly without tunneling underground
    state = VehicleState(
        pos_ned_m=np.array([10.0, 0.0, 3.6]),
        quat_b_to_n=euler_rad_to_quat(0.0, math.radians(-20.0), 0.0),
        vel_body_mps=np.array([1.5, 0.0, 0.5]),
    )
    cmd = ActuatorCmd(prop_rpm_cmd=0.0)
    for _ in range(300):
        state, _, _, _ = plant.step(state, cmd, dt_s=0.005)
    assert float(state.pos_ned_m[2]) <= 4.05


def test_wind_coupled_rocket_ballistics_and_power_lipo_sag() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    st_launch = VehicleState(
        pos_ned_m=np.array([35.0, 0.0, 0.10]),
        quat_b_to_n=euler_rad_to_quat(0.0, math.radians(30.0), 0.0),
        vel_body_mps=np.array([2.0, 0.0, 0.0]),
    )

    def _fly(wind_x: float) -> float:
        pm = PayloadModel(veh)
        pm.state.hatch_open_fraction = 1.0
        pm.state.hatch_fully_open = True
        wind = np.array([wind_x, 0.0, 0.0], dtype=np.float64)
        pm.step(
            st_launch, hatch_open_cmd=True, rocket_release_cmd=True, dt_s=0.005, wind_ned_mps=wind
        )
        for _ in range(800):
            ps = pm.step(
                st_launch,
                hatch_open_cmd=True,
                rocket_release_cmd=False,
                dt_s=0.005,
                wind_ned_mps=wind,
            )
            if ps.rocket_flight and ps.rocket_flight.impacted:
                return ps.rocket_flight.horizontal_distance_m
        return 0.0

    dist_headwind = _fly(-8.0)
    dist_tailwind = _fly(+8.0)
    assert dist_tailwind > dist_headwind + 0.3

    # Shaft-power LiPo model: full-RPM load sags bus voltage noticeably below idle
    batt = DiscreteSafetySensors(SensorPluginConfig(sensor_id="b", plugin="discrete_safety"))
    ctx_idle = SensorContext(
        state=VehicleState(vel_body_mps=np.array([0.0, 0.0, 0.0])),
        accel_body_true_mps2=np.zeros(3),
        prop_rpm_true=0.0,
        payload=PayloadState(),
        environment=EnvironmentState(),
        vehicle=veh,
    )
    ctx_load = SensorContext(
        state=VehicleState(time_s=0.04, vel_body_mps=np.array([1.5, 0.0, 0.0])),
        accel_body_true_mps2=np.zeros(3),
        prop_rpm_true=2800.0,
        payload=PayloadState(),
        environment=EnvironmentState(),
        vehicle=veh,
    )
    f_idle = SensorFrame(time_s=0.0)
    f_load = SensorFrame(time_s=0.04)
    batt.update_frame(ctx_idle, f_idle, dt_s=0.02)
    batt.update_frame(ctx_load, f_load, dt_s=0.02)
    assert f_load.battery_current_a > f_idle.battery_current_a + 2.0
    assert f_load.battery_voltage_v < f_idle.battery_voltage_v - 0.1


def test_jonswap_irregular_sea_spectrum_and_3dof_parity() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    hs = 0.36
    env_cfg = EnvironmentConfig(
        enable_waves=True,
        wave_model="jonswap",
        significant_wave_height_m=hs,
        peak_period_s=4.5,
        jonswap_gamma=3.3,
        wave_components=20,
        wave_directional_spread_deg=30.0,
        water_depth_m=8.0,
    )
    env_a = EnvironmentModel(env_cfg, seed=11)
    env_b = EnvironmentModel(env_cfg, seed=11)
    # Deterministic reproducibility
    t_grid = np.linspace(0.0, 240.0, 2400)
    z_a = np.array([env_a.surface_elevation_ned_m(12.0, 0.0, float(t)) for t in t_grid])
    z_b = np.array([env_b.surface_elevation_ned_m(12.0, 0.0, float(t)) for t in t_grid])
    assert np.allclose(z_a, z_b, atol=1e-12)

    # 4 * sigma_zeta closely matches significant wave height H_s
    hs_est = 4.0 * float(np.std(z_a))
    assert hs_est == pytest.approx(hs, rel=0.15)

    # Multi-directional spreading yields lateral orbital velocity and Froude-Krylov accel
    st = env_a.sample(np.array([15.0, 2.0, 0.6]), 1.7)
    assert abs(float(st.wave_vel_ned_mps[1])) > 1e-3
    assert float(np.linalg.norm(st.wave_accel_ned_mps2)) > 0.05

    # Long-crested (0 deg spread) JONSWAP preserves exact 3-DOF == 6-DOF equivalence
    env_lc = EnvironmentModel(
        env_cfg.model_copy(update={"wave_directional_spread_deg": 0.0}), seed=5
    )
    p6 = Plant6DOF(veh, environment=env_lc)
    p3 = Plant3DOF(veh, environment=env_lc)
    s3 = VehicleState3DOF(time_s=2.3, x_m=18.0, z_m=0.9, theta_rad=0.12, u_mps=1.7)
    s6 = s3.to_6dof()
    d6, _ = p6.state_derivative(s6, include_roll_torque=False)
    d3, _ = p3.state_derivative(s3)
    assert d3[3] == pytest.approx(d6[7], abs=1e-12)
    assert d3[4] == pytest.approx(d6[9], abs=1e-12)
    assert d3[5] == pytest.approx(d6[11], abs=1e-12)


def test_6dof_rocket_tube_friction_tipoff_and_weathercocking() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh_low_fric = veh.model_copy(
        update={"payload": veh.payload.model_copy(update={"rocket_tube_friction_n": 0.0})}
    )
    veh_high_fric = veh.model_copy(
        update={"payload": veh.payload.model_copy(update={"rocket_tube_friction_n": 18.0})}
    )

    pm_low = PayloadModel(veh_low_fric)
    pm_high = PayloadModel(veh_high_fric)
    assert pm_low.effective_exit_speed_mps() > pm_high.effective_exit_speed_mps() + 2.0

    # Tip-off transfers SARA angular rates and nose arcs naturally + weathercocks into crosswind
    st_launch = VehicleState(
        pos_ned_m=np.array([35.0, 0.0, 0.05]),
        quat_b_to_n=euler_rad_to_quat(0.0, math.radians(32.0), 0.0),
        vel_body_mps=np.array([2.0, 0.0, 0.0]),
        omega_body_rad_s=np.array([0.0, 0.25, 0.15]),
    )
    pm = PayloadModel(veh)
    pm.state.hatch_open_fraction = 1.0
    pm.state.hatch_fully_open = True
    # Crosswind blowing toward -y (coming from starboard +y -> weathercock nose toward +y, yaw > 0)
    crosswind = np.array([0.0, -7.0, 0.0], dtype=np.float64)
    ps = pm.step(
        st_launch, hatch_open_cmd=True, rocket_release_cmd=True, dt_s=0.005, wind_ned_mps=crosswind
    )
    assert ps.rocket_flight is not None
    # Initial tip-off rate (0.15 rad/s) plus immediate positive weathercocking yaw acceleration
    assert float(ps.rocket_flight.omega_body_rad_s[2]) > 0.15

    for _ in range(900):
        ps = pm.step(
            st_launch,
            hatch_open_cmd=True,
            rocket_release_cmd=False,
            dt_s=0.005,
            wind_ned_mps=crosswind,
        )
        if ps.rocket_flight and ps.rocket_flight.impacted:
            break

    assert ps.rocket_flight is not None and ps.rocket_flight.impacted
    # Nose naturally pitches down over apex (negative impact pitch) and weathercocks into +y wind
    assert ps.rocket_flight.pitch_deg < -10.0
    assert ps.rocket_flight.yaw_deg > 5.0


def test_seabed_ground_effect_and_esc_shaft_power_ceiling() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    env_cfg = EnvironmentConfig(water_depth_m=4.0)
    p6 = Plant6DOF(veh, environment=EnvironmentModel(env_cfg))
    p3 = Plant3DOF(veh, environment=EnvironmentModel(env_cfg))

    s_mid = VehicleState3DOF(time_s=0.0, x_m=10.0, z_m=2.0, theta_rad=0.0, u_mps=1.8)
    s_bed = VehicleState3DOF(time_s=0.0, x_m=10.0, z_m=3.82, theta_rad=0.0, u_mps=1.8)

    m_mid = p6.evaluate_matrices(s_mid.to_6dof(), include_roll_torque=False)
    m_bed = p6.evaluate_matrices(s_bed.to_6dof(), include_roll_torque=False)

    # Near seabed: heave & pitch added mass increase, M_total stays SPD, downward squat suction > 0
    assert float(m_bed.M_a[2, 2]) > float(m_mid.M_a[2, 2]) * 1.10
    assert float(m_bed.M_a[4, 4]) > float(m_mid.M_a[4, 4]) * 1.10
    assert float(np.min(np.linalg.eigvalsh(m_bed.M_total))) > 0.0
    assert float(m_bed.tau_env_extra[2]) > 0.2

    # Exact 3-DOF == 6-DOF equivalence preserved inside seabed ground-effect layer
    d6, _ = p6.state_derivative(s_bed.to_6dof(), include_roll_torque=False)
    d3, _ = p3.state_derivative(s_bed)
    assert d3[3] == pytest.approx(d6[7], abs=1e-12)
    assert d3[4] == pytest.approx(d6[9], abs=1e-12)
    assert d3[5] == pytest.approx(d6[11], abs=1e-12)

    # ESC shaft power cap limits extreme bollard torque/power to <= max_shaft_power_w
    veh_cap = veh.model_copy(
        update={
            "propulsion": veh.propulsion.model_copy(
                update={"max_rpm": 4500.0, "max_shaft_power_w": 150.0}
            )
        }
    )
    act = ActuatorModel(veh_cap)
    thrust_cap, q_cap = act.propeller_wrench(
        u_rel_mps=0.0, rho_kg_m3=1025.0, prop_rpm_override=4200.0, include_roll_torque=True
    )
    shaft_power_w = abs(q_cap) * (2.0 * math.pi * 4200.0 / 60.0)
    assert thrust_cap > 0.0
    assert shaft_power_w <= 150.0 + 1e-6
