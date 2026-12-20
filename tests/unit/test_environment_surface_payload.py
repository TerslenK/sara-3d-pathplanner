"""Unit tests for environment disturbances, free-surface tapering, and payload physics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sara_sim.config import EnvironmentConfig, load_vehicle_config
from sara_sim.config.schemas import DepthShearPoint
from sara_sim.core.frames import GRAVITY_MPS2, euler_rad_to_quat, euler_rad_to_rotation_matrix
from sara_sim.core.types import VehicleState
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.payload import PayloadModel
from sara_sim.physics.surface import FreeSurfaceModel

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_environment_shear_waves_and_seeded_gust_determinism() -> None:
    cfg = EnvironmentConfig(
        water_density_kg_m3=1025.0,
        enable_current=True,
        constant_current_ned_mps=(0.1, -0.05, 0.0),
        enable_depth_shear=True,
        depth_shear_profile=[
            DepthShearPoint(depth_m=0.0, current_ned_mps=(0.2, 0.0, 0.0)),
            DepthShearPoint(depth_m=4.0, current_ned_mps=(0.0, 0.0, 0.0)),
        ],
        enable_gusts=True,
        gust_sigma_ned_mps=(0.08, 0.04, 0.01),
        enable_waves=True,
        wave_amplitude_m=0.20,
        wave_period_s=4.0,
    )
    e1 = EnvironmentModel(cfg, seed=1234)
    e2 = EnvironmentModel(cfg, seed=1234)
    for _ in range(50):
        e1.step(0.02)
        e2.step(0.02)

    s_shallow = e1.sample(np.array([5.0, 0.0, 0.5]), time_s=1.0)
    s_deep = e1.sample(np.array([5.0, 0.0, 5.0]), time_s=1.0)
    s_shallow_2 = e2.sample(np.array([5.0, 0.0, 0.5]), time_s=1.0)

    # Exact RNG determinism
    assert np.allclose(s_shallow.current_ned_mps, s_shallow_2.current_ned_mps, atol=1e-15)
    # Depth shear stronger near surface than at 5 m
    assert s_shallow.current_ned_mps[0] > s_deep.current_ned_mps[0]
    # Wave orbital velocity attenuates exponentially with depth
    assert float(np.linalg.norm(s_shallow.wave_vel_ned_mps)) > float(
        np.linalg.norm(s_deep.wave_vel_ned_mps)
    )


def test_free_surface_submergence_monotonic_and_pitch_breach() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    surf = FreeSurfaceModel(veh)
    R_level = np.eye(3)

    deep = surf.evaluate(np.array([0.0, 0.0, 2.0]), R_level)
    assert deep.volume_fraction == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(deep.effective_cb_b_m, veh.mass_properties.r_cb_b_m, atol=1e-12)
    assert deep.prop_submergence == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(deep.fin_submergence, 1.0, atol=1e-12)

    dry = surf.evaluate(np.array([0.0, 0.0, -1.0]), R_level)
    assert dry.volume_fraction == pytest.approx(0.0, abs=1e-12)
    assert dry.prop_submergence == pytest.approx(0.0, abs=1e-12)

    # Monotonic increase across waterline z in [-0.1, +0.1]
    depths = np.linspace(-0.10, 0.10, 11)
    fracs = [surf.evaluate(np.array([0.0, 0.0, float(z)]), R_level).volume_fraction for z in depths]
    assert all(fracs[i] <= fracs[i + 1] + 1e-12 for i in range(len(fracs) - 1))
    assert fracs[5] == pytest.approx(0.5, abs=0.05)

    # +30 deg nose-up breach with C_G at z=0.05 m: nose emerges, stern/propeller stays submerged
    R_breach = euler_rad_to_rotation_matrix(0.0, math.radians(30.0), 0.0)
    breach = surf.evaluate(np.array([30.0, 0.0, 0.05]), R_breach)
    assert 0.35 < breach.volume_fraction < 0.85
    assert breach.prop_submergence == pytest.approx(1.0, abs=1e-12)
    # Submerged buoyancy centroid shifts aft (-x_b) as nose emerges
    assert breach.effective_cb_b_m[0] < veh.mass_properties.r_cb_b_m[0]


def test_payload_interlock_cg_shift_recoil_and_ballistic_distance() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    payload = PayloadModel(veh)
    breach_state = VehicleState(
        time_s=10.0,
        pos_ned_m=np.array([35.0, 0.0, 0.15], dtype=np.float64),
        quat_b_to_n=euler_rad_to_quat(0.0, math.radians(30.0), 0.0),
        vel_body_mps=np.array([0.5, 0.0, 0.0], dtype=np.float64),
    )

    # Premature release with hatch closed causes hatch collision and blocks clean flight
    ps_bad = payload.step(breach_state, hatch_open_cmd=False, rocket_release_cmd=True, dt_s=0.01)
    assert ps_bad.hatch_collision is True
    assert ps_bad.rocket_attached is True
    assert ps_bad.rocket_flight is None

    # Reset and run proper two-stage sequence: open hatch until limit switch -> release
    payload.reset()
    t = 10.0
    for _ in range(50):  # 0.50 s > 0.40 s open duration
        breach_state.time_s = t
        ps = payload.step(breach_state, hatch_open_cmd=True, rocket_release_cmd=False, dt_s=0.01)
        t += 0.01
    assert ps.hatch_fully_open is True

    # Hatch open drag/pitch perturbation non-zero at forward speed
    w_hatch = payload.external_wrench_body(
        nu_r=np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
        rho_kg_m3=1025.0,
        submergence_fraction=0.7,
        time_s=t,
    )
    assert w_hatch[0] < 0.0
    assert w_hatch[4] != 0.0

    # Release rocket
    breach_state.time_s = t
    ps_rel = payload.step(breach_state, hatch_open_cmd=True, rocket_release_cmd=True, dt_s=0.005)
    assert ps_rel.rocket_attached is False
    assert ps_rel.hatch_collision is False
    assert ps_rel.rocket_flight is not None

    # Verify mass loss and aft C_G shift (Rule 3.4.13)
    m_after, r_cg_after, _ = payload.current_mass_properties()
    assert m_after == pytest.approx(veh.mass_properties.dry_mass_kg - veh.payload.rocket_mass_kg)
    assert r_cg_after[0] < 0.0

    # Recoil impulse active during stroke
    w_recoil = payload.external_wrench_body(
        nu_r=np.zeros(6), rho_kg_m3=1025.0, submergence_fraction=0.7, time_s=t + 0.02
    )
    assert w_recoil[0] < -50.0

    # Step ballistic flight to impact and verify realistic T2.8 landing range (10-15 m full band)
    for _ in range(1000):
        t += 0.005
        breach_state.time_s = t
        ps_f = payload.step(breach_state, hatch_open_cmd=True, rocket_release_cmd=False, dt_s=0.005)
        if ps_f.rocket_flight is not None and ps_f.rocket_flight.impacted:
            break
    assert ps_f.rocket_flight is not None
    assert ps_f.rocket_flight.impacted is True
    assert 10.0 <= ps_f.rocket_flight.horizontal_distance_m <= 16.0


def test_ballistic_model_matches_analytic_vacuum_parabola() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh_vac = veh.model_copy(
        update={
            "payload": veh.payload.model_copy(
                update={
                    "rocket_air_drag_coeff": 0.0,
                    "rocket_tube_friction_n": 0.0,
                    "rocket_cl_alpha_per_rad": 0.0,
                    "rocket_exit_nose_b_m": (0.0, 0.0, 0.0),
                    "rocket_exit_speed_mps": 12.0,
                }
            )
        }
    )
    payload = PayloadModel(veh_vac)
    theta_rad = math.radians(30.0)
    s0 = VehicleState(
        time_s=0.0,
        pos_ned_m=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        quat_b_to_n=euler_rad_to_quat(0.0, theta_rad, 0.0),
        vel_body_mps=np.zeros(3, dtype=np.float64),
    )
    # Open hatch completely then fire
    for _ in range(50):
        payload.step(s0, hatch_open_cmd=True, rocket_release_cmd=False, dt_s=0.01)
    payload.step(s0, hatch_open_cmd=True, rocket_release_cmd=True, dt_s=0.002)
    for _ in range(2000):
        ps = payload.step(s0, hatch_open_cmd=True, rocket_release_cmd=False, dt_s=0.002)
        if ps.rocket_flight is not None and ps.rocket_flight.impacted:
            break
    assert ps.rocket_flight is not None and ps.rocket_flight.impacted
    expected_range = (12.0 * 12.0 * math.sin(2.0 * theta_rad)) / GRAVITY_MPS2
    assert ps.rocket_flight.horizontal_distance_m == pytest.approx(expected_range, rel=1e-3)
