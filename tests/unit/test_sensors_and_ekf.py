"""Unit tests for pluggable sensors, lever-arm pressure, EMI, optional aids, and Error-State EKF."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sara_sim.config import (
    SensorPluginConfig,
    SensorSuiteConfig,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.core.frames import euler_rad_to_quat
from sara_sim.core.registry import registry
from sara_sim.core.types import EnvironmentState, PayloadState, SensorFrame, VehicleState
from sara_sim.gnc import ErrorStateEKF
from sara_sim.sensors import SensorContext, SensorPlugin, SensorSuite

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_default_sensor_suite_determinism_and_lever_arm_pressure() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    suite1 = SensorSuite(s_cfg, dt_ref_s=0.02, seed=77)
    suite2 = SensorSuite(s_cfg, dt_ref_s=0.02, seed=77)

    # Stationary hull pitched +30 deg nose up at z_CG = 2.0 m:
    # sensor at x_b = +0.18 m is 0.18 * sin(30 deg) = 0.09 m shallower (z_port = 1.91 m)
    state = VehicleState(
        time_s=1.0,
        pos_ned_m=np.array([20.0, 0.0, 2.0], dtype=np.float64),
        quat_b_to_n=euler_rad_to_quat(0.0, math.radians(30.0), 0.0),
        vel_body_mps=np.zeros(3, dtype=np.float64),
    )
    payload = PayloadState()
    f1 = suite1.sample(state, act_rpm=0.0, payload=payload, dt_s=0.02, vehicle=veh)
    f2 = suite2.sample(state, act_rpm=0.0, payload=payload, dt_s=0.02, vehicle=veh)

    # Exact RNG determinism
    assert f1.depth_m == pytest.approx(f2.depth_m, abs=1e-15)
    assert np.array_equal(f1.gyro_body_rad_s, f2.gyro_body_rad_s)

    # Lever-arm check: z_sensor = 2.0 - 0.18*sin(30 deg) = 1.91 m
    assert f1.depth_m is not None
    assert 1.85 <= f1.depth_m <= 1.97

    # Error-State EKF compensates lever arm and recovers true z_CG = 2.00 m
    ekf = ErrorStateEKF(pressure_lever_arm_b_m=suite1.pressure_lever_arm_b_m)
    ekf.reset(
        initial_pos_ned_m=np.array([20.0, 0.0, 1.85]),
        initial_euler_rad=np.array([0.0, math.radians(30.0), 0.0]),
        initial_vel_body_mps=np.zeros(3),
    )
    est = ekf.step(f1, dt_s=0.02)
    for k in range(1, 50):
        st_k = state.copy()
        st_k.time_s = 1.0 + k * 0.02
        fk = suite1.sample(st_k, act_rpm=0.0, payload=payload, dt_s=0.02, vehicle=veh)
        est = ekf.step(fk, dt_s=0.02)
    assert est.pos_ned_m[2] == pytest.approx(2.0, abs=0.03)


def test_magnetometer_iron_and_thruster_emi_and_optional_aiding_sensors() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    # Enable EMI + iron distortion + DVL + Surface GPS + USBL
    updated = []
    for item in s_cfg.sensors:
        if item.plugin == "imu_ahrs":
            p = dict(item.params)
            p["enable_iron_distortion"] = True
            p["hard_iron_offset_ut"] = [5.0, -4.0, 2.0]
            p["enable_thruster_emi"] = True
            p["mag_noise_std_ut"] = 0.0
            p["ahrs_yaw_noise_deg"] = 0.0
            updated.append(item.model_copy(update={"delay_s": 0.0, "params": p}))
        elif item.plugin in {"dvl", "surface_gps", "usbl"}:
            updated.append(item.model_copy(update={"enabled": True, "delay_s": 0.0}))
        else:
            updated.append(item)

    suite_clean = SensorSuite(s_cfg, dt_ref_s=0.02, seed=5)
    suite_emi = SensorSuite(s_cfg.model_copy(update={"sensors": updated}), dt_ref_s=0.02, seed=5)

    submerged = VehicleState(
        time_s=0.0,
        pos_ned_m=np.array([15.0, 2.0, 2.5]),
        vel_body_mps=np.array([1.5, 0.1, -0.05]),
    )
    f_clean = suite_clean.sample(
        submerged, act_rpm=2500.0, payload=PayloadState(), dt_s=0.02, vehicle=veh
    )
    f_emi = suite_emi.sample(
        submerged, act_rpm=2500.0, payload=PayloadState(), dt_s=0.02, vehicle=veh
    )

    assert f_clean.mag_body_ut is not None and f_emi.mag_body_ut is not None
    assert float(np.linalg.norm(f_emi.mag_body_ut - f_clean.mag_body_ut)) > 3.0
    # DVL and USBL active underwater; Surface GPS must be None at z = 2.5 m
    assert f_emi.dvl_vel_body_mps is not None
    assert f_emi.usbl_pos_ned_m is not None
    assert f_emi.gps_pos_ned_m is None

    # Surface GPS becomes available when surfaced (z = 0.10 m)
    surfaced = VehicleState(time_s=0.5, pos_ned_m=np.array([15.0, 2.0, 0.10]))
    f_surf = suite_emi.sample(surfaced, act_rpm=0.0, payload=PayloadState(), dt_s=0.02, vehicle=veh)
    assert f_surf.gps_pos_ned_m is not None
    assert abs(float(f_surf.gps_pos_ned_m[0]) - 15.0) < 4.0


def test_sanity_gate_rejects_spikes_and_ekf_learns_gyro_bias() -> None:
    ekf = ErrorStateEKF()
    ekf.reset(
        initial_pos_ned_m=np.array([0.0, 0.0, 2.0]),
        initial_euler_rad=np.zeros(3),
        initial_vel_body_mps=np.array([1.5, 0.0, 0.0]),
    )
    true_bias = np.array([0.015, -0.02, 0.025], dtype=np.float64)

    # Feed 150 clean ticks with constant gyro bias; inject huge depth spike & NaN mid-way
    for k in range(150):
        t = k * 0.02
        depth = 2.0
        if k == 40:
            depth = 14.5  # Corrupted spike
        elif k == 41:
            depth = float("nan")
        frame = SensorFrame(
            time_s=t,
            gyro_body_rad_s=true_bias.copy(),
            ahrs_euler_rad=np.zeros(3, dtype=np.float64),
            depth_m=depth,
            surge_speed_meas_mps=1.5,
        )
        est = ekf.step(frame, dt_s=0.02)
        assert est.healthy is True
        # Depth spike must NOT corrupt estimated depth!
        assert abs(float(est.pos_ned_m[2]) - 2.0) < 0.08

    assert ekf.gate.rejected_count >= 2
    # Gyro bias estimator converges toward true_bias
    assert np.linalg.norm(ekf.gyro_bias - true_bias) < 0.012


def test_custom_sensor_plugin_registration() -> None:
    class CustomTempPlugin(SensorPlugin):
        def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
            frame.battery_voltage_v = 15.5

    registry.register("sensors", "custom_temp_test", CustomTempPlugin)
    cfg = SensorSuiteConfig(
        suite_id="custom_test",
        sensors=[SensorPluginConfig(sensor_id="c1", plugin="custom_temp_test", rate_hz=50.0)],
    )
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    suite = SensorSuite(cfg, dt_ref_s=0.02, seed=1)
    frame = suite.sample(
        VehicleState(),
        act_rpm=0.0,
        payload=PayloadState(),
        dt_s=0.02,
        vehicle=veh,
        environment=EnvironmentState(),
    )
    assert frame.battery_voltage_v == pytest.approx(15.5)
