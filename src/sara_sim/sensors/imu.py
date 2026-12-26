"""9-DOF IMU/AHRS sensor plugin with bias random walk, soft/hard-iron, and thruster EMI."""

from __future__ import annotations

import math

import numpy as np

from sara_sim.config.schemas import SensorPluginConfig
from sara_sim.core.frames import GRAVITY_MPS2, quat_to_rotation_matrix, wrap_angle_rad
from sara_sim.core.registry import registry
from sara_sim.core.types import SensorFrame
from sara_sim.sensors.base import BiasRandomWalk, SensorContext, SensorPlugin, quantize

# Approximate Earth magnetic field in Turkey (NED, uT: North ~24, East ~2, Down ~39)
EARTH_MAG_NED_UT = np.array([24.0, 2.0, 39.0], dtype=np.float64)


class ImuAhrsSensor(SensorPlugin):
    """9-DOF IMU (accel, gyro, mag) + optional onboard AHRS Euler estimate."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.accel_noise_std = float(p.get("accel_noise_std_mps2", 0.04))
        self.gyro_noise_std = float(p.get("gyro_noise_std_rad_s", 0.004))
        self.mag_noise_std = float(p.get("mag_noise_std_ut", 0.35))
        self.q_gyro = float(p.get("quantization_gyro_rad_s", 0.0))

        self.enable_iron = bool(p.get("enable_iron_distortion", False))
        self.hard_iron_ut = np.asarray(
            p.get("hard_iron_offset_ut", [0.0, 0.0, 0.0]), dtype=np.float64
        )
        self.soft_iron_mat = np.asarray(
            p.get("soft_iron_matrix", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            dtype=np.float64,
        )
        self.enable_emi = bool(p.get("enable_thruster_emi", False))
        self.emi_ut_max = np.asarray(
            p.get("thruster_emi_ut_at_max_rpm", [0.0, 3.0, 1.5]), dtype=np.float64
        )
        self.current_emi_ut_per_amp = np.asarray(
            p.get("current_emi_ut_per_amp", [0.0, 0.0, 0.0]), dtype=np.float64
        )
        self.rpm_vib_accel_mps2 = float(p.get("rpm_vibration_accel_mps2", 0.0))
        self.rpm_vib_gyro_rad_s = float(p.get("rpm_vibration_gyro_rad_s", 0.0))
        self.dropout_prob = float(p.get("dropout_prob", 0.0))
        self._last_output: (
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
            ]
            | None
        ) = None

        self.provide_ahrs = bool(p.get("provide_ahrs_euler", True))
        self.ahrs_rp_noise_rad = math.radians(float(p.get("ahrs_roll_pitch_noise_deg", 0.35)))
        self.ahrs_yaw_noise_rad = math.radians(float(p.get("ahrs_yaw_noise_deg", 0.70)))

        self._accel_bw = BiasRandomWalk(
            np.asarray(p.get("accel_bias_init_mps2", [0.0, 0.0, 0.0]), dtype=np.float64),
            float(p.get("accel_bias_rw_std", 0.0005)),
        )
        self._gyro_bw = BiasRandomWalk(
            np.asarray(p.get("gyro_bias_init_rad_s", [0.0, 0.0, 0.0]), dtype=np.float64),
            float(p.get("gyro_bias_rw_std", 0.00005)),
        )

    def reset(self, seed: int = 0) -> None:
        super().reset(seed=seed)
        self._accel_bw.reset()
        self._gyro_bw.reset()
        self._last_output = None

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            if self._last_output is not None:
                frame.accel_body_mps2 = self._last_output[0].copy()
                frame.gyro_body_rad_s = self._last_output[1].copy()
                frame.mag_body_ut = self._last_output[2].copy()
                frame.ahrs_euler_rad = (
                    self._last_output[3].copy() if self._last_output[3] is not None else None
                )
            return

        # Realistic bus dropout / frozen IMU packet
        if (
            self.dropout_prob > 0.0
            and self._last_output is not None
            and float(self._rng.random()) < self.dropout_prob
        ):
            frame.accel_body_mps2 = self._last_output[0].copy()
            frame.gyro_body_rad_s = self._last_output[1].copy()
            frame.mag_body_ut = self._last_output[2].copy()
            frame.ahrs_euler_rad = (
                self._last_output[3].copy() if self._last_output[3] is not None else None
            )
            return

        rpm_frac = abs(ctx.prop_rpm_true) / max(ctx.vehicle.propulsion.max_rpm, 1.0)
        vib_scale = rpm_frac * rpm_frac

        R_b_n = quat_to_rotation_matrix(ctx.state.quat_b_to_n)
        # Specific force measured by accelerometer: f_b = a_b - g_b (rest upright => [0, 0, -g])
        g_b = R_b_n.T @ np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64)
        accel_true = ctx.accel_body_true_mps2 - g_b
        accel_std_eff = math.hypot(self.accel_noise_std, self.rpm_vib_accel_mps2 * vib_scale)
        # Mild vibration rectification bias along surge/heave at high propeller RPM
        vib_rect_bias = (
            np.array([0.15, 0.0, -0.20], dtype=np.float64) * self.rpm_vib_accel_mps2 * vib_scale
        )
        accel_meas = (
            accel_true
            + vib_rect_bias
            + self._accel_bw.step(self._rng, dt_s)
            + self._rng.normal(0.0, accel_std_eff, size=3)
        )

        gyro_std_eff = math.hypot(self.gyro_noise_std, self.rpm_vib_gyro_rad_s * vib_scale)
        gyro_raw = (
            ctx.state.omega_body_rad_s
            + self._gyro_bw.step(self._rng, dt_s)
            + self._rng.normal(0.0, gyro_std_eff, size=3)
        )
        gyro_meas = np.asarray(quantize(gyro_raw, self.q_gyro), dtype=np.float64)

        # Magnetometer with optional soft/hard-iron distortion & motor-current/RPM EMI
        mag_b = R_b_n.T @ EARTH_MAG_NED_UT
        if self.enable_iron:
            mag_b = self.soft_iron_mat @ mag_b + self.hard_iron_ut
        if self.enable_emi:
            mag_b = mag_b + rpm_frac * self.emi_ut_max
            if float(np.linalg.norm(self.current_emi_ut_per_amp)) > 0.0:
                est_amps = (
                    frame.battery_current_a if frame.battery_current_a > 0.0 else (15.0 * vib_scale)
                )
                mag_b = mag_b + est_amps * self.current_emi_ut_per_amp
        mag_meas = mag_b + self._rng.normal(0.0, self.mag_noise_std, size=3)

        ahrs_euler = None
        if self.provide_ahrs:
            roll, pitch, yaw = ctx.state.euler_rad
            # Reflect magnetic heading disturbance into AHRS yaw if iron/EMI is active
            yaw_emi_err = 0.0
            if self.enable_iron or self.enable_emi:
                mag_clean_h = R_b_n @ (R_b_n.T @ EARTH_MAG_NED_UT)
                mag_dist_h = R_b_n @ mag_b
                yaw_emi_err = wrap_angle_rad(
                    math.atan2(float(mag_dist_h[1]), float(mag_dist_h[0]))
                    - math.atan2(float(mag_clean_h[1]), float(mag_clean_h[0]))
                )
            rp_std = math.hypot(
                self.ahrs_rp_noise_rad, 0.008 * vib_scale * (self.rpm_vib_accel_mps2 > 0.0)
            )
            ahrs_euler = np.array(
                [
                    wrap_angle_rad(roll + float(self._rng.normal(0.0, rp_std))),
                    float(
                        np.clip(
                            pitch + float(self._rng.normal(0.0, rp_std)),
                            -0.49 * math.pi,
                            0.49 * math.pi,
                        )
                    ),
                    wrap_angle_rad(
                        yaw + yaw_emi_err + float(self._rng.normal(0.0, self.ahrs_yaw_noise_rad))
                    ),
                ],
                dtype=np.float64,
            )

        delayed = self._delay.push_pop((accel_meas, gyro_meas, mag_meas, ahrs_euler))
        self._last_output = (
            delayed[0].copy(),
            delayed[1].copy(),
            delayed[2].copy(),
            delayed[3].copy() if delayed[3] is not None else None,
        )
        frame.accel_body_mps2 = delayed[0].copy()
        frame.gyro_body_rad_s = delayed[1].copy()
        frame.mag_body_ut = delayed[2].copy()
        frame.ahrs_euler_rad = delayed[3].copy() if delayed[3] is not None else None


registry.register("sensors", "imu_ahrs", ImuAhrsSensor)
