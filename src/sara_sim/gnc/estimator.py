"""Pre-filter sensor sanity gating & 12-state Error-State EKF (TEKNOFEST Rules 3.6.29-3.6.30)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sara_sim.core.frames import (
    euler_rad_to_quat,
    euler_rad_to_rotation_matrix,
    quat_multiply,
    quat_normalize,
    quat_to_euler_rad,
    quat_to_rotation_matrix,
    skew,
)
from sara_sim.core.registry import registry
from sara_sim.core.types import EstimatedState, SensorFrame


def _so3_exp(rotvec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map 3D rotation vector [rad] to scalar-first unit quaternion [w, x, y, z]."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-10:
        return quat_normalize(np.array([1.0, 0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2]]))
    half = 0.5 * angle
    axis = rotvec / angle
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _so3_log(R_err: NDArray[np.float64]) -> NDArray[np.float64]:
    """Extract 3D rotation vector [rad] from 3x3 rotation matrix R_err = R_hat^T @ R_meas."""
    tr = float(np.trace(R_err))
    cos_theta = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    theta = math.acos(cos_theta)
    vee = 0.5 * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )
    if theta < 1e-6:
        return vee
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-6:
        return vee
    return (theta / sin_theta) * vee


@dataclass(slots=True)
class SanityGateConfig:
    """Hard physical range bounds and Mahalanobis chi-squared innovation gates."""

    min_depth_m: float = -0.5
    max_depth_m: float = 20.0
    max_gyro_norm_rad_s: float = 12.0
    max_accel_norm_mps2: float = 80.0
    min_surge_mps: float = -4.0
    max_surge_mps: float = 5.5
    max_depth_jump_m: float = 1.2
    nis_gate_1d: float = 16.0  # ~4 sigma
    nis_gate_3d: float = 25.0
    max_consecutive_rejects: int = 30
    max_covariance_trace: float = 500.0


class SensorSanityGate:
    """Validates raw SensorFrame signals prior to EKF fusion (Rules 3.6.29-3.6.30)."""

    def __init__(self, config: SanityGateConfig | None = None) -> None:
        self.cfg = config if config is not None else SanityGateConfig()
        self.rejected_count = 0
        self._consec_critical_rejects = 0
        self._last_valid_depth_m: float | None = None

    def reset(self) -> None:
        self.rejected_count = 0
        self._consec_critical_rejects = 0
        self._last_valid_depth_m = None

    def check_gyro(self, gyro: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
        if gyro is None:
            return None
        arr = np.asarray(gyro, dtype=np.float64)
        if (
            not np.all(np.isfinite(arr))
            or float(np.linalg.norm(arr)) > self.cfg.max_gyro_norm_rad_s
        ):
            self.rejected_count += 1
            self._consec_critical_rejects += 1
            return None
        return arr

    def check_depth(self, depth_m: float | None) -> float | None:
        if depth_m is None:
            return None
        if not math.isfinite(depth_m) or not (
            self.cfg.min_depth_m <= depth_m <= self.cfg.max_depth_m
        ):
            self.rejected_count += 1
            self._consec_critical_rejects += 1
            return None
        if (
            self._last_valid_depth_m is not None
            and abs(depth_m - self._last_valid_depth_m) > self.cfg.max_depth_jump_m
        ):
            self.rejected_count += 1
            self._consec_critical_rejects += 1
            return None
        self._last_valid_depth_m = depth_m
        self._consec_critical_rejects = 0
        return float(depth_m)

    def check_euler(self, euler_rad: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
        if euler_rad is None:
            return None
        arr = np.asarray(euler_rad, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            self.rejected_count += 1
            return None
        return arr

    def check_surge(self, u_mps: float | None) -> float | None:
        if u_mps is None:
            return None
        if not math.isfinite(u_mps) or not (
            self.cfg.min_surge_mps <= u_mps <= self.cfg.max_surge_mps
        ):
            self.rejected_count += 1
            return None
        return float(u_mps)

    def check_vec3(
        self, vec: NDArray[np.float64] | None, max_norm: float = 200.0
    ) -> NDArray[np.float64] | None:
        if vec is None:
            return None
        arr = np.asarray(vec, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or float(np.linalg.norm(arr)) > max_norm:
            self.rejected_count += 1
            return None
        return arr

    @property
    def critically_degraded(self) -> bool:
        return self._consec_critical_rejects >= self.cfg.max_consecutive_rejects


@dataclass(slots=True)
class EKFConfig:
    """Process and measurement noise tuning for the 12-state Error-State EKF."""

    sigma_pos_proc_m: float = 0.02
    sigma_vel_u_proc_mps: float = 0.25
    sigma_vel_vw_proc_mps: float = 0.12
    sigma_gyro_noise_rad_s: float = 0.008
    sigma_gyro_bias_rw: float = 0.0005
    transverse_vel_decay_1_s: float = 2.0

    r_depth_std_m: float = 0.025
    r_ahrs_rp_std_rad: float = math.radians(0.8)
    r_ahrs_yaw_std_rad: float = math.radians(1.5)
    r_surge_std_mps: float = 0.08
    r_zero_sideslip_v_std_mps: float = 0.15
    r_zero_sideslip_w_std_mps: float = 0.20
    r_dvl_std_mps: float = 0.025
    r_gps_std_m: float = 0.90
    r_usbl_std_m: float = 0.50


class ErrorStateEKF:
    """12-state Error-State EKF fusing IMU/AHRS, lever-arm pressure, surge model, and optional aids.

    Error state: dx = [dp_ned(3), dv_body(3), dtheta(3), db_gyro(3)]^T.
    """

    def __init__(
        self,
        pressure_lever_arm_b_m: NDArray[np.float64] | None = None,
        config: EKFConfig | None = None,
        sanity_config: SanityGateConfig | None = None,
    ) -> None:
        self.cfg = config if config is not None else EKFConfig()
        self.gate = SensorSanityGate(sanity_config)
        self.lever_arm_b = (
            np.asarray(pressure_lever_arm_b_m, dtype=np.float64).copy()
            if pressure_lever_arm_b_m is not None
            else np.zeros(3, dtype=np.float64)
        )

        self.pos_ned = np.zeros(3, dtype=np.float64)
        self.vel_body = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.omega_est = np.zeros(3, dtype=np.float64)
        self.P = np.eye(12, dtype=np.float64) * 0.05
        self._last_innov_norm = 0.0

    def reset(
        self,
        initial_pos_ned_m: NDArray[np.float64] | None = None,
        initial_euler_rad: NDArray[np.float64] | None = None,
        initial_vel_body_mps: NDArray[np.float64] | None = None,
    ) -> None:
        """Initialize nominal state, covariance matrix P, and sensor sanity gate."""
        self.pos_ned = (
            np.asarray(initial_pos_ned_m, dtype=np.float64).copy()
            if initial_pos_ned_m is not None
            else np.zeros(3, dtype=np.float64)
        )
        self.vel_body = (
            np.asarray(initial_vel_body_mps, dtype=np.float64).copy()
            if initial_vel_body_mps is not None
            else np.zeros(3, dtype=np.float64)
        )
        if initial_euler_rad is not None:
            self.quat = euler_rad_to_quat(
                float(initial_euler_rad[0]),
                float(initial_euler_rad[1]),
                float(initial_euler_rad[2]),
            )
        else:
            self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.omega_est = np.zeros(3, dtype=np.float64)
        self.P = np.diag(
            [
                0.05,
                0.05,
                0.02,
                0.05,
                0.02,
                0.02,
                0.01,
                0.01,
                0.02,
                1e-4,
                1e-4,
                1e-4,
            ]
        )
        self._last_innov_norm = 0.0
        self.gate.reset()

    def _predict(self, gyro_meas: NDArray[np.float64] | None, dt_s: float) -> None:
        if dt_s <= 0.0:
            return
        omega = (gyro_meas - self.gyro_bias) if gyro_meas is not None else self.omega_est
        self.omega_est = omega.copy()

        R = quat_to_rotation_matrix(self.quat)

        # Nominal kinematics propagation
        self.pos_ned = self.pos_ned + (R @ self.vel_body) * dt_s
        decay = math.exp(-self.cfg.transverse_vel_decay_1_s * dt_s)
        self.vel_body[1] *= decay
        self.vel_body[2] *= decay
        self.quat = quat_normalize(quat_multiply(self.quat, _so3_exp(omega * dt_s)))

        # Error-state transition Jacobian F = I + A * dt
        F = np.eye(12, dtype=np.float64)
        F[0:3, 3:6] = R * dt_s
        F[0:3, 6:9] = -(R @ skew(self.vel_body)) * dt_s
        F[4, 4] = decay
        F[5, 5] = decay
        F[6:9, 6:9] = np.eye(3) - skew(omega) * dt_s
        F[6:9, 9:12] = -np.eye(3) * dt_s

        q_diag = np.array(
            [
                (self.cfg.sigma_pos_proc_m**2) * dt_s,
                (self.cfg.sigma_pos_proc_m**2) * dt_s,
                (self.cfg.sigma_pos_proc_m**2) * dt_s,
                (self.cfg.sigma_vel_u_proc_mps**2) * dt_s,
                (self.cfg.sigma_vel_vw_proc_mps**2) * dt_s,
                (self.cfg.sigma_vel_vw_proc_mps**2) * dt_s,
                (self.cfg.sigma_gyro_noise_rad_s**2) * dt_s,
                (self.cfg.sigma_gyro_noise_rad_s**2) * dt_s,
                (self.cfg.sigma_gyro_noise_rad_s**2) * dt_s,
                (self.cfg.sigma_gyro_bias_rw**2) * dt_s,
                (self.cfg.sigma_gyro_bias_rw**2) * dt_s,
                (self.cfg.sigma_gyro_bias_rw**2) * dt_s,
            ],
            dtype=np.float64,
        )
        self.P = F @ self.P @ F.T + np.diag(q_diag)
        # Keep symmetric numerically
        self.P = 0.5 * (self.P + self.P.T)

    def _apply_update(
        self,
        residual: NDArray[np.float64],
        H: NDArray[np.float64],
        R_meas: NDArray[np.float64],
        nis_gate: float,
    ) -> float | None:
        """Joseph-form EKF measurement update with Mahalanobis NIS gating and error injection."""
        S = H @ self.P @ H.T + R_meas
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return None

        nis = float(residual.T @ S_inv @ residual)
        if nis > nis_gate:
            self.gate.rejected_count += 1
            return None

        K = self.P @ H.T @ S_inv
        dx = K @ residual

        # Joseph stabilized covariance update preserves symmetry and positive-definiteness
        I_KH = np.eye(12, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        # Inject error state into nominal state & reset error to zero
        self.pos_ned += dx[0:3]
        self.vel_body += dx[3:6]
        self.quat = quat_normalize(quat_multiply(self.quat, _so3_exp(dx[6:9])))
        self.gyro_bias += dx[9:12]
        return math.sqrt(max(0.0, nis))

    def step(self, sensor: SensorFrame, dt_s: float) -> EstimatedState:
        """Run sanity gate, EKF prediction, and gated measurement updates for one SensorFrame."""
        gyro = self.gate.check_gyro(sensor.gyro_body_rad_s)
        self._predict(gyro, dt_s)

        innov_sq_sum = 0.0
        n_updates = 0

        # 1. Attitude update (AHRS Euler measurement)
        ahrs = self.gate.check_euler(sensor.ahrs_euler_rad)
        if ahrs is not None:
            R_hat = quat_to_rotation_matrix(self.quat)
            R_meas = euler_rad_to_rotation_matrix(float(ahrs[0]), float(ahrs[1]), float(ahrs[2]))
            y_theta = _so3_log(R_hat.T @ R_meas)
            H_th = np.zeros((3, 12), dtype=np.float64)
            H_th[0:3, 6:9] = np.eye(3)
            R_th = np.diag(
                [
                    self.cfg.r_ahrs_rp_std_rad**2,
                    self.cfg.r_ahrs_rp_std_rad**2,
                    self.cfg.r_ahrs_yaw_std_rad**2,
                ]
            )
            inn = self._apply_update(y_theta, H_th, R_th, self.gate.cfg.nis_gate_3d)
            if inn is not None:
                innov_sq_sum += inn * inn
                n_updates += 1

        # 2. Lever-arm compensated pressure depth update (Spec p. 5)
        depth_meas = self.gate.check_depth(sensor.depth_m)
        if depth_meas is not None:
            R_hat = quat_to_rotation_matrix(self.quat)
            z_pred = float(self.pos_ned[2] + (R_hat @ self.lever_arm_b)[2])
            # Apply full lever-arm pressure update when submerged, plus physical free-surface
            # ceiling clamp if atmospheric reading occurs while dead-reckoning drifts into air
            if depth_meas > 0.01 or z_pred > 0.01 or z_pred < -0.15:
                submerged_update = depth_meas > 0.01 or z_pred > 0.01
                r_std = self.cfg.r_depth_std_m if submerged_update else 0.08
                gate_limit = self.gate.cfg.nis_gate_1d if submerged_update else 1e6
                y_z = np.array([depth_meas - z_pred], dtype=np.float64)
                H_z = np.zeros((1, 12), dtype=np.float64)
                H_z[0, 2] = 1.0
                H_z[0, 6:9] = -(R_hat @ skew(self.lever_arm_b))[2, :]
                R_z = np.array([[r_std**2]], dtype=np.float64)
                inn = self._apply_update(y_z, H_z, R_z, gate_limit)
                if inn is not None:
                    innov_sq_sum += inn * inn
                    n_updates += 1

        # 3. Velocity update: DVL (3-axis) if available, else RPM surge + zero-sideslip prior
        dvl = self.gate.check_vec3(sensor.dvl_vel_body_mps, max_norm=8.0)
        if dvl is not None:
            y_v = dvl - self.vel_body
            H_v = np.zeros((3, 12), dtype=np.float64)
            H_v[0:3, 3:6] = np.eye(3)
            R_v = np.eye(3) * (self.cfg.r_dvl_std_mps**2)
            inn = self._apply_update(y_v, H_v, R_v, self.gate.cfg.nis_gate_3d)
            if inn is not None:
                innov_sq_sum += inn * inn
                n_updates += 1
        else:
            u_meas = self.gate.check_surge(sensor.surge_speed_meas_mps)
            if u_meas is not None:
                y_v = np.array([u_meas - self.vel_body[0], -self.vel_body[1], -self.vel_body[2]])
                H_v = np.zeros((3, 12), dtype=np.float64)
                H_v[0:3, 3:6] = np.eye(3)
                R_v = np.diag(
                    [
                        self.cfg.r_surge_std_mps**2,
                        self.cfg.r_zero_sideslip_v_std_mps**2,
                        self.cfg.r_zero_sideslip_w_std_mps**2,
                    ]
                )
                inn = self._apply_update(y_v, H_v, R_v, self.gate.cfg.nis_gate_3d)
                if inn is not None:
                    innov_sq_sum += inn * inn
                    n_updates += 1

        # 4. Optional Surface GPS horizontal position aiding
        gps = self.gate.check_vec3(sensor.gps_pos_ned_m, max_norm=500.0)
        if gps is not None:
            y_g = gps[0:2] - self.pos_ned[0:2]
            H_g = np.zeros((2, 12), dtype=np.float64)
            H_g[0:2, 0:2] = np.eye(2)
            R_g = np.eye(2) * (self.cfg.r_gps_std_m**2)
            inn = self._apply_update(y_g, H_g, R_g, self.gate.cfg.nis_gate_3d)
            if inn is not None:
                innov_sq_sum += inn * inn
                n_updates += 1

        # 5. Optional Acoustic USBL 3D position aiding
        usbl = self.gate.check_vec3(sensor.usbl_pos_ned_m, max_norm=500.0)
        if usbl is not None:
            y_u = usbl - self.pos_ned
            H_u = np.zeros((3, 12), dtype=np.float64)
            H_u[0:3, 0:3] = np.eye(3)
            R_u = np.eye(3) * (self.cfg.r_usbl_std_m**2)
            inn = self._apply_update(y_u, H_u, R_u, self.gate.cfg.nis_gate_3d)
            if inn is not None:
                innov_sq_sum += inn * inn
                n_updates += 1

        cov_trace = float(np.trace(self.P))
        self._last_innov_norm = (
            math.sqrt(innov_sq_sum / max(1, n_updates)) if n_updates > 0 else 0.0
        )
        healthy = (
            bool(sensor.sensor_healthy)
            and (not self.gate.critically_degraded)
            and math.isfinite(cov_trace)
            and (cov_trace <= self.gate.cfg.max_covariance_trace)
        )

        roll, pitch, yaw = quat_to_euler_rad(self.quat)
        return EstimatedState(
            time_s=sensor.time_s,
            pos_ned_m=self.pos_ned.copy(),
            vel_body_mps=self.vel_body.copy(),
            euler_rad=np.array([roll, pitch, yaw], dtype=np.float64),
            omega_body_rad_s=self.omega_est.copy(),
            covariance_trace=cov_trace,
            innovation_norm=self._last_innov_norm,
            healthy=healthy,
        )


registry.register("estimators", "error_state_ekf", ErrorStateEKF)
