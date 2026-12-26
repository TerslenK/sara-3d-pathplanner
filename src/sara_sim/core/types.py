"""Strict SI data contracts shared across physics, sensors, GNC, and telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from sara_sim.core.frames import euler_rad_to_quat, quat_normalize, quat_to_euler_rad


class FSMState(StrEnum):
    """Autonomous safety and mission execution states."""

    IDLE = "IDLE"
    ARMED = "ARMED"
    SURFACE_START = "SURFACE_START"
    DIVE_CORRIDOR = "DIVE_CORRIDOR"
    PATH_FOLLOW = "PATH_FOLLOW"
    LAUNCH_ASCENT = "LAUNCH_ASCENT"
    SURFACE_DWELL = "SURFACE_DWELL"
    HATCH_OPEN = "HATCH_OPEN"
    ROCKET_RELEASE = "ROCKET_RELEASE"
    COMPLETE = "COMPLETE"
    ABORT_FAILSAFE = "ABORT_FAILSAFE"


class FaultCode(StrEnum):
    """Standardized fault codes logged with event timestamps (Spec Rule 3.5.37 / 3.6.14)."""

    NONE = "NONE"
    LEAK_DETECTED = "LEAK_DETECTED"
    GEOFENCE_BREACH = "GEOFENCE_BREACH"
    MAX_DEPTH_EXCEEDED = "MAX_DEPTH_EXCEEDED"
    MISSION_TIMEOUT = "MISSION_TIMEOUT"
    LOW_BATTERY = "LOW_BATTERY"
    EXCESSIVE_ATTITUDE = "EXCESSIVE_ATTITUDE"
    ESTIMATOR_DIVERGENCE = "ESTIMATOR_DIVERGENCE"
    SENSOR_FAULT = "SENSOR_FAULT"
    HATCH_INTERLOCK_VIOLATION = "HATCH_INTERLOCK_VIOLATION"


@dataclass(slots=True)
class VehicleState:
    """Full 6-DOF vehicle truth state with internal unit-quaternion attitude."""

    time_s: float = 0.0
    pos_ned_m: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    quat_b_to_n: NDArray[np.float64] = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    vel_body_mps: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    omega_body_rad_s: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )

    @property
    def depth_m(self) -> float:
        """Depth of C_G reference mark below local mean surface (+z_s down) [m]."""
        return float(self.pos_ned_m[2])

    @property
    def euler_rad(self) -> tuple[float, float, float]:
        """3-2-1 Euler angles (roll_rad, pitch_rad, yaw_rad)."""
        return quat_to_euler_rad(self.quat_b_to_n)

    @property
    def roll_rad(self) -> float:
        return self.euler_rad[0]

    @property
    def pitch_rad(self) -> float:
        return self.euler_rad[1]

    @property
    def yaw_rad(self) -> float:
        return self.euler_rad[2]

    @property
    def roll_deg(self) -> float:
        return math.degrees(self.roll_rad)

    @property
    def pitch_deg(self) -> float:
        return math.degrees(self.pitch_rad)

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw_rad)

    @property
    def nu(self) -> NDArray[np.float64]:
        """6x1 generalized body-frame velocity vector [u, v, w, p, q, r]."""
        return np.concatenate((self.vel_body_mps, self.omega_body_rad_s))

    def to_vector(self) -> NDArray[np.float64]:
        """Pack into 13-element ODE state vector [pos(3), quat(4), vel(3), omega(3)]."""
        return np.concatenate(
            (self.pos_ned_m, self.quat_b_to_n, self.vel_body_mps, self.omega_body_rad_s)
        )

    @classmethod
    def from_vector(cls, time_s: float, y: NDArray[np.float64]) -> VehicleState:
        """Unpack 13-element ODE vector with quaternion normalization."""
        return cls(
            time_s=time_s,
            pos_ned_m=np.array(y[0:3], dtype=np.float64),
            quat_b_to_n=quat_normalize(y[3:7]),
            vel_body_mps=np.array(y[7:10], dtype=np.float64),
            omega_body_rad_s=np.array(y[10:13], dtype=np.float64),
        )

    def copy(self) -> VehicleState:
        return VehicleState(
            time_s=self.time_s,
            pos_ned_m=self.pos_ned_m.copy(),
            quat_b_to_n=self.quat_b_to_n.copy(),
            vel_body_mps=self.vel_body_mps.copy(),
            omega_body_rad_s=self.omega_body_rad_s.copy(),
        )


@dataclass(slots=True)
class VehicleState3DOF:
    """Strict 3-DOF longitudinal vertical-plane state (u, w, q; x, z, theta)."""

    time_s: float = 0.0
    x_m: float = 0.0
    z_m: float = 0.0
    theta_rad: float = 0.0
    u_mps: float = 0.0
    w_mps: float = 0.0
    q_rad_s: float = 0.0

    @property
    def theta_deg(self) -> float:
        return math.degrees(self.theta_rad)

    def to_vector(self) -> NDArray[np.float64]:
        return np.array(
            [self.x_m, self.z_m, self.theta_rad, self.u_mps, self.w_mps, self.q_rad_s],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, time_s: float, y: NDArray[np.float64]) -> VehicleState3DOF:
        return cls(
            time_s=time_s,
            x_m=float(y[0]),
            z_m=float(y[1]),
            theta_rad=float(y[2]),
            u_mps=float(y[3]),
            w_mps=float(y[4]),
            q_rad_s=float(y[5]),
        )

    def to_6dof(self) -> VehicleState:
        """Embed vertical-plane 3-DOF state into full 6-DOF state (v=p=r=y=phi=psi=0)."""
        return VehicleState(
            time_s=self.time_s,
            pos_ned_m=np.array([self.x_m, 0.0, self.z_m], dtype=np.float64),
            quat_b_to_n=euler_rad_to_quat(0.0, self.theta_rad, 0.0),
            vel_body_mps=np.array([self.u_mps, 0.0, self.w_mps], dtype=np.float64),
            omega_body_rad_s=np.array([0.0, self.q_rad_s, 0.0], dtype=np.float64),
        )

    @classmethod
    def from_6dof(cls, state: VehicleState) -> VehicleState3DOF:
        """Project 6-DOF state onto vertical-plane 3-DOF state."""
        return cls(
            time_s=state.time_s,
            x_m=float(state.pos_ned_m[0]),
            z_m=float(state.pos_ned_m[2]),
            theta_rad=state.pitch_rad,
            u_mps=float(state.vel_body_mps[0]),
            w_mps=float(state.vel_body_mps[2]),
            q_rad_s=float(state.omega_body_rad_s[1]),
        )


@dataclass(slots=True)
class ActuatorCmd:
    """Command contract from GNC stack to physical actuators."""

    prop_rpm_cmd: float = 0.0
    fin_deflections_cmd_rad: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(4, dtype=np.float64)
    )
    hatch_open_cmd: bool = False
    rocket_release_cmd: bool = False
    emergency_cutoff: bool = False


@dataclass(slots=True)
class ActuatorState:
    """Instantaneous physical actuator state and resulting body-frame wrench."""

    prop_rpm: float = 0.0
    fin_deflections_rad: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(4, dtype=np.float64)
    )
    prop_thrust_n: float = 0.0
    prop_roll_torque_nm: float = 0.0
    fin_forces_body_n: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fin_moments_body_nm: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fin_hinge_moments_nm: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(4, dtype=np.float64)
    )


@dataclass(slots=True)
class EnvironmentState:
    """Local fluid environment state evaluated at vehicle position and time."""

    water_density_kg_m3: float = 1025.0
    current_ned_mps: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    wave_elevation_m: float = 0.0
    wave_vel_ned_mps: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    wave_accel_ned_mps2: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    wind_ned_mps: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    air_density_kg_m3: float = 1.225
    water_depth_m: float = 8.0

    @property
    def total_fluid_vel_ned_mps(self) -> NDArray[np.float64]:
        """Combined current + wave orbital velocity in NED [m/s]."""
        return self.current_ned_mps + self.wave_vel_ned_mps


@dataclass(slots=True)
class RocketFlightState:
    """6-DOF aerodynamic flight state of the separated non-energetic model rocket."""

    pos_ned_m: NDArray[np.float64]
    vel_ned_mps: NDArray[np.float64]
    release_pos_ned_m: NDArray[np.float64]
    quat_b_to_n: NDArray[np.float64] = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    omega_body_rad_s: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    time_since_release_s: float = 0.0
    impacted: bool = False
    impact_pos_ned_m: NDArray[np.float64] | None = None
    horizontal_distance_m: float = 0.0


@dataclass(slots=True)
class PayloadState:
    """State of nose hatch mechanism and non-energetic model rocket payload."""

    hatch_open_fraction: float = 0.0
    hatch_fully_open: bool = False
    rocket_attached: bool = True
    rocket_release_time_s: float | None = None
    hatch_collision: bool = False
    recoil_active: bool = False
    tube_flood_fraction: float = 0.0
    rocket_flight: RocketFlightState | None = None


@dataclass(slots=True)
class SensorFrame:
    """Decoupled sensor measurement packet consumed by the GNC stack."""

    time_s: float
    accel_body_mps2: NDArray[np.float64] | None = None
    gyro_body_rad_s: NDArray[np.float64] | None = None
    mag_body_ut: NDArray[np.float64] | None = None
    ahrs_euler_rad: NDArray[np.float64] | None = None
    depth_m: float | None = None
    prop_rpm_meas: float | None = None
    surge_speed_meas_mps: float | None = None
    dvl_vel_body_mps: NDArray[np.float64] | None = None
    gps_pos_ned_m: NDArray[np.float64] | None = None
    usbl_pos_ned_m: NDArray[np.float64] | None = None
    leak_detected: bool = False
    battery_voltage_v: float = 16.4
    battery_current_a: float = 0.0
    hatch_limit_switch_open: bool = False
    rocket_separated_switch: bool = False
    sensor_healthy: bool = True


@dataclass(slots=True)
class EstimatedState:
    """State estimate produced by the onboard estimator (or ground-truth bypass)."""

    time_s: float = 0.0
    pos_ned_m: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel_body_mps: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    euler_rad: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    omega_body_rad_s: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    covariance_trace: float = 0.0
    innovation_norm: float = 0.0
    healthy: bool = True


@dataclass(slots=True)
class EventRecord:
    """Timestamped mission event, state transition, or fault/action record."""

    time_s: float
    code: str
    detail: str = ""
    fault: FaultCode = FaultCode.NONE
    action_taken: str = ""
