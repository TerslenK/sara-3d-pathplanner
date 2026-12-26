"""Hardware-agnostic NDJSON wire protocol for SARA Hardware-in-the-Loop (HIL).

All quantities use strict SI units (m, m/s, rad/s, uT, V, A, s) with explicit
``_deg`` / ``_rad`` suffixes so embedded C++/Python/MATLAB boards cannot mix units.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from sara_sim.core.types import ActuatorCmd, FSMState, SensorFrame


class SensorPacket(BaseModel):
    """Simulator -> External Board sensor frame packet (50 Hz default)."""

    type: Literal["sensor"] = "sensor"
    seq: int = Field(ge=0)
    time_s: float
    depth_m: float | None = None
    accel_body_mps2: tuple[float, float, float] | None = None
    gyro_body_rad_s: tuple[float, float, float] | None = None
    mag_body_ut: tuple[float, float, float] | None = None
    ahrs_euler_deg: tuple[float, float, float] | None = None
    prop_rpm_meas: float | None = None
    surge_speed_meas_mps: float | None = None
    dvl_vel_body_mps: tuple[float, float, float] | None = None
    gps_pos_ned_m: tuple[float, float, float] | None = None
    usbl_pos_ned_m: tuple[float, float, float] | None = None
    battery_voltage_v: float = 16.4
    battery_current_a: float = 0.0
    leak_detected: bool = False
    hatch_limit_switch_open: bool = False
    rocket_separated_switch: bool = False
    sensor_healthy: bool = True


class ActuatorPacket(BaseModel):
    """External Board -> Simulator actuator command packet."""

    type: Literal["actuator"] = "actuator"
    seq: int = Field(default=0, ge=0)
    prop_rpm_cmd: float = 0.0
    fin_deflections_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    hatch_open_cmd: bool = False
    rocket_release_cmd: bool = False
    emergency_cutoff: bool = False
    fsm_state: str = FSMState.PATH_FOLLOW.value
    est_pos_ned_m: tuple[float, float, float] | None = None
    est_vel_body_mps: tuple[float, float, float] | None = None
    est_euler_deg: tuple[float, float, float] | None = None
    mission_complete: bool = False


def _vec3_or_none(arr: np.ndarray | None) -> tuple[float, float, float] | None:
    if arr is None:
        return None
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def sensor_frame_to_packet(frame: SensorFrame, seq: int) -> SensorPacket:
    """Convert internal ``SensorFrame`` to a wire-ready ``SensorPacket``."""
    ahrs_deg = None
    if frame.ahrs_euler_rad is not None:
        ahrs_deg = (
            math.degrees(float(frame.ahrs_euler_rad[0])),
            math.degrees(float(frame.ahrs_euler_rad[1])),
            math.degrees(float(frame.ahrs_euler_rad[2])),
        )
    return SensorPacket(
        seq=seq,
        time_s=float(frame.time_s),
        depth_m=float(frame.depth_m) if frame.depth_m is not None else None,
        accel_body_mps2=_vec3_or_none(frame.accel_body_mps2),
        gyro_body_rad_s=_vec3_or_none(frame.gyro_body_rad_s),
        mag_body_ut=_vec3_or_none(frame.mag_body_ut),
        ahrs_euler_deg=ahrs_deg,
        prop_rpm_meas=float(frame.prop_rpm_meas) if frame.prop_rpm_meas is not None else None,
        surge_speed_meas_mps=(
            float(frame.surge_speed_meas_mps) if frame.surge_speed_meas_mps is not None else None
        ),
        dvl_vel_body_mps=_vec3_or_none(frame.dvl_vel_body_mps),
        gps_pos_ned_m=_vec3_or_none(frame.gps_pos_ned_m),
        usbl_pos_ned_m=_vec3_or_none(frame.usbl_pos_ned_m),
        battery_voltage_v=float(frame.battery_voltage_v),
        battery_current_a=float(frame.battery_current_a),
        leak_detected=bool(frame.leak_detected),
        hatch_limit_switch_open=bool(frame.hatch_limit_switch_open),
        rocket_separated_switch=bool(frame.rocket_separated_switch),
        sensor_healthy=bool(frame.sensor_healthy),
    )


def packet_to_sensor_frame(pkt: SensorPacket) -> SensorFrame:
    """Convert a received ``SensorPacket`` back into an internal ``SensorFrame``."""
    ahrs_rad = (
        np.radians(np.asarray(pkt.ahrs_euler_deg, dtype=np.float64))
        if pkt.ahrs_euler_deg is not None
        else None
    )
    return SensorFrame(
        time_s=pkt.time_s,
        accel_body_mps2=(
            np.asarray(pkt.accel_body_mps2, dtype=np.float64)
            if pkt.accel_body_mps2 is not None
            else None
        ),
        gyro_body_rad_s=(
            np.asarray(pkt.gyro_body_rad_s, dtype=np.float64)
            if pkt.gyro_body_rad_s is not None
            else None
        ),
        mag_body_ut=(
            np.asarray(pkt.mag_body_ut, dtype=np.float64) if pkt.mag_body_ut is not None else None
        ),
        ahrs_euler_rad=ahrs_rad,
        depth_m=pkt.depth_m,
        prop_rpm_meas=pkt.prop_rpm_meas,
        surge_speed_meas_mps=pkt.surge_speed_meas_mps,
        dvl_vel_body_mps=(
            np.asarray(pkt.dvl_vel_body_mps, dtype=np.float64)
            if pkt.dvl_vel_body_mps is not None
            else None
        ),
        gps_pos_ned_m=(
            np.asarray(pkt.gps_pos_ned_m, dtype=np.float64)
            if pkt.gps_pos_ned_m is not None
            else None
        ),
        usbl_pos_ned_m=(
            np.asarray(pkt.usbl_pos_ned_m, dtype=np.float64)
            if pkt.usbl_pos_ned_m is not None
            else None
        ),
        leak_detected=pkt.leak_detected,
        battery_voltage_v=pkt.battery_voltage_v,
        battery_current_a=pkt.battery_current_a,
        hatch_limit_switch_open=pkt.hatch_limit_switch_open,
        rocket_separated_switch=pkt.rocket_separated_switch,
        sensor_healthy=pkt.sensor_healthy,
    )


def actuator_cmd_to_packet(
    cmd: ActuatorCmd,
    seq: int = 0,
    fsm_state: FSMState = FSMState.PATH_FOLLOW,
    mission_complete: bool = False,
) -> ActuatorPacket:
    """Convert internal ``ActuatorCmd`` into an NDJSON ``ActuatorPacket``."""
    fins_deg = np.degrees(cmd.fin_deflections_cmd_rad)
    return ActuatorPacket(
        seq=seq,
        prop_rpm_cmd=float(cmd.prop_rpm_cmd),
        fin_deflections_deg=(
            float(fins_deg[0]),
            float(fins_deg[1]),
            float(fins_deg[2]),
            float(fins_deg[3]),
        ),
        hatch_open_cmd=bool(cmd.hatch_open_cmd),
        rocket_release_cmd=bool(cmd.rocket_release_cmd),
        emergency_cutoff=bool(cmd.emergency_cutoff),
        fsm_state=fsm_state.value,
        mission_complete=mission_complete,
    )


def packet_to_actuator_cmd(pkt: ActuatorPacket) -> ActuatorCmd:
    """Convert wire ``ActuatorPacket`` into internal ``ActuatorCmd`` (deg -> rad)."""
    return ActuatorCmd(
        prop_rpm_cmd=float(pkt.prop_rpm_cmd),
        fin_deflections_cmd_rad=np.radians(np.asarray(pkt.fin_deflections_deg, dtype=np.float64)),
        hatch_open_cmd=bool(pkt.hatch_open_cmd),
        rocket_release_cmd=bool(pkt.rocket_release_cmd),
        emergency_cutoff=bool(pkt.emergency_cutoff),
    )


def serialize_hil_packet(pkt: SensorPacket | ActuatorPacket) -> str:
    """Serialize a HIL packet as a compact single-line JSON string."""
    return pkt.model_dump_json()


def parse_hil_line(line: str) -> SensorPacket | ActuatorPacket:
    """Parse a single NDJSON line into either ``SensorPacket`` or ``ActuatorPacket``."""
    raw: dict[str, Any] = json.loads(line)
    pkt_type = raw.get("type")
    if pkt_type == "sensor":
        return SensorPacket.model_validate(raw)
    if pkt_type == "actuator":
        return ActuatorPacket.model_validate(raw)
    raise ValueError(f"Unknown HIL packet type: {pkt_type!r}")
