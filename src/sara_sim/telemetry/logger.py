"""Canonical telemetry CSV writer separating true_*, meas_*, est_*, ref_*, and cmd_* signals."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sara_sim.core.types import (
    ActuatorState,
    EstimatedState,
    EventRecord,
    PayloadState,
    SensorFrame,
    VehicleState,
)
from sara_sim.gnc.stack import GNCOutput


@dataclass(slots=True)
class TelemetryRow:
    """Single canonical telemetry record with explicit SI and deg/rad unit suffixes."""

    time_s: float
    fsm_state: str
    active_fault: str

    # Plant ground truth
    true_x_m: float
    true_y_m: float
    true_z_m: float
    true_roll_deg: float
    true_pitch_deg: float
    true_yaw_deg: float
    true_u_mps: float
    true_v_mps: float
    true_w_mps: float
    true_p_rad_s: float
    true_q_rad_s: float
    true_r_rad_s: float

    # Sensor measurements (NaN when sensor sample absent)
    meas_depth_m: float
    meas_roll_deg: float
    meas_pitch_deg: float
    meas_yaw_deg: float
    meas_u_mps: float
    meas_prop_rpm: float
    meas_leak: int
    meas_battery_v: float
    meas_hatch_open_sw: int
    meas_rocket_sep_sw: int

    # Onboard estimator outputs
    est_x_m: float
    est_y_m: float
    est_z_m: float
    est_roll_deg: float
    est_pitch_deg: float
    est_yaw_deg: float
    est_u_mps: float
    est_cov_trace: float
    est_innov_norm: float

    # Guidance reference & tracking errors
    ref_x_m: float
    ref_y_m: float
    ref_z_m: float
    ref_u_mps: float
    ref_pitch_deg: float
    ref_yaw_deg: float
    ref_cross_track_err_m: float
    ref_depth_err_m: float
    ref_path_s_m: float

    # Commanded actuator values
    cmd_prop_rpm: float
    cmd_fin1_deg: float
    cmd_fin2_deg: float
    cmd_fin3_deg: float
    cmd_fin4_deg: float
    cmd_hatch_open: int
    cmd_rocket_release: int
    cmd_emergency_cutoff: int

    # Physical actuator states & payload status
    act_prop_rpm: float
    act_thrust_n: float
    act_roll_torque_nm: float
    act_fin1_deg: float
    act_fin2_deg: float
    act_fin3_deg: float
    act_fin4_deg: float
    fin_saturated: int
    fin_sat_ratio: float
    submergence_frac: float
    hatch_open_frac: float
    rocket_attached: int
    hatch_collision: int
    rocket_impacted: int
    rocket_mr_x_m: float
    rocket_pos_x_m: float
    rocket_pos_y_m: float
    rocket_pos_z_m: float
    rocket_roll_deg: float = float("nan")
    rocket_pitch_deg: float = float("nan")
    rocket_yaw_deg: float = float("nan")

    @classmethod
    def from_step(
        cls,
        state: VehicleState,
        sensor: SensorFrame,
        est: EstimatedState,
        gnc_out: GNCOutput,
        act: ActuatorState,
        payload: PayloadState,
        submergence_frac: float,
    ) -> TelemetryRow:
        """Assemble one canonical telemetry row from decoupled truth/meas/est/ref/cmd objects."""
        nan = float("nan")
        ahrs = sensor.ahrs_euler_rad
        rf = payload.rocket_flight

        return cls(
            time_s=state.time_s,
            fsm_state=gnc_out.fsm_state.value,
            active_fault=gnc_out.active_fault.value,
            true_x_m=float(state.pos_ned_m[0]),
            true_y_m=float(state.pos_ned_m[1]),
            true_z_m=float(state.pos_ned_m[2]),
            true_roll_deg=state.roll_deg,
            true_pitch_deg=state.pitch_deg,
            true_yaw_deg=state.yaw_deg,
            true_u_mps=float(state.vel_body_mps[0]),
            true_v_mps=float(state.vel_body_mps[1]),
            true_w_mps=float(state.vel_body_mps[2]),
            true_p_rad_s=float(state.omega_body_rad_s[0]),
            true_q_rad_s=float(state.omega_body_rad_s[1]),
            true_r_rad_s=float(state.omega_body_rad_s[2]),
            meas_depth_m=sensor.depth_m if sensor.depth_m is not None else nan,
            meas_roll_deg=math.degrees(float(ahrs[0])) if ahrs is not None else nan,
            meas_pitch_deg=math.degrees(float(ahrs[1])) if ahrs is not None else nan,
            meas_yaw_deg=math.degrees(float(ahrs[2])) if ahrs is not None else nan,
            meas_u_mps=(
                sensor.surge_speed_meas_mps if sensor.surge_speed_meas_mps is not None else nan
            ),
            meas_prop_rpm=sensor.prop_rpm_meas if sensor.prop_rpm_meas is not None else nan,
            meas_leak=int(sensor.leak_detected),
            meas_battery_v=sensor.battery_voltage_v,
            meas_hatch_open_sw=int(sensor.hatch_limit_switch_open),
            meas_rocket_sep_sw=int(sensor.rocket_separated_switch),
            est_x_m=float(est.pos_ned_m[0]),
            est_y_m=float(est.pos_ned_m[1]),
            est_z_m=float(est.pos_ned_m[2]),
            est_roll_deg=math.degrees(float(est.euler_rad[0])),
            est_pitch_deg=math.degrees(float(est.euler_rad[1])),
            est_yaw_deg=math.degrees(float(est.euler_rad[2])),
            est_u_mps=float(est.vel_body_mps[0]),
            est_cov_trace=est.covariance_trace,
            est_innov_norm=est.innovation_norm,
            ref_x_m=float(gnc_out.guidance_ref.path_pos_ned_m[0]),
            ref_y_m=float(gnc_out.guidance_ref.path_pos_ned_m[1]),
            ref_z_m=gnc_out.guidance_ref.z_ref_m,
            ref_u_mps=gnc_out.guidance_ref.u_ref_mps,
            ref_pitch_deg=math.degrees(gnc_out.guidance_ref.theta_d_rad),
            ref_yaw_deg=math.degrees(gnc_out.guidance_ref.psi_d_rad),
            ref_cross_track_err_m=gnc_out.guidance_ref.cross_track_err_m,
            ref_depth_err_m=gnc_out.guidance_ref.depth_err_m,
            ref_path_s_m=gnc_out.guidance_ref.path_progress_s_m,
            cmd_prop_rpm=gnc_out.cmd.prop_rpm_cmd,
            cmd_fin1_deg=math.degrees(float(gnc_out.cmd.fin_deflections_cmd_rad[0])),
            cmd_fin2_deg=math.degrees(float(gnc_out.cmd.fin_deflections_cmd_rad[1])),
            cmd_fin3_deg=math.degrees(float(gnc_out.cmd.fin_deflections_cmd_rad[2])),
            cmd_fin4_deg=math.degrees(float(gnc_out.cmd.fin_deflections_cmd_rad[3])),
            cmd_hatch_open=int(gnc_out.cmd.hatch_open_cmd),
            cmd_rocket_release=int(gnc_out.cmd.rocket_release_cmd),
            cmd_emergency_cutoff=int(gnc_out.cmd.emergency_cutoff),
            act_prop_rpm=act.prop_rpm,
            act_thrust_n=act.prop_thrust_n,
            act_roll_torque_nm=act.prop_roll_torque_nm,
            act_fin1_deg=math.degrees(float(act.fin_deflections_rad[0])),
            act_fin2_deg=math.degrees(float(act.fin_deflections_rad[1])),
            act_fin3_deg=math.degrees(float(act.fin_deflections_rad[2])),
            act_fin4_deg=math.degrees(float(act.fin_deflections_rad[3])),
            fin_saturated=int(gnc_out.control_output.allocation.saturated),
            fin_sat_ratio=gnc_out.control_output.allocation.saturation_ratio,
            submergence_frac=submergence_frac,
            hatch_open_frac=payload.hatch_open_fraction,
            rocket_attached=int(payload.rocket_attached),
            hatch_collision=int(payload.hatch_collision),
            rocket_impacted=int(rf.impacted) if rf is not None else 0,
            rocket_mr_x_m=rf.horizontal_distance_m if rf is not None else 0.0,
            rocket_pos_x_m=float(rf.pos_ned_m[0]) if rf is not None else nan,
            rocket_pos_y_m=float(rf.pos_ned_m[1]) if rf is not None else nan,
            rocket_pos_z_m=float(rf.pos_ned_m[2]) if rf is not None else nan,
            rocket_roll_deg=rf.roll_deg if rf is not None else nan,
            rocket_pitch_deg=rf.pitch_deg if rf is not None else nan,
            rocket_yaw_deg=rf.yaw_deg if rf is not None else nan,
        )


CANONICAL_COLUMNS: tuple[str, ...] = tuple(TelemetryRow.__dataclass_fields__.keys())


def write_telemetry_csv(
    csv_path: str | Path,
    rows: list[TelemetryRow],
    metadata: dict[str, Any] | None = None,
    events: list[EventRecord] | None = None,
) -> Path:
    """Write canonical telemetry CSV with immutable metadata header comments + events JSON."""
    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        if metadata:
            for k, v in metadata.items():
                f.write(f"# {k}: {v}\n")
        writer = csv.DictWriter(f, fieldnames=list(CANONICAL_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    if events is not None:
        ev_path = out_path.with_name(f"{out_path.stem}_events.json")
        ev_payload = [
            {
                "time_s": ev.time_s,
                "code": ev.code,
                "detail": ev.detail,
                "fault": ev.fault.value,
                "action_taken": ev.action_taken,
            }
            for ev in events
        ]
        ev_path.write_text(json.dumps(ev_payload, indent=2), encoding="utf-8")

    return out_path
