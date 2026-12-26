"""Auto System-Identification (System-ID) fitting SARA physics to real pool/sea CSV logs.

Replays recorded actuator commands (RPM + 4 tail fins) open-loop through Plant6DOF and
optimizes selected physical parameters via bounded nonlinear least squares (TRF) so the
digital twin matches measured depth, pitch, roll, yaw, and surge trajectories.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.optimize import least_squares

from sara_sim.config.schemas import EnvironmentConfig, VehicleConfig
from sara_sim.core.frames import euler_rad_to_quat, wrap_angle_rad
from sara_sim.core.types import ActuatorCmd, VehicleState
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.plant_6dof import Plant6DOF
from sara_sim.telemetry.importer import load_telemetry_csv
from sara_sim.telemetry.logger import TelemetryRow

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Parameter name -> (lower_bound, upper_bound)
PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "drag_scale": (0.40, 2.50),
    "kt_scale": (0.50, 1.80),
    "fin_effectiveness_scale": (0.40, 2.20),
    "cb_z_m": (-0.060, 0.005),
    "trim_mass_offset_kg": (-1.50, 1.50),
    "pitch_trim_bias_deg": (-4.0, 4.0),
}

DEFAULT_CALIBRATION_PARAMS: tuple[str, ...] = (
    "drag_scale",
    "fin_effectiveness_scale",
    "cb_z_m",
    "trim_mass_offset_kg",
)


@dataclass(slots=True)
class FitMetrics:
    """RMSE error summary comparing simulated open-loop rollout against real log."""

    depth_rmse_m: float
    pitch_rmse_deg: float
    roll_rmse_deg: float
    yaw_rmse_deg: float
    speed_rmse_mps: float | None
    weighted_cost: float


@dataclass(slots=True)
class SystemIDReport:
    """Complete output of an automated pool/sea System-ID calibration run."""

    vehicle_id: str
    params_optimized: list[str]
    initial_params: dict[str, float]
    fitted_params: dict[str, float]
    before_metrics: FitMetrics
    after_metrics: FitMetrics
    cost_improvement_pct: float
    n_samples: int
    n_function_evals: int
    success: bool
    calibrated_vehicle: VehicleConfig
    artifacts: dict[str, str] = field(default_factory=dict)


def _extract_param_value(vehicle: VehicleConfig, name: str) -> float:
    if name == "drag_scale":
        return float(vehicle.hydrodynamics.drag_scale)
    if name == "kt_scale":
        return 1.0
    if name == "fin_effectiveness_scale":
        return float(vehicle.fins.effectiveness_scale)
    if name == "cb_z_m":
        return float(vehicle.mass_properties.r_cb_b_m[2])
    if name == "trim_mass_offset_kg":
        return float(vehicle.mass_properties.trim_mass_offset_kg)
    if name == "pitch_trim_bias_deg":
        b = vehicle.fins.fin_trim_bias_deg
        if vehicle.fins.layout == "+":
            return float(0.5 * (-b[1] + b[3]))
        return float(0.25 * (-b[0] - b[1] + b[2] + b[3]))
    raise ValueError(f"Unsupported System-ID parameter: {name!r}")


def apply_calibrated_params(
    base_vehicle: VehicleConfig,
    param_values: dict[str, float],
) -> VehicleConfig:
    """Return a validated VehicleConfig with fitted physical parameters applied."""
    v = base_vehicle.model_dump()
    for name, val in param_values.items():
        if name == "drag_scale":
            v["hydrodynamics"]["drag_scale"] = float(val)
        elif name == "kt_scale":
            kt = base_vehicle.propulsion.kt_coeffs
            v["propulsion"]["kt_coeffs"] = (
                float(kt[0] * val),
                float(kt[1] * val),
                float(kt[2] * val),
            )
        elif name == "fin_effectiveness_scale":
            v["fins"]["effectiveness_scale"] = float(val)
        elif name == "cb_z_m":
            rcb = list(v["mass_properties"]["r_cb_b_m"])
            rcb[2] = float(val)
            v["mass_properties"]["r_cb_b_m"] = tuple(rcb)
        elif name == "trim_mass_offset_kg":
            v["mass_properties"]["trim_mass_offset_kg"] = float(val)
        elif name == "pitch_trim_bias_deg":
            if base_vehicle.fins.layout == "+":
                v["fins"]["fin_trim_bias_deg"] = (0.0, -float(val), 0.0, float(val))
            else:
                v["fins"]["fin_trim_bias_deg"] = (
                    -float(val),
                    -float(val),
                    float(val),
                    float(val),
                )
        else:
            raise ValueError(f"Unsupported System-ID parameter: {name!r}")
    return VehicleConfig.model_validate(v)


def _pick_first_finite(*vals: float) -> float:
    for v in vals:
        if math.isfinite(v):
            return float(v)
    return 0.0


@dataclass(slots=True)
class _ExtractedLog:
    time_s: NDArray[np.float64]
    depth_m: NDArray[np.float64]
    roll_deg: NDArray[np.float64]
    pitch_deg: NDArray[np.float64]
    yaw_deg: NDArray[np.float64]
    u_mps: NDArray[np.float64]
    has_speed: bool
    x0_m: float
    y0_m: float
    cmd_rpm: NDArray[np.float64]
    cmd_fins_rad: NDArray[np.float64]


def _extract_log_arrays(rows: list[TelemetryRow], stride: int = 1) -> _ExtractedLog:
    sub = rows[:: max(1, stride)]
    if len(sub) < 5:
        raise ValueError("System-ID requires at least 5 telemetry rows.")

    n = len(sub)
    t = np.array([r.time_s for r in sub], dtype=np.float64)
    z = np.array([_pick_first_finite(r.meas_depth_m, r.est_z_m, r.true_z_m) for r in sub])
    roll = np.array(
        [_pick_first_finite(r.meas_roll_deg, r.est_roll_deg, r.true_roll_deg) for r in sub]
    )
    pitch = np.array(
        [_pick_first_finite(r.meas_pitch_deg, r.est_pitch_deg, r.true_pitch_deg) for r in sub]
    )
    yaw = np.array([_pick_first_finite(r.meas_yaw_deg, r.est_yaw_deg, r.true_yaw_deg) for r in sub])

    u_raw = np.array(
        [
            r.est_u_mps
            if math.isfinite(r.est_u_mps)
            else (r.true_u_mps if math.isfinite(r.true_u_mps) else math.nan)
            for r in sub
        ],
        dtype=np.float64,
    )
    has_speed = bool(np.all(np.isfinite(u_raw)))
    u = u_raw if has_speed else np.zeros(n, dtype=np.float64)

    x0 = _pick_first_finite(sub[0].est_x_m, sub[0].true_x_m, 0.0)
    y0 = _pick_first_finite(sub[0].est_y_m, sub[0].true_y_m, 0.0)

    cmd_rpm = np.array([_pick_first_finite(r.cmd_prop_rpm, 0.0) for r in sub], dtype=np.float64)
    cmd_fins_deg = np.array(
        [
            [
                _pick_first_finite(r.cmd_fin1_deg, 0.0),
                _pick_first_finite(r.cmd_fin2_deg, 0.0),
                _pick_first_finite(r.cmd_fin3_deg, 0.0),
                _pick_first_finite(r.cmd_fin4_deg, 0.0),
            ]
            for r in sub
        ],
        dtype=np.float64,
    )
    return _ExtractedLog(
        time_s=t,
        depth_m=z,
        roll_deg=roll,
        pitch_deg=pitch,
        yaw_deg=yaw,
        u_mps=u,
        has_speed=has_speed,
        x0_m=x0,
        y0_m=y0,
        cmd_rpm=cmd_rpm,
        cmd_fins_rad=np.radians(cmd_fins_deg),
    )


def _rollout_open_loop(
    vehicle: VehicleConfig,
    log: _ExtractedLog,
    env_cfg: EnvironmentConfig,
    dt_sim_s: float = 0.01,
) -> dict[str, NDArray[np.float64]]:
    plant = Plant6DOF(
        vehicle=vehicle, environment=EnvironmentModel(env_cfg), dt_delay_ref_s=dt_sim_s
    )
    plant.reset(prop_rpm=float(log.cmd_rpm[0]), fin_deflections_rad=log.cmd_fins_rad[0])

    u0 = float(log.u_mps[0]) if log.has_speed else 0.25
    state = VehicleState(
        time_s=float(log.time_s[0]),
        pos_ned_m=np.array([log.x0_m, log.y0_m, float(log.depth_m[0])], dtype=np.float64),
        quat_b_to_n=euler_rad_to_quat(
            math.radians(float(log.roll_deg[0])),
            math.radians(float(log.pitch_deg[0])),
            math.radians(float(log.yaw_deg[0])),
        ),
        vel_body_mps=np.array([u0, 0.0, 0.0], dtype=np.float64),
        omega_body_rad_s=np.zeros(3, dtype=np.float64),
    )

    n = len(log.time_s)
    z_sim = np.empty(n, dtype=np.float64)
    roll_sim = np.empty(n, dtype=np.float64)
    pitch_sim = np.empty(n, dtype=np.float64)
    yaw_sim = np.empty(n, dtype=np.float64)
    u_sim = np.empty(n, dtype=np.float64)

    for i in range(n):
        z_sim[i] = state.depth_m
        roll_sim[i] = state.roll_deg
        pitch_sim[i] = state.pitch_deg
        yaw_sim[i] = state.yaw_deg
        u_sim[i] = float(state.vel_body_mps[0])

        if i + 1 < n:
            dt_span = max(0.0, float(log.time_s[i + 1] - log.time_s[i]))
            n_sub = max(1, round(dt_span / dt_sim_s))
            dt_sub = dt_span / n_sub if dt_span > 0.0 else 0.0
            cmd = ActuatorCmd(
                prop_rpm_cmd=float(log.cmd_rpm[i]),
                fin_deflections_cmd_rad=log.cmd_fins_rad[i],
            )
            for _ in range(n_sub):
                if dt_sub > 0.0:
                    state, _, _, _ = plant.step(state, cmd, dt_sub)

    return {
        "depth_m": z_sim,
        "roll_deg": roll_sim,
        "pitch_deg": pitch_sim,
        "yaw_deg": yaw_sim,
        "u_mps": u_sim,
    }


def _residuals_and_metrics(
    sim: dict[str, NDArray[np.float64]], log: _ExtractedLog
) -> tuple[NDArray[np.float64], FitMetrics]:
    e_z = sim["depth_m"] - log.depth_m
    e_pitch = sim["pitch_deg"] - log.pitch_deg
    e_roll = sim["roll_deg"] - log.roll_deg
    e_yaw = np.array(
        [
            math.degrees(wrap_angle_rad(math.radians(a - b)))
            for a, b in zip(sim["yaw_deg"], log.yaw_deg, strict=True)
        ],
        dtype=np.float64,
    )

    parts = [e_z / 0.25, e_pitch / 3.0, e_roll / 4.0, e_yaw / 6.0]
    speed_rmse: float | None = None
    if log.has_speed:
        e_u = sim["u_mps"] - log.u_mps
        parts.append(e_u / 0.20)
        speed_rmse = float(np.sqrt(np.mean(e_u * e_u)))

    res = np.concatenate(parts)
    metrics = FitMetrics(
        depth_rmse_m=float(np.sqrt(np.mean(e_z * e_z))),
        pitch_rmse_deg=float(np.sqrt(np.mean(e_pitch * e_pitch))),
        roll_rmse_deg=float(np.sqrt(np.mean(e_roll * e_roll))),
        yaw_rmse_deg=float(np.sqrt(np.mean(e_yaw * e_yaw))),
        speed_rmse_mps=speed_rmse,
        weighted_cost=float(0.5 * np.mean(res * res)),
    )
    return (res, metrics)


def _plot_calibration_fit(
    out_path: Path,
    log: _ExtractedLog,
    sim_before: dict[str, NDArray[np.float64]],
    sim_after: dict[str, NDArray[np.float64]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    t = log.time_s - log.time_s[0]

    axes[0, 0].plot(t, log.depth_m, "k-", lw=2.0, label="Real Log")
    axes[0, 0].plot(t, sim_before["depth_m"], "r--", alpha=0.75, label="Before Calib")
    axes[0, 0].plot(t, sim_after["depth_m"], "g-", lw=1.6, label="After System-ID")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylabel("Depth z [m]")
    axes[0, 0].set_title("Depth Fit")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(t, log.pitch_deg, "k-", lw=2.0, label="Real Log")
    axes[0, 1].plot(t, sim_before["pitch_deg"], "r--", alpha=0.75, label="Before Calib")
    axes[0, 1].plot(t, sim_after["pitch_deg"], "g-", lw=1.6, label="After System-ID")
    axes[0, 1].set_ylabel("Pitch θ [deg]")
    axes[0, 1].set_title("Pitch Fit")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t, log.yaw_deg, "k-", lw=2.0, label="Real Log")
    axes[1, 0].plot(t, sim_before["yaw_deg"], "r--", alpha=0.75, label="Before Calib")
    axes[1, 0].plot(t, sim_after["yaw_deg"], "g-", lw=1.6, label="After System-ID")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Yaw ψ [deg]")
    axes[1, 0].set_title("Heading Fit")
    axes[1, 0].grid(True, alpha=0.3)

    if log.has_speed:
        axes[1, 1].plot(t, log.u_mps, "k-", lw=2.0, label="Real Log")
    axes[1, 1].plot(t, sim_before["u_mps"], "r--", alpha=0.75, label="Before Calib")
    axes[1, 1].plot(t, sim_after["u_mps"], "g-", lw=1.6, label="After System-ID")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Surge u [m/s]")
    axes[1, 1].set_title("Surge Speed Fit")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("SARA Auto System-ID Calibration (Open-Loop Plant Fit)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_system_id(
    vehicle: VehicleConfig,
    real_rows: list[TelemetryRow] | None = None,
    real_csv_path: str | Path | None = None,
    mapping_path: str | Path | None = None,
    params_to_fit: list[str] | tuple[str, ...] = DEFAULT_CALIBRATION_PARAMS,
    environment_config: EnvironmentConfig | None = None,
    sample_stride: int = 2,
    dt_sim_s: float = 0.01,
    max_nfev: int = 45,
    output_dir: str | Path | None = None,
) -> SystemIDReport:
    """Fit SARA physical parameters to a real pool/sea telemetry log via bounded TRF."""
    if real_rows is None:
        if real_csv_path is None:
            raise ValueError("Provide either real_rows or real_csv_path.")
        imported = load_telemetry_csv(real_csv_path, mapping_path=mapping_path)
        real_rows = imported.rows

    param_names = list(params_to_fit)
    for p in param_names:
        if p not in PARAMETER_BOUNDS:
            raise ValueError(f"Unknown parameter {p!r}. Valid: {sorted(PARAMETER_BOUNDS)}")

    log = _extract_log_arrays(real_rows, stride=sample_stride)
    env_cfg = environment_config if environment_config is not None else EnvironmentConfig()

    init_map = {p: _extract_param_value(vehicle, p) for p in param_names}
    x0 = np.array([init_map[p] for p in param_names], dtype=np.float64)
    lb = np.array([PARAMETER_BOUNDS[p][0] for p in param_names], dtype=np.float64)
    ub = np.array([PARAMETER_BOUNDS[p][1] for p in param_names], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    sim_before = _rollout_open_loop(vehicle, log, env_cfg, dt_sim_s=dt_sim_s)
    _, before_metrics = _residuals_and_metrics(sim_before, log)

    def _residual_fn(x: NDArray[np.float64]) -> NDArray[np.float64]:
        cand_map = {p: float(v) for p, v in zip(param_names, x, strict=True)}
        cand_veh = apply_calibrated_params(vehicle, cand_map)
        sim_cand = _rollout_open_loop(cand_veh, log, env_cfg, dt_sim_s=dt_sim_s)
        res, _ = _residuals_and_metrics(sim_cand, log)
        return res

    opt = least_squares(
        _residual_fn,
        x0=x0,
        bounds=(lb, ub),
        method="trf",
        ftol=1e-4,
        xtol=1e-4,
        diff_step=0.02,
        max_nfev=max_nfev,
    )

    fitted_map = {p: float(v) for p, v in zip(param_names, opt.x, strict=True)}
    calibrated_veh = apply_calibrated_params(vehicle, fitted_map)
    calibrated_veh = calibrated_veh.model_copy(
        update={
            "vehicle_id": f"{vehicle.vehicle_id}_calibrated",
            "name": f"{vehicle.name} (System-ID Calibrated)",
        }
    )
    sim_after = _rollout_open_loop(calibrated_veh, log, env_cfg, dt_sim_s=dt_sim_s)
    _, after_metrics = _residuals_and_metrics(sim_after, log)

    improvement_pct = (
        100.0
        * (before_metrics.weighted_cost - after_metrics.weighted_cost)
        / max(before_metrics.weighted_cost, 1e-12)
    )

    artifacts: dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        yaml_path = out / "calibrated_vehicle.yaml"
        yaml_path.write_text(
            yaml.safe_dump(calibrated_veh.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        artifacts["calibrated_vehicle_yaml"] = str(yaml_path)

        plot_path = out / "calibration_fit.png"
        _plot_calibration_fit(plot_path, log, sim_before, sim_after)
        artifacts["calibration_fit_png"] = str(plot_path)

        json_path = out / "calibration_report.json"
        summary: dict[str, Any] = {
            "vehicle_id": calibrated_veh.vehicle_id,
            "params_optimized": param_names,
            "initial_params": init_map,
            "fitted_params": fitted_map,
            "before_metrics": {
                "depth_rmse_m": round(before_metrics.depth_rmse_m, 4),
                "pitch_rmse_deg": round(before_metrics.pitch_rmse_deg, 3),
                "roll_rmse_deg": round(before_metrics.roll_rmse_deg, 3),
                "yaw_rmse_deg": round(before_metrics.yaw_rmse_deg, 3),
                "speed_rmse_mps": (
                    round(before_metrics.speed_rmse_mps, 4)
                    if before_metrics.speed_rmse_mps is not None
                    else None
                ),
                "weighted_cost": round(before_metrics.weighted_cost, 6),
            },
            "after_metrics": {
                "depth_rmse_m": round(after_metrics.depth_rmse_m, 4),
                "pitch_rmse_deg": round(after_metrics.pitch_rmse_deg, 3),
                "roll_rmse_deg": round(after_metrics.roll_rmse_deg, 3),
                "yaw_rmse_deg": round(after_metrics.yaw_rmse_deg, 3),
                "speed_rmse_mps": (
                    round(after_metrics.speed_rmse_mps, 4)
                    if after_metrics.speed_rmse_mps is not None
                    else None
                ),
                "weighted_cost": round(after_metrics.weighted_cost, 6),
            },
            "cost_improvement_pct": round(improvement_pct, 2),
            "n_samples": len(log.time_s),
            "n_function_evals": int(opt.nfev),
            "success": bool(opt.success),
        }
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        artifacts["calibration_report_json"] = str(json_path)

    return SystemIDReport(
        vehicle_id=calibrated_veh.vehicle_id,
        params_optimized=param_names,
        initial_params=init_map,
        fitted_params=fitted_map,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
        cost_improvement_pct=improvement_pct,
        n_samples=len(log.time_s),
        n_function_evals=int(opt.nfev),
        success=bool(opt.success),
        calibrated_vehicle=calibrated_veh,
        artifacts=artifacts,
    )
