"""TEKNOFEST E6 (30 pts): Post-mission replay & planned vs. SIL vs. real test log comparison."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from sara_sim.config.schemas import MissionConfig
from sara_sim.core.frames import wrap_angle_deg
from sara_sim.planning import CubicSpline3D
from sara_sim.telemetry.importer import load_telemetry_csv
from sara_sim.telemetry.logger import TelemetryRow

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(slots=True)
class TrackMetrics:
    """Quantitative tracking, actuator saturation, and estimator metrics for one logged run."""

    label: str
    n_samples: int
    duration_s: float
    cross_track_rmse_m: float
    cross_track_max_m: float
    depth_rmse_m: float
    depth_mae_m: float
    pitch_rmse_deg: float
    yaw_rmse_deg: float
    fin_saturation_pct: float
    mean_fin_abs_deg: float
    est_pos_rmse_m: float
    mean_innov_norm: float


@dataclass(slots=True)
class E6ComparisonReport:
    """TEKNOFEST E6 post-mission analysis comparing planned spline, SIL run, and real CSV."""

    mission_id: str
    sil_metrics: TrackMetrics
    real_metrics: TrackMetrics | None
    artifacts: dict[str, str]


def _pick_xyz(row: TelemetryRow) -> tuple[float, float, float]:
    """Use true_* when available (SIL), else est_* / meas_depth_m (real pool/sea logs)."""
    x = row.true_x_m if not math.isnan(row.true_x_m) else row.est_x_m
    y = row.true_y_m if not math.isnan(row.true_y_m) else row.est_y_m
    if not math.isnan(row.true_z_m):
        z = row.true_z_m
    elif not math.isnan(row.est_z_m):
        z = row.est_z_m
    else:
        z = row.meas_depth_m
    return (x, y, z)


def _compute_track_metrics(
    label: str,
    rows: list[TelemetryRow],
    spline: CubicSpline3D,
) -> TrackMetrics:
    if not rows:
        nan = float("nan")
        return TrackMetrics(label, 0, 0.0, nan, nan, nan, nan, nan, nan, 0.0, nan, nan, nan)

    ct_errs: list[float] = []
    z_errs: list[float] = []
    pitch_errs: list[float] = []
    yaw_errs: list[float] = []
    fin_abs: list[float] = []
    sat_count = 0
    est_pos_errs: list[float] = []
    innovs: list[float] = []

    s_hint = 0.0
    for r in rows:
        x, y, z = _pick_xyz(r)
        if not (math.isnan(x) or math.isnan(y) or math.isnan(z)):
            p_vec = np.array([x, y, z], dtype=np.float64)
            smp = spline.project_point(
                p_vec, s_hint_m=s_hint, back_window_m=3.0, forward_window_m=15.0
            )
            s_hint = max(s_hint, smp.s_m)
            ct = math.hypot(x - float(smp.pos_ned_m[0]), y - float(smp.pos_ned_m[1]))
            ct_errs.append(ct)
            z_ref = r.ref_z_m if not math.isnan(r.ref_z_m) else float(smp.pos_ned_m[2])
            z_errs.append(z - z_ref)

        p_act = r.true_pitch_deg if not math.isnan(r.true_pitch_deg) else r.est_pitch_deg
        if not math.isnan(p_act) and not math.isnan(r.ref_pitch_deg):
            pitch_errs.append(p_act - r.ref_pitch_deg)

        y_act = r.true_yaw_deg if not math.isnan(r.true_yaw_deg) else r.est_yaw_deg
        if not math.isnan(y_act) and not math.isnan(r.ref_yaw_deg):
            yaw_errs.append(wrap_angle_deg(y_act - r.ref_yaw_deg))

        fins = [r.cmd_fin1_deg, r.cmd_fin2_deg, r.cmd_fin3_deg, r.cmd_fin4_deg]
        valid_fins = [abs(v) for v in fins if not math.isnan(v)]
        if valid_fins:
            fin_abs.append(sum(valid_fins) / len(valid_fins))
        if r.fin_saturated == 1:
            sat_count += 1

        if (
            not math.isnan(r.true_x_m)
            and not math.isnan(r.est_x_m)
            and not math.isnan(r.true_y_m)
            and not math.isnan(r.est_y_m)
            and not math.isnan(r.true_z_m)
            and not math.isnan(r.est_z_m)
        ):
            est_pos_errs.append(
                math.sqrt(
                    (r.est_x_m - r.true_x_m) ** 2
                    + (r.est_y_m - r.true_y_m) ** 2
                    + (r.est_z_m - r.true_z_m) ** 2
                )
            )
        if not math.isnan(r.est_innov_norm):
            innovs.append(r.est_innov_norm)

    def _rmse(vals: list[float]) -> float:
        return float(math.sqrt(np.mean(np.square(vals)))) if vals else float("nan")

    duration = max(0.0, rows[-1].time_s - rows[0].time_s)
    return TrackMetrics(
        label=label,
        n_samples=len(rows),
        duration_s=duration,
        cross_track_rmse_m=_rmse(ct_errs),
        cross_track_max_m=float(max(ct_errs)) if ct_errs else float("nan"),
        depth_rmse_m=_rmse(z_errs),
        depth_mae_m=float(np.mean(np.abs(z_errs))) if z_errs else float("nan"),
        pitch_rmse_deg=_rmse(pitch_errs),
        yaw_rmse_deg=_rmse(yaw_errs),
        fin_saturation_pct=100.0 * sat_count / max(1, len(rows)),
        mean_fin_abs_deg=float(np.mean(fin_abs)) if fin_abs else float("nan"),
        est_pos_rmse_m=_rmse(est_pos_errs),
        mean_innov_norm=float(np.mean(innovs)) if innovs else float("nan"),
    )


def run_e6_replay(
    mission: MissionConfig,
    sil_csv_path: str | Path,
    output_dir: str | Path,
    real_csv_path: str | Path | None = None,
    real_mapping_path: str | Path | None = None,
) -> E6ComparisonReport:
    """Compare planned spline against SIL CSV and optional real log, writing plots & JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    spline = CubicSpline3D(mission.waypoints)
    plan_samples = spline.sample_uniform(step_m=0.4)
    plan_x = [float(s.pos_ned_m[0]) for s in plan_samples]
    plan_y = [float(s.pos_ned_m[1]) for s in plan_samples]
    plan_z = [float(s.pos_ned_m[2]) for s in plan_samples]

    sil_log = load_telemetry_csv(sil_csv_path)
    sil_metrics = _compute_track_metrics("SIL", sil_log.rows, spline)

    real_log = (
        load_telemetry_csv(real_csv_path, mapping_path=real_mapping_path)
        if real_csv_path is not None
        else None
    )
    real_metrics = (
        _compute_track_metrics("Real", real_log.rows, spline) if real_log is not None else None
    )

    sil_xyz = [_pick_xyz(r) for r in sil_log.rows]
    sil_x = [p[0] for p in sil_xyz]
    sil_y = [p[1] for p in sil_xyz]
    sil_z = [p[2] for p in sil_xyz]
    sil_t = [r.time_s for r in sil_log.rows]

    # Plot 1: Trajectory overlay (Top X-Y, Side X-Z depth profile, and 3D view)
    fig1 = plt.figure(figsize=(14.0, 4.5), dpi=150)
    ax_xy = fig1.add_subplot(1, 3, 1)
    ax_xz = fig1.add_subplot(1, 3, 2)
    ax_3d = fig1.add_subplot(1, 3, 3, projection="3d")

    ax_xy.plot(plan_x, plan_y, "--", color="black", linewidth=1.6, label="Planned")
    ax_xy.plot(sil_x, sil_y, "-", color="steelblue", linewidth=2.0, label="SIL")
    ax_xz.plot(plan_x, plan_z, "--", color="black", linewidth=1.6, label="Planned")
    ax_xz.plot(sil_x, sil_z, "-", color="steelblue", linewidth=2.0, label="SIL")
    ax_3d.plot(plan_x, plan_y, plan_z, "--", color="black", linewidth=1.4, label="Planned")
    ax_3d.plot(sil_x, sil_y, sil_z, "-", color="steelblue", linewidth=1.8, label="SIL")

    if real_log is not None and real_log.rows:
        real_xyz = [_pick_xyz(r) for r in real_log.rows]
        rx = [p[0] for p in real_xyz]
        ry = [p[1] for p in real_xyz]
        rz = [p[2] for p in real_xyz]
        ax_xy.plot(rx, ry, ":", color="darkorange", linewidth=2.0, label="Real CSV")
        ax_xz.plot(rx, rz, ":", color="darkorange", linewidth=2.0, label="Real CSV")
        ax_3d.plot(rx, ry, rz, ":", color="darkorange", linewidth=1.8, label="Real CSV")

    ax_xy.set_title("Top View (X-Y NED)")
    ax_xy.set_xlabel("x_s [m]")
    ax_xy.set_ylabel("y_s [m]")
    ax_xy.legend()
    ax_xy.grid(True, alpha=0.3)

    ax_xz.invert_yaxis()
    ax_xz.set_title("Depth Profile (X-Z NED)")
    ax_xz.set_xlabel("x_s [m]")
    ax_xz.set_ylabel("Depth z_s [m]")
    ax_xz.legend()
    ax_xz.grid(True, alpha=0.3)

    ax_3d.invert_zaxis()
    ax_3d.set_title("3D Trajectory Overlay")
    ax_3d.set_xlabel("x_s [m]")
    ax_3d.set_ylabel("y_s [m]")
    ax_3d.set_zlabel("z_s [m]")
    ax_3d.legend()

    fig1.tight_layout()
    traj_png = out / "e6_trajectory_overlay.png"
    fig1.savefig(traj_png)
    plt.close(fig1)

    # Plot 2: Tracking errors, attitude, fin commands & estimator innovation residuals
    fig2, axes2 = plt.subplots(2, 2, figsize=(12.0, 6.8), dpi=150)

    axes2[0, 0].plot(sil_t, [r.true_z_m for r in sil_log.rows], label="True z [m]", linewidth=1.8)
    axes2[0, 0].plot(
        sil_t, [r.est_z_m for r in sil_log.rows], "--", label="Est z [m]", linewidth=1.4
    )
    axes2[0, 0].plot(
        sil_t, [r.ref_z_m for r in sil_log.rows], ":", label="Ref z [m]", linewidth=1.4
    )
    if real_log is not None and real_log.rows:
        axes2[0, 0].plot(
            [r.time_s for r in real_log.rows],
            [_pick_xyz(r)[2] for r in real_log.rows],
            "-.",
            label="Real z [m]",
            linewidth=1.5,
        )
    axes2[0, 0].invert_yaxis()
    axes2[0, 0].set_title("Depth Tracking (True / Est / Ref)")
    axes2[0, 0].set_ylabel("Depth [m]")
    axes2[0, 0].legend(fontsize=8)
    axes2[0, 0].grid(True, alpha=0.3)

    axes2[0, 1].plot(sil_t, [r.true_pitch_deg for r in sil_log.rows], label="True pitch [deg]")
    axes2[0, 1].plot(sil_t, [r.ref_pitch_deg for r in sil_log.rows], "--", label="Ref pitch [deg]")
    axes2[0, 1].set_title("Pitch Tracking")
    axes2[0, 1].set_ylabel("Pitch [deg]")
    axes2[0, 1].legend(fontsize=8)
    axes2[0, 1].grid(True, alpha=0.3)

    axes2[1, 0].plot(sil_t, [r.cmd_fin1_deg for r in sil_log.rows], label="Fin 1")
    axes2[1, 0].plot(sil_t, [r.cmd_fin2_deg for r in sil_log.rows], label="Fin 2")
    axes2[1, 0].plot(sil_t, [r.cmd_fin3_deg for r in sil_log.rows], label="Fin 3")
    axes2[1, 0].plot(sil_t, [r.cmd_fin4_deg for r in sil_log.rows], label="Fin 4")
    axes2[1, 0].set_title(f"Fin Commands (Sat: {sil_metrics.fin_saturation_pct:.1f}%)")
    axes2[1, 0].set_xlabel("Time [s]")
    axes2[1, 0].set_ylabel("Deflection [deg]")
    axes2[1, 0].legend(fontsize=8, ncol=2)
    axes2[1, 0].grid(True, alpha=0.3)

    axes2[1, 1].plot(
        sil_t, [r.est_innov_norm for r in sil_log.rows], color="purple", label="EKF innov norm"
    )
    axes2[1, 1].set_title("Estimator Innovation Residuals")
    axes2[1, 1].set_xlabel("Time [s]")
    axes2[1, 1].set_ylabel("NIS sqrt")
    axes2[1, 1].legend(fontsize=8)
    axes2[1, 1].grid(True, alpha=0.3)

    fig2.tight_layout()
    diag_png = out / "e6_tracking_and_actuators.png"
    fig2.savefig(diag_png)
    plt.close(fig2)

    artifacts = {
        "trajectory_overlay_png": str(traj_png),
        "tracking_and_actuators_png": str(diag_png),
    }
    metrics_path = out / "e6_metrics.json"
    payload: dict[str, Any] = {
        "mission_id": mission.mission_id,
        "sil_metrics": asdict(sil_metrics),
        "real_metrics": asdict(real_metrics) if real_metrics is not None else None,
        "artifacts": artifacts,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    artifacts["metrics_json"] = str(metrics_path)

    return E6ComparisonReport(
        mission_id=mission.mission_id,
        sil_metrics=sil_metrics,
        real_metrics=real_metrics,
        artifacts=artifacts,
    )
