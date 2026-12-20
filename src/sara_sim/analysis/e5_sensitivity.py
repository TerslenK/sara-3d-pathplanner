"""TEKNOFEST E5 (20 pts): Parallel OAT & Latin Hypercube parametric sensitivity sweep runner."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import yaml
from scipy.stats import qmc

from sara_sim.config.schemas import (
    CompetitionRulesConfig,
    EnvironmentConfig,
    MissionConfig,
    SensorSuiteConfig,
    VehicleConfig,
)
from sara_sim.core.frames import GRAVITY_MPS2
from sara_sim.simulation import SimulationRunner

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(slots=True)
class SweepRunRecord:
    """Flattened metrics for one parametric sensitivity simulation case."""

    case_id: str
    sweep_mode: str
    varied_param: str
    passed: bool
    valid: bool
    aborted: bool
    abort_fault: str
    total_score: int
    scored_duration_s: float
    depth_mae_m: float
    cross_track_rmse_m: float
    max_roll_deg: float
    rocket_mr_x_m: float
    params: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class E5SweepReport:
    """Aggregated E5 sensitivity results, OAT tornado rankings, and output paths."""

    sweep_id: str
    mode: str
    n_runs: int
    pass_rate: float
    mean_score: float
    min_score: int
    max_score: int
    oat_sensitivity: list[dict[str, Any]]
    records: list[SweepRunRecord]
    artifacts: dict[str, str]


def apply_parameter_overrides(
    vehicle: VehicleConfig,
    env_cfg: EnvironmentConfig,
    sensor_cfg: SensorSuiteConfig | None,
    overrides: dict[str, float],
) -> tuple[VehicleConfig, EnvironmentConfig, SensorSuiteConfig | None]:
    """Apply named E5 sensitivity parameter overrides cleanly without mutating originals."""
    v_dict = vehicle.model_dump()
    e_dict = env_cfg.model_dump()
    s_dict = sensor_cfg.model_dump() if sensor_cfg is not None else None

    current_speed = overrides.get("current_speed_mps")
    current_heading_deg = overrides.get("current_heading_deg", 90.0)

    for key, val in overrides.items():
        if key == "cg_x_shift_m":
            rcg = list(v_dict["mass_properties"]["r_cg_b_m"])
            rcg[0] += float(val)
            v_dict["mass_properties"]["r_cg_b_m"] = tuple(rcg)
        elif key == "cg_z_shift_m":
            rcg = list(v_dict["mass_properties"]["r_cg_b_m"])
            rcg[2] += float(val)
            v_dict["mass_properties"]["r_cg_b_m"] = tuple(rcg)
        elif key == "cb_z_offset_m":
            rcb = list(v_dict["mass_properties"]["r_cb_b_m"])
            rcb[2] = float(val)
            v_dict["mass_properties"]["r_cb_b_m"] = tuple(rcb)
        elif key == "net_buoyancy_delta_n":
            # Positive delta_F_net means lighter vehicle -> negative mass offset
            v_dict["mass_properties"]["trim_mass_offset_kg"] += -float(val) / GRAVITY_MPS2
        elif key == "drag_scale":
            v_dict["hydrodynamics"]["drag_scale"] = float(val)
        elif key == "added_mass_scale":
            v_dict["hydrodynamics"]["added_mass_scale"] = float(val)
        elif key == "fin_effectiveness_scale":
            v_dict["fins"]["effectiveness_scale"] = float(val)
        elif key == "depth_bias_m" and s_dict is not None:
            for s in s_dict["sensors"]:
                if s["plugin"] == "pressure_depth":
                    s["params"]["surface_tare_bias_m"] = float(val)
        elif key == "ahrs_yaw_noise_deg" and s_dict is not None:
            for s in s_dict["sensors"]:
                if s["plugin"] == "imu_ahrs":
                    s["params"]["ahrs_yaw_noise_deg"] = float(val)
        elif key in {"current_speed_mps", "current_heading_deg"}:
            continue
        else:
            raise KeyError(f"Unsupported E5 sweep parameter '{key}'.")

    if current_speed is not None and abs(current_speed) > 1e-9:
        ang = math.radians(current_heading_deg)
        e_dict["enable_current"] = True
        e_dict["constant_current_ned_mps"] = (
            float(current_speed * math.cos(ang)),
            float(current_speed * math.sin(ang)),
            0.0,
        )

    v_new = VehicleConfig.model_validate(v_dict)
    e_new = EnvironmentConfig.model_validate(e_dict)
    s_new = SensorSuiteConfig.model_validate(s_dict) if s_dict is not None else None
    return (v_new, e_new, s_new)


def _run_single_case_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for Windows/Linux/macOS ProcessPoolExecutor."""
    vehicle = VehicleConfig.model_validate(job["vehicle"])
    mission = MissionConfig.model_validate(job["mission"])
    rules = CompetitionRulesConfig.model_validate(job["rules"])
    env_cfg = EnvironmentConfig.model_validate(job["environment"])
    sensor_cfg = (
        SensorSuiteConfig.model_validate(job["sensor_suite"])
        if job["sensor_suite"] is not None
        else None
    )

    v_mod, e_mod, s_mod = apply_parameter_overrides(vehicle, env_cfg, sensor_cfg, job["overrides"])
    runner = SimulationRunner(
        vehicle=v_mod,
        mission=mission,
        rules=rules,
        environment_config=e_mod,
        perfect_state=bool(job["perfect_state"]),
        sensor_suite_config=s_mod,
        seed=int(job["seed"]),
    )
    res = runner.run(run_id=str(job["case_id"]), post_complete_settle_s=2.0)
    ev = res.evaluation

    # Compute cruise tracking metrics over post-10 m active rows
    active = [r for r in res.telemetry if r.true_x_m >= 10.0 and r.fsm_state == "PATH_FOLLOW"]
    if active:
        depth_mae = float(np.mean([abs(r.ref_depth_err_m) for r in active]))
        ct_rmse = float(math.sqrt(np.mean([r.ref_cross_track_err_m**2 for r in active])))
    else:
        depth_mae = float("nan")
        ct_rmse = float("nan")
    max_roll = float(max((abs(r.true_roll_deg) for r in res.telemetry), default=0.0))
    mr_x = (
        res.final_payload.rocket_flight.horizontal_distance_m
        if res.final_payload.rocket_flight is not None
        else 0.0
    )

    return {
        "case_id": str(job["case_id"]),
        "sweep_mode": str(job["sweep_mode"]),
        "varied_param": str(job["varied_param"]),
        "passed": bool(ev.passed) if ev is not None else False,
        "valid": bool(ev.valid) if ev is not None else False,
        "aborted": bool(ev.aborted) if ev is not None else False,
        "abort_fault": ev.abort_fault.value if ev is not None else "NONE",
        "total_score": int(ev.total_score) if ev is not None else 0,
        "scored_duration_s": float(ev.scored_duration_s) if ev is not None else 0.0,
        "depth_mae_m": depth_mae,
        "cross_track_rmse_m": ct_rmse,
        "max_roll_deg": max_roll,
        "rocket_mr_x_m": float(mr_x),
        "params": dict(job["overrides"]),
    }


def _write_optional_parquet(csv_rows: list[dict[str, Any]], parquet_path: Path) -> str | None:
    if importlib.util.find_spec("pyarrow") is None or not csv_rows:
        return None
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist(csv_rows)
    pq.write_table(table, parquet_path)
    return str(parquet_path)


def run_e5_sweep(
    vehicle: VehicleConfig,
    mission: MissionConfig,
    rules: CompetitionRulesConfig,
    output_dir: str | Path,
    parameters: dict[str, tuple[float, float]],
    mode: Literal["oat", "lhs", "both"] = "oat",
    lhs_samples: int = 8,
    sensor_cfg: SensorSuiteConfig | None = None,
    perfect_state: bool = False,
    seed: int = 2027,
    workers: int = 1,
    sweep_id: str = "e5_sensitivity",
) -> E5SweepReport:
    """Execute OAT and/or Latin Hypercube parametric sweep and generate report tables + figures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_job = {
        "vehicle": vehicle.model_dump(),
        "mission": mission.model_dump(),
        "rules": rules.model_dump(),
        "environment": mission.environment.model_dump(),
        "sensor_suite": sensor_cfg.model_dump() if sensor_cfg is not None else None,
        "perfect_state": perfect_state,
    }

    jobs: list[dict[str, Any]] = []
    # Always run nominal baseline first
    jobs.append(
        {
            **base_job,
            "case_id": "baseline",
            "sweep_mode": "baseline",
            "varied_param": "baseline",
            "overrides": {},
            "seed": seed,
        }
    )

    if mode in {"oat", "both"}:
        for p_name, (lo, hi) in parameters.items():
            jobs.append(
                {
                    **base_job,
                    "case_id": f"oat_{p_name}_low",
                    "sweep_mode": "oat",
                    "varied_param": p_name,
                    "overrides": {p_name: float(lo)},
                    "seed": seed,
                }
            )
            jobs.append(
                {
                    **base_job,
                    "case_id": f"oat_{p_name}_high",
                    "sweep_mode": "oat",
                    "varied_param": p_name,
                    "overrides": {p_name: float(hi)},
                    "seed": seed,
                }
            )

    if mode in {"lhs", "both"} and lhs_samples > 0 and parameters:
        p_names = list(parameters.keys())
        lows = np.array([parameters[k][0] for k in p_names], dtype=np.float64)
        highs = np.array([parameters[k][1] for k in p_names], dtype=np.float64)
        sampler = qmc.LatinHypercube(d=len(p_names), seed=seed)
        unit_samples = sampler.random(n=lhs_samples)
        scaled = qmc.scale(unit_samples, lows, highs)
        for i in range(lhs_samples):
            ov = {p_names[j]: float(scaled[i, j]) for j in range(len(p_names))}
            jobs.append(
                {
                    **base_job,
                    "case_id": f"lhs_{i + 1:03d}",
                    "sweep_mode": "lhs",
                    "varied_param": "multi_lhs",
                    "overrides": ov,
                    "seed": seed + i + 1,
                }
            )

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            raw_results = list(pool.map(_run_single_case_worker, jobs))
    else:
        raw_results = [_run_single_case_worker(j) for j in jobs]

    records = [SweepRunRecord(**r) for r in raw_results]
    baseline_rec = records[0]

    # Compute OAT sensitivity rankings
    oat_sensitivity: list[dict[str, Any]] = []
    if mode in {"oat", "both"}:
        for p_name, (lo, hi) in parameters.items():
            low_rec = next((r for r in records if r.case_id == f"oat_{p_name}_low"), None)
            high_rec = next((r for r in records if r.case_id == f"oat_{p_name}_high"), None)
            if low_rec and high_rec:
                d_lo = low_rec.total_score - baseline_rec.total_score
                d_hi = high_rec.total_score - baseline_rec.total_score
                oat_sensitivity.append(
                    {
                        "parameter": p_name,
                        "low_val": lo,
                        "high_val": hi,
                        "baseline_score": baseline_rec.total_score,
                        "low_score": low_rec.total_score,
                        "high_score": high_rec.total_score,
                        "delta_low": d_lo,
                        "delta_high": d_hi,
                        "score_swing": abs(high_rec.total_score - low_rec.total_score)
                        + max(0, -min(d_lo, d_hi)),
                        "depth_mae_low_m": low_rec.depth_mae_m,
                        "depth_mae_high_m": high_rec.depth_mae_m,
                    }
                )
        oat_sensitivity.sort(key=lambda d: d["score_swing"], reverse=True)

    # Write flat CSV (and optional Parquet)
    param_keys = sorted(parameters.keys())
    flat_rows: list[dict[str, Any]] = []
    for rec in records:
        row_d = {k: v for k, v in asdict(rec).items() if k != "params"}
        for pk in param_keys:
            row_d[f"param_{pk}"] = rec.params.get(pk, float("nan"))
        flat_rows.append(row_d)

    csv_path = out / "e5_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    artifacts: dict[str, str] = {"results_csv": str(csv_path)}
    pq_path = _write_optional_parquet(flat_rows, out / "e5_results.parquet")
    if pq_path is not None:
        artifacts["results_parquet"] = pq_path

    # Plot 1: Tornado sensitivity chart (if OAT present)
    if oat_sensitivity:
        fig_t, ax_t = plt.subplots(
            figsize=(8.5, max(3.5, 0.55 * len(oat_sensitivity) + 1.5)), dpi=150
        )
        labels = [item["parameter"] for item in oat_sensitivity][::-1]
        d_lows = [item["delta_low"] for item in oat_sensitivity][::-1]
        d_highs = [item["delta_high"] for item in oat_sensitivity][::-1]
        y_pos = np.arange(len(labels))
        ax_t.barh(y_pos - 0.16, d_lows, height=0.30, label="Low perturbation", color="steelblue")
        ax_t.barh(y_pos + 0.16, d_highs, height=0.30, label="High perturbation", color="darkorange")
        ax_t.axvline(0.0, color="black", linewidth=1.0)
        ax_t.set_yticks(y_pos)
        ax_t.set_yticklabels(labels)
        ax_t.set_xlabel(f"Score Δ vs. Baseline ({baseline_rec.total_score}/300)")
        ax_t.set_title(f"TEKNOFEST E5 OAT Sensitivity Tornado ({mission.mission_id})")
        ax_t.legend()
        ax_t.grid(True, axis="x", alpha=0.3)
        fig_t.tight_layout()
        tornado_path = out / "e5_tornado_sensitivity.png"
        fig_t.savefig(tornado_path)
        plt.close(fig_t)
        artifacts["tornado_png"] = str(tornado_path)

    # Plot 2: Score & Tracking Error Envelope
    fig_e, axes_e = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)
    idx_x = np.arange(len(records))
    scores = [r.total_score for r in records]
    colors = ["seagreen" if r.passed else "crimson" for r in records]
    axes_e[0].bar(idx_x, scores, color=colors, alpha=0.85)
    axes_e[0].axhline(150, color="black", linestyle="--", label="Pass threshold (150)")
    axes_e[0].set_title(
        f"E5 Run Scores (Pass rate: {100.0 * sum(r.passed for r in records) / len(records):.1f}%)"
    )
    axes_e[0].set_xlabel("Sweep case index")
    axes_e[0].set_ylabel("TEKNOFEST score [/300]")
    axes_e[0].set_ylim(0, 315)
    axes_e[0].legend()
    axes_e[0].grid(True, axis="y", alpha=0.3)

    d_maes = [r.depth_mae_m for r in records if not math.isnan(r.depth_mae_m)]
    ct_rmses = [r.cross_track_rmse_m for r in records if not math.isnan(r.cross_track_rmse_m)]
    sc_cols = [
        "seagreen" if r.passed else "crimson" for r in records if not math.isnan(r.depth_mae_m)
    ]
    axes_e[1].scatter(ct_rmses, d_maes, c=sc_cols, s=55, alpha=0.85)
    axes_e[1].axhline(0.25, color="steelblue", linestyle=":", label="T1.5 full band (0.25 m)")
    axes_e[1].set_title("Depth MAE vs. Cross-Track RMSE Envelope")
    axes_e[1].set_xlabel("Cross-track RMSE [m]")
    axes_e[1].set_ylabel("Cruise depth MAE [m]")
    axes_e[1].legend()
    axes_e[1].grid(True, alpha=0.3)

    fig_e.tight_layout()
    env_path = out / "e5_score_envelope.png"
    fig_e.savefig(env_path)
    plt.close(fig_e)
    artifacts["envelope_png"] = str(env_path)

    pass_rate = sum(r.passed for r in records) / max(1, len(records))
    mean_score = float(np.mean(scores)) if scores else 0.0
    summary_path = out / "e5_summary.json"
    summary_payload = {
        "sweep_id": sweep_id,
        "mode": mode,
        "n_runs": len(records),
        "pass_rate": pass_rate,
        "mean_score": mean_score,
        "min_score": min(scores) if scores else 0,
        "max_score": max(scores) if scores else 0,
        "oat_sensitivity": oat_sensitivity,
        "artifacts": artifacts,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    artifacts["summary_json"] = str(summary_path)

    return E5SweepReport(
        sweep_id=sweep_id,
        mode=mode,
        n_runs=len(records),
        pass_rate=pass_rate,
        mean_score=mean_score,
        min_score=min(scores) if scores else 0,
        max_score=max(scores) if scores else 0,
        oat_sensitivity=oat_sensitivity,
        records=records,
        artifacts=artifacts,
    )


def load_sweep_yaml(path: str | Path) -> dict[str, Any]:
    """Load an E5 sweep YAML configuration file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sweep config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid sweep YAML in {p}")
    return data
