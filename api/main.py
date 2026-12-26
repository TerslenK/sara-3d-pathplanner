"""FastAPI REST & WebSocket service powering the SARA 3D Mission Editor and SIL simulator."""

from __future__ import annotations

import asyncio
import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from api.models import (
    CodegenRequest,
    CodegenResponse,
    E2AnalyticsRequest,
    E5AnalyticsRequest,
    ImportedLogResponse,
    MirrorMissionRequest,
    PresetsResponse,
    SaveVehicleRequest,
    SimulateRequest,
    SimulateResponse,
    SplineEvaluateRequest,
    SplineEvaluateResponse,
    SplinePointDTO,
    VehicleOverridesDTO,
)
from sara_sim.analysis.e2_verification import (
    compute_longitudinal_eigenvalues,
    solve_level_trim_3dof,
)
from sara_sim.analysis.e5_sensitivity import run_e5_sweep
from sara_sim.config import (
    EnvironmentConfig,
    MissionConfig,
    VehicleConfig,
    load_competition_rules,
    load_mission_config,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.core.frames import GRAVITY_MPS2, euler_rad_to_quat
from sara_sim.core.types import ActuatorCmd, FSMState, VehicleState, VehicleState3DOF
from sara_sim.gnc.commands import generate_command_stubs
from sara_sim.physics import (
    EnvironmentModel,
    Plant3DOF,
    analyze_stl_hull,
    apply_cad_hull_to_vehicle,
)
from sara_sim.planning import CubicSpline3D, mirror_mission_turn_direction
from sara_sim.simulation import SimulationRunner, evaluate_mission
from sara_sim.simulation.runner import _ideal_estimated_state, _ideal_sensor_frame
from sara_sim.telemetry import TelemetryRow, load_telemetry_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"

app = FastAPI(
    title="SARA 3D PathPlanner & Underwater AUV Simulator API",
    version="0.2.0",
    description="TEKNOFEST 2027 6-DOF/3-DOF SIL simulation, spline validation, and log replay API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC 8259 JSON encoding."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_id(raw_id: str) -> str:
    cleaned = Path(raw_id).name
    if cleaned != raw_id or ".." in raw_id or "/" in raw_id or "\\" in raw_id:
        raise HTTPException(status_code=400, detail=f"Invalid identifier: {raw_id}")
    return cleaned


def _find_config_file(subdir: str, item_id: str, exts: tuple[str, ...]) -> Path:
    safe = _safe_id(item_id)
    folder = CONFIGS_DIR / subdir
    for ext in exts:
        cand = folder / f"{safe}{ext}"
        if cand.exists():
            return cand
    raise HTTPException(status_code=404, detail=f"{subdir}/{safe} not found.")


def _serialize_evaluation(ev: Any) -> dict[str, Any] | None:
    if ev is None:
        return None
    d = asdict(ev)
    d["abort_fault"] = ev.abort_fault.value
    return _sanitize_json(d)


SCORED_MISSION_TYPES = {"T1", "T2", "Z1-A", "Z1-B", "Z1", "Z2"}


def _apply_vehicle_overrides(
    vehicle: VehicleConfig,
    overrides: VehicleOverridesDTO | None,
    fin_layout: str | None = None,
) -> VehicleConfig:
    """Apply validated GUI vehicle/rocket overrides cleanly without mutating the base config."""
    v_dict = vehicle.model_dump()
    if fin_layout is not None:
        v_dict["fins"]["layout"] = fin_layout
    if overrides is not None:
        if overrides.dry_mass_kg is not None:
            v_dict["mass_properties"]["dry_mass_kg"] = overrides.dry_mass_kg
        if overrides.trim_mass_offset_kg is not None:
            v_dict["mass_properties"]["trim_mass_offset_kg"] = overrides.trim_mass_offset_kg
        if overrides.cg_x_m is not None:
            rcg = list(v_dict["mass_properties"]["r_cg_b_m"])
            rcg[0] = overrides.cg_x_m
            v_dict["mass_properties"]["r_cg_b_m"] = tuple(rcg)
        if overrides.cb_z_m is not None:
            rcb = list(v_dict["mass_properties"]["r_cb_b_m"])
            rcb[2] = overrides.cb_z_m
            v_dict["mass_properties"]["r_cb_b_m"] = tuple(rcb)
        if overrides.length_m is not None:
            v_dict["geometry"]["length_m"] = overrides.length_m
            v_dict["geometry"]["cg_from_nose_m"] = min(
                v_dict["geometry"]["cg_from_nose_m"], 0.49 * overrides.length_m
            )
        if overrides.max_diameter_m is not None:
            v_dict["geometry"]["max_diameter_m"] = overrides.max_diameter_m
            v_dict["geometry"]["enclosing_diameter_m"] = max(
                v_dict["geometry"]["enclosing_diameter_m"], overrides.max_diameter_m
            )
        if overrides.displaced_volume_m3 is not None:
            v_dict["geometry"]["displaced_volume_m3"] = overrides.displaced_volume_m3
        if overrides.drag_scale is not None:
            v_dict["hydrodynamics"]["drag_scale"] = overrides.drag_scale
        if overrides.fin_effectiveness_scale is not None:
            v_dict["fins"]["effectiveness_scale"] = overrides.fin_effectiveness_scale
        if overrides.max_rpm is not None:
            v_dict["propulsion"]["max_rpm"] = overrides.max_rpm
        if overrides.max_shaft_power_w is not None:
            v_dict["propulsion"]["max_shaft_power_w"] = overrides.max_shaft_power_w
        if overrides.rocket_mass_kg is not None:
            v_dict["payload"]["rocket_mass_kg"] = overrides.rocket_mass_kg
        if overrides.rocket_exit_speed_mps is not None:
            v_dict["payload"]["rocket_exit_speed_mps"] = overrides.rocket_exit_speed_mps
    try:
        return VehicleConfig.model_validate(v_dict)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid vehicle parameters: {exc}") from exc


def _prepare_simulation(req: SimulateRequest) -> tuple[SimulationRunner, Any]:
    veh_path = _find_config_file("vehicles", req.vehicle_id, (".yaml", ".yml", ".json"))
    vehicle = load_vehicle_config(veh_path)
    vehicle = _apply_vehicle_overrides(vehicle, req.vehicle_overrides, req.fin_layout)

    preset = req.arena_preset or req.mission.arena_preset
    rules_path = _find_config_file("competition_rules", preset, (".json", ".yaml", ".yml"))
    rules = load_competition_rules(rules_path)
    if req.strict_literal_table:
        rules = rules.model_copy(update={"strict_literal_table": True})

    env_dict = req.mission.environment.model_dump()
    env_dict["water_density_kg_m3"] = rules.arena.water_density_kg_m3
    env_dict["water_depth_m"] = rules.arena.seabed_depth_m
    if req.current_ned_mps is not None and any(abs(v) > 1e-9 for v in req.current_ned_mps):
        env_dict["enable_current"] = True
        env_dict["constant_current_ned_mps"] = req.current_ned_mps
    if req.wind_ned_mps is not None and any(abs(v) > 1e-9 for v in req.wind_ned_mps):
        env_dict["wind_ned_mps"] = req.wind_ned_mps
    if req.enable_waves:
        env_dict["enable_waves"] = True
        env_dict["wave_model"] = req.wave_model
        env_dict["significant_wave_height_m"] = req.significant_wave_height_m
        env_dict["wave_amplitude_m"] = max(float(env_dict.get("wave_amplitude_m", 0.0)), 0.12)
    env_cfg = EnvironmentConfig.model_validate(env_dict)

    sensor_cfg = None
    if not req.perfect_state:
        s_path = _find_config_file("sensors", req.sensor_suite_id, (".yaml", ".yml", ".json"))
        sensor_cfg = load_sensor_suite_config(s_path)

    runner = SimulationRunner(
        vehicle=vehicle,
        mission=req.mission,
        rules=rules,
        environment_config=env_cfg,
        perfect_state=req.perfect_state,
        sensor_suite_config=sensor_cfg,
        seed=req.seed,
    )
    return (runner, vehicle)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.get("/api/presets", response_model=PresetsResponse)
def list_presets() -> PresetsResponse:
    def _stems(subdir: str, exts: set[str]) -> list[str]:
        folder = CONFIGS_DIR / subdir
        if not folder.exists():
            return []
        return sorted(p.stem for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)

    return PresetsResponse(
        missions=_stems("missions", {".json", ".yaml", ".yml"}),
        vehicles=_stems("vehicles", {".yaml", ".yml", ".json"}),
        rules=_stems("competition_rules", {".json", ".yaml", ".yml"}),
        sensors=_stems("sensors", {".yaml", ".yml", ".json"}),
        log_mappings=_stems("log_mappings", {".yaml", ".yml", ".json"}),
    )


@app.get("/api/rules/{preset_id}")
def get_rules(preset_id: str) -> dict[str, Any]:
    path = _find_config_file("competition_rules", preset_id, (".json", ".yaml", ".yml"))
    return load_competition_rules(path).model_dump()


@app.get("/api/vehicles/{vehicle_id}")
def get_vehicle(vehicle_id: str) -> dict[str, Any]:
    path = _find_config_file("vehicles", vehicle_id, (".yaml", ".yml", ".json"))
    return load_vehicle_config(path).model_dump()


@app.post("/api/vehicles/import-stl")
async def import_vehicle_stl(
    file: Annotated[UploadFile, File(...)],
    base_vehicle_id: Annotated[str, Form()] = "default_sara",
    vehicle_id: Annotated[str, Form()] = "sara_cad_hull",
    n_stations: Annotated[int, Form()] = 21,
) -> dict[str, Any]:
    """Slice an uploaded binary/ASCII .STL CAD hull and extract exact SARA hydrostatics."""
    raw = await file.read()
    base = load_vehicle_config(
        _find_config_file("vehicles", base_vehicle_id, (".yaml", ".yml", ".json"))
    )
    try:
        cad = analyze_stl_hull(raw, n_stations=n_stations)
        veh = apply_cad_hull_to_vehicle(base, cad, vehicle_id=_safe_id(vehicle_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _sanitize_json(
        {
            "filename": file.filename or "hull.stl",
            "analysis": asdict(cad),
            "vehicle": veh.model_dump(mode="json"),
        }
    )


@app.post("/api/vehicles/{vehicle_id}")
def save_vehicle(vehicle_id: str, req: SaveVehicleRequest) -> dict[str, Any]:
    path = _find_config_file("vehicles", vehicle_id, (".yaml", ".yml", ".json"))
    base = load_vehicle_config(path)
    updated = _apply_vehicle_overrides(base, req.vehicle_overrides, req.fin_layout)
    out_path = CONFIGS_DIR / "vehicles" / f"{_safe_id(vehicle_id)}.yaml"
    out_path.write_text(
        yaml.safe_dump(updated.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    return {"saved": True, "vehicle_id": updated.vehicle_id, "vehicle": updated.model_dump()}


@app.get("/api/missions/{mission_id}")
def get_mission(mission_id: str) -> dict[str, Any]:
    path = _find_config_file("missions", mission_id, (".json", ".yaml", ".yml"))
    return load_mission_config(path).model_dump()


@app.post("/api/missions/mirror")
def mirror_mission(req: MirrorMissionRequest) -> dict[str, Any]:
    mirrored = mirror_mission_turn_direction(req.mission, req.target_direction)
    return mirrored.model_dump()


@app.post("/api/missions/codegen", response_model=CodegenResponse)
def generate_mission_code(req: CodegenRequest) -> CodegenResponse:
    """Export PathPlanner-style external Python/C++ command handler stubs for mission markers."""
    filename, count, code = generate_command_stubs(req.mission, language=req.language)
    return CodegenResponse(
        language=req.language,
        filename=filename,
        command_count=count,
        code=code,
    )


@app.post("/api/missions/{mission_id}")
def save_mission(mission_id: str, mission: MissionConfig) -> dict[str, Any]:
    safe = _safe_id(mission_id)
    out_path = CONFIGS_DIR / "missions" / f"{safe}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    updated = mission.model_copy(update={"mission_id": safe})
    out_path.write_text(json.dumps(updated.model_dump(), indent=2), encoding="utf-8")
    return {"saved": True, "mission_id": safe, "path": str(out_path)}


@app.post("/api/spline/evaluate", response_model=SplineEvaluateResponse)
def evaluate_spline(req: SplineEvaluateRequest) -> SplineEvaluateResponse:
    veh = load_vehicle_config(
        _find_config_file("vehicles", req.vehicle_id, (".yaml", ".yml", ".json"))
    )
    rules = load_competition_rules(
        _find_config_file("competition_rules", req.arena_preset, (".json", ".yaml", ".yml"))
    )
    spline = CubicSpline3D(req.waypoints)
    report = spline.validate_feasibility(
        veh.limits, arena=rules.arena, sample_step_m=req.sample_step_m
    )

    # Map violation kinds by arc-length sample so the 3D spline can heat-color violations per vertex
    viol_by_s: dict[int, list[str]] = {}
    for v in report.violations:
        key = round(v.s_m * 100)
        viol_by_s.setdefault(key, []).append(v.kind)

    samples = spline.sample_uniform(step_m=req.sample_step_m)
    pts: list[SplinePointDTO] = []
    for smp in samples:
        key = round(smp.s_m * 100)
        pts.append(
            SplinePointDTO(
                s_m=smp.s_m,
                x_m=float(smp.pos_ned_m[0]),
                y_m=float(smp.pos_ned_m[1]),
                z_m=float(smp.pos_ned_m[2]),
                heading_deg=math.degrees(smp.heading_rad),
                pitch_deg=math.degrees(smp.pitch_rad),
                curvature_1_m=smp.curvature_1_m,
                target_speed_mps=smp.target_speed_mps,
                violation_kinds=viol_by_s.get(key, []),
            )
        )

    return SplineEvaluateResponse(
        feasible=report.feasible,
        total_length_m=report.total_length_m,
        max_curvature_1_m=report.max_curvature_1_m,
        min_turn_radius_m=(
            report.min_turn_radius_m if math.isfinite(report.min_turn_radius_m) else None
        ),
        max_abs_pitch_deg=report.max_abs_pitch_deg,
        min_depth_m=report.min_depth_m,
        max_depth_m=report.max_depth_m,
        violation_count=len(report.violations),
        violations=[asdict(v) for v in report.violations],
        points=pts,
    )


@app.post("/api/simulate", response_model=SimulateResponse)
async def simulate_mission(req: SimulateRequest) -> SimulateResponse:
    def _exec() -> SimulateResponse:
        runner, vehicle = _prepare_simulation(req)
        res = runner.run(run_id=req.run_id)
        stride = req.frame_stride
        # Keep every stride-th frame plus always include the final frame
        selected = res.telemetry[::stride]
        if res.telemetry and selected[-1] is not res.telemetry[-1]:
            selected.append(res.telemetry[-1])

        frames = [_sanitize_json(asdict(r)) for r in selected]
        events = [
            {
                "time_s": ev.time_s,
                "code": ev.code,
                "detail": ev.detail,
                "fault": ev.fault.value,
                "action_taken": ev.action_taken,
            }
            for ev in res.events
        ]
        return SimulateResponse(
            run_id=res.run_id,
            mission_id=res.mission_id,
            mission_type=res.mission_type,
            vehicle_id=res.vehicle_id,
            fin_layout=vehicle.fins.layout,
            metadata=_sanitize_json(res.metadata),
            evaluation=_serialize_evaluation(res.evaluation),
            events=events,
            frames=frames,
        )

    return await asyncio.to_thread(_exec)


@app.post("/api/analytics/e2")
async def analytics_e2(req: E2AnalyticsRequest) -> dict[str, Any]:
    """Run in-memory TEKNOFEST E2 3-DOF trim, pole-zero stability, step & ascent analytics."""

    def _exec() -> dict[str, Any]:
        veh_path = _find_config_file("vehicles", req.vehicle_id, (".yaml", ".yml", ".json"))
        vehicle = _apply_vehicle_overrides(
            load_vehicle_config(veh_path), req.vehicle_overrides, req.fin_layout
        )
        rho = req.water_density_kg_m3
        speeds = [0.8, 1.2, 1.5, 2.0, 2.5, 3.0]
        trim_points = [
            solve_level_trim_3dof(vehicle, spd, water_density_kg_m3=rho) for spd in speeds
        ]

        eig_map: dict[str, list[dict[str, float]]] = {}
        all_stable = True
        for spd in (1.5, 2.5):
            tp = solve_level_trim_3dof(vehicle, spd, water_density_kg_m3=rho)
            _, eigs = compute_longitudinal_eigenvalues(vehicle, tp, water_density_kg_m3=rho)
            if any(float(np.real(ev)) >= 0.0 for ev in eigs):
                all_stable = False
            eig_map[f"{spd:.1f}_mps"] = [
                {
                    "real": float(np.real(ev)),
                    "imag": float(np.imag(ev)),
                    "damping_ratio": (float(-np.real(ev) / abs(ev)) if abs(ev) > 1e-12 else 1.0),
                    "omega_n_rad_s": float(abs(ev)),
                }
                for ev in eigs
            ]

        # Open-loop +5 deg elevator step response from 1.5 m/s trim
        tp_c = solve_level_trim_3dof(vehicle, 1.5, water_density_kg_m3=rho)
        p_step = Plant3DOF(
            vehicle, environment=EnvironmentModel(EnvironmentConfig(water_density_kg_m3=rho))
        )
        p_step.reset(prop_rpm=tp_c.prop_rpm, elevator_rad=math.radians(tp_c.elevator_deg))
        st = VehicleState3DOF(
            time_s=0.0,
            x_m=0.0,
            z_m=3.0,
            theta_rad=math.radians(tp_c.pitch_deg),
            u_mps=tp_c.u_body_mps,
            w_mps=tp_c.w_body_mps,
            q_rad_s=0.0,
        )
        dt = 0.005
        step_t: list[float] = []
        step_pitch: list[float] = []
        step_depth: list[float] = []
        for k in range(1000):
            elev_cmd = math.radians(tp_c.elevator_deg + (5.0 if st.time_s >= 0.5 else 0.0))
            st, _, _, _ = p_step.step(st, tp_c.prop_rpm, elev_cmd, dt)
            if k % 8 == 0:
                step_t.append(round(st.time_s, 3))
                step_pitch.append(round(st.theta_deg, 3))
                step_depth.append(round(st.z_m, 3))

        # Closed-loop strict 3-DOF T2 dive-to-3 m + +30 deg ascent verification profile
        p_t2 = Plant3DOF(
            vehicle, environment=EnvironmentModel(EnvironmentConfig(water_density_kg_m3=rho))
        )
        p_t2.reset(prop_rpm=1800.0, elevator_rad=0.0)
        st2 = VehicleState3DOF(time_s=0.0, x_m=10.0, z_m=2.0, u_mps=1.8)
        t2_x: list[float] = []
        t2_z: list[float] = []
        t2_p: list[float] = []
        ascent_started = False
        t_ascent = 0.0
        breach_t: float | None = None
        breach_pitch = 0.0
        pitch_int = 0.0
        max_z = 2.0
        for k in range(3600):
            if not ascent_started and st2.x_m >= 35.0 and st2.z_m >= 2.95:
                ascent_started = True
                t_ascent = st2.time_s
            if ascent_started:
                theta_d = math.radians(30.0)
                rpm_cmd = 2650.0
            else:
                z_tgt = 2.0 if st2.x_m < 29.0 else 3.05
                theta_d = float(
                    np.clip(
                        math.atan2(st2.z_m - z_tgt, 3.0), math.radians(-22.0), math.radians(22.0)
                    )
                )
                rpm_cmd = 2100.0
            p_err = theta_d - st2.theta_rad
            pitch_int = float(np.clip(pitch_int + p_err * dt, -0.3, 0.3))
            elev = float(
                np.clip(
                    1.6 * p_err + 0.3 * pitch_int - 0.55 * st2.q_rad_s,
                    math.radians(-25.0),
                    math.radians(25.0),
                )
            )
            st2, _, _, _ = p_t2.step(st2, rpm_cmd, elev, dt)
            max_z = max(max_z, st2.z_m)
            if k % 12 == 0:
                t2_x.append(round(st2.x_m, 3))
                t2_z.append(round(st2.z_m, 3))
                t2_p.append(round(st2.theta_deg, 2))
            if ascent_started and breach_t is None and st2.z_m <= 0.25:
                breach_t = st2.time_s
                breach_pitch = st2.theta_deg
                break

        return _sanitize_json(
            {
                "vehicle_id": vehicle.vehicle_id,
                "fin_layout": vehicle.fins.layout,
                "water_density_kg_m3": rho,
                "all_open_loop_stable": all_stable,
                "step_peak_pitch_deg": max(step_pitch) if step_pitch else 0.0,
                "t2_3dof_max_depth_m": max_z,
                "t2_3dof_breach_pitch_deg": breach_pitch,
                "t2_3dof_ascent_time_s": (breach_t - t_ascent) if breach_t is not None else None,
                "trim_points": [asdict(tp) for tp in trim_points],
                "eigenvalues_by_speed": eig_map,
                "step_series": {"time_s": step_t, "pitch_deg": step_pitch, "depth_m": step_depth},
                "t2_ascent_series": {"x_m": t2_x, "z_m": t2_z, "pitch_deg": t2_p},
            }
        )

    return await asyncio.to_thread(_exec)


@app.post("/api/analytics/e5")
async def analytics_e5(req: E5AnalyticsRequest) -> dict[str, Any]:
    """Run parallel TEKNOFEST E5 OAT parametric sensitivity sweep and return JSON report."""

    def _exec() -> dict[str, Any]:
        veh_path = _find_config_file("vehicles", req.vehicle_id, (".yaml", ".yml", ".json"))
        vehicle = _apply_vehicle_overrides(
            load_vehicle_config(veh_path), req.vehicle_overrides, req.fin_layout
        )
        preset = req.arena_preset or req.mission.arena_preset
        rules = load_competition_rules(
            _find_config_file("competition_rules", preset, (".json", ".yaml", ".yml"))
        )
        sensor_cfg = (
            load_sensor_suite_config(
                _find_config_file("sensors", req.sensor_suite_id, (".yaml", ".yml", ".json"))
            )
            if not req.perfect_state
            else None
        )
        params = req.parameters or {
            "net_buoyancy_delta_n": (-1.5, 2.5),
            "drag_scale": (0.85, 1.20),
            "fin_effectiveness_scale": (0.80, 1.20),
            "current_speed_mps": (0.0, 0.14),
        }
        workers = max(1, min(4, os.cpu_count() or 2))
        max_possible = (
            100
            if req.mission.mission_type == "Z1-A"
            else (200 if req.mission.mission_type == "Z1-B" else 300)
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_e5_sweep(
                vehicle=vehicle,
                mission=req.mission,
                rules=rules,
                output_dir=tmpdir,
                parameters=params,
                mode="oat",
                lhs_samples=0,
                sensor_cfg=sensor_cfg,
                perfect_state=req.perfect_state,
                seed=req.seed,
                workers=workers,
                sweep_id=f"gui_e5_{req.mission.mission_id}",
            )
        return _sanitize_json(
            {
                "sweep_id": report.sweep_id,
                "mode": report.mode,
                "n_runs": report.n_runs,
                "pass_rate": report.pass_rate,
                "mean_score": report.mean_score,
                "min_score": report.min_score,
                "max_score": report.max_score,
                "max_possible_score": max_possible,
                "oat_sensitivity": report.oat_sensitivity,
                "records": [asdict(r) for r in report.records],
            }
        )

    return await asyncio.to_thread(_exec)


@app.post("/api/logs/import", response_model=ImportedLogResponse)
async def import_real_log(
    file: Annotated[UploadFile, File(...)],
    mapping_id: Annotated[str | None, Form()] = None,
    frame_stride: Annotated[int, Form()] = 1,
) -> ImportedLogResponse:
    raw_bytes = await file.read()
    mapping_path: Path | None = None
    if mapping_id:
        mapping_path = _find_config_file("log_mappings", mapping_id, (".yaml", ".yml", ".json"))

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_tmp = Path(tmpdir) / (file.filename or "uploaded_log.csv")
        csv_tmp.write_bytes(raw_bytes)
        try:
            imported = load_telemetry_csv(csv_tmp, mapping_path=mapping_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse CSV log: {exc}") from exc

    stride = max(1, int(frame_stride))
    selected = imported.rows[::stride]
    if imported.rows and selected[-1] is not imported.rows[-1]:
        selected.append(imported.rows[-1])

    frames = [_sanitize_json(asdict(r)) for r in selected]
    return ImportedLogResponse(
        filename=file.filename or "uploaded_log.csv",
        metadata=imported.metadata,
        mapped_fields=sorted(imported.mapped_fields),
        frame_count=len(frames),
        frames=frames,
    )


@app.websocket("/api/ws/simulate")
async def websocket_live_simulate(ws: WebSocket) -> None:
    """Live step-by-step SIL streaming endpoint with pause/resume/stop control."""
    await ws.accept()
    try:
        init_msg = await ws.receive_json()
        req = SimulateRequest.model_validate(init_msg)
        step_delay_s = max(0.0, float(init_msg.get("step_delay_ms", 0.0)) / 1000.0)
        runner, _ = _prepare_simulation(req)

        runner.plant.reset(env_seed=runner.seed)
        runner.gnc.reset(start_active=True)
        wp0 = runner.mission.waypoints[0]
        state = VehicleState(
            time_s=0.0,
            pos_ned_m=np.array([wp0.x_m, wp0.y_m, wp0.z_m], dtype=np.float64),
            quat_b_to_n=euler_rad_to_quat(0.0, 0.0, np.radians(wp0.heading_deg)),
        )
        if runner.sensor_suite is not None and hasattr(runner.sensor_suite, "reset"):
            runner.sensor_suite.reset(seed=runner.seed)
        if runner.estimator is not None and hasattr(runner.estimator, "reset"):
            runner.estimator.reset(
                initial_pos_ned_m=state.pos_ned_m,
                initial_euler_rad=np.array(state.euler_rad),
            )

        max_t = runner.mission.safety_limits.max_duration_s + 25.0
        n_steps = round(max_t / runner.dt_sim_s)
        current_cmd = ActuatorCmd()
        payload_state = runner.plant.payload.state
        rows: list[TelemetryRow] = []
        complete_time_s: float | None = None
        paused = False

        for step_idx in range(n_steps):
            # Poll control commands without blocking physics
            try:
                ctrl_msg = await asyncio.wait_for(ws.receive_json(), timeout=0.0001)
                action = ctrl_msg.get("action")
                if action == "pause":
                    paused = True
                elif action == "resume":
                    paused = False
                elif action == "stop":
                    break
            except TimeoutError:
                pass

            while paused:
                ctrl_msg = await ws.receive_json()
                action = ctrl_msg.get("action")
                if action == "resume":
                    paused = False
                elif action == "stop":
                    paused = False
                    step_idx = n_steps
                    break
            if step_idx >= n_steps:
                break

            if step_idx % runner.ctrl_stride == 0:
                env_now = runner.env_model.sample(state.pos_ned_m, state.time_s)
                deriv_now, mats = runner.plant.state_derivative(state, env_state=env_now)
                accel_true = deriv_now[7:10] + np.cross(state.omega_body_rad_s, state.vel_body_mps)

                if runner.sensor_suite is not None and not runner.perfect_state:
                    sensor_frame = runner.sensor_suite.sample(
                        state=state,
                        act_rpm=runner.plant.actuators.prop_rpm,
                        payload=payload_state,
                        dt_s=runner.dt_ctrl_s,
                        vehicle=runner.vehicle,
                        environment=env_now,
                        accel_body_true_mps2=accel_true,
                    )
                else:
                    sensor_frame = _ideal_sensor_frame(
                        state, runner.plant.actuators.prop_rpm, payload_state
                    )

                est_state = (
                    _ideal_estimated_state(state)
                    if (runner.perfect_state or runner.estimator is None)
                    else runner.estimator.step(sensor_frame, runner.dt_ctrl_s)
                )
                gnc_out = runner.gnc.step(sensor_frame, est_state, runner.dt_ctrl_s)
                current_cmd = gnc_out.cmd

                row = TelemetryRow.from_step(
                    state=state,
                    sensor=sensor_frame,
                    est=est_state,
                    gnc_out=gnc_out,
                    act=mats.actuator_state,
                    payload=payload_state,
                    submergence_frac=mats.surface.volume_fraction,
                )
                rows.append(row)

                if (len(rows) - 1) % req.frame_stride == 0:
                    await ws.send_json({"type": "frame", "frame": _sanitize_json(asdict(row))})
                    if step_delay_s > 0.0:
                        await asyncio.sleep(step_delay_s)

                if gnc_out.fsm_state in {FSMState.COMPLETE, FSMState.ABORT_FAILSAFE}:
                    if complete_time_s is None:
                        complete_time_s = state.time_s
                    rf = payload_state.rocket_flight
                    if (state.time_s - complete_time_s >= 3.0) and not (rf and not rf.impacted):
                        break

            state, _, payload_state, _ = runner.plant.step(state, current_cmd, runner.dt_sim_s)

        rho = runner.env_model.config.water_density_kg_m3
        f_net = (
            rho * GRAVITY_MPS2 * runner.vehicle.geometry.displaced_volume_m3
            - runner.vehicle.mass_properties.total_mass_kg * GRAVITY_MPS2
        )
        ev = (
            evaluate_mission(runner.mission.mission_type, rows, runner.rules, net_buoyancy_n=f_net)
            if runner.mission.mission_type in SCORED_MISSION_TYPES
            else None
        )
        await ws.send_json(
            {"type": "complete", "evaluation": _serialize_evaluation(ev), "total_frames": len(rows)}
        )
    except WebSocketDisconnect:
        return


# ---------------------------------------------------------------------------
# Live 3D HIL Broadcast Hub
# ---------------------------------------------------------------------------

_HIL_WATCHERS: set[WebSocket] = set()


@app.post("/api/hil/push")
async def push_hil_event(payload: dict[str, Any]) -> dict[str, int]:
    """Receive live HIL frames from ``sara-sim hil --gui-url`` and broadcast to 3D watchers."""
    dead: list[WebSocket] = []
    clean = _sanitize_json(payload)
    for ws in list(_HIL_WATCHERS):
        try:
            await ws.send_json(clean)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _HIL_WATCHERS.discard(ws)
    return {"watchers": len(_HIL_WATCHERS)}


@app.websocket("/api/ws/hil/watch")
async def ws_watch_hil(ws: WebSocket) -> None:
    """Stream live Hardware-in-the-Loop (HIL) frames directly into the 3D Web GUI."""
    await ws.accept()
    _HIL_WATCHERS.add(ws)
    try:
        await ws.send_json({"type": "connected", "watchers": len(_HIL_WATCHERS)})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _HIL_WATCHERS.discard(ws)


def run_server() -> None:
    """Entrypoint for ``sara-api`` launching Uvicorn on localhost:8000."""
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
