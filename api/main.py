"""FastAPI REST & WebSocket service powering the SARA 3D Mission Editor and SIL simulator."""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from api.models import (
    ImportedLogResponse,
    MirrorMissionRequest,
    PresetsResponse,
    SimulateRequest,
    SimulateResponse,
    SplineEvaluateRequest,
    SplineEvaluateResponse,
    SplinePointDTO,
)
from sara_sim.config import (
    EnvironmentConfig,
    MissionConfig,
    load_competition_rules,
    load_mission_config,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.core.frames import GRAVITY_MPS2, euler_rad_to_quat
from sara_sim.core.types import ActuatorCmd, FSMState, VehicleState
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


def _prepare_simulation(req: SimulateRequest) -> tuple[SimulationRunner, Any]:
    veh_path = _find_config_file("vehicles", req.vehicle_id, (".yaml", ".yml", ".json"))
    vehicle = load_vehicle_config(veh_path)
    if req.fin_layout is not None:
        vehicle = vehicle.model_copy(
            update={"fins": vehicle.fins.model_copy(update={"layout": req.fin_layout})}
        )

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
    if req.enable_waves:
        env_dict["enable_waves"] = True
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


@app.get("/api/missions/{mission_id}")
def get_mission(mission_id: str) -> dict[str, Any]:
    path = _find_config_file("missions", mission_id, (".json", ".yaml", ".yml"))
    return load_mission_config(path).model_dump()


@app.post("/api/missions/mirror")
def mirror_mission(req: MirrorMissionRequest) -> dict[str, Any]:
    mirrored = mirror_mission_turn_direction(req.mission, req.target_direction)
    return mirrored.model_dump()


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
            if runner.mission.mission_type in {"T1", "T2"}
            else None
        )
        await ws.send_json(
            {"type": "complete", "evaluation": _serialize_evaluation(ev), "total_frames": len(rows)}
        )
    except WebSocketDisconnect:
        return


def run_server() -> None:
    """Entrypoint for ``sara-api`` launching Uvicorn on localhost:8000."""
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
