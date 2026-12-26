"""Hardware-in-the-Loop (HIL) simulation runner bridging Plant6DOF/Sensors to external boards."""

from __future__ import annotations

import contextlib
import json
import math
import queue
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sara_sim.config.schemas import (
    CompetitionRulesConfig,
    EnvironmentConfig,
    MissionConfig,
    SensorSuiteConfig,
    VehicleConfig,
)
from sara_sim.core.frames import GRAVITY_MPS2, euler_rad_to_quat
from sara_sim.core.types import (
    ActuatorCmd,
    EstimatedState,
    EventRecord,
    FaultCode,
    FSMState,
    PayloadState,
    VehicleState,
)
from sara_sim.gnc.allocation import AllocationResult
from sara_sim.gnc.controllers import ControlOutput
from sara_sim.gnc.guidance import GuidanceRef
from sara_sim.gnc.stack import GNCOutput
from sara_sim.hil.protocol import (
    ActuatorPacket,
    packet_to_actuator_cmd,
    parse_hil_line,
    sensor_frame_to_packet,
    serialize_hil_packet,
)
from sara_sim.hil.transports import HILTransport
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.plant_6dof import Plant6DOF
from sara_sim.sensors import SensorSuite
from sara_sim.simulation.rules_evaluator import MissionEvaluation, evaluate_mission
from sara_sim.telemetry.logger import TelemetryRow, write_telemetry_csv


@dataclass(slots=True)
class HILResult:
    """Complete output of a closed-loop Hardware-in-the-Loop run."""

    run_id: str
    mission_id: str
    vehicle_id: str
    telemetry: list[TelemetryRow]
    events: list[EventRecord]
    evaluation: MissionEvaluation | None
    final_state: VehicleState
    final_payload: PayloadState
    packets_sent: int
    packets_received: int
    dropped_packets: int
    mean_rtt_ms: float
    max_rtt_ms: float
    watchdog_aborted: bool
    metadata: dict[str, Any] = field(default_factory=dict)


class HILSimulationRunner:
    """200 Hz 6-DOF plant + 50 Hz sensor suite driven by an external MCU/board over HILTransport."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        mission: MissionConfig,
        rules: CompetitionRulesConfig,
        transport: HILTransport,
        sensor_suite_config: SensorSuiteConfig,
        environment_config: EnvironmentConfig | None = None,
        dt_sim_s: float = 0.005,
        dt_ctrl_s: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.vehicle = vehicle
        self.mission = mission
        self.rules = rules
        self.transport = transport
        self.dt_sim_s = dt_sim_s
        self.dt_ctrl_s = dt_ctrl_s
        self.ctrl_stride = max(1, round(dt_ctrl_s / dt_sim_s))
        self.seed = seed

        env_cfg = environment_config
        if env_cfg is None:
            env_cfg = EnvironmentConfig(
                water_density_kg_m3=rules.arena.water_density_kg_m3,
                water_depth_m=rules.arena.seabed_depth_m,
            )
        self.env_model = EnvironmentModel(env_cfg)
        self.plant = Plant6DOF(vehicle=vehicle, environment=self.env_model, dt_delay_ref_s=dt_sim_s)
        self.sensor_suite = SensorSuite(sensor_suite_config, dt_ref_s=dt_ctrl_s, seed=seed)

    def run(
        self,
        run_id: str = "hil_run",
        max_sim_time_s: float | None = None,
        reply_timeout_s: float = 0.25,
        max_consecutive_timeouts: int = 10,
        realtime: bool = False,
        post_complete_settle_s: float = 2.0,
        csv_output_path: str | Path | None = None,
        on_frame: Callable[[TelemetryRow], None] | None = None,
    ) -> HILResult:
        """Execute closed-loop HIL run exchanging SensorPacket / ActuatorPacket at 1/dt_ctrl_s."""
        self.plant.reset(prop_rpm=0.0, env_seed=self.seed)
        self.sensor_suite.reset(seed=self.seed)

        wp0 = self.mission.waypoints[0]
        state = VehicleState(
            time_s=0.0,
            pos_ned_m=np.array([wp0.x_m, wp0.y_m, max(0.05, wp0.z_m)], dtype=np.float64),
            quat_b_to_n=euler_rad_to_quat(0.0, 0.0, np.radians(wp0.heading_deg)),
            vel_body_mps=np.array([0.25, 0.0, 0.0], dtype=np.float64),
            omega_body_rad_s=np.zeros(3, dtype=np.float64),
        )

        max_t = (
            max_sim_time_s
            if max_sim_time_s is not None
            else (self.mission.safety_limits.max_duration_s + 20.0)
        )
        n_steps = round(max_t / self.dt_sim_s)

        rows: list[TelemetryRow] = []
        events: list[EventRecord] = []
        current_cmd = ActuatorCmd()
        payload_state = self.plant.payload.state
        latest_bus_v: float | None = None
        complete_time_s: float | None = None

        seq = 0
        packets_sent = 0
        packets_received = 0
        dropped_packets = 0
        consec_timeouts = 0
        watchdog_aborted = False
        rtt_ms_samples: list[float] = []
        wall_start = time.perf_counter()

        for step_idx in range(n_steps):
            if step_idx % self.ctrl_stride == 0:
                if realtime and state.time_s > 0.0:
                    sleep_s = state.time_s - (time.perf_counter() - wall_start)
                    if sleep_s > 0.0005:
                        time.sleep(sleep_s)

                env_now = self.env_model.sample(state.pos_ned_m, state.time_s)
                deriv_now, mats = self.plant.state_derivative(state, env_state=env_now)
                accel_body_true = deriv_now[7:10] + np.cross(
                    state.omega_body_rad_s, state.vel_body_mps
                )

                sensor_frame = self.sensor_suite.sample(
                    state=state,
                    act_rpm=self.plant.actuators.prop_rpm,
                    payload=payload_state,
                    dt_s=self.dt_ctrl_s,
                    vehicle=self.vehicle,
                    environment=env_now,
                    accel_body_true_mps2=accel_body_true,
                )

                pkt_out = sensor_frame_to_packet(sensor_frame, seq=seq)
                t_send = time.perf_counter()
                self.transport.send_line(serialize_hil_packet(pkt_out))
                packets_sent += 1
                seq += 1

                reply_line = self.transport.recv_line(timeout_s=reply_timeout_s)
                t_recv = time.perf_counter()

                fsm_state = FSMState.PATH_FOLLOW
                active_fault = FaultCode.NONE
                est_pos = state.pos_ned_m.copy()
                est_vel = state.vel_body_mps.copy()
                est_euler = np.array(state.euler_rad, dtype=np.float64)
                mission_complete = False

                if reply_line is not None:
                    try:
                        parsed = parse_hil_line(reply_line)
                    except (ValueError, KeyError):
                        parsed = None
                    if isinstance(parsed, ActuatorPacket):
                        packets_received += 1
                        consec_timeouts = 0
                        rtt_ms_samples.append((t_recv - t_send) * 1000.0)
                        current_cmd = packet_to_actuator_cmd(parsed)
                        mission_complete = parsed.mission_complete
                        try:
                            fsm_state = FSMState(parsed.fsm_state)
                        except ValueError:
                            fsm_state = FSMState.PATH_FOLLOW
                        if parsed.est_pos_ned_m is not None:
                            est_pos = np.asarray(parsed.est_pos_ned_m, dtype=np.float64)
                        if parsed.est_vel_body_mps is not None:
                            est_vel = np.asarray(parsed.est_vel_body_mps, dtype=np.float64)
                        if parsed.est_euler_deg is not None:
                            est_euler = np.radians(
                                np.asarray(parsed.est_euler_deg, dtype=np.float64)
                            )
                    else:
                        dropped_packets += 1
                        consec_timeouts += 1
                else:
                    dropped_packets += 1
                    consec_timeouts += 1

                if consec_timeouts >= max_consecutive_timeouts:
                    watchdog_aborted = True
                    fsm_state = FSMState.ABORT_FAILSAFE
                    active_fault = FaultCode.SENSOR_FAULT
                    current_cmd = ActuatorCmd(emergency_cutoff=True)
                    events.append(
                        EventRecord(
                            time_s=state.time_s,
                            code="HIL_WATCHDOG_ABORT",
                            detail=f"{consec_timeouts} consecutive HIL timeouts.",
                            fault=FaultCode.SENSOR_FAULT,
                            action_taken="EMERGENCY_CUTOFF",
                        )
                    )

                est_state = EstimatedState(
                    time_s=state.time_s,
                    pos_ned_m=est_pos,
                    vel_body_mps=est_vel,
                    euler_rad=est_euler,
                    omega_body_rad_s=state.omega_body_rad_s.copy(),
                    healthy=not watchdog_aborted,
                )
                max_fin_rad = float(np.radians(self.vehicle.fins.max_deflection_deg))
                max_cmd_rad = float(np.max(np.abs(current_cmd.fin_deflections_cmd_rad)))
                gnc_out = GNCOutput(
                    cmd=current_cmd,
                    guidance_ref=GuidanceRef(
                        u_ref_mps=self.vehicle.limits.u_cruise_mps,
                        psi_d_rad=float(est_euler[2]),
                        theta_d_rad=float(est_euler[1]),
                        z_ref_m=float(state.depth_m),
                        cross_track_err_m=0.0,
                        depth_err_m=0.0,
                        path_progress_s_m=0.0,
                        path_heading_rad=float(est_euler[2]),
                        path_pitch_rad=float(est_euler[1]),
                        path_pos_ned_m=state.pos_ned_m.copy(),
                    ),
                    control_output=ControlOutput(
                        prop_rpm_cmd=current_cmd.prop_rpm_cmd,
                        allocation=AllocationResult(
                            fin_deflections_cmd_rad=current_cmd.fin_deflections_cmd_rad.copy(),
                            saturated=max_cmd_rad >= max_fin_rad - 1e-6,
                            saturation_ratio=max_cmd_rad / max(max_fin_rad, 1e-6),
                            yaw_scale_applied=1.0,
                        ),
                        u_roll_virt_rad=0.0,
                        u_pitch_virt_rad=0.0,
                        u_yaw_virt_rad=0.0,
                        q_gain_scale=1.0,
                    ),
                    fsm_state=fsm_state,
                    active_fault=active_fault,
                    events=[],
                )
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
                if on_frame is not None:
                    on_frame(row)

                if (
                    mission_complete
                    or watchdog_aborted
                    or fsm_state in {FSMState.COMPLETE, FSMState.ABORT_FAILSAFE}
                ):
                    if complete_time_s is None:
                        complete_time_s = state.time_s
                    rf = payload_state.rocket_flight
                    rocket_still_flying = rf is not None and not rf.impacted
                    if watchdog_aborted or (
                        state.time_s - complete_time_s >= post_complete_settle_s
                        and not rocket_still_flying
                    ):
                        break

                latest_bus_v = (
                    sensor_frame.battery_voltage_v if sensor_frame.battery_voltage_v > 0.0 else None
                )

            state, _, payload_state, _ = self.plant.step(
                state, current_cmd, self.dt_sim_s, bus_voltage_v=latest_bus_v
            )

        rho = self.env_model.config.water_density_kg_m3
        f_net = (
            rho * GRAVITY_MPS2 * self.vehicle.geometry.displaced_volume_m3
            - self.vehicle.mass_properties.total_mass_kg * GRAVITY_MPS2
        )
        evaluation = (
            evaluate_mission(
                mission_type=self.mission.mission_type,
                rows=rows,
                rules=self.rules,
                net_buoyancy_n=f_net,
            )
            if self.mission.mission_type in {"T1", "T2", "Z1-A", "Z1-B", "Z1", "Z2"}
            else None
        )

        mean_rtt = float(np.mean(rtt_ms_samples)) if rtt_ms_samples else 0.0
        max_rtt = float(np.max(rtt_ms_samples)) if rtt_ms_samples else 0.0
        metadata = {
            "schema_version": "1.0.0",
            "mode": "HIL",
            "run_id": run_id,
            "mission_id": self.mission.mission_id,
            "vehicle_id": self.vehicle.vehicle_id,
            "packets_sent": packets_sent,
            "packets_received": packets_received,
            "dropped_packets": dropped_packets,
            "mean_rtt_ms": round(mean_rtt, 3),
            "max_rtt_ms": round(max_rtt, 3),
            "watchdog_aborted": watchdog_aborted,
        }
        if csv_output_path is not None:
            write_telemetry_csv(csv_output_path, rows, metadata=metadata, events=events)

        return HILResult(
            run_id=run_id,
            mission_id=self.mission.mission_id,
            vehicle_id=self.vehicle.vehicle_id,
            telemetry=rows,
            events=events,
            evaluation=evaluation,
            final_state=state,
            final_payload=payload_state,
            packets_sent=packets_sent,
            packets_received=packets_received,
            dropped_packets=dropped_packets,
            mean_rtt_ms=mean_rtt,
            max_rtt_ms=max_rtt,
            watchdog_aborted=watchdog_aborted,
            metadata=metadata,
        )


def _clean_json_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}


class GuiHilStreamPublisher:
    """Non-blocking background HTTP streamer pushing live HIL frames to the 3D Web GUI."""

    def __init__(self, gui_api_url: str, frame_stride: int = 2) -> None:
        self._url = gui_api_url.rstrip("/") + "/api/hil/push"
        self._stride = max(1, int(frame_stride))
        self._count = 0
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=64)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _post(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with contextlib.suppress(Exception), urllib.request.urlopen(req, timeout=0.35):
            pass

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            self._post(item)

    def push_reset(self, mission_id: str, vehicle_id: str) -> None:
        self._count = 0
        with contextlib.suppress(queue.Full):
            self._q.put_nowait(
                {"type": "reset", "mission_id": mission_id, "vehicle_id": vehicle_id}
            )

    def push_frame(self, row: TelemetryRow) -> None:
        idx = self._count
        self._count += 1
        if idx % self._stride != 0:
            return
        with contextlib.suppress(queue.Full):
            self._q.put_nowait({"type": "frame", "frame": _clean_json_dict(asdict(row))})

    def push_complete(self, summary: dict[str, Any]) -> None:
        with contextlib.suppress(queue.Full):
            self._q.put({"type": "complete", "summary": summary}, timeout=0.5)

    def close(self) -> None:
        with contextlib.suppress(queue.Full):
            self._q.put(None, timeout=0.5)
        self._thread.join(timeout=1.5)
