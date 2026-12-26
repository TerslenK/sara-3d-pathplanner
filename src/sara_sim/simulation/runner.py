"""Deterministic multi-rate SIL simulation runner (200 Hz physics / 50 Hz GNC & logging)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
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
    FSMState,
    PayloadState,
    SensorFrame,
    VehicleState,
)
from sara_sim.gnc.commands import NamedCommandRegistry
from sara_sim.gnc.controllers import ControllerGains
from sara_sim.gnc.estimator import ErrorStateEKF
from sara_sim.gnc.guidance import ILOS3DGains
from sara_sim.gnc.stack import GNCStack
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.plant_6dof import Plant6DOF
from sara_sim.planning.mission import MissionPlan
from sara_sim.sensors import SensorSuite
from sara_sim.simulation.rules_evaluator import MissionEvaluation, evaluate_mission
from sara_sim.telemetry.logger import TelemetryRow, write_telemetry_csv


@dataclass(slots=True)
class SimulationResult:
    """Complete deterministic SIL simulation output."""

    run_id: str
    mission_id: str
    mission_type: str
    vehicle_id: str
    seed: int
    telemetry: list[TelemetryRow]
    events: list[EventRecord]
    evaluation: MissionEvaluation | None
    final_state: VehicleState
    final_payload: PayloadState
    metadata: dict[str, Any] = field(default_factory=dict)


def _ideal_sensor_frame(
    state: VehicleState,
    prop_rpm: float,
    payload: PayloadState,
) -> SensorFrame:
    """Construct noise-free SensorFrame for perfect_state=True SIL verification."""
    roll, pitch, yaw = state.euler_rad
    return SensorFrame(
        time_s=state.time_s,
        accel_body_mps2=np.zeros(3, dtype=np.float64),
        gyro_body_rad_s=state.omega_body_rad_s.copy(),
        mag_body_ut=np.zeros(3, dtype=np.float64),
        ahrs_euler_rad=np.array([roll, pitch, yaw], dtype=np.float64),
        depth_m=state.depth_m,
        prop_rpm_meas=prop_rpm,
        surge_speed_meas_mps=float(state.vel_body_mps[0]),
        leak_detected=False,
        battery_voltage_v=16.4,
        battery_current_a=8.0,
        hatch_limit_switch_open=payload.hatch_fully_open,
        rocket_separated_switch=not payload.rocket_attached,
        sensor_healthy=True,
    )


def _ideal_estimated_state(state: VehicleState) -> EstimatedState:
    """Ground-truth state estimate bypass when perfect_state=True."""
    roll, pitch, yaw = state.euler_rad
    return EstimatedState(
        time_s=state.time_s,
        pos_ned_m=state.pos_ned_m.copy(),
        vel_body_mps=state.vel_body_mps.copy(),
        euler_rad=np.array([roll, pitch, yaw], dtype=np.float64),
        omega_body_rad_s=state.omega_body_rad_s.copy(),
        covariance_trace=0.0,
        innovation_norm=0.0,
        healthy=True,
    )


class SimulationRunner:
    """Multi-rate deterministic 6-DOF SIL runner wiring plant, sensors/EKF, GNC & scorer."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        mission: MissionConfig,
        rules: CompetitionRulesConfig,
        environment_config: EnvironmentConfig | None = None,
        controller_gains: ControllerGains | None = None,
        guidance_gains: ILOS3DGains | None = None,
        dt_sim_s: float = 0.005,
        dt_ctrl_s: float = 0.02,
        perfect_state: bool = True,
        sensor_suite_config: SensorSuiteConfig | None = None,
        sensor_suite: SensorSuite | Any | None = None,
        estimator: ErrorStateEKF | Any | None = None,
        command_registry: NamedCommandRegistry | None = None,
        seed: int = 0,
    ) -> None:
        self.vehicle = vehicle
        self.mission = mission
        self.rules = rules
        self.dt_sim_s = dt_sim_s
        self.dt_ctrl_s = dt_ctrl_s
        self.ctrl_stride = max(1, round(dt_ctrl_s / dt_sim_s))
        self.perfect_state = perfect_state
        self.seed = seed

        if sensor_suite is not None:
            self.sensor_suite = sensor_suite
        elif sensor_suite_config is not None:
            self.sensor_suite = SensorSuite(sensor_suite_config, dt_ref_s=dt_ctrl_s, seed=seed)
        else:
            self.sensor_suite = None

        if estimator is not None:
            self.estimator = estimator
        elif not perfect_state:
            lever = (
                self.sensor_suite.pressure_lever_arm_b_m
                if isinstance(self.sensor_suite, SensorSuite)
                else np.zeros(3, dtype=np.float64)
            )
            self.estimator = ErrorStateEKF(pressure_lever_arm_b_m=lever)
        else:
            self.estimator = None

        env_cfg = (
            environment_config
            if environment_config is not None
            else mission.environment.model_copy(
                update={
                    "water_density_kg_m3": rules.arena.water_density_kg_m3,
                    "water_depth_m": rules.arena.seabed_depth_m,
                }
            )
        )
        self.env_model = EnvironmentModel(env_cfg, seed=seed)
        self.plant = Plant6DOF(vehicle=vehicle, environment=self.env_model, dt_delay_ref_s=dt_sim_s)
        self.mission_plan = MissionPlan(mission)
        self.gnc = GNCStack(
            vehicle=vehicle,
            mission_plan=self.mission_plan,
            arena=rules.arena,
            controller_gains=controller_gains,
            guidance_gains=guidance_gains,
            water_density_kg_m3=env_cfg.water_density_kg_m3,
            corridor_length_m=rules.common_start.corridor_length_m,
            command_registry=command_registry,
        )

    def run(
        self,
        run_id: str = "sil_run_001",
        max_sim_time_s: float | None = None,
        post_complete_settle_s: float = 4.0,
        csv_output_path: str | Path | None = None,
        fault_injector: Callable[[float, SensorFrame], None] | None = None,
    ) -> SimulationResult:
        """Execute closed-loop SIL mission run and return telemetry, events, and TEKNOFEST score."""
        self.plant.reset(env_seed=self.seed)
        self.gnc.reset(start_active=True)

        wp0 = self.mission.waypoints[0]
        state = VehicleState(
            time_s=0.0,
            pos_ned_m=np.array([wp0.x_m, wp0.y_m, wp0.z_m], dtype=np.float64),
            quat_b_to_n=euler_rad_to_quat(0.0, 0.0, np.radians(wp0.heading_deg)),
            vel_body_mps=np.zeros(3, dtype=np.float64),
            omega_body_rad_s=np.zeros(3, dtype=np.float64),
        )

        if self.sensor_suite is not None and hasattr(self.sensor_suite, "reset"):
            self.sensor_suite.reset(seed=self.seed)
        if self.estimator is not None and hasattr(self.estimator, "reset"):
            self.estimator.reset(
                initial_pos_ned_m=state.pos_ned_m, initial_euler_rad=np.array(state.euler_rad)
            )

        max_t = (
            max_sim_time_s
            if max_sim_time_s is not None
            else (self.mission.safety_limits.max_duration_s + 25.0)
        )
        n_steps = round(max_t / self.dt_sim_s)

        rows: list[TelemetryRow] = []
        events: list[EventRecord] = []
        current_cmd = ActuatorCmd()
        complete_time_s: float | None = None
        payload_state = self.plant.payload.state
        latest_bus_v: float | None = None

        for step_idx in range(n_steps):
            if step_idx % self.ctrl_stride == 0:
                env_now = self.env_model.sample(state.pos_ned_m, state.time_s)
                deriv_now, mats = self.plant.state_derivative(state, env_state=env_now)
                accel_body_true = deriv_now[7:10] + np.cross(
                    state.omega_body_rad_s, state.vel_body_mps
                )

                if self.sensor_suite is not None and not self.perfect_state:
                    sensor_frame = self.sensor_suite.sample(
                        state=state,
                        act_rpm=self.plant.actuators.prop_rpm,
                        payload=payload_state,
                        dt_s=self.dt_ctrl_s,
                        vehicle=self.vehicle,
                        environment=env_now,
                        accel_body_true_mps2=accel_body_true,
                    )
                else:
                    sensor_frame = _ideal_sensor_frame(
                        state=state,
                        prop_rpm=self.plant.actuators.prop_rpm,
                        payload=payload_state,
                    )

                if fault_injector is not None:
                    fault_injector(state.time_s, sensor_frame)

                if self.perfect_state or self.estimator is None:
                    est_state = _ideal_estimated_state(state)
                else:
                    est_state = self.estimator.step(sensor_frame, self.dt_ctrl_s)

                gnc_out = self.gnc.step(sensor_frame, est_state, self.dt_ctrl_s)
                current_cmd = gnc_out.cmd
                if gnc_out.events:
                    events.extend(gnc_out.events)

                rows.append(
                    TelemetryRow.from_step(
                        state=state,
                        sensor=sensor_frame,
                        est=est_state,
                        gnc_out=gnc_out,
                        act=mats.actuator_state,
                        payload=payload_state,
                        submergence_frac=mats.surface.volume_fraction,
                    )
                )

                if gnc_out.fsm_state in {FSMState.COMPLETE, FSMState.ABORT_FAILSAFE}:
                    if complete_time_s is None:
                        complete_time_s = state.time_s
                    # Stop once settle window finishes and any airborne rocket has impacted
                    rf = payload_state.rocket_flight
                    rocket_still_flying = rf is not None and not rf.impacted
                    if (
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

        # Compute vehicle net buoyancy in scenario water density for T1.4 Rule 6.5.4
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

        metadata = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "mission_id": self.mission.mission_id,
            "mission_type": self.mission.mission_type,
            "vehicle_id": self.vehicle.vehicle_id,
            "fin_layout": self.vehicle.fins.layout,
            "perfect_state": self.perfect_state,
            "seed": self.seed,
            "dt_sim_s": self.dt_sim_s,
            "dt_ctrl_s": self.dt_ctrl_s,
            "total_score": evaluation.total_score if evaluation is not None else "N/A",
            "passed": evaluation.passed if evaluation is not None else "N/A",
        }
        if csv_output_path is not None:
            write_telemetry_csv(csv_output_path, rows, metadata=metadata, events=events)

        return SimulationResult(
            run_id=run_id,
            mission_id=self.mission.mission_id,
            mission_type=self.mission.mission_type,
            vehicle_id=self.vehicle.vehicle_id,
            seed=self.seed,
            telemetry=rows,
            events=events,
            evaluation=evaluation,
            final_state=state,
            final_payload=payload_state,
            metadata=metadata,
        )
