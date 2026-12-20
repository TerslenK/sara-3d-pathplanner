"""Unified decoupled GNCStack consuming SensorFrame + EstimatedState and returning ActuatorCmd."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sara_sim.config.schemas import ArenaBoundsConfig, MissionConfig, VehicleConfig
from sara_sim.core.types import (
    ActuatorCmd,
    EstimatedState,
    EventRecord,
    FaultCode,
    FSMState,
    SensorFrame,
)
from sara_sim.gnc.commands import NamedCommandRegistry
from sara_sim.gnc.controllers import CascadedAUVController, ControllerGains, ControlOutput
from sara_sim.gnc.fsm import AutonomousFSM
from sara_sim.gnc.guidance import GuidanceRef, ILOS3DGains, ILOS3DGuidance
from sara_sim.planning.mission import MissionPlan


@dataclass(slots=True)
class GNCOutput:
    """Complete GNC step output for actuator execution and canonical telemetry logging."""

    cmd: ActuatorCmd
    guidance_ref: GuidanceRef
    control_output: ControlOutput
    fsm_state: FSMState
    active_fault: FaultCode
    events: list[EventRecord]


class GNCStack:
    """Decoupled Guidance, Navigation, Control & Safety stack (SensorFrame -> ActuatorCmd)."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        mission_plan: MissionPlan,
        arena: ArenaBoundsConfig,
        controller_gains: ControllerGains | None = None,
        guidance_gains: ILOS3DGains | None = None,
        water_density_kg_m3: float = 1025.0,
        corridor_length_m: float = 10.0,
        command_registry: NamedCommandRegistry | None = None,
    ) -> None:
        self.vehicle = vehicle
        self.mission_plan = mission_plan
        self.guidance = ILOS3DGuidance(vehicle.limits, gains=guidance_gains)
        self.controller = CascadedAUVController(
            vehicle, gains=controller_gains, water_density_kg_m3=water_density_kg_m3
        )
        self.fsm = AutonomousFSM(
            mission=mission_plan.config,
            arena=arena,
            corridor_length_m=corridor_length_m,
            command_registry=command_registry,
        )

    @classmethod
    def from_mission_config(
        cls,
        vehicle: VehicleConfig,
        mission: MissionConfig,
        arena: ArenaBoundsConfig,
        controller_gains: ControllerGains | None = None,
        guidance_gains: ILOS3DGains | None = None,
        corridor_length_m: float = 10.0,
    ) -> GNCStack:
        return cls(
            vehicle=vehicle,
            mission_plan=MissionPlan(mission),
            arena=arena,
            controller_gains=controller_gains,
            guidance_gains=guidance_gains,
            water_density_kg_m3=mission.environment.water_density_kg_m3,
            corridor_length_m=corridor_length_m,
        )

    def reset(self, start_active: bool = True) -> None:
        """Reset planner event markers, ILOS integrals, PIDs, and safety FSM."""
        self.mission_plan.reset()
        self.guidance.reset()
        self.controller.reset()
        self.fsm.reset(start_active=start_active)

    def step(
        self,
        sensor_frame: SensorFrame,
        est_state: EstimatedState,
        dt_s: float,
    ) -> GNCOutput:
        """Execute one GNC cycle at ``dt_s`` [s] from decoupled sensor & estimated state."""
        t = sensor_frame.time_s

        # Project position first for arc-length event triggers
        smp = self.mission_plan.spline.project_point(
            est_state.pos_ned_m,
            s_hint_m=self.guidance.progress_s_m,
            back_window_m=2.0,
            forward_window_m=10.0,
        )
        s_now = max(self.guidance.progress_s_m, smp.s_m)

        markers = self.mission_plan.check_events(
            time_s=t,
            pos_ned_m=est_state.pos_ned_m,
            arc_length_m=s_now,
        )
        fsm_out = self.fsm.step(
            time_s=t,
            sensor=sensor_frame,
            est=est_state,
            path_progress_s_m=s_now,
            total_path_length_m=self.mission_plan.spline.total_length_m,
            triggered_markers=markers,
        )

        # Compute guidance reference based on active FSM state
        if fsm_out.state in {
            FSMState.IDLE,
            FSMState.ARMED,
            FSMState.COMPLETE,
            FSMState.ABORT_FAILSAFE,
        }:
            g_ref = GuidanceRef(
                u_ref_mps=0.0,
                psi_d_rad=float(est_state.euler_rad[2]),
                theta_d_rad=0.0,
                z_ref_m=0.0,
                cross_track_err_m=0.0,
                depth_err_m=float(est_state.pos_ned_m[2]),
                path_progress_s_m=s_now,
                path_heading_rad=float(est_state.euler_rad[2]),
                path_pitch_rad=0.0,
                path_pos_ned_m=est_state.pos_ned_m.copy(),
            )
            ctrl_out = self.controller.step(
                est=est_state,
                u_ref_mps=0.0,
                theta_d_rad=0.0,
                psi_d_rad=float(est_state.euler_rad[2]),
                dt_s=dt_s,
                disable_fins=True,
            )
            cmd = ActuatorCmd(
                prop_rpm_cmd=0.0,
                fin_deflections_cmd_rad=np.zeros(4, dtype=np.float64),
                hatch_open_cmd=False,
                rocket_release_cmd=False,
                emergency_cutoff=fsm_out.emergency_cutoff,
            )
            return GNCOutput(
                cmd=cmd,
                guidance_ref=g_ref,
                control_output=ctrl_out,
                fsm_state=fsm_out.state,
                active_fault=fsm_out.active_fault,
                events=fsm_out.events,
            )

        if fsm_out.state == FSMState.LAUNCH_ASCENT:
            g_ref = self.guidance.launch_ascent_ref(
                est=est_state,
                target_pitch_deg=fsm_out.launch_pitch_deg,
                target_heading_rad=math.radians(fsm_out.launch_heading_deg),
                ascent_speed_mps=fsm_out.launch_speed_mps,
            )
        elif fsm_out.state in {
            FSMState.SURFACE_DWELL,
            FSMState.HATCH_OPEN,
            FSMState.ROCKET_RELEASE,
        }:
            # Maintain full climb thrust during breach/hatch open (Adjustment #2) so tail fins
            # overcome propeller ventilation & emerged-nose gravity until rocket separation.
            surf_speed = fsm_out.launch_speed_mps if fsm_out.hold_pitch_at_surface else 0.0
            g_ref = self.guidance.launch_ascent_ref(
                est=est_state,
                target_pitch_deg=fsm_out.launch_pitch_deg,
                target_heading_rad=math.radians(fsm_out.launch_heading_deg),
                ascent_speed_mps=surf_speed,
            )
        else:
            g_ref = self.guidance.step_path_follow(
                est=est_state,
                spline=self.mission_plan.spline,
                dt_s=dt_s,
                speed_override_mps=fsm_out.speed_override_mps,
                depth_override_m=fsm_out.depth_override_m,
            )

        ctrl_out = self.controller.step(
            est=est_state,
            u_ref_mps=g_ref.u_ref_mps,
            theta_d_rad=g_ref.theta_d_rad,
            psi_d_rad=g_ref.psi_d_rad,
            dt_s=dt_s,
            r_ff_rad_s=g_ref.r_ff_rad_s,
            disable_fins=(
                fsm_out.state == FSMState.ROCKET_RELEASE and not fsm_out.hold_pitch_at_surface
            ),
        )
        cmd = ActuatorCmd(
            prop_rpm_cmd=ctrl_out.prop_rpm_cmd,
            fin_deflections_cmd_rad=ctrl_out.allocation.fin_deflections_cmd_rad.copy(),
            hatch_open_cmd=fsm_out.hatch_open_cmd,
            rocket_release_cmd=fsm_out.rocket_release_cmd,
            emergency_cutoff=fsm_out.emergency_cutoff,
        )
        return GNCOutput(
            cmd=cmd,
            guidance_ref=g_ref,
            control_output=ctrl_out,
            fsm_state=fsm_out.state,
            active_fault=fsm_out.active_fault,
            events=fsm_out.events,
        )
