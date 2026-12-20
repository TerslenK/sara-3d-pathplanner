"""Autonomous safety & mission state machine (TEKNOFEST 2027 safety & interlock compliance)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sara_sim.config.schemas import ArenaBoundsConfig, MissionConfig
from sara_sim.core.types import EstimatedState, EventRecord, FaultCode, FSMState, SensorFrame
from sara_sim.gnc.commands import CommandContext, NamedCommandRegistry, named_commands
from sara_sim.planning.mission import EventTriggerResult


@dataclass(slots=True)
class FSMOutput:
    """Instantaneous FSM state, actuator mode commands, active faults, and new event records."""

    state: FSMState
    active_fault: FaultCode
    emergency_cutoff: bool
    hatch_open_cmd: bool
    rocket_release_cmd: bool
    speed_override_mps: float | None
    depth_override_m: float | None
    launch_pitch_deg: float
    launch_heading_deg: float
    launch_speed_mps: float
    hold_pitch_at_surface: bool
    events: list[EventRecord] = field(default_factory=list)


class AutonomousFSM:
    """Mission & safety FSM enforcing TEKNOFEST 2027 fault cutoffs and hatch/rocket interlocks.

    Key compliance rules:
    - Rules 3.5.35-3.5.38: Leak triggers immediate propulsion/payload cutoff and latches
      ABORT_FAILSAFE with no automatic restart even if sensor clears.
    - Rules 3.7.11-3.7.15: Two-stage hatch open -> physical limit switch confirmation +
      surface depth + safe launch pitch envelope before rocket release is permitted.
    - Rule 4.1.10: Arena geofence breach triggers safe mission termination.
    - Rule 6.4.1 / 6.4.4: Mission timer excludes first 10 m corridor and enforces max_duration_s.
    """

    def __init__(
        self,
        mission: MissionConfig,
        arena: ArenaBoundsConfig,
        corridor_length_m: float = 10.0,
        command_registry: NamedCommandRegistry | None = None,
    ) -> None:
        self.mission = mission
        self.arena = arena
        self.limits = mission.safety_limits
        self.corridor_length_m = corridor_length_m
        self.command_registry = command_registry if command_registry is not None else named_commands

        self.state = FSMState.IDLE
        self.active_fault = FaultCode.NONE
        self._fault_latched = False
        self._crossed_10m_time_s: float | None = None
        self._dwell_start_time_s: float | None = None
        self._rocket_cmd_sent = False
        self._rocket_release_done_time_s: float | None = None
        self._speed_override_mps: float | None = None
        self._depth_override_m: float | None = None
        self._launch_pitch_deg = 30.0
        self._launch_heading_deg = 0.0
        self._launch_speed_mps = 2.75

    def reset(self, start_active: bool = True) -> None:
        """Reset FSM to IDLE or immediately to SURFACE_START (post-referee start signal)."""
        self.state = FSMState.SURFACE_START if start_active else FSMState.IDLE
        self.active_fault = FaultCode.NONE
        self._fault_latched = False
        self._crossed_10m_time_s = None
        self._dwell_start_time_s = None
        self._rocket_cmd_sent = False
        self._rocket_release_done_time_s = None
        self._speed_override_mps = None
        self._depth_override_m = None
        self._launch_pitch_deg = 30.0
        self._launch_heading_deg = 0.0
        self._launch_speed_mps = 2.75

    def arm(self) -> None:
        if self.state == FSMState.IDLE and not self._fault_latched:
            self.state = FSMState.ARMED

    def start_mission(self) -> None:
        if self.state in {FSMState.IDLE, FSMState.ARMED} and not self._fault_latched:
            self.state = FSMState.SURFACE_START

    def _trigger_abort(
        self,
        time_s: float,
        fault: FaultCode,
        detail: str,
        events: list[EventRecord],
    ) -> None:
        self.state = FSMState.ABORT_FAILSAFE
        self.active_fault = fault
        self._fault_latched = True
        events.append(
            EventRecord(
                time_s=time_s,
                code="FSM_ABORT_FAILSAFE",
                detail=detail,
                fault=fault,
                action_taken="CUT_THRUST_CENTER_FINS_LOCK_HATCH_PASSIVE_SURFACE",
            )
        )

    def _check_faults(
        self,
        time_s: float,
        sensor: SensorFrame,
        est: EstimatedState,
        events: list[EventRecord],
    ) -> bool:
        if self._fault_latched:
            return True

        # 1. Leak detection: immediate highest-priority cutoff (Rule 3.5.35)
        if sensor.leak_detected:
            self._trigger_abort(
                time_s,
                FaultCode.LEAK_DETECTED,
                "Dry-compartment leak sensor triggered.",
                events,
            )
            return True

        # 2. Mission timeout (excluding first 10 m transit per Rule 6.4.1)
        if self._crossed_10m_time_s is not None:
            scored_elapsed = time_s - self._crossed_10m_time_s
            if scored_elapsed > self.limits.max_duration_s:
                self._trigger_abort(
                    time_s,
                    FaultCode.MISSION_TIMEOUT,
                    f"Scored duration {scored_elapsed:.2f} s > {self.limits.max_duration_s:.1f} s.",
                    events,
                )
                return True
        elif time_s > self.limits.max_duration_s + 30.0:
            self._trigger_abort(
                time_s,
                FaultCode.MISSION_TIMEOUT,
                f"Total elapsed time {time_s:.2f} s exceeded start timeout.",
                events,
            )
            return True

        # 3. Arena geofence check (Rule 4.1.10)
        x, y, z = float(est.pos_ned_m[0]), float(est.pos_ned_m[1]), float(est.pos_ned_m[2])
        if (
            x < self.arena.x_min_m - 1.0
            or x > self.arena.x_max_m
            or y < self.arena.y_min_m
            or y > self.arena.y_max_m
        ):
            self._trigger_abort(
                time_s,
                FaultCode.GEOFENCE_BREACH,
                f"Position ({x:.2f}, {y:.2f}) m breached arena bounds.",
                events,
            )
            return True

        # 4. Max depth check
        if z > self.limits.max_depth_m:
            self._trigger_abort(
                time_s,
                FaultCode.MAX_DEPTH_EXCEEDED,
                f"Depth {z:.2f} m exceeded safety limit {self.limits.max_depth_m:.2f} m.",
                events,
            )
            return True

        # 5. Battery voltage check
        if sensor.battery_voltage_v < self.limits.min_battery_voltage_v:
            self._trigger_abort(
                time_s,
                FaultCode.LOW_BATTERY,
                (
                    f"Battery {sensor.battery_voltage_v:.2f} V < "
                    f"{self.limits.min_battery_voltage_v:.2f} V."
                ),
                events,
            )
            return True

        # 6. Attitude envelope check
        roll_deg = abs(math.degrees(float(est.euler_rad[0])))
        pitch_deg = abs(math.degrees(float(est.euler_rad[1])))
        if roll_deg > self.limits.max_roll_deg or pitch_deg > self.limits.max_pitch_deg:
            self._trigger_abort(
                time_s,
                FaultCode.EXCESSIVE_ATTITUDE,
                f"Attitude excursion (|roll|={roll_deg:.1f} deg, |pitch|={pitch_deg:.1f} deg).",
                events,
            )
            return True

        # 7. Estimator / sensor health check
        if not est.healthy:
            self._trigger_abort(
                time_s,
                FaultCode.ESTIMATOR_DIVERGENCE,
                "State estimator reported divergence / unhealthy flag.",
                events,
            )
            return True

        return False

    def step(
        self,
        time_s: float,
        sensor: SensorFrame,
        est: EstimatedState,
        path_progress_s_m: float,
        total_path_length_m: float,
        triggered_markers: list[EventTriggerResult],
    ) -> FSMOutput:
        """Advance autonomous mission state machine and enforce all safety interlocks."""
        events: list[EventRecord] = []

        if self.state == FSMState.COMPLETE:
            return FSMOutput(
                state=self.state,
                active_fault=self.active_fault,
                emergency_cutoff=False,
                hatch_open_cmd=False,
                rocket_release_cmd=False,
                speed_override_mps=0.0,
                depth_override_m=None,
                launch_pitch_deg=self._launch_pitch_deg,
                launch_heading_deg=self._launch_heading_deg,
                launch_speed_mps=self._launch_speed_mps,
                hold_pitch_at_surface=False,
                events=events,
            )

        # Fault check runs before any transition (latched ABORT cannot self-clear)
        if self._check_faults(time_s, sensor, est, events):
            return FSMOutput(
                state=FSMState.ABORT_FAILSAFE,
                active_fault=self.active_fault,
                emergency_cutoff=True,
                hatch_open_cmd=False,
                rocket_release_cmd=False,
                speed_override_mps=0.0,
                depth_override_m=None,
                launch_pitch_deg=self._launch_pitch_deg,
                launch_heading_deg=self._launch_heading_deg,
                launch_speed_mps=self._launch_speed_mps,
                hold_pitch_at_surface=False,
                events=events,
            )

        x_m = float(est.pos_ned_m[0])
        z_m = float(est.pos_ned_m[2])
        pitch_deg = math.degrees(float(est.euler_rad[1]))

        if self._crossed_10m_time_s is None and x_m >= self.corridor_length_m:
            self._crossed_10m_time_s = time_s
            events.append(
                EventRecord(
                    time_s=time_s,
                    code="START_LINE_10M_CROSSED",
                    detail=f"Crossed x={x_m:.2f} m at z={z_m:.2f} m.",
                )
            )

        # Process newly triggered path event markers & invoke registered external commands
        hatch_cmd = False
        rocket_cmd = False
        hold_pitch_surface = False

        for trig in triggered_markers:
            mk = trig.marker
            cmd_key = (mk.command_name or mk.name).strip() or mk.name
            events.append(
                EventRecord(
                    time_s=time_s,
                    code=f"EVENT_{mk.event_type}",
                    detail=(f"Marker '{mk.name}' (cmd='{cmd_key}') at s={trig.arc_length_m:.2f} m"),
                )
            )
            if mk.event_type == "SET_SPEED" and "speed_mps" in mk.params:
                self._speed_override_mps = float(mk.params["speed_mps"])
            elif mk.event_type == "HOLD_DEPTH" and "depth_m" in mk.params:
                self._depth_override_m = float(mk.params["depth_m"])
            elif mk.event_type == "START_LAUNCH_ASCENT":
                self._launch_pitch_deg = float(mk.params.get("target_pitch_deg", 30.0))
                self._launch_heading_deg = float(mk.params.get("target_heading_deg", 0.0))
                self._launch_speed_mps = float(mk.params.get("ascent_speed_mps", 2.75))
                self._depth_override_m = None
                self.state = FSMState.LAUNCH_ASCENT
                events.append(
                    EventRecord(
                        time_s=time_s,
                        code="FSM_LAUNCH_ASCENT",
                        detail=f"Target pitch +{self._launch_pitch_deg:.1f} deg.",
                    )
                )
            elif mk.event_type == "OPEN_HATCH":
                if z_m <= self.limits.surface_depth_threshold_m + 0.20:
                    hatch_cmd = True
                    self.state = FSMState.HATCH_OPEN
            elif mk.event_type == "RELEASE_ROCKET":
                pitch_ok = (
                    self.limits.hatch_pitch_min_deg <= pitch_deg <= self.limits.hatch_pitch_max_deg
                )
                if (
                    sensor.hatch_limit_switch_open
                    and z_m <= self.limits.surface_depth_threshold_m + 0.20
                    and pitch_ok
                ):
                    hatch_cmd = True
                    rocket_cmd = True
                    self._rocket_cmd_sent = True
                    self.state = FSMState.ROCKET_RELEASE
            elif mk.event_type == "MISSION_STOP":
                self.state = FSMState.COMPLETE
                events.append(
                    EventRecord(
                        time_s=time_s,
                        code="FSM_COMPLETE",
                        detail=f"Safe shutdown via marker '{mk.name}' at x={x_m:.2f} m.",
                    )
                )

            # Dispatch PathPlanner-style external named command handler if registered
            ctx = CommandContext(
                time_s=time_s,
                marker_name=mk.name,
                command_name=cmd_key,
                event_type=mk.event_type,
                arc_length_m=trig.arc_length_m,
                pos_ned_m=est.pos_ned_m.copy(),
                vel_body_mps=est.vel_body_mps.copy(),
                euler_deg=(
                    math.degrees(float(est.euler_rad[0])),
                    pitch_deg,
                    math.degrees(float(est.euler_rad[2])),
                ),
                fsm_state=self.state,
                params=dict(mk.params),
            )
            executed, cmd_res = self.command_registry.execute(cmd_key, ctx)
            if executed and cmd_res is not None:
                if cmd_res.clear_speed_override:
                    self._speed_override_mps = None
                elif cmd_res.speed_override_mps is not None:
                    self._speed_override_mps = float(cmd_res.speed_override_mps)
                if cmd_res.clear_depth_override:
                    self._depth_override_m = None
                elif cmd_res.depth_override_m is not None:
                    self._depth_override_m = float(cmd_res.depth_override_m)
                if cmd_res.hatch_open_cmd and z_m <= self.limits.surface_depth_threshold_m + 0.20:
                    hatch_cmd = True
                pitch_ok = (
                    self.limits.hatch_pitch_min_deg <= pitch_deg <= self.limits.hatch_pitch_max_deg
                )
                if (
                    cmd_res.rocket_release_cmd
                    and sensor.hatch_limit_switch_open
                    and z_m <= self.limits.surface_depth_threshold_m + 0.20
                    and pitch_ok
                ):
                    rocket_cmd = True
                    self._rocket_cmd_sent = True
                if cmd_res.mission_stop:
                    self.state = FSMState.COMPLETE
                events.append(
                    EventRecord(
                        time_s=time_s,
                        code=f"COMMAND_{cmd_key}",
                        detail=cmd_res.log_detail or f"Executed external command '{cmd_key}'.",
                    )
                )

        # Nominal state progression

        if self.state == FSMState.SURFACE_START:
            self.state = FSMState.DIVE_CORRIDOR
            events.append(EventRecord(time_s=time_s, code="FSM_DIVE_CORRIDOR"))
        elif self.state == FSMState.DIVE_CORRIDOR:
            if x_m >= self.corridor_length_m:
                self.state = FSMState.PATH_FOLLOW
                events.append(EventRecord(time_s=time_s, code="FSM_PATH_FOLLOW"))
        elif self.state == FSMState.PATH_FOLLOW:
            if (
                path_progress_s_m >= total_path_length_m - 0.35
                and self.mission.mission_type
                not in {
                    "T2",
                    "Z2",
                }
            ):
                self.state = FSMState.COMPLETE
                events.append(
                    EventRecord(
                        time_s=time_s,
                        code="FSM_COMPLETE",
                        detail=f"Reached path end at x={x_m:.2f} m, z={z_m:.2f} m.",
                    )
                )
        elif self.state == FSMState.LAUNCH_ASCENT:
            if z_m <= self.limits.surface_depth_threshold_m:
                self.state = FSMState.SURFACE_DWELL
                self._dwell_start_time_s = time_s
                hold_pitch_surface = True
                events.append(
                    EventRecord(
                        time_s=time_s,
                        code="FSM_SURFACE_DWELL",
                        detail=f"Surface breach at z={z_m:.2f} m, pitch={pitch_deg:.1f} deg.",
                    )
                )
        elif self.state == FSMState.SURFACE_DWELL:
            hold_pitch_surface = True
            dwell_elapsed = (
                (time_s - self._dwell_start_time_s) if self._dwell_start_time_s is not None else 0.0
            )
            pitch_ok = (
                self.limits.hatch_pitch_min_deg <= pitch_deg <= self.limits.hatch_pitch_max_deg
            )
            at_surface = z_m <= self.limits.surface_depth_threshold_m + 0.15
            if dwell_elapsed >= self.limits.surface_dwell_s and at_surface and pitch_ok:
                self.state = FSMState.HATCH_OPEN
                hatch_cmd = True
                events.append(
                    EventRecord(
                        time_s=time_s,
                        code="FSM_HATCH_OPEN",
                        detail=f"Opening nose hatch at z={z_m:.2f} m, pitch={pitch_deg:.1f} deg.",
                    )
                )
        elif self.state == FSMState.HATCH_OPEN:
            hatch_cmd = True
            hold_pitch_surface = True
            # Strict physical interlock (Rules 3.7.11-3.7.15): require physical limit switch
            at_surface = z_m <= self.limits.surface_depth_threshold_m + 0.20
            pitch_ok = (
                self.limits.hatch_pitch_min_deg <= pitch_deg <= self.limits.hatch_pitch_max_deg
            )
            if sensor.hatch_limit_switch_open and at_surface and pitch_ok:
                self.state = FSMState.ROCKET_RELEASE
                rocket_cmd = True
                self._rocket_cmd_sent = True
                events.append(
                    EventRecord(
                        time_s=time_s,
                        code="FSM_ROCKET_RELEASE",
                        detail=(
                            f"Physical hatch switch confirmed; firing rocket at "
                            f"x={x_m:.2f} m, z={z_m:.2f} m, pitch={pitch_deg:.1f} deg."
                        ),
                    )
                )
        elif self.state == FSMState.ROCKET_RELEASE:
            hatch_cmd = True
            if not self._rocket_cmd_sent and sensor.hatch_limit_switch_open:
                rocket_cmd = True
                self._rocket_cmd_sent = True
            if sensor.rocket_separated_switch:
                if self._rocket_release_done_time_s is None:
                    self._rocket_release_done_time_s = time_s
                # Brief post-separation coast before safe mission shutdown
                if time_s - self._rocket_release_done_time_s >= 0.25:
                    self.state = FSMState.COMPLETE
                    events.append(
                        EventRecord(
                            time_s=time_s,
                            code="FSM_COMPLETE",
                            detail="Rocket separation confirmed; safe mission shutdown.",
                        )
                    )

        return FSMOutput(
            state=self.state,
            active_fault=self.active_fault,
            emergency_cutoff=False,
            hatch_open_cmd=hatch_cmd,
            rocket_release_cmd=rocket_cmd,
            speed_override_mps=self._speed_override_mps,
            depth_override_m=self._depth_override_m,
            launch_pitch_deg=self._launch_pitch_deg,
            launch_heading_deg=self._launch_heading_deg,
            launch_speed_mps=self._launch_speed_mps,
            hold_pitch_at_surface=hold_pitch_surface,
            events=events,
        )
