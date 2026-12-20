"""Mission plan wrapper, port/starboard turn mirroring, and path event marker triggers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import EventMarkerConfig, MissionConfig, Waypoint3DConfig
from sara_sim.core.frames import wrap_angle_deg
from sara_sim.planning.spline3d import CubicSpline3D


@dataclass(frozen=True, slots=True)
class EventTriggerResult:
    """Fired mission event marker along the path."""

    marker: EventMarkerConfig
    time_s: float
    arc_length_m: float


def mirror_mission_turn_direction(
    mission: MissionConfig, target_direction: Literal["port", "starboard"]
) -> MissionConfig:
    """Return a MissionConfig mirrored laterally (y -> -y, heading -> -heading) if turn flips.

    Supports TEKNOFEST Rule 4.2.1 on-site port/starboard U-turn reconfiguration without
    manually re-authoring waypoints.
    """
    if mission.turn_direction == target_direction:
        return mission

    mirrored_wps = [
        Waypoint3DConfig(
            x_m=wp.x_m,
            y_m=-wp.y_m,
            z_m=wp.z_m,
            heading_deg=wrap_angle_deg(-wp.heading_deg),
            pitch_deg=wp.pitch_deg,
            tangent_in_scale_m=wp.tangent_in_scale_m,
            tangent_out_scale_m=wp.tangent_out_scale_m,
            target_speed_mps=wp.target_speed_mps,
        )
        for wp in mission.waypoints
    ]
    mirrored_markers: list[EventMarkerConfig] = []
    for mk in mission.event_markers:
        center = (
            (mk.center_ned_m[0], -mk.center_ned_m[1], mk.center_ned_m[2])
            if mk.center_ned_m is not None
            else None
        )
        normal = (
            (mk.plane_normal_ned[0], -mk.plane_normal_ned[1], mk.plane_normal_ned[2])
            if mk.plane_normal_ned is not None
            else None
        )
        mirrored_markers.append(
            mk.model_copy(update={"center_ned_m": center, "plane_normal_ned": normal})
        )

    return mission.model_copy(
        update={
            "turn_direction": target_direction,
            "waypoints": mirrored_wps,
            "event_markers": mirrored_markers,
        }
    )


class MissionPlan:
    """Compiled 3D mission holding spline geometry and one-shot event marker trigger logic."""

    def __init__(self, config: MissionConfig) -> None:
        self.config = config
        self.spline = CubicSpline3D(config.waypoints)
        self._fired_indices: set[int] = set()
        self._prev_plane_signed_dist: dict[int, float] = {}

    def reset(self) -> None:
        """Reset all event marker trigger states before a new simulation run."""
        self._fired_indices.clear()
        self._prev_plane_signed_dist.clear()

    def check_events(
        self,
        time_s: float,
        pos_ned_m: NDArray[np.float64],
        arc_length_m: float,
    ) -> list[EventTriggerResult]:
        """Evaluate unfired event markers using arc_length, sphere, or crossing-plane mode."""
        fired: list[EventTriggerResult] = []
        p = np.asarray(pos_ned_m, dtype=np.float64)

        for idx, mk in enumerate(self.config.event_markers):
            if idx in self._fired_indices:
                continue

            triggered = False
            if mk.trigger_mode == "arc_length":
                if mk.arc_length_m is not None and arc_length_m >= mk.arc_length_m:
                    triggered = True
            elif mk.trigger_mode == "sphere":
                if mk.center_ned_m is not None and mk.radius_m is not None:
                    c = np.asarray(mk.center_ned_m, dtype=np.float64)
                    if float(np.linalg.norm(p - c)) <= mk.radius_m:
                        triggered = True
            elif (
                mk.trigger_mode == "plane"
                and mk.center_ned_m is not None
                and mk.plane_normal_ned is not None
            ):
                c = np.asarray(mk.center_ned_m, dtype=np.float64)
                n_vec = np.asarray(mk.plane_normal_ned, dtype=np.float64)
                n_norm = float(np.linalg.norm(n_vec))
                if n_norm > 1e-12:
                    n_hat = n_vec / n_norm
                    signed_d = float(np.dot(p - c, n_hat))
                    prev_d = self._prev_plane_signed_dist.get(idx)
                    self._prev_plane_signed_dist[idx] = signed_d
                    if prev_d is not None and prev_d < 0.0 <= signed_d:
                        triggered = True

            if triggered:
                self._fired_indices.add(idx)
                fired.append(
                    EventTriggerResult(marker=mk, time_s=time_s, arc_length_m=arc_length_m)
                )

        return fired
