"""Piecewise 3D cubic Bezier/Hermite spline with arc-length lookup and feasibility checks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import ArenaBoundsConfig, VehicleLimitsConfig, Waypoint3DConfig


def _unit_tangent_from_angles_deg(heading_deg: float, pitch_deg: float) -> NDArray[np.float64]:
    """Return NED unit tangent vector from heading (psi) and nose-up pitch (theta) [deg]."""
    psi = math.radians(heading_deg)
    theta = math.radians(pitch_deg)
    cp = math.cos(theta)
    return np.array(
        [cp * math.cos(psi), cp * math.sin(psi), -math.sin(theta)],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class SplineSample:
    """Evaluated kinematic properties at arc-length ``s`` along a 3D spline."""

    s_m: float
    pos_ned_m: NDArray[np.float64]
    tangent_ned: NDArray[np.float64]
    heading_rad: float
    pitch_rad: float
    curvature_1_m: float
    horiz_curvature_1_m: float
    target_speed_mps: float
    signed_horiz_curvature_1_m: float = 0.0


@dataclass(frozen=True, slots=True)
class SplineViolation:
    """Single kinematic or envelope feasibility violation along the planned path."""

    s_m: float
    kind: str
    value: float
    limit: float
    message: str


@dataclass(slots=True)
class SplineValidationReport:
    """Feasibility report flagging curvature, pitch, depth, speed, and geofence violations."""

    feasible: bool
    total_length_m: float
    max_curvature_1_m: float
    min_turn_radius_m: float
    max_abs_pitch_deg: float
    min_depth_m: float
    max_depth_m: float
    violations: list[SplineViolation] = field(default_factory=list)


class CubicSpline3D:
    """Piecewise C^1 3D cubic Bezier spline parameterized by cumulative arc-length s in [0, L]."""

    def __init__(
        self,
        waypoints: list[Waypoint3DConfig],
        samples_per_segment: int = 64,
    ) -> None:
        if len(waypoints) < 2:
            raise ValueError("CubicSpline3D requires at least 2 waypoints.")
        self.waypoints = list(waypoints)
        self._n_seg = len(waypoints) - 1
        self._samples_per_seg = max(16, samples_per_segment)

        # Build cubic Bezier control points (P0, P1, P2, P3) per segment
        self._segments: list[tuple[NDArray[np.float64], ...]] = []
        self._seg_speeds: list[tuple[float, float]] = []
        for i in range(self._n_seg):
            w0 = waypoints[i]
            w1 = waypoints[i + 1]
            p0 = np.array([w0.x_m, w0.y_m, w0.z_m], dtype=np.float64)
            p3 = np.array([w1.x_m, w1.y_m, w1.z_m], dtype=np.float64)
            t0 = _unit_tangent_from_angles_deg(w0.heading_deg, w0.pitch_deg)
            t1 = _unit_tangent_from_angles_deg(w1.heading_deg, w1.pitch_deg)
            p1 = p0 + (w0.tangent_out_scale_m / 3.0) * t0
            p2 = p3 - (w1.tangent_in_scale_m / 3.0) * t1
            self._segments.append((p0, p1, p2, p3))
            self._seg_speeds.append((w0.target_speed_mps, w1.target_speed_mps))

        # Precompute dense arc-length lookup table
        self._s_table: NDArray[np.float64]
        self._seg_idx_table: NDArray[np.intp]
        self._u_table: NDArray[np.float64]
        self._pos_table: NDArray[np.float64]
        self._build_arc_length_table()

    @property
    def total_length_m(self) -> float:
        return float(self._s_table[-1])

    def _eval_segment(
        self, seg_idx: int, u: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        p0, p1, p2, p3 = self._segments[seg_idx]
        om = 1.0 - u
        pos = (
            (om * om * om) * p0
            + 3.0 * (om * om) * u * p1
            + 3.0 * om * (u * u) * p2
            + (u * u * u) * p3
        )
        d1 = 3.0 * (om * om) * (p1 - p0) + 6.0 * om * u * (p2 - p1) + 3.0 * (u * u) * (p3 - p2)
        d2 = 6.0 * om * (p2 - 2.0 * p1 + p0) + 6.0 * u * (p3 - 2.0 * p2 + p1)
        return (pos, d1, d2)

    def _build_arc_length_table(self) -> None:
        m = self._samples_per_seg
        total_pts = self._n_seg * m + 1
        s_arr = np.zeros(total_pts, dtype=np.float64)
        seg_arr = np.zeros(total_pts, dtype=np.intp)
        u_arr = np.zeros(total_pts, dtype=np.float64)
        pos_arr = np.zeros((total_pts, 3), dtype=np.float64)

        idx = 0
        cum_s = 0.0
        for seg_idx in range(self._n_seg):
            start_j = 0 if seg_idx == 0 else 1
            for j in range(start_j, m + 1):
                u = j / m
                pos, _, _ = self._eval_segment(seg_idx, u)
                if idx > 0:
                    cum_s += float(np.linalg.norm(pos - pos_arr[idx - 1]))
                s_arr[idx] = cum_s
                seg_arr[idx] = seg_idx
                u_arr[idx] = u
                pos_arr[idx] = pos
                idx += 1

        self._s_table = s_arr
        self._seg_idx_table = seg_arr
        self._u_table = u_arr
        self._pos_table = pos_arr

    def _locate_s(self, s_m: float) -> tuple[int, float]:
        s_clamped = float(np.clip(s_m, 0.0, self.total_length_m))
        if s_clamped <= 0.0:
            return (0, 0.0)
        if s_clamped >= self.total_length_m:
            return (self._n_seg - 1, 1.0)

        hi = int(np.searchsorted(self._s_table, s_clamped, side="right"))
        hi = min(max(hi, 1), len(self._s_table) - 1)
        lo = hi - 1
        ds = float(self._s_table[hi] - self._s_table[lo])
        frac = ((s_clamped - float(self._s_table[lo])) / ds) if ds > 1e-12 else 0.0

        seg_hi = int(self._seg_idx_table[hi])
        seg_lo = int(self._seg_idx_table[lo])
        if seg_hi == seg_lo:
            u = float(self._u_table[lo] + frac * (self._u_table[hi] - self._u_table[lo]))
            return (seg_hi, u)
        # Transition across segment boundary (u_lo == 1.0 of seg_lo -> u == 0.0 of seg_hi)
        return (seg_hi, float(frac * self._u_table[hi]))

    def sample_at_s(self, s_m: float) -> SplineSample:
        """Evaluate position, tangent, heading, pitch, curvature, and target speed at s."""
        s_clamped = float(np.clip(s_m, 0.0, self.total_length_m))
        seg_idx, u = self._locate_s(s_clamped)
        pos, d1, d2 = self._eval_segment(seg_idx, u)

        speed_d1 = float(np.linalg.norm(d1))
        if speed_d1 > 1e-12:
            tangent = d1 / speed_d1
            cross = np.cross(d1, d2)
            curvature = float(np.linalg.norm(cross)) / (speed_d1**3)
        else:
            tangent = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            curvature = 0.0

        horiz_speed = math.hypot(float(d1[0]), float(d1[1]))
        if horiz_speed > 1e-12:
            cross_z = float(d1[0] * d2[1] - d1[1] * d2[0])
            signed_horiz_curv = cross_z / (horiz_speed**3)
            horiz_curv = abs(signed_horiz_curv)
            heading_rad = math.atan2(float(tangent[1]), float(tangent[0]))
        else:
            signed_horiz_curv = 0.0
            horiz_curv = 0.0
            heading_rad = 0.0

        # Positive pitch is nose UP (-z_s in NED)
        pitch_rad = math.asin(float(np.clip(-tangent[2], -1.0, 1.0)))

        v0, v1 = self._seg_speeds[seg_idx]
        target_speed = (1.0 - u) * v0 + u * v1

        return SplineSample(
            s_m=s_clamped,
            pos_ned_m=pos,
            tangent_ned=tangent,
            heading_rad=heading_rad,
            pitch_rad=pitch_rad,
            curvature_1_m=curvature,
            horiz_curvature_1_m=horiz_curv,
            signed_horiz_curvature_1_m=signed_horiz_curv,
            target_speed_mps=target_speed,
        )

    def project_point(
        self,
        pos_ned_m: NDArray[np.float64],
        s_hint_m: float | None = None,
        back_window_m: float = 3.0,
        forward_window_m: float = 12.0,
    ) -> SplineSample:
        """Project 3D NED point onto spline, optionally restricting to a local arc-length window."""
        p = np.asarray(pos_ned_m, dtype=np.float64)
        if s_hint_m is not None:
            s_lo = max(0.0, s_hint_m - back_window_m)
            s_hi = min(self.total_length_m, s_hint_m + forward_window_m)
            i_lo = int(np.searchsorted(self._s_table, s_lo, side="left"))
            i_hi = int(np.searchsorted(self._s_table, s_hi, side="right"))
            i_hi = min(max(i_hi, i_lo + 1), len(self._s_table))
        else:
            i_lo = 0
            i_hi = len(self._s_table)

        diffs = self._pos_table[i_lo:i_hi] - p
        dists_sq = np.einsum("ij,ij->i", diffs, diffs)
        best_local = int(np.argmin(dists_sq))
        best_idx = i_lo + best_local

        # Local quadratic refinement between neighbors
        s_best = float(self._s_table[best_idx])
        if 0 < best_idx < len(self._s_table) - 1:
            s_prev = float(self._s_table[best_idx - 1])
            s_next = float(self._s_table[best_idx + 1])
            # Refine with 10-point sub-grid around best index
            cand_s = np.linspace(s_prev, s_next, 11)
            best_d2 = float("inf")
            for cs in cand_s:
                smp = self.sample_at_s(float(cs))
                d2_val = float(np.sum((smp.pos_ned_m - p) ** 2))
                if d2_val < best_d2:
                    best_d2 = d2_val
                    s_best = float(cs)

        return self.sample_at_s(s_best)

    def sample_uniform(self, step_m: float = 0.5) -> list[SplineSample]:
        """Return uniformly spaced samples along [0, L] for visualization or validation."""
        n_pts = max(2, math.ceil(self.total_length_m / max(step_m, 0.05)) + 1)
        return [self.sample_at_s(float(s)) for s in np.linspace(0.0, self.total_length_m, n_pts)]

    def validate_feasibility(
        self,
        limits: VehicleLimitsConfig,
        arena: ArenaBoundsConfig | None = None,
        sample_step_m: float = 0.25,
    ) -> SplineValidationReport:
        """Check 3D spline against turning radius, cruise pitch, depth, speed, and arena bounds."""
        samples = self.sample_uniform(step_m=sample_step_m)
        max_curv = 0.0
        max_abs_pitch_deg = 0.0
        min_z = float("inf")
        max_z = float("-inf")
        violations: list[SplineViolation] = []

        max_curv_allowed = 1.0 / limits.min_turning_radius_m
        for smp in samples:
            max_curv = max(max_curv, smp.curvature_1_m)
            pitch_deg = math.degrees(smp.pitch_rad)
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(pitch_deg))
            z = float(smp.pos_ned_m[2])
            min_z = min(min_z, z)
            max_z = max(max_z, z)

            if smp.curvature_1_m > max_curv_allowed + 1e-6:
                violations.append(
                    SplineViolation(
                        s_m=smp.s_m,
                        kind="curvature",
                        value=smp.curvature_1_m,
                        limit=max_curv_allowed,
                        message=(
                            f"Turn radius {1.0 / smp.curvature_1_m:.2f} m < "
                            f"R_min {limits.min_turning_radius_m:.2f} m"
                        ),
                    )
                )
            if abs(pitch_deg) > limits.max_cruise_pitch_deg + 1e-3:
                violations.append(
                    SplineViolation(
                        s_m=smp.s_m,
                        kind="pitch",
                        value=abs(pitch_deg),
                        limit=limits.max_cruise_pitch_deg,
                        message=(
                            f"|pitch| {abs(pitch_deg):.1f} deg > "
                            f"max_cruise_pitch {limits.max_cruise_pitch_deg:.1f} deg"
                        ),
                    )
                )
            if z < limits.min_depth_m - 1e-6 or z > limits.max_depth_m + 1e-6:
                violations.append(
                    SplineViolation(
                        s_m=smp.s_m,
                        kind="depth",
                        value=z,
                        limit=limits.max_depth_m if z > limits.max_depth_m else limits.min_depth_m,
                        message=(
                            f"Depth {z:.2f} m outside "
                            f"[{limits.min_depth_m}, {limits.max_depth_m}] m"
                        ),
                    )
                )
            if (
                smp.target_speed_mps < limits.u_min_mps - 1e-6
                or smp.target_speed_mps > limits.u_max_mps + 1e-6
            ):
                violations.append(
                    SplineViolation(
                        s_m=smp.s_m,
                        kind="speed",
                        value=smp.target_speed_mps,
                        limit=limits.u_max_mps,
                        message=(
                            f"Target speed {smp.target_speed_mps:.2f} m/s outside "
                            f"[{limits.u_min_mps}, {limits.u_max_mps}] m/s"
                        ),
                    )
                )
            if arena is not None:
                x, y = float(smp.pos_ned_m[0]), float(smp.pos_ned_m[1])
                if not (
                    arena.x_min_m <= x <= arena.x_max_m
                    and arena.y_min_m <= y <= arena.y_max_m
                    and 0.0 <= z <= arena.seabed_depth_m
                ):
                    violations.append(
                        SplineViolation(
                            s_m=smp.s_m,
                            kind="geofence",
                            value=x,
                            limit=arena.x_max_m,
                            message=f"Position ({x:.2f}, {y:.2f}, {z:.2f}) m outside arena bounds",
                        )
                    )

        min_radius = (1.0 / max_curv) if max_curv > 1e-9 else float("inf")
        return SplineValidationReport(
            feasible=len(violations) == 0,
            total_length_m=self.total_length_m,
            max_curvature_1_m=max_curv,
            min_turn_radius_m=min_radius,
            max_abs_pitch_deg=max_abs_pitch_deg,
            min_depth_m=min_z,
            max_depth_m=max_z,
            violations=violations,
        )
