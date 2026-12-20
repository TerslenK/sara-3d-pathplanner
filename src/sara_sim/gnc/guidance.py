"""3D Integral Line-of-Sight (ILOS) path follower and T2 launch-ascent guidance."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import VehicleLimitsConfig
from sara_sim.core.frames import wrap_angle_rad
from sara_sim.core.types import EstimatedState
from sara_sim.planning.spline3d import CubicSpline3D


@dataclass(frozen=True, slots=True)
class GuidanceRef:
    """Spatial guidance references passed from guidance layer to inner attitude/surge loops."""

    u_ref_mps: float
    psi_d_rad: float
    theta_d_rad: float
    z_ref_m: float
    cross_track_err_m: float
    depth_err_m: float
    path_progress_s_m: float
    path_heading_rad: float
    path_pitch_rad: float
    path_pos_ned_m: NDArray[np.float64]
    r_ff_rad_s: float = 0.0


@dataclass(slots=True)
class ILOS3DGains:
    """Lookahead distances and integral crab/pitch drift gains for 3D ILOS."""

    lookahead_horiz_m: float = 2.3
    lookahead_vert_m: float = 4.0
    kappa_y_int: float = 0.14
    kappa_z_int: float = 0.14
    k_z_damp: float = 0.65
    max_int_y_m: float = 4.0
    max_int_z_m: float = 3.0
    curvature_speed_gain: float = 0.85


class ILOS3DGuidance:
    """3D spatial Integral Line-of-Sight path follower + dedicated launch-ascent guidance."""

    def __init__(
        self,
        limits: VehicleLimitsConfig,
        gains: ILOS3DGains | None = None,
    ) -> None:
        self.limits = limits
        self.gains = gains if gains is not None else ILOS3DGains()
        self._s_progress_m = 0.0
        self._sigma_y = 0.0
        self._sigma_z = 0.0

    @property
    def progress_s_m(self) -> float:
        return self._s_progress_m

    def reset(self) -> None:
        self._s_progress_m = 0.0
        self._sigma_y = 0.0
        self._sigma_z = 0.0

    def step_path_follow(
        self,
        est: EstimatedState,
        spline: CubicSpline3D,
        dt_s: float,
        speed_override_mps: float | None = None,
        depth_override_m: float | None = None,
    ) -> GuidanceRef:
        """Compute 3D ILOS desired heading, pitch, and curvature-scheduled surge speed."""
        pos = est.pos_ned_m
        smp = spline.project_point(
            pos,
            s_hint_m=self._s_progress_m,
            back_window_m=2.0,
            forward_window_m=10.0,
        )
        # Monotonic progress guard prevents jumping backward on close U-turn/figure-8 branches
        self._s_progress_m = max(self._s_progress_m, smp.s_m)

        # Look slightly ahead on tangent for smooth corner entry
        s_tan = min(spline.total_length_m, self._s_progress_m + 0.6)
        smp_ahead = spline.sample_at_s(s_tan)

        psi_p = smp_ahead.heading_rad
        theta_p = smp_ahead.pitch_rad

        # Horizontal cross-track error e_y (positive = vehicle to starboard of path)
        dx = float(pos[0] - smp.pos_ned_m[0])
        dy = float(pos[1] - smp.pos_ned_m[1])
        e_y = -math.sin(psi_p) * dx + math.cos(psi_p) * dy

        # Vertical depth error e_z (positive = vehicle deeper than reference -> pitch nose UP)
        z_ref = depth_override_m if depth_override_m is not None else float(smp_ahead.pos_ned_m[2])
        e_z = float(pos[2]) - z_ref

        # Bounded integral drift terms (Fossen/Lekkas adaptive ILOS law)
        if dt_s > 0.0:
            dh = self.gains.lookahead_horiz_m
            dv = self.gains.lookahead_vert_m
            den_h = dh * dh + (e_y + self.gains.kappa_y_int * self._sigma_y) ** 2
            den_v = dv * dv + (e_z + self.gains.kappa_z_int * self._sigma_z) ** 2
            self._sigma_y = float(
                np.clip(
                    self._sigma_y + (dh * e_y / max(den_h, 1.0)) * dt_s * 6.0,
                    -self.gains.max_int_y_m,
                    self.gains.max_int_y_m,
                )
            )
            self._sigma_z = float(
                np.clip(
                    self._sigma_z + (dv * e_z / max(den_v, 1.0)) * dt_s * 6.0,
                    -self.gains.max_int_z_m,
                    self.gains.max_int_z_m,
                )
            )

        psi_d = wrap_angle_rad(
            psi_p
            - math.atan2(e_y + self.gains.kappa_y_int * self._sigma_y, self.gains.lookahead_horiz_m)
        )
        max_pitch_rad = math.radians(self.limits.max_cruise_pitch_deg)
        # Vertical velocity z_dot (+down) provides active flare damping to prevent depth porpoising
        theta_est = float(est.euler_rad[1])
        z_dot_est = -float(est.vel_body_mps[0]) * math.sin(theta_est) + float(
            est.vel_body_mps[2]
        ) * math.cos(theta_est)
        theta_raw = (0.0 if depth_override_m is not None else theta_p) + math.atan2(
            e_z + self.gains.kappa_z_int * self._sigma_z + self.gains.k_z_damp * z_dot_est,
            self.gains.lookahead_vert_m,
        )
        theta_d = float(np.clip(theta_raw, -max_pitch_rad, max_pitch_rad))

        # Curvature-scheduled surge speed & anticipatory yaw-rate feedforward r_ff = kappa_h * u
        base_speed = (
            speed_override_mps if speed_override_mps is not None else smp_ahead.target_speed_mps
        )
        curv_factor = 1.0 / (1.0 + self.gains.curvature_speed_gain * smp_ahead.horiz_curvature_1_m)
        u_ref = float(
            np.clip(base_speed * curv_factor, self.limits.u_min_mps, self.limits.u_max_mps)
        )
        u_turn = max(float(est.vel_body_mps[0]), self.limits.u_min_mps)
        r_ff = float(smp_ahead.signed_horiz_curvature_1_m * u_turn)

        return GuidanceRef(
            u_ref_mps=u_ref,
            psi_d_rad=psi_d,
            theta_d_rad=theta_d,
            z_ref_m=z_ref,
            cross_track_err_m=e_y,
            depth_err_m=e_z,
            path_progress_s_m=self._s_progress_m,
            path_heading_rad=psi_p,
            path_pitch_rad=theta_p,
            path_pos_ned_m=smp.pos_ned_m.copy(),
            r_ff_rad_s=r_ff,
        )

    def launch_ascent_ref(
        self,
        est: EstimatedState,
        target_pitch_deg: float,
        target_heading_rad: float,
        ascent_speed_mps: float,
    ) -> GuidanceRef:
        """Dedicated steep-ascent guidance holding target launch pitch and straight heading."""
        u_ref = float(np.clip(ascent_speed_mps, self.limits.u_min_mps, self.limits.u_max_mps))
        theta_d = math.radians(target_pitch_deg)
        return GuidanceRef(
            u_ref_mps=u_ref,
            psi_d_rad=wrap_angle_rad(target_heading_rad),
            theta_d_rad=theta_d,
            z_ref_m=0.0,
            cross_track_err_m=0.0,
            depth_err_m=float(est.pos_ned_m[2]),
            path_progress_s_m=self._s_progress_m,
            path_heading_rad=target_heading_rad,
            path_pitch_rad=theta_d,
            path_pos_ned_m=est.pos_ned_m.copy(),
        )
