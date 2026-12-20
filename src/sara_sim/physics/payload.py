"""Hatch mechanism, rocket separation dynamics (mass/CG shift & recoil), and 3-DOF ballistics."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import VehicleConfig
from sara_sim.core.frames import GRAVITY_MPS2, quat_to_rotation_matrix
from sara_sim.core.types import PayloadState, RocketFlightState, VehicleState


class PayloadModel:
    """Models nose hatch drag/pitch perturbation, rocket release dynamics, and ballistic flight."""

    def __init__(self, vehicle: VehicleConfig) -> None:
        self.vehicle = vehicle
        self.cfg = vehicle.payload
        self._base_mass_kg = vehicle.mass_properties.total_mass_kg
        self._base_cg_b = np.asarray(vehicle.mass_properties.r_cg_b_m, dtype=np.float64)
        self._base_inertia = np.asarray(
            vehicle.mass_properties.inertia_tensor_kg_m2, dtype=np.float64
        )
        self._rocket_cg_b = np.asarray(self.cfg.rocket_cg_b_m, dtype=np.float64)
        self._rocket_exit_b = np.asarray(self.cfg.rocket_exit_nose_b_m, dtype=np.float64)
        self._rocket_area_m2 = 0.25 * math.pi * (self.cfg.rocket_diameter_m**2)

        self._state = PayloadState()

    @property
    def state(self) -> PayloadState:
        return self._state

    def reset(self) -> None:
        """Reset hatch to closed and model rocket to attached inside nose tube."""
        self._state = PayloadState()

    def current_mass_properties(
        self,
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """Return instantaneous (mass_kg, r_cg_b_m, inertia_kg_m2) accounting for separation."""
        if self._state.rocket_attached:
            return (
                self._base_mass_kg,
                self._base_cg_b.copy(),
                self._base_inertia.copy(),
            )

        m_r = self.cfg.rocket_mass_kg
        m_new = max(1.0, self._base_mass_kg - m_r)
        # Rigid-body mass conservation about fixed body origin O_b (Spec Rule 3.4.13)
        r_cg_new = (self._base_mass_kg * self._base_cg_b - m_r * self._rocket_cg_b) / m_new

        # Remove rocket point-mass parallel-axis contribution from I_o
        rx, ry, rz = (
            float(self._rocket_cg_b[0]),
            float(self._rocket_cg_b[1]),
            float(self._rocket_cg_b[2]),
        )
        r_sq = rx * rx + ry * ry + rz * rz
        i_rocket_o = m_r * (r_sq * np.eye(3) - np.outer(self._rocket_cg_b, self._rocket_cg_b))
        i_new = self._base_inertia - i_rocket_o
        # Keep strictly positive definite even for extreme custom configs
        eigvals = np.linalg.eigvalsh(i_new)
        if float(np.min(eigvals)) <= 1e-4:
            i_new = 0.5 * self._base_inertia
        return (m_new, r_cg_new, i_new)

    def external_wrench_body(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        submergence_fraction: float,
        time_s: float,
    ) -> NDArray[np.float64]:
        """Return 6x1 RHS body-frame wrench from open hatch drag/pitch moment and rocket recoil."""
        wrench = np.zeros(6, dtype=np.float64)
        u_r = float(nu_r[0])

        # Open hatch drag and nose pitching perturbation
        if self._state.hatch_open_fraction > 1e-6 and submergence_fraction > 1e-6:
            h_open = self._state.hatch_open_fraction
            dyn_u = u_r * abs(u_r) * (rho_kg_m3 / 1025.0) * submergence_fraction
            wrench[0] -= h_open * self.cfg.hatch_drag_increment_n_s2_m2 * dyn_u
            wrench[4] += h_open * self.cfg.hatch_pitch_moment_coeff_nm_s2_m2 * dyn_u

        # Rocket separation axial recoil impulse over launch stroke duration
        if (
            not self._state.rocket_attached
            and self._state.rocket_release_time_s is not None
            and not self._state.hatch_collision
        ):
            elapsed = time_s - self._state.rocket_release_time_s
            if 0.0 <= elapsed <= self.cfg.rocket_launch_stroke_s:
                recoil_force_n = (
                    self.cfg.rocket_mass_kg * self.cfg.rocket_exit_speed_mps
                ) / self.cfg.rocket_launch_stroke_s
                wrench[0] -= recoil_force_n
                self._state.recoil_active = True
            else:
                self._state.recoil_active = False
        else:
            self._state.recoil_active = False

        return wrench

    def _rocket_accel_ned(
        self,
        vel_ned_mps: NDArray[np.float64],
        wind_ned_mps: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        v_rel = vel_ned_mps - wind_ned_mps if wind_ned_mps is not None else vel_ned_mps
        speed = float(np.linalg.norm(v_rel))
        drag_acc = (
            -0.5
            * self.cfg.rocket_air_density_kg_m3
            * self.cfg.rocket_air_drag_coeff
            * self._rocket_area_m2
            * speed
            * v_rel
            / self.cfg.rocket_mass_kg
        )
        return np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64) + drag_acc

    def _step_ballistic_rk4(
        self,
        dt_s: float,
        surface_elevation_fn: Callable[[float, float], float] | None = None,
        wind_ned_mps: NDArray[np.float64] | None = None,
    ) -> None:
        rf = self._state.rocket_flight
        if rf is None or rf.impacted or dt_s <= 0.0:
            return

        p0 = rf.pos_ned_m.copy()
        v0 = rf.vel_ned_mps.copy()

        k1_p = v0
        k1_v = self._rocket_accel_ned(v0, wind_ned_mps)

        v2 = v0 + 0.5 * dt_s * k1_v
        k2_p = v2
        k2_v = self._rocket_accel_ned(v2, wind_ned_mps)

        v3 = v0 + 0.5 * dt_s * k2_v
        k3_p = v3
        k3_v = self._rocket_accel_ned(v3, wind_ned_mps)

        v4 = v0 + dt_s * k3_v
        k4_p = v4
        k4_v = self._rocket_accel_ned(v4, wind_ned_mps)

        p1 = p0 + (dt_s / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v1 = v0 + (dt_s / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        rf.time_since_release_s += dt_s

        # Detect water impact when descending through surface (z_ned >= zeta_ned)
        zeta1 = (
            surface_elevation_fn(float(p1[0]), float(p1[1]))
            if surface_elevation_fn is not None
            else 0.0
        )
        if rf.time_since_release_s > 0.05 and float(v1[2]) > 0.0 and float(p1[2]) >= zeta1:
            zeta0 = (
                surface_elevation_fn(float(p0[0]), float(p0[1]))
                if surface_elevation_fn is not None
                else 0.0
            )
            d0 = float(p0[2]) - zeta0
            d1 = float(p1[2]) - zeta1
            frac = (-d0 / (d1 - d0)) if (d1 - d0) > 1e-12 else 1.0
            frac = float(np.clip(frac, 0.0, 1.0))
            p_imp = p0 + frac * (p1 - p0)
            rf.pos_ned_m = p_imp
            rf.vel_ned_mps = v0 + frac * (v1 - v0)
            rf.impacted = True
            rf.impact_pos_ned_m = p_imp.copy()
            rf.horizontal_distance_m = float(
                math.hypot(
                    float(p_imp[0] - rf.release_pos_ned_m[0]),
                    float(p_imp[1] - rf.release_pos_ned_m[1]),
                )
            )
        else:
            rf.pos_ned_m = p1
            rf.vel_ned_mps = v1
            rf.horizontal_distance_m = float(
                math.hypot(
                    float(p1[0] - rf.release_pos_ned_m[0]),
                    float(p1[1] - rf.release_pos_ned_m[1]),
                )
            )

    def step(
        self,
        vehicle_state: VehicleState,
        hatch_open_cmd: bool,
        rocket_release_cmd: bool,
        dt_s: float,
        surface_elevation_fn: Callable[[float, float], float] | None = None,
        wind_ned_mps: NDArray[np.float64] | None = None,
    ) -> PayloadState:
        """Advance hatch mechanism, handle rocket separation, and integrate ballistic flight."""
        if hatch_open_cmd and dt_s > 0.0:
            rate = 1.0 / self.cfg.hatch_open_duration_s
            self._state.hatch_open_fraction = min(
                1.0, self._state.hatch_open_fraction + rate * dt_s
            )
        self._state.hatch_fully_open = self._state.hatch_open_fraction >= 0.99

        if rocket_release_cmd and self._state.rocket_attached:
            if not self._state.hatch_fully_open:
                # Physical obstruction by closed/partially-open hatch (Spec Rule 3.7.14 / 6.6.6)
                self._state.hatch_collision = True
            else:
                R_b_n = quat_to_rotation_matrix(vehicle_state.quat_b_to_n)
                release_pos = vehicle_state.pos_ned_m + R_b_n @ self._rocket_exit_b
                nose_vel_body = vehicle_state.vel_body_mps + np.cross(
                    vehicle_state.omega_body_rad_s, self._rocket_exit_b
                )
                exit_vel_body = nose_vel_body + np.array(
                    [self.cfg.rocket_exit_speed_mps, 0.0, 0.0], dtype=np.float64
                )
                release_vel = R_b_n @ exit_vel_body

                self._state.rocket_attached = False
                self._state.rocket_release_time_s = vehicle_state.time_s
                self._state.recoil_active = True
                self._state.rocket_flight = RocketFlightState(
                    pos_ned_m=release_pos.copy(),
                    vel_ned_mps=release_vel.copy(),
                    release_pos_ned_m=release_pos.copy(),
                )

        if self._state.rocket_flight is not None and not self._state.rocket_flight.impacted:
            self._step_ballistic_rk4(
                dt_s,
                surface_elevation_fn=surface_elevation_fn,
                wind_ned_mps=wind_ned_mps,
            )

        return self._state
