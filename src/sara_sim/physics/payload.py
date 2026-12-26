"""Hatch mechanism, rocket separation (mass/CG/recoil/rail tip-off), and 6-DOF flight."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import VehicleConfig
from sara_sim.core.frames import (
    GRAVITY_MPS2,
    quat_derivative,
    quat_normalize,
    quat_to_euler_rad,
    quat_to_rotation_matrix,
)
from sara_sim.core.types import PayloadState, RocketFlightState, VehicleState


class PayloadModel:
    """Models nose hatch perturbation, rail launch dynamics, and 6-DOF aerodynamic rocket flight."""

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
        self._tube_flood_cg_b = np.asarray(self.cfg.tube_flood_cg_b_m, dtype=np.float64)
        self._rocket_area_m2 = 0.25 * math.pi * (self.cfg.rocket_diameter_m**2)
        self._rocket_inertia = np.array(
            [
                self.cfg.rocket_inertia_axial_kg_m2,
                self.cfg.rocket_inertia_transverse_kg_m2,
                self.cfg.rocket_inertia_transverse_kg_m2,
            ],
            dtype=np.float64,
        )

        self._state = PayloadState()

    @property
    def state(self) -> PayloadState:
        return self._state

    def reset(self) -> None:
        """Reset hatch to closed and model rocket to attached inside nose tube."""
        self._state = PayloadState()

    def effective_exit_speed_mps(self) -> float:
        """Net launch-tube muzzle exit speed after guide-rail sliding friction loss [m/s]."""
        dv_fric = (
            self.cfg.rocket_tube_friction_n * self.cfg.rocket_launch_stroke_s
        ) / self.cfg.rocket_mass_kg
        return max(1.0, self.cfg.rocket_exit_speed_mps - dv_fric)

    def current_mass_properties(
        self,
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """Return instantaneous (mass_kg, r_cg_b_m, inertia_kg_m2) with separation & tube flood."""
        if self._state.rocket_attached:
            m_cur = self._base_mass_kg
            r_cg_cur = self._base_cg_b.copy()
            i_cur = self._base_inertia.copy()
        else:
            m_r = self.cfg.rocket_mass_kg
            m_cur = max(1.0, self._base_mass_kg - m_r)
            # Rigid-body mass conservation about fixed body origin O_b (Spec Rule 3.4.13)
            r_cg_cur = (self._base_mass_kg * self._base_cg_b - m_r * self._rocket_cg_b) / m_cur

            # Remove rocket point-mass parallel-axis contribution from I_o
            r_sq = float(np.dot(self._rocket_cg_b, self._rocket_cg_b))
            i_rocket_o = m_r * (r_sq * np.eye(3) - np.outer(self._rocket_cg_b, self._rocket_cg_b))
            i_cur = self._base_inertia - i_rocket_o
            # Keep strictly positive definite even for extreme custom configs
            eigvals = np.linalg.eigvalsh(i_cur)
            if float(np.min(eigvals)) <= 1e-4:
                i_cur = 0.5 * self._base_inertia

        # Entrained water mass inside open nose launch tube (added-weight naval architecture model)
        m_flood = self._state.tube_flood_fraction * self.cfg.tube_flood_water_mass_kg
        if m_flood > 1e-9:
            m_tot = m_cur + m_flood
            r_cg_tot = (m_cur * r_cg_cur + m_flood * self._tube_flood_cg_b) / m_tot
            rf_sq = float(np.dot(self._tube_flood_cg_b, self._tube_flood_cg_b))
            i_flood = m_flood * (
                rf_sq * np.eye(3) - np.outer(self._tube_flood_cg_b, self._tube_flood_cg_b)
            )
            return (m_tot, r_cg_tot, i_cur + i_flood)

        return (m_cur, r_cg_cur, i_cur)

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
                    self.cfg.rocket_mass_kg * self.effective_exit_speed_mps()
                ) / self.cfg.rocket_launch_stroke_s
                wrench[0] -= recoil_force_n
                self._state.recoil_active = True
            else:
                self._state.recoil_active = False
        else:
            self._state.recoil_active = False

        return wrench

    def _rocket_6dof_derivative(
        self,
        y: NDArray[np.float64],
        wind_ned_mps: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute 13-element 6-DOF rocket state derivative [pos(3), vel(3), quat(4), omega(3)]."""
        vel_n = y[3:6]
        quat = quat_normalize(y[6:10])
        omega_b = y[10:13]
        R_r_n = quat_to_rotation_matrix(quat)

        v_rel_n = vel_n - wind_ned_mps if wind_ned_mps is not None else vel_n
        v_rel_b = R_r_n.T @ v_rel_n
        speed = float(np.linalg.norm(v_rel_b))

        f_aero_b = np.zeros(3, dtype=np.float64)
        m_aero_b = np.zeros(3, dtype=np.float64)

        if speed > 1e-4:
            rho = self.cfg.rocket_air_density_kg_m3
            area = self._rocket_area_m2
            length = self.cfg.rocket_length_m
            diam = self.cfg.rocket_diameter_m
            q_dyn = 0.5 * rho * speed * speed

            u_b = float(v_rel_b[0])
            v_perp = np.array([0.0, float(v_rel_b[1]), float(v_rel_b[2])], dtype=np.float64)
            v_perp_mag = float(np.linalg.norm(v_perp))
            alpha_tot = math.atan2(v_perp_mag, max(abs(u_b), 1e-4))
            sin_a = v_perp_mag / speed

            # Body-axis aerodynamics (Barrowman/OpenRocket): axial drag + normal lift/crossflow
            f_axial_b = np.array(
                [-q_dyn * area * self.cfg.rocket_air_drag_coeff * (u_b / speed), 0.0, 0.0],
                dtype=np.float64,
            )
            stall_taper = 1.0 / (1.0 + (alpha_tot / 0.65) ** 2)
            forward_factor = max(0.0, u_b / speed)
            cd_cross = 1.1 if self.cfg.rocket_air_drag_coeff > 0.0 else 0.0
            cn_eff = (
                self.cfg.rocket_cl_alpha_per_rad * forward_factor * stall_taper + cd_cross * sin_a
            )
            f_normal_b = -q_dyn * area * cn_eff * (v_perp / speed)
            f_aero_b = f_axial_b + f_normal_b

            # Weathercock restoring moment: C_P aft of C_G by static margin d_sm > 0
            # M_restoring = r_cp x F_normal = [-d_sm, 0, 0] x [0, Fy, Fz] = [0, +d_sm*Fz, -d_sm*Fy]
            if self.cfg.rocket_cl_alpha_per_rad > 1e-6:
                d_sm = length * (
                    self.cfg.rocket_cm_alpha_per_rad / self.cfg.rocket_cl_alpha_per_rad
                )
            else:
                d_sm = 0.0
            m_weathercock = np.array(
                [0.0, d_sm * float(f_normal_b[2]), -d_sm * float(f_normal_b[1])],
                dtype=np.float64,
            )

            # Fin aerodynamic pitch/yaw/roll damping moments
            v_ref = max(speed, 0.5)
            c_damp_tr = (
                q_dyn * area * length * self.cfg.rocket_cm_q_per_rad * (length / (2.0 * v_ref))
            )
            c_damp_ax = q_dyn * area * diam * 0.25 * (diam / (2.0 * v_ref))
            m_damp = np.array(
                [
                    -c_damp_ax * float(omega_b[0]),
                    -c_damp_tr * float(omega_b[1]),
                    -c_damp_tr * float(omega_b[2]),
                ],
                dtype=np.float64,
            )
            m_aero_b = m_weathercock + m_damp

        acc_n = (
            np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64)
            + (R_r_n @ f_aero_b) / self.cfg.rocket_mass_kg
        )
        quat_dot = quat_derivative(quat, omega_b)

        # Rigid-body Euler rotational dynamics I*omega_dot + omega x (I*omega) = M_aero
        h_ang = self._rocket_inertia * omega_b
        omega_dot = (m_aero_b - np.cross(omega_b, h_ang)) / self._rocket_inertia

        return np.concatenate((vel_n, acc_n, quat_dot, omega_dot))

    def _step_ballistic_rk4(
        self,
        dt_s: float,
        surface_elevation_fn: Callable[[float, float], float] | None = None,
        wind_ned_mps: NDArray[np.float64] | None = None,
    ) -> None:
        rf = self._state.rocket_flight
        if rf is None or rf.impacted or dt_s <= 0.0:
            return

        y0 = np.concatenate((rf.pos_ned_m, rf.vel_ned_mps, rf.quat_b_to_n, rf.omega_body_rad_s))
        p0 = rf.pos_ned_m.copy()
        v0 = rf.vel_ned_mps.copy()

        k1 = self._rocket_6dof_derivative(y0, wind_ned_mps)
        k2 = self._rocket_6dof_derivative(y0 + 0.5 * dt_s * k1, wind_ned_mps)
        k3 = self._rocket_6dof_derivative(y0 + 0.5 * dt_s * k2, wind_ned_mps)
        k4 = self._rocket_6dof_derivative(y0 + dt_s * k3, wind_ned_mps)

        y1 = y0 + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        p1 = y1[0:3]
        v1 = y1[3:6]
        q1 = quat_normalize(y1[6:10])
        w1 = y1[10:13]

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
            rf.quat_b_to_n = q1
            rf.omega_body_rad_s = np.zeros(3, dtype=np.float64)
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
            rf.quat_b_to_n = q1
            rf.omega_body_rad_s = w1
            rf.horizontal_distance_m = float(
                math.hypot(
                    float(p1[0] - rf.release_pos_ned_m[0]),
                    float(p1[1] - rf.release_pos_ned_m[1]),
                )
            )

        r_rad, p_rad, y_rad = quat_to_euler_rad(rf.quat_b_to_n)
        rf.roll_deg = math.degrees(r_rad)
        rf.pitch_deg = math.degrees(p_rad)
        rf.yaw_deg = math.degrees(y_rad)

    def step(
        self,
        vehicle_state: VehicleState,
        hatch_open_cmd: bool,
        rocket_release_cmd: bool,
        dt_s: float,
        surface_elevation_fn: Callable[[float, float], float] | None = None,
        wind_ned_mps: NDArray[np.float64] | None = None,
    ) -> PayloadState:
        """Advance hatch mechanism, handle rocket separation, and integrate 6-DOF flight."""
        if hatch_open_cmd and dt_s > 0.0:
            rate = 1.0 / self.cfg.hatch_open_duration_s
            self._state.hatch_open_fraction = min(
                1.0, self._state.hatch_open_fraction + rate * dt_s
            )
        self._state.hatch_fully_open = self._state.hatch_open_fraction >= 0.99

        # Nose launch-tube free-flooding / draining dynamics when hatch is open
        if self.cfg.tube_flood_water_mass_kg > 0.0 and dt_s > 0.0:
            R_b_n_now = quat_to_rotation_matrix(vehicle_state.quat_b_to_n)
            nose_pos_ned = vehicle_state.pos_ned_m + R_b_n_now @ self._rocket_exit_b
            zeta_nose = (
                surface_elevation_fn(float(nose_pos_ned[0]), float(nose_pos_ned[1]))
                if surface_elevation_fn is not None
                else 0.0
            )
            nose_sub = float(np.clip((float(nose_pos_ned[2]) - zeta_nose + 0.03) / 0.08, 0.0, 1.0))
            target_flood = self._state.hatch_open_fraction * nose_sub
            tau_f = self.cfg.tube_flood_time_constant_s
            alpha_f = 1.0 - math.exp(-dt_s / tau_f)
            self._state.tube_flood_fraction = float(
                np.clip(
                    self._state.tube_flood_fraction
                    + alpha_f * (target_flood - self._state.tube_flood_fraction),
                    0.0,
                    1.0,
                )
            )

        if rocket_release_cmd and self._state.rocket_attached:
            if not self._state.hatch_fully_open:
                # Physical obstruction by closed/partially-open hatch (Spec Rule 3.7.14 / 6.6.6)
                self._state.hatch_collision = True
            else:
                R_b_n = quat_to_rotation_matrix(vehicle_state.quat_b_to_n)
                v_exit_eff = self.effective_exit_speed_mps()
                release_pos = vehicle_state.pos_ned_m + R_b_n @ self._rocket_exit_b
                nose_vel_body = vehicle_state.vel_body_mps + np.cross(
                    vehicle_state.omega_body_rad_s, self._rocket_exit_b
                )
                exit_vel_body = nose_vel_body + np.array([v_exit_eff, 0.0, 0.0], dtype=np.float64)
                release_vel = R_b_n @ exit_vel_body

                # Rail-exit tip-off angular rate: SARA body pitch/yaw rate + overhang gravity dip
                s_tip = self.cfg.rocket_tipoff_rate_scale
                dt_overhang = 0.25 * self.cfg.rocket_length_m / max(v_exit_eff, 1.0)
                q_grav_tip = (
                    -s_tip
                    * (
                        self.cfg.rocket_mass_kg
                        * GRAVITY_MPS2
                        * math.cos(vehicle_state.pitch_rad)
                        * (0.25 * self.cfg.rocket_length_m)
                        / self.cfg.rocket_inertia_transverse_kg_m2
                    )
                    * dt_overhang
                )
                omega_init = np.array(
                    [
                        0.0,
                        s_tip * float(vehicle_state.omega_body_rad_s[1]) + q_grav_tip,
                        s_tip * float(vehicle_state.omega_body_rad_s[2]),
                    ],
                    dtype=np.float64,
                )
                q_init = quat_normalize(vehicle_state.quat_b_to_n.copy())
                r0, p0, y0 = quat_to_euler_rad(q_init)

                self._state.rocket_attached = False
                self._state.rocket_release_time_s = vehicle_state.time_s
                self._state.recoil_active = True
                self._state.rocket_flight = RocketFlightState(
                    pos_ned_m=release_pos.copy(),
                    vel_ned_mps=release_vel.copy(),
                    release_pos_ned_m=release_pos.copy(),
                    quat_b_to_n=q_init,
                    omega_body_rad_s=omega_init,
                    roll_deg=math.degrees(r0),
                    pitch_deg=math.degrees(p0),
                    yaw_deg=math.degrees(y0),
                )

        if self._state.rocket_flight is not None and not self._state.rocket_flight.impacted:
            self._step_ballistic_rk4(
                dt_s,
                surface_elevation_fn=surface_elevation_fn,
                wind_ned_mps=wind_ned_mps,
            )

        return self._state
