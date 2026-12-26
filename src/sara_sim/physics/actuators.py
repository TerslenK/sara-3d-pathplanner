"""Propeller (K_T(J)/K_Q(J) + roll reaction torque) and X/+ tail fin actuator models.

Fin Indexing & Sign Convention:
- Looking forward from the stern along +x_b (+z_b down = 6 o'clock, +y_b starboard = 3 o'clock):
  Azimuthal angle gamma_i is measured clockwise from top (-z_b = 12 o'clock):
  - '+' layout: Fin 1 = 0 deg (top), Fin 2 = 90 deg (starboard),
                Fin 3 = 180 deg (bottom), Fin 4 = 270 deg (port).
  - 'X' layout: Fin 1 = 45 deg (top-starboard), Fin 2 = 135 deg (bottom-starboard),
                Fin 3 = 225 deg (bottom-port), Fin 4 = 315 deg (top-port).
- Outward hinge unit vector: e_h = [0, sin(gamma), -cos(gamma)].
- Tangential fin-normal unit vector: e_n = e_h x e_x = [0, -cos(gamma), -sin(gamma)].
- Positive deflection delta_i > 0 follows the right-hand rule about outward hinge axis e_h,
  producing positive lift along +e_n in forward surge (u > 0).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import FinConfig, VehicleConfig
from sara_sim.core.frames import cross3
from sara_sim.core.types import ActuatorCmd, ActuatorState


@dataclass(frozen=True, slots=True)
class FinGeometry:
    """Geometric placement and unit axes of a single tail control fin in body frame."""

    index: int
    azimuth_deg: float
    position_b_m: NDArray[np.float64]
    hinge_axis_b: NDArray[np.float64]
    normal_axis_b: NDArray[np.float64]


def compute_fin_geometries(fin_cfg: FinConfig) -> tuple[FinGeometry, ...]:
    """Build exact 4-fin geometry descriptors for 'X' or '+' tail layout."""
    azimuths_deg = (
        (45.0, 135.0, 225.0, 315.0) if fin_cfg.layout == "X" else (0.0, 90.0, 180.0, 270.0)
    )
    geoms: list[FinGeometry] = []
    for i, az_deg in enumerate(azimuths_deg, start=1):
        g_rad = math.radians(az_deg)
        e_h = np.array([0.0, math.sin(g_rad), -math.cos(g_rad)], dtype=np.float64)
        e_n = np.array([0.0, -math.cos(g_rad), -math.sin(g_rad)], dtype=np.float64)
        pos = (
            np.array([fin_cfg.fin_x_b_m, 0.0, 0.0], dtype=np.float64)
            + fin_cfg.fin_radial_center_m * e_h
        )
        geoms.append(
            FinGeometry(
                index=i,
                azimuth_deg=az_deg,
                position_b_m=pos,
                hinge_axis_b=e_h,
                normal_axis_b=e_n,
            )
        )
    return tuple(geoms)


def symmetric_elevator_fins_rad(
    elevator_rad: float, layout: Literal["X", "+"]
) -> NDArray[np.float64]:
    """Return 4-fin deflection vector producing pure nose-up pitch (M > 0) with zero Y, K, N."""
    if layout == "+":
        return np.array([0.0, -elevator_rad, 0.0, elevator_rad], dtype=np.float64)
    return np.array([-elevator_rad, -elevator_rad, elevator_rad, elevator_rad], dtype=np.float64)


def _fin_lift_drag_coeffs(alpha_rad: float, fin_cfg: FinConfig) -> tuple[float, float]:
    """Smooth pre-stall + post-stall blended airfoil polar (C_L, C_D)."""
    stall_rad = math.radians(fin_cfg.stall_angle_deg)
    abs_a = abs(alpha_rad)

    # Pre-stall linear lift + induced drag
    cl_pre = fin_cfg.cl_alpha_per_rad * alpha_rad
    cd_pre = fin_cfg.cd0 + (cl_pre * cl_pre) / (
        math.pi * fin_cfg.oswald_efficiency * fin_cfg.fin_aspect_ratio
    )

    # Post-stall flat-plate approximation
    cl_post = 1.05 * math.sin(2.0 * alpha_rad)
    cd_post = fin_cfg.cd0 + 1.8 * (math.sin(alpha_rad) ** 2)

    # Smooth sigmoid stall transition over ~3 deg around stall_rad
    blend_width = math.radians(3.0)
    z = max(-40.0, min(40.0, (abs_a - stall_rad) / blend_width))
    w_post = 1.0 / (1.0 + math.exp(-z))
    cl = (1.0 - w_post) * cl_pre + w_post * cl_post
    cd = (1.0 - w_post) * cd_pre + w_post * cd_post
    return (cl, cd)


class ActuatorModel:
    """High-realism propeller and 4-fin actuator dynamics and body-frame wrench computation."""

    def __init__(self, vehicle: VehicleConfig, dt_delay_ref_s: float = 0.005) -> None:
        self.vehicle = vehicle
        self.prop_cfg = vehicle.propulsion
        self.fin_cfg = vehicle.fins
        self.fin_geometries = compute_fin_geometries(self.fin_cfg)

        self._prop_rpm: float = 0.0
        self._fin_shaft_rad: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
        self._fin_deflections_rad: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
        self._bus_voltage_v: float | None = None
        self._fin_trim_bias_rad: NDArray[np.float64] = np.radians(
            np.asarray(self.fin_cfg.fin_trim_bias_deg, dtype=np.float64)
        )
        self._mean_chord_m: float = math.sqrt(
            self.fin_cfg.fin_area_m2 / max(self.fin_cfg.fin_aspect_ratio, 0.2)
        )

        delay_steps = max(0, round(self.fin_cfg.servo_delay_s / max(dt_delay_ref_s, 1e-6)))
        self._delay_steps = delay_steps
        self._fin_cmd_queue: deque[NDArray[np.float64]] = deque(
            [np.zeros(4, dtype=np.float64) for _ in range(delay_steps)],
            maxlen=max(1, delay_steps),
        )

    @property
    def prop_rpm(self) -> float:
        return self._prop_rpm

    @property
    def fin_deflections_rad(self) -> NDArray[np.float64]:
        return self._fin_deflections_rad.copy()

    def reset(
        self,
        prop_rpm: float = 0.0,
        fin_deflections_rad: NDArray[np.float64] | None = None,
    ) -> None:
        """Reset actuator internal states and servo delay queue."""
        self._prop_rpm = float(np.clip(prop_rpm, self.prop_cfg.min_rpm, self.prop_cfg.max_rpm))
        max_rad = math.radians(self.fin_cfg.max_deflection_deg)
        init_fins = (
            np.zeros(4, dtype=np.float64)
            if fin_deflections_rad is None
            else np.clip(np.asarray(fin_deflections_rad, dtype=np.float64), -max_rad, max_rad)
        )
        self._fin_shaft_rad = init_fins.copy()
        self._fin_deflections_rad = init_fins.copy()
        self._bus_voltage_v = None
        self._fin_cmd_queue.clear()
        for _ in range(self._delay_steps):
            self._fin_cmd_queue.append(init_fins.copy())

    def _voltage_scale(self, bus_voltage_v: float | None = None) -> float:
        """Compute BLDC/servo voltage scaling ratio V_bus / V_nom when coupling is enabled."""
        v_eff = self._bus_voltage_v if bus_voltage_v is None else bus_voltage_v
        if not self.prop_cfg.enable_voltage_coupling or v_eff is None:
            return 1.0
        return float(np.clip(v_eff / max(self.prop_cfg.nominal_bus_voltage_v, 1.0), 0.25, 1.15))

    def step_dynamics(
        self,
        cmd: ActuatorCmd,
        dt_s: float,
        bus_voltage_v: float | None = None,
        hinge_moments_nm: NDArray[np.float64] | None = None,
    ) -> None:
        """Advance motor lag, ESC deadband, voltage sag, servo delay/lag/torque & backlash."""
        if bus_voltage_v is not None:
            self._bus_voltage_v = float(bus_voltage_v)
        v_scale = self._voltage_scale()

        if cmd.emergency_cutoff:
            target_rpm = 0.0
            raw_fin_cmd = np.zeros(4, dtype=np.float64)
        else:
            raw_rpm = float(cmd.prop_rpm_cmd)
            if abs(raw_rpm) < self.prop_cfg.esc_deadband_rpm:
                raw_rpm = 0.0
            target_rpm = float(
                np.clip(
                    raw_rpm,
                    self.prop_cfg.min_rpm * v_scale,
                    self.prop_cfg.max_rpm * v_scale,
                )
            )
            max_rad = math.radians(self.fin_cfg.max_deflection_deg)
            raw_fin_cmd = np.clip(
                np.asarray(cmd.fin_deflections_cmd_rad, dtype=np.float64), -max_rad, max_rad
            )

        # Propeller motor/ESC first-order lag
        if dt_s > 0.0:
            tau_m = self.prop_cfg.motor_time_constant_s
            alpha_m = 1.0 - math.exp(-dt_s / tau_m) if tau_m > 1e-9 else 1.0
            self._prop_rpm += alpha_m * (target_rpm - self._prop_rpm)

        # Servo transport delay queue
        if self._delay_steps > 0:
            delayed_cmd = self._fin_cmd_queue[0].copy()
            self._fin_cmd_queue.append(raw_fin_cmd.copy())
        else:
            delayed_cmd = raw_fin_cmd

        # First-order servo lag + hydrodynamic hinge torque speed-torque curve + gear backlash
        if dt_s > 0.0:
            tau_s = self.fin_cfg.servo_time_constant_s
            alpha_s = 1.0 - math.exp(-dt_s / tau_s) if tau_s > 1e-9 else 1.0
            desired_delta = alpha_s * (delayed_cmd - self._fin_shaft_rad)
            base_max_step = math.radians(self.fin_cfg.slew_rate_deg_s) * dt_s

            tau_max_eff = self.fin_cfg.servo_max_torque_nm * v_scale
            if tau_max_eff > 1e-9 and hinge_moments_nm is not None:
                step_vec = np.zeros(4, dtype=np.float64)
                for i in range(4):
                    mh = float(hinge_moments_nm[i])
                    des = float(desired_delta[i])
                    r_load = abs(mh) / tau_max_eff
                    if r_load >= 1.0:
                        # Hydrodynamic torque overcomes servo stall limit -> blade blowback
                        blowback_sign = 1.0 if mh > 0.0 else -1.0
                        step_vec[i] = blowback_sign * base_max_step * min(1.0, r_load - 1.0)
                    elif des * mh < 0.0:
                        # Opposing hydrodynamic load -> linear DC servo speed-torque derating
                        lim = base_max_step * max(0.0, 1.0 - r_load)
                        step_vec[i] = float(np.clip(des, -lim, lim))
                    else:
                        step_vec[i] = float(np.clip(des, -base_max_step, base_max_step))
                self._fin_shaft_rad += step_vec
            else:
                self._fin_shaft_rad += np.clip(desired_delta, -base_max_step, base_max_step)

            max_rad = math.radians(self.fin_cfg.max_deflection_deg)
            self._fin_shaft_rad = np.clip(self._fin_shaft_rad, -max_rad, max_rad)

            # Mechanical gear backlash between servo output shaft and fin blade
            half_play = 0.5 * math.radians(self.fin_cfg.servo_backlash_deg)
            if half_play <= 1e-12:
                self._fin_deflections_rad = self._fin_shaft_rad.copy()
            else:
                for i in range(4):
                    diff = float(self._fin_shaft_rad[i] - self._fin_deflections_rad[i])
                    if diff > half_play:
                        self._fin_deflections_rad[i] = self._fin_shaft_rad[i] - half_play
                    elif diff < -half_play:
                        self._fin_deflections_rad[i] = self._fin_shaft_rad[i] + half_play
                self._fin_deflections_rad = np.clip(self._fin_deflections_rad, -max_rad, max_rad)

    def propeller_wrench(
        self,
        u_rel_mps: float,
        rho_kg_m3: float,
        prop_submergence: float = 1.0,
        prop_depth_below_surface_m: float | None = None,
        prop_rpm_override: float | None = None,
        include_roll_torque: bool | None = None,
    ) -> tuple[float, float]:
        """Compute propeller thrust T [N] and axial roll reaction torque K_prop [N*m].

        Includes optional Smogeli (2006) free-surface ventilation air-drawing loss when
        the propeller shaft approaches within 2.2 * R_p of the water surface.
        """
        rpm = self._prop_rpm if prop_rpm_override is None else prop_rpm_override
        sub = float(np.clip(prop_submergence, 0.0, 1.0))
        if abs(rpm) < 1e-6 or sub <= 1e-9:
            return (0.0, 0.0)

        # Smogeli smooth ventilation factor beta_V(h / R_p)
        vent_factor = 1.0
        if self.prop_cfg.enable_surface_ventilation and prop_depth_below_surface_m is not None:
            r_p = 0.5 * self.prop_cfg.propeller_diameter_m
            h_over_r = prop_depth_below_surface_m / max(r_p, 1e-6)
            if h_over_r < 2.2:
                # Smooth ramp from 0.25 at h/R=0 (half-immersed) to 1.0 at h/R>=2.2
                s_v = max(0.0, min(1.0, (h_over_r + 0.5) / 2.7))
                vent_factor = 0.20 + 0.80 * (s_v * s_v * (3.0 - 2.0 * s_v))
        eff_sub = sub * vent_factor

        n_rps = rpm / 60.0
        dp = self.prop_cfg.propeller_diameter_m
        u_a = (1.0 - self.prop_cfg.wake_fraction) * u_rel_mps

        # Advance ratio J (clamped cleanly across four-quadrant operation)
        j_val = (u_a / (n_rps * dp)) if abs(n_rps) > 1e-6 else 0.0
        j_eff = float(np.clip(j_val, -0.5, 1.8))

        kt0, kt1, kt2 = self.prop_cfg.kt_coeffs
        kq0, kq1, kq2 = self.prop_cfg.kq_coeffs

        if n_rps >= 0.0:
            kt = max(0.0, kt0 + kt1 * j_eff + kt2 * j_eff * j_eff)
            kq = max(0.0, kq0 + kq1 * j_eff + kq2 * j_eff * j_eff)
            thrust_n = (
                eff_sub
                * (1.0 - self.prop_cfg.thrust_deduction)
                * rho_kg_m3
                * (n_rps * n_rps)
                * (dp**4)
                * kt
            )
            torque_mag = eff_sub * rho_kg_m3 * (n_rps * n_rps) * (dp**5) * kq
        else:
            # Reverse thrust has ~70% bollard efficiency relative to forward
            j_rev = max(0.0, -j_eff)
            kt = 0.70 * max(0.0, kt0 + kt1 * j_rev + kt2 * j_rev * j_rev)
            kq = 0.75 * max(0.0, kq0 + kq1 * j_rev + kq2 * j_rev * j_rev)
            thrust_n = (
                -eff_sub
                * (1.0 - self.prop_cfg.thrust_deduction)
                * rho_kg_m3
                * (n_rps * n_rps)
                * (dp**4)
                * kt
            )
            torque_mag = -eff_sub * rho_kg_m3 * (n_rps * n_rps) * (dp**5) * kq

        # ESC/motor mechanical shaft-power ceiling scaled by live bus voltage sag
        omega_prop = abs(2.0 * math.pi * n_rps)
        raw_power_w = abs(torque_mag) * omega_prop
        max_power_eff = self.prop_cfg.max_shaft_power_w * self._voltage_scale()
        if raw_power_w > max_power_eff > 0.0:
            power_scale = max_power_eff / raw_power_w
            torque_mag *= power_scale
            # Actuator-disk momentum scaling: T ~ P^(2/3)
            thrust_n *= power_scale ** (2.0 / 3.0)

        use_roll = (
            self.prop_cfg.enable_roll_reaction_torque
            if include_roll_torque is None
            else include_roll_torque
        )
        # Right-hand prop spinning +x_b imparts negative (-x_b) reaction roll torque on the hull.
        roll_torque_nm = (-float(self.prop_cfg.handedness) * torque_mag) if use_roll else 0.0
        return (float(thrust_n), float(roll_torque_nm))

    def _prop_induced_inflow_mps(
        self, thrust_n: float, u_rel_mps: float, rho_kg_m3: float
    ) -> tuple[float, float]:
        """Momentum actuator-disk axial induced inflow & tangential swirl over tail fins."""
        k_inflow = self.prop_cfg.fin_suction_inflow_factor
        k_swirl = self.prop_cfg.swirl_inflow_factor
        if (k_inflow <= 0.0 and k_swirl <= 0.0) or abs(thrust_n) <= 1e-6:
            return (0.0, 0.0)
        a_disk = 0.25 * math.pi * (self.prop_cfg.propeller_diameter_m**2)
        u_a = max(0.0, (1.0 - self.prop_cfg.wake_fraction) * u_rel_mps)
        u_ind = 0.5 * (
            math.sqrt(u_a * u_a + 2.0 * abs(thrust_n) / max(rho_kg_m3 * a_disk, 1e-6)) - u_a
        )
        axial_inflow = float(k_inflow * u_ind) if thrust_n > 0.0 else 0.0
        spin_sign = 1.0 if self._prop_rpm >= 0.0 else -1.0
        swirl_mps = float(k_swirl * spin_sign * float(self.prop_cfg.handedness) * u_ind)
        return (axial_inflow, swirl_mps)

    def _compute_fin_wrench_and_hinge(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        fin_submergence: NDArray[np.float64] | None = None,
        fin_deflections_override_rad: NDArray[np.float64] | None = None,
        prop_inflow_mps: float = 0.0,
        prop_swirl_mps: float = 0.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Compute body-frame fin force [N], moment [N*m], and per-fin hinge moments [N*m]."""
        v_r = nu_r[0:3]
        omega = nu_r[3:6]
        deltas = (
            self._fin_deflections_rad
            if fin_deflections_override_rad is None
            else np.asarray(fin_deflections_override_rad, dtype=np.float64)
        )
        subs = (
            np.ones(4, dtype=np.float64)
            if fin_submergence is None
            else np.clip(np.asarray(fin_submergence, dtype=np.float64), 0.0, 1.0)
        )

        total_f = np.zeros(3, dtype=np.float64)
        total_m = np.zeros(3, dtype=np.float64)
        hinge_m = np.zeros(4, dtype=np.float64)
        e_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        eff_scale = self.fin_cfg.effectiveness_scale
        k_body = self.fin_cfg.body_interference_factor
        hinge_arm_m = self._mean_chord_m * self.fin_cfg.fin_hinge_offset_chord_frac

        for idx, fg in enumerate(self.fin_geometries):
            sub_i = float(subs[idx])
            if sub_i <= 1e-9:
                continue

            v_fin = v_r + cross3(omega, fg.position_b_m)
            u_i = float(v_fin[0]) + prop_inflow_mps
            v_n_i = float(np.dot(v_fin, fg.normal_axis_b)) * k_body + prop_swirl_mps
            speed_2d = math.hypot(u_i, v_n_i)
            if speed_2d < 1e-6:
                continue

            delta_i = float(deltas[idx] + self._fin_trim_bias_rad[idx])
            # Effective AoA producing lift along +e_n when u_i >= 0
            if u_i >= 0.0:
                alpha_flow = math.atan2(v_n_i, u_i)
                alpha_eff = delta_i - alpha_flow
                e_drag = -(u_i * e_x + v_n_i * fg.normal_axis_b) / speed_2d
                e_lift = (-v_n_i * e_x + u_i * fg.normal_axis_b) / speed_2d
            else:
                alpha_flow = math.atan2(v_n_i, -u_i)
                alpha_eff = -delta_i - alpha_flow
                e_drag = -(u_i * e_x + v_n_i * fg.normal_axis_b) / speed_2d
                e_lift = (v_n_i * e_x - u_i * fg.normal_axis_b) / speed_2d

            cl, cd = _fin_lift_drag_coeffs(alpha_eff, self.fin_cfg)
            q_dyn = (
                0.5
                * rho_kg_m3
                * (speed_2d * speed_2d)
                * self.fin_cfg.fin_area_m2
                * sub_i
                * eff_scale
            )
            f_i = q_dyn * (cl * e_lift + cd * e_drag)
            m_i = cross3(fg.position_b_m, f_i)
            # Restoring hydrodynamic hinge moment opposing positive deflection (C_P aft of hinge)
            hinge_m[idx] = -q_dyn * cl * hinge_arm_m

            total_f += f_i
            total_m += m_i

        return (total_f, total_m, hinge_m)

    def fin_wrench(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        fin_submergence: NDArray[np.float64] | None = None,
        fin_deflections_override_rad: NDArray[np.float64] | None = None,
        prop_inflow_mps: float = 0.0,
        prop_swirl_mps: float = 0.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute total body-frame fin force [N] and moment [N*m] across all 4 tail fins."""
        total_f, total_m, _ = self._compute_fin_wrench_and_hinge(
            nu_r=nu_r,
            rho_kg_m3=rho_kg_m3,
            fin_submergence=fin_submergence,
            fin_deflections_override_rad=fin_deflections_override_rad,
            prop_inflow_mps=prop_inflow_mps,
            prop_swirl_mps=prop_swirl_mps,
        )
        return (total_f, total_m)

    def evaluate_state(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        prop_submergence: float = 1.0,
        prop_depth_below_surface_m: float | None = None,
        fin_submergence: NDArray[np.float64] | None = None,
        include_roll_torque: bool | None = None,
    ) -> ActuatorState:
        """Compute complete instantaneous ActuatorState and body-frame forces/moments."""
        thrust_n, roll_torque_nm = self.propeller_wrench(
            u_rel_mps=float(nu_r[0]),
            rho_kg_m3=rho_kg_m3,
            prop_submergence=prop_submergence,
            prop_depth_below_surface_m=prop_depth_below_surface_m,
            include_roll_torque=include_roll_torque,
        )
        inflow_mps, swirl_mps = self._prop_induced_inflow_mps(thrust_n, float(nu_r[0]), rho_kg_m3)
        use_swirl = (
            self.prop_cfg.enable_roll_reaction_torque
            if include_roll_torque is None
            else include_roll_torque
        )
        fin_f, fin_m, hinge_m = self._compute_fin_wrench_and_hinge(
            nu_r=nu_r,
            rho_kg_m3=rho_kg_m3,
            fin_submergence=fin_submergence,
            prop_inflow_mps=inflow_mps,
            prop_swirl_mps=swirl_mps if use_swirl else 0.0,
        )
        return ActuatorState(
            prop_rpm=self._prop_rpm,
            fin_deflections_rad=self._fin_deflections_rad.copy(),
            prop_thrust_n=thrust_n,
            prop_roll_torque_nm=roll_torque_nm,
            fin_forces_body_n=fin_f,
            fin_moments_body_nm=fin_m,
            fin_hinge_moments_nm=hinge_m,
        )
