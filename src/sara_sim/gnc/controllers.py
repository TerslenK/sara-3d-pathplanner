"""Cascaded AUV PID controllers with 1/u^2 dynamic-pressure scheduling & back-calculation AW."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sara_sim.config.schemas import VehicleConfig
from sara_sim.core.frames import wrap_angle_rad
from sara_sim.core.types import EstimatedState
from sara_sim.gnc.allocation import AllocationResult, ControlAllocator
from sara_sim.physics.hydrodynamics import total_straight_axial_drag_quad_n_s2_m2


class PIDController:
    """Discrete PID with optional external derivative rate and back-calculation anti-windup."""

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        out_min: float,
        out_max: float,
        kb_antiwindup: float | None = None,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.out_min = out_min
        self.out_max = out_max
        self.kb = (
            kb_antiwindup
            if kb_antiwindup is not None
            else (math.sqrt(abs(kp * ki)) if ki > 0.0 else 0.0)
        )
        self._integrator = 0.0
        self._prev_meas: float | None = None

    def reset(self) -> None:
        self._integrator = 0.0
        self._prev_meas = None

    def step(
        self,
        error: float,
        dt_s: float,
        meas_rate: float | None = None,
        meas_value: float | None = None,
        gain_scale: float = 1.0,
    ) -> float:
        """Compute saturated PID output with derivative-on-measurement and back-calculation AW."""
        if meas_rate is not None:
            d_term = -self.kd * meas_rate
        elif meas_value is not None and self._prev_meas is not None and dt_s > 1e-9:
            d_term = -self.kd * ((meas_value - self._prev_meas) / dt_s)
        else:
            d_term = 0.0
        if meas_value is not None:
            self._prev_meas = meas_value

        p_term = self.kp * error
        u_unsat = gain_scale * (p_term + self._integrator + d_term)
        u_sat = float(np.clip(u_unsat, self.out_min, self.out_max))

        if dt_s > 0.0 and self.ki > 0.0:
            aw_corr = self.kb * (u_sat - u_unsat) / max(gain_scale, 1e-3)
            self._integrator += (self.ki * error + aw_corr) * dt_s
            max_i = max(abs(self.out_min), abs(self.out_max)) / max(gain_scale, 0.25)
            self._integrator = float(np.clip(self._integrator, -max_i, max_i))

        return u_sat


@dataclass(slots=True)
class ControllerGains:
    """Tuned cascaded PID gains for SARA default torpedo dynamics."""

    # Pitch inner loop (theta [rad] -> virtual pitch command u_M [rad])
    kp_pitch: float = 1.80
    ki_pitch: float = 0.35
    kd_pitch: float = 0.65

    # Yaw inner loop (psi [rad] -> virtual yaw command u_N [rad]) + curvature turn feedforward
    kp_yaw: float = 2.20
    ki_yaw: float = 0.10
    kd_yaw: float = 0.65
    k_yaw_rate_ff: float = 0.55

    # Active roll stabilization loop (phi [rad] -> virtual roll command u_K [rad])
    active_roll_control: bool = True
    kp_roll: float = 1.20
    ki_roll: float = 2.20
    kd_roll: float = 0.22

    # Surge speed trim loop (u_err [m/s] -> RPM trim around analytical feedforward)
    kp_surge_rpm: float = 480.0
    ki_surge_rpm: float = 160.0
    kd_surge_rpm: float = 35.0

    # Dynamic-pressure gain scheduling reference speed u_nom [m/s]
    u_sched_nom_mps: float = 2.0
    sched_min: float = 0.35
    sched_max: float = 3.0


@dataclass(frozen=True, slots=True)
class ControlOutput:
    """Controller output with actuator commands and allocation diagnostics."""

    prop_rpm_cmd: float
    allocation: AllocationResult
    u_roll_virt_rad: float
    u_pitch_virt_rad: float
    u_yaw_virt_rad: float
    q_gain_scale: float


class CascadedAUVController:
    """Cascaded surge + attitude (pitch/q, yaw/r, roll/p) controller with X/+ allocation."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        gains: ControllerGains | None = None,
        water_density_kg_m3: float = 1025.0,
    ) -> None:
        self.vehicle = vehicle
        self.gains = gains if gains is not None else ControllerGains()
        self.rho = water_density_kg_m3
        self.allocator = ControlAllocator(vehicle.fins)

        max_fin_rad = math.radians(vehicle.fins.max_deflection_deg)
        self.pitch_pid = PIDController(
            self.gains.kp_pitch,
            self.gains.ki_pitch,
            self.gains.kd_pitch,
            out_min=-max_fin_rad,
            out_max=max_fin_rad,
        )
        self.yaw_pid = PIDController(
            self.gains.kp_yaw,
            self.gains.ki_yaw,
            self.gains.kd_yaw,
            out_min=-max_fin_rad,
            out_max=max_fin_rad,
        )
        self.roll_pid = PIDController(
            self.gains.kp_roll,
            self.gains.ki_roll,
            self.gains.kd_roll,
            out_min=-0.6 * max_fin_rad,
            out_max=0.6 * max_fin_rad,
        )
        self.surge_pid = PIDController(
            self.gains.kp_surge_rpm,
            self.gains.ki_surge_rpm,
            self.gains.kd_surge_rpm,
            out_min=vehicle.propulsion.min_rpm,
            out_max=vehicle.propulsion.max_rpm,
        )

        # Precompute linear surge damping (quadratic drag evaluated via ITTC-1957 + shroud helper)
        self._drag_lin = vehicle.hydrodynamics.drag_scale * (
            vehicle.hydrodynamics.linear_surge_damping_n_s_m
        )

    def reset(self) -> None:
        """Reset all inner-loop PID integrators cleanly."""
        self.pitch_pid.reset()
        self.yaw_pid.reset()
        self.roll_pid.reset()
        self.surge_pid.reset()

    def feedforward_rpm(self, u_ref_mps: float) -> float:
        """Analytically invert propeller K_T(J) vs hull+fin axial drag at target surge speed."""
        if u_ref_mps <= 1e-4:
            return 0.0
        prop = self.vehicle.propulsion
        dp = prop.propeller_diameter_m
        kt0, kt1, _ = prop.kt_coeffs
        drag_quad = total_straight_axial_drag_quad_n_s2_m2(self.vehicle, u_ref_mps, self.rho)
        drag_n = self._drag_lin * u_ref_mps + drag_quad * (u_ref_mps * u_ref_mps)

        c_t = (1.0 - prop.thrust_deduction) * self.rho * (dp**4)
        a_q = c_t * kt0
        b_q = c_t * kt1 * (1.0 - prop.wake_fraction) * u_ref_mps / dp
        disc = b_q * b_q + 4.0 * a_q * drag_n
        if a_q <= 1e-12 or disc < 0.0:
            return 0.0
        n_rps = (-b_q + math.sqrt(disc)) / (2.0 * a_q)
        return float(np.clip(n_rps * 60.0, prop.min_rpm, prop.max_rpm))

    def step(
        self,
        est: EstimatedState,
        u_ref_mps: float,
        theta_d_rad: float,
        psi_d_rad: float,
        dt_s: float,
        phi_d_rad: float = 0.0,
        disable_fins: bool = False,
        r_ff_rad_s: float = 0.0,
    ) -> ControlOutput:
        """Compute propeller RPM and 4-fin deflection commands from estimated state & references."""
        u_est = float(est.vel_body_mps[0])
        p_est, q_est, r_est = (
            float(est.omega_body_rad_s[0]),
            float(est.omega_body_rad_s[1]),
            float(est.omega_body_rad_s[2]),
        )
        phi_est, theta_est, psi_est = (
            float(est.euler_rad[0]),
            float(est.euler_rad[1]),
            float(est.euler_rad[2]),
        )

        # Surge feedforward + saturation-aware PID trim (prevents startup integrator windup!)
        if u_ref_mps <= 1e-4:
            rpm_cmd = 0.0
            self.surge_pid.reset()
        else:
            rpm_ff = self.feedforward_rpm(u_ref_mps)
            # Align PID output clamps with remaining headroom around rpm_ff so anti-windup
            # engages immediately whenever rpm_ff + rpm_trim hits thruster min/max limits.
            self.surge_pid.out_min = max(self.vehicle.propulsion.min_rpm - rpm_ff, -800.0)
            self.surge_pid.out_max = min(self.vehicle.propulsion.max_rpm - rpm_ff, 800.0)
            rpm_trim = self.surge_pid.step(u_ref_mps - u_est, dt_s, meas_value=u_est)
            rpm_cmd = float(
                np.clip(
                    rpm_ff + rpm_trim,
                    self.vehicle.propulsion.min_rpm,
                    self.vehicle.propulsion.max_rpm,
                )
            )

        # Dynamic-pressure gain scheduling: fin authority scales with u^2
        u_eff = max(abs(u_est), self.vehicle.limits.u_min_mps)
        q_scale = float(
            np.clip(
                (self.gains.u_sched_nom_mps / u_eff) ** 2,
                self.gains.sched_min,
                self.gains.sched_max,
            )
        )

        if disable_fins:
            alloc = self.allocator.allocate(0.0, 0.0, 0.0)
            return ControlOutput(
                prop_rpm_cmd=rpm_cmd,
                allocation=alloc,
                u_roll_virt_rad=0.0,
                u_pitch_virt_rad=0.0,
                u_yaw_virt_rad=0.0,
                q_gain_scale=q_scale,
            )

        pitch_err = theta_d_rad - theta_est
        yaw_err = wrap_angle_rad(psi_d_rad - psi_est)
        roll_err = wrap_angle_rad(phi_d_rad - phi_est)

        u_pitch = self.pitch_pid.step(pitch_err, dt_s, meas_rate=q_est, gain_scale=q_scale)
        # Damp (r_est - r_ff) so yaw D-term never fights commanded steady turn rate + add rudder FF
        u_yaw_fb = self.yaw_pid.step(
            yaw_err, dt_s, meas_rate=(r_est - r_ff_rad_s), gain_scale=q_scale
        )
        u_yaw_ff = self.gains.k_yaw_rate_ff * (r_ff_rad_s / u_eff)
        max_fin_rad = math.radians(self.vehicle.fins.max_deflection_deg)
        u_yaw = float(np.clip(u_yaw_fb + u_yaw_ff, -max_fin_rad, max_fin_rad))
        u_roll = (
            self.roll_pid.step(roll_err, dt_s, meas_rate=p_est, gain_scale=q_scale)
            if self.gains.active_roll_control
            else 0.0
        )

        alloc = self.allocator.allocate(u_roll_rad=u_roll, u_pitch_rad=u_pitch, u_yaw_rad=u_yaw)
        return ControlOutput(
            prop_rpm_cmd=rpm_cmd,
            allocation=alloc,
            u_roll_virt_rad=u_roll,
            u_pitch_virt_rad=u_pitch,
            u_yaw_virt_rad=u_yaw,
            q_gain_scale=q_scale,
        )
