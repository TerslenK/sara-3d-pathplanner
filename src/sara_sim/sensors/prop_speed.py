"""Propeller tachometer + 1-DOF hydrodynamic surge speed observer for dead-reckoning navigation."""

from __future__ import annotations

import math

from sara_sim.config.schemas import SensorPluginConfig
from sara_sim.core.registry import registry
from sara_sim.core.types import SensorFrame
from sara_sim.physics.hydrodynamics import total_straight_axial_drag_quad_n_s2_m2
from sara_sim.sensors.base import SensorContext, SensorPlugin, quantize


class PropSpeedSensor(SensorPlugin):
    """Measures propeller RPM and estimates surge speed via a 1-DOF hydrodynamic surge observer.

    Uses only onboard-observable quantities: measured propeller RPM (tachometer/ESC) and
    onboard IMU angular rates (q, r) to capture inertial acceleration/braking lag and
    centripetal/induced turning drag during tight maneuvers without leaking ground truth.
    """

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.rpm_noise_std = float(p.get("rpm_noise_std", 8.0))
        self.rpm_quantization = float(p.get("rpm_quantization", 1.0))
        self.speed_noise_std = float(p.get("speed_noise_std_mps", 0.04))
        self.speed_scale_error = float(p.get("speed_scale_error", 1.0))
        self.turn_drag_coeff = float(p.get("turn_drag_coeff", 1.55))
        self._u_obs_mps = 0.0
        self._last_obs_time_s: float | None = None

    def reset(self, seed: int = 0) -> None:
        super().reset(seed=seed)
        self._u_obs_mps = 0.0
        self._last_obs_time_s = None

    @staticmethod
    def _rpm_to_steady_speed(rpm: float, ctx: SensorContext, omega_perp_sq: float = 0.0) -> float:
        """Invert steady thrust == axial + turning drag to predict equilibrium surge speed u."""
        if abs(rpm) < 1e-3:
            return 0.0
        veh = ctx.vehicle
        rho = ctx.environment.water_density_kg_m3
        n_rps = abs(rpm) / 60.0
        dp = veh.propulsion.propeller_diameter_m
        kt0, kt1, _ = veh.propulsion.kt_coeffs
        drag_quad = total_straight_axial_drag_quad_n_s2_m2(veh, 1.8, rho)
        drag_lin = veh.hydrodynamics.drag_scale * veh.hydrodynamics.linear_surge_damping_n_s_m
        c_t = (1.0 - veh.propulsion.thrust_deduction) * rho * (dp**4)
        mass_total = veh.mass_properties.dry_mass_kg + veh.mass_properties.trim_mass_offset_kg
        turn_drag_n = 1.55 * mass_total * veh.geometry.length_m * omega_perp_sq

        a_u = drag_quad
        b_u = drag_lin - c_t * n_rps * kt1 * (1.0 - veh.propulsion.wake_fraction) / dp
        c_u = turn_drag_n - c_t * (n_rps * n_rps) * kt0
        disc = b_u * b_u - 4.0 * a_u * c_u
        if a_u <= 1e-12 or disc < 0.0:
            return 0.0
        u_mag = max(0.0, (-b_u + math.sqrt(disc)) / (2.0 * a_u))
        return u_mag if rpm >= 0.0 else -0.7 * u_mag

    def _step_surge_observer(
        self,
        rpm_meas: float,
        omega_perp_sq: float,
        ctx: SensorContext,
        dt_obs_s: float,
    ) -> float:
        """Advance 1-DOF longitudinal surge observer (m + m_ax) du/dt = T(rpm, u) - D(u, q, r)."""
        veh = ctx.vehicle
        rho = ctx.environment.water_density_kg_m3
        mass_total = veh.mass_properties.dry_mass_kg + veh.mass_properties.trim_mass_offset_kg
        m_eff = mass_total + 0.055 * rho * veh.geometry.displaced_volume_m3
        dp = veh.propulsion.propeller_diameter_m
        kt0, kt1, kt2 = veh.propulsion.kt_coeffs
        drag_lin = veh.hydrodynamics.drag_scale * veh.hydrodynamics.linear_surge_damping_n_s_m
        turn_drag_n = self.turn_drag_coeff * mass_total * veh.geometry.length_m * omega_perp_sq

        # Sub-step for unconditional numerical stability
        n_sub = max(1, math.ceil(dt_obs_s / 0.01))
        h = dt_obs_s / n_sub
        n_rps = rpm_meas / 60.0
        u = self._u_obs_mps
        for _ in range(n_sub):
            drag_quad = total_straight_axial_drag_quad_n_s2_m2(veh, abs(u), rho)
            if abs(n_rps) < 1e-4:
                thrust_n = 0.0
            else:
                va = (1.0 - veh.propulsion.wake_fraction) * u
                j_adv = max(0.0, min(1.5, va / (abs(n_rps) * dp)))
                kt = max(0.0, kt0 + kt1 * j_adv + kt2 * j_adv * j_adv)
                thrust_n = (
                    (1.0 - veh.propulsion.thrust_deduction)
                    * rho
                    * abs(n_rps)
                    * n_rps
                    * (dp**4)
                    * kt
                )
            drag_n = (
                drag_lin * u
                + drag_quad * u * abs(u)
                + math.copysign(turn_drag_n, u) * (1.0 if abs(u) > 0.05 else abs(u) / 0.05)
            )
            du = (thrust_n - drag_n) / max(m_eff, 1.0)
            u = float(max(-2.0, min(5.0, u + du * h)))

        self._u_obs_mps = u
        return u

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            return

        rpm_noisy = ctx.prop_rpm_true + float(self._rng.normal(0.0, self.rpm_noise_std))
        rpm_meas = float(quantize(rpm_noisy, self.rpm_quantization))

        # Use onboard IMU gyro measurement for centripetal turning drag (no ground-truth leak)
        if frame.gyro_body_rad_s is not None:
            q_m = float(frame.gyro_body_rad_s[1])
            r_m = float(frame.gyro_body_rad_s[2])
            omega_perp_sq = q_m * q_m + r_m * r_m
        else:
            omega_perp_sq = 0.0

        now = ctx.state.time_s
        if self._last_obs_time_s is None:
            # Initialize observer cleanly at t=0 (or steady-state if started mid-flight)
            self._u_obs_mps = (
                0.0
                if now <= 0.05
                else self._rpm_to_steady_speed(rpm_meas, ctx, omega_perp_sq=omega_perp_sq)
            )
            u_model = self._u_obs_mps * self.speed_scale_error
        else:
            dt_obs = max(0.0, min(0.5, now - self._last_obs_time_s))
            u_obs = (
                self._step_surge_observer(rpm_meas, omega_perp_sq, ctx, dt_obs)
                if dt_obs > 1e-6
                else self._u_obs_mps
            )
            u_model = u_obs * self.speed_scale_error
        self._last_obs_time_s = now

        u_meas = u_model + float(self._rng.normal(0.0, self.speed_noise_std))

        delayed = self._delay.push_pop((rpm_meas, u_meas))
        frame.prop_rpm_meas = float(delayed[0])
        frame.surge_speed_meas_mps = float(delayed[1])


registry.register("sensors", "prop_speed", PropSpeedSensor)
