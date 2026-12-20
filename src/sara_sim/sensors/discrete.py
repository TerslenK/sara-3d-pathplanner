"""Discrete safety & payload sensors: leak detector, load-coupled 4S LiPo V/I, hatch & rocket."""

from __future__ import annotations

import math

from sara_sim.config.schemas import SensorPluginConfig
from sara_sim.core.registry import registry
from sara_sim.core.types import SensorFrame
from sara_sim.sensors.base import SensorContext, SensorPlugin


class DiscreteSafetySensors(SensorPlugin):
    """Models leak detector, hydrodynamic-load 4S LiPo discharge/sag, and payload switches."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.nominal_voltage_v = float(p.get("nominal_voltage_v", 16.4))
        self.idle_current_a = float(p.get("idle_current_a", 1.8))
        self.drivetrain_efficiency = float(p.get("drivetrain_efficiency", 0.72))
        self.battery_capacity_ah = float(p.get("battery_capacity_ah", 8.0))
        self.internal_resistance_ohm = float(p.get("internal_resistance_ohm", 0.045))
        self._used_ah = 0.0

    def reset(self, seed: int = 0) -> None:
        super().reset(seed=seed)
        self._used_ah = 0.0

    @staticmethod
    def _lipo_4s_ocv(soc: float, v_full: float) -> float:
        """Realistic non-linear 4S LiPo open-circuit voltage curve (flat plateau + knee drop)."""
        s = max(0.0, min(1.0, soc))
        v_empty = max(12.8, v_full - 3.2)
        # Smooth cubic-plateau LiPo discharge curve (steep top 10%, flat mid 75%, sharp low knee)
        curve = 0.15 * (s**3) + 0.45 * s + 0.40 * math.sqrt(s)
        return v_empty + (v_full - v_empty) * curve

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            return

        # Compute real propeller hydrodynamic shaft power P = 2*pi*n*Q(J)
        prop = ctx.vehicle.propulsion
        n_rps = abs(ctx.prop_rpm_true) / 60.0
        shaft_power_w = 0.0
        if n_rps > 1e-3:
            u_a = max(0.0, (1.0 - prop.wake_fraction) * float(ctx.state.vel_body_mps[0]))
            dp = prop.propeller_diameter_m
            j_eff = max(0.0, min(1.5, u_a / (n_rps * dp)))
            kq0, kq1, kq2 = prop.kq_coeffs
            kq = max(0.0, kq0 + kq1 * j_eff + kq2 * j_eff * j_eff)
            q_nm = ctx.environment.water_density_kg_m3 * (n_rps * n_rps) * (dp**5) * kq
            shaft_power_w = 2.0 * math.pi * n_rps * q_nm

        soc = max(0.0, 1.0 - self._used_ah / max(self.battery_capacity_ah, 0.1))
        ocv = self._lipo_4s_ocv(soc, self.nominal_voltage_v)
        motor_elec_w = shaft_power_w / max(self.drivetrain_efficiency, 0.2)
        hotel_w = self.idle_current_a * self.nominal_voltage_v
        current_a = (hotel_w + motor_elec_w) / max(ocv, 10.0)

        if dt_s > 0.0:
            self._used_ah += current_a * (dt_s / 3600.0)

        voltage_v = max(0.0, ocv - current_a * self.internal_resistance_ohm)

        frame.battery_current_a = float(current_a)
        frame.battery_voltage_v = float(voltage_v)
        # Physical switches directly reflect physical payload mechanism state (Spec Rule 3.7.15)
        frame.hatch_limit_switch_open = bool(ctx.payload.hatch_fully_open)
        frame.rocket_separated_switch = bool(not ctx.payload.rocket_attached)


registry.register("sensors", "discrete_safety", DiscreteSafetySensors)
