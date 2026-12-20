"""Pressure/depth sensor plugin (MS5837-class) with body-frame lever-arm offset (Spec p. 5)."""

from __future__ import annotations

import numpy as np

from sara_sim.config.schemas import SensorPluginConfig
from sara_sim.core.frames import quat_to_rotation_matrix
from sara_sim.core.registry import registry
from sara_sim.core.types import SensorFrame
from sara_sim.sensors.base import SensorContext, SensorPlugin, quantize


class PressureDepthSensor(SensorPlugin):
    """Depth sensor modeling body-frame lever arm, wave surface offset, tare bias & quantization."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.lever_arm_b_m = np.asarray(p.get("lever_arm_b_m", [0.18, 0.0, 0.0]), dtype=np.float64)
        self.noise_std_m = float(p.get("noise_std_m", 0.012))
        self.surface_tare_bias_m = float(p.get("surface_tare_bias_m", 0.005))
        self.quantization_m = float(p.get("quantization_m", 0.002))

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            return

        R_b_n = quat_to_rotation_matrix(ctx.state.quat_b_to_n)
        # Physical sensor port position in NED accounts for pitch/roll & lever arm (Spec p. 5)
        sensor_pos_ned = ctx.state.pos_ned_m + R_b_n @ self.lever_arm_b_m
        true_depth_at_port = float(sensor_pos_ned[2]) - ctx.environment.wave_elevation_m

        # Pressure gauge clamps at atmospheric surface (0 m) when port emerges into air
        raw_depth = max(0.0, true_depth_at_port)
        noisy = (
            raw_depth + self.surface_tare_bias_m + float(self._rng.normal(0.0, self.noise_std_m))
        )
        meas_depth = float(quantize(max(0.0, noisy), self.quantization_m))

        frame.depth_m = float(self._delay.push_pop(meas_depth))


registry.register("sensors", "pressure_depth", PressureDepthSensor)
