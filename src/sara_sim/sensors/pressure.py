"""Pressure/depth sensor plugin (MS5837-class) with body-frame lever-arm offset (Spec p. 5)."""

from __future__ import annotations

import numpy as np

from sara_sim.config.schemas import SensorPluginConfig
from sara_sim.core.frames import GRAVITY_MPS2, quat_to_rotation_matrix
from sara_sim.core.registry import registry
from sara_sim.core.types import SensorFrame
from sara_sim.sensors.base import SensorContext, SensorPlugin, quantize


class PressureDepthSensor(SensorPlugin):
    """Depth sensor modeling lever arm, Bernoulli flow pressure error, wave offset & dropouts."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.lever_arm_b_m = np.asarray(p.get("lever_arm_b_m", [0.18, 0.0, 0.0]), dtype=np.float64)
        self.noise_std_m = float(p.get("noise_std_m", 0.012))
        self.surface_tare_bias_m = float(p.get("surface_tare_bias_m", 0.005))
        self.quantization_m = float(p.get("quantization_m", 0.002))
        self.bernoulli_cp = float(p.get("bernoulli_cp", 0.0))
        self.dropout_prob = float(p.get("dropout_prob", 0.0))
        self._last_depth_m: float | None = None

    def reset(self, seed: int = 0) -> None:
        super().reset(seed=seed)
        self._last_depth_m = None

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            if self._last_depth_m is not None:
                frame.depth_m = self._last_depth_m
            return

        # Realistic I2C/SPI read dropout (holds previous valid sample)
        if (
            self.dropout_prob > 0.0
            and self._last_depth_m is not None
            and float(self._rng.random()) < self.dropout_prob
        ):
            frame.depth_m = self._last_depth_m
            return

        R_b_n = quat_to_rotation_matrix(ctx.state.quat_b_to_n)
        # Physical sensor port position in NED accounts for pitch/roll & lever arm (Spec p. 5)
        sensor_pos_ned = ctx.state.pos_ned_m + R_b_n @ self.lever_arm_b_m
        true_depth_at_port = float(sensor_pos_ned[2]) - ctx.environment.wave_elevation_m

        # Bernoulli hydrodynamic static-port pressure error: delta_z = C_p * u_r^2 / (2*g)
        bernoulli_err_m = 0.0
        if abs(self.bernoulli_cp) > 1e-9 and true_depth_at_port > 0.0:
            v_fluid_b = R_b_n.T @ ctx.environment.total_fluid_vel_ned_mps
            u_rel = float(ctx.state.vel_body_mps[0] - v_fluid_b[0])
            bernoulli_err_m = self.bernoulli_cp * (u_rel * u_rel) / (2.0 * GRAVITY_MPS2)

        # Pressure gauge clamps at atmospheric surface (0 m) when port emerges into air
        raw_depth = max(0.0, true_depth_at_port + bernoulli_err_m)
        noisy = (
            raw_depth + self.surface_tare_bias_m + float(self._rng.normal(0.0, self.noise_std_m))
        )
        meas_depth = float(quantize(max(0.0, noisy), self.quantization_m))

        delayed_depth = float(self._delay.push_pop(meas_depth))
        self._last_depth_m = delayed_depth
        frame.depth_m = delayed_depth


registry.register("sensors", "pressure_depth", PressureDepthSensor)
