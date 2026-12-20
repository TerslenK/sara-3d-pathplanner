"""Optional plug-in aiding sensors (disabled by default): DVL, surface-only GPS, and USBL."""

from __future__ import annotations

from sara_sim.config.schemas import SensorPluginConfig
from sara_sim.core.registry import registry
from sara_sim.core.types import SensorFrame
from sara_sim.sensors.base import SensorContext, SensorPlugin


class DvlSensor(SensorPlugin):
    """3-axis bottom-track Doppler Velocity Log measuring body-frame velocity over ground."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.vel_noise_std = float(p.get("vel_noise_std_mps", 0.015))
        self.scale_error = float(p.get("scale_factor_error", 1.0))
        self.dropout_prob = float(p.get("dropout_prob", 0.0))

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            return
        if self.dropout_prob > 0.0 and float(self._rng.random()) < self.dropout_prob:
            frame.dvl_vel_body_mps = None
            return
        vel_meas = ctx.state.vel_body_mps * self.scale_error + self._rng.normal(
            0.0, self.vel_noise_std, size=3
        )
        delayed = self._delay.push_pop(vel_meas)
        frame.dvl_vel_body_mps = delayed.copy()


class SurfaceGpsSensor(SensorPlugin):
    """Surface-only GPS fix available solely when antenna depth <= max_antenna_depth_m."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.pos_noise_std = float(p.get("pos_noise_std_m", 0.8))
        self.max_depth_m = float(p.get("max_antenna_depth_m", 0.25))

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            return
        if ctx.state.depth_m > self.max_depth_m:
            frame.gps_pos_ned_m = None
            return
        fix = ctx.state.pos_ned_m.copy()
        fix[0] += float(self._rng.normal(0.0, self.pos_noise_std))
        fix[1] += float(self._rng.normal(0.0, self.pos_noise_std))
        fix[2] = 0.0
        delayed = self._delay.push_pop(fix)
        frame.gps_pos_ned_m = delayed.copy()


class UsblSensor(SensorPlugin):
    """Low-rate underwater acoustic USBL position aiding sensor."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        super().__init__(config, dt_ref_s=dt_ref_s)
        p = config.params
        self.pos_noise_std = float(p.get("pos_noise_std_m", 0.45))

    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        if not self._rate_gate.should_sample(ctx.state.time_s):
            return
        fix = ctx.state.pos_ned_m + self._rng.normal(0.0, self.pos_noise_std, size=3)
        delayed = self._delay.push_pop(fix)
        frame.usbl_pos_ned_m = delayed.copy()


registry.register("sensors", "dvl", DvlSensor)
registry.register("sensors", "surface_gps", SurfaceGpsSensor)
registry.register("sensors", "usbl", UsblSensor)
