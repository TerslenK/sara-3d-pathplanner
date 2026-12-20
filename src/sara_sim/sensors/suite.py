"""Multi-rate deterministic sensor suite orchestrator loading modular SensorPlugin configs."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import SensorSuiteConfig, VehicleConfig
from sara_sim.core.registry import registry
from sara_sim.core.types import EnvironmentState, PayloadState, SensorFrame, VehicleState
from sara_sim.sensors.base import SensorContext, SensorPlugin


class SensorSuite:
    """Instantiates and runs enabled SensorPlugin modules deterministically on each GNC tick."""

    def __init__(
        self,
        config: SensorSuiteConfig,
        dt_ref_s: float = 0.02,
        seed: int = 0,
    ) -> None:
        self.config = config
        self.dt_ref_s = dt_ref_s
        self._seed = seed
        self.plugins: list[SensorPlugin] = []

        for s_cfg in config.sensors:
            if not s_cfg.enabled:
                continue
            cls = registry.resolve("sensors", s_cfg.plugin)
            self.plugins.append(cls(s_cfg, dt_ref_s=dt_ref_s))

        self.reset(seed=seed)

    @property
    def pressure_lever_arm_b_m(self) -> NDArray[np.float64]:
        """Return configured pressure-sensor body lever arm if present, else zero."""
        for s_cfg in self.config.sensors:
            if s_cfg.enabled and s_cfg.plugin == "pressure_depth":
                return np.asarray(
                    s_cfg.params.get("lever_arm_b_m", [0.0, 0.0, 0.0]), dtype=np.float64
                )
        return np.zeros(3, dtype=np.float64)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = seed
        ss = np.random.SeedSequence(self._seed)
        child_seeds = ss.spawn(max(1, len(self.plugins)))
        for plugin, child in zip(self.plugins, child_seeds, strict=False):
            plugin.reset(seed=int(child.generate_state(1)[0]))

    def sample(
        self,
        state: VehicleState,
        act_rpm: float,
        payload: PayloadState,
        dt_s: float,
        vehicle: VehicleConfig,
        environment: EnvironmentState | None = None,
        accel_body_true_mps2: NDArray[np.float64] | None = None,
    ) -> SensorFrame:
        """Assemble a complete SensorFrame by polling all enabled sensor plugins."""
        env = environment if environment is not None else EnvironmentState()
        acc = (
            accel_body_true_mps2
            if accel_body_true_mps2 is not None
            else np.zeros(3, dtype=np.float64)
        )
        ctx = SensorContext(
            state=state,
            accel_body_true_mps2=acc,
            prop_rpm_true=act_rpm,
            payload=payload,
            environment=env,
            vehicle=vehicle,
        )
        frame = SensorFrame(time_s=state.time_s)
        for plugin in self.plugins:
            plugin.update_frame(ctx, frame, dt_s)
        return frame
