"""Base sensor plugin contract and reusable noise, bias-walk, quantization, & delay primitives."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import SensorPluginConfig, VehicleConfig
from sara_sim.core.types import EnvironmentState, PayloadState, SensorFrame, VehicleState


def quantize(value: float | NDArray[np.float64], step: float) -> float | NDArray[np.float64]:
    """Quantize scalar or array to nearest multiple of ``step`` when ``step > 0``."""
    if step <= 0.0:
        return value
    if isinstance(value, np.ndarray):
        return np.round(value / step) * step
    return float(round(value / step) * step)


class BiasRandomWalk:
    """Deterministic bias + Gaussian random walk generator (supports 1D or N-D vectors)."""

    def __init__(
        self,
        init_bias: NDArray[np.float64],
        rw_std_per_sqrt_s: float,
    ) -> None:
        self._init_bias = np.asarray(init_bias, dtype=np.float64).copy()
        self._rw_std = float(rw_std_per_sqrt_s)
        self._bias = self._init_bias.copy()

    @property
    def bias(self) -> NDArray[np.float64]:
        return self._bias.copy()

    def reset(self) -> None:
        self._bias = self._init_bias.copy()

    def step(self, rng: np.random.Generator, dt_s: float) -> NDArray[np.float64]:
        if self._rw_std > 0.0 and dt_s > 0.0:
            self._bias = self._bias + rng.normal(
                0.0, self._rw_std * math.sqrt(dt_s), size=self._bias.shape
            )
        return self._bias.copy()


class DelayBuffer:
    """Fixed-step transport delay queue for simulating sensor communication latency."""

    def __init__(self, delay_s: float, dt_ref_s: float = 0.02) -> None:
        self.delay_steps = max(0, round(delay_s / max(dt_ref_s, 1e-6)))
        self._queue: deque[Any] = deque()

    def reset(self) -> None:
        self._queue.clear()

    def push_pop(self, value: Any) -> Any:
        if self.delay_steps <= 0:
            return value
        self._queue.append(value)
        if len(self._queue) <= self.delay_steps:
            return self._queue[0]
        return self._queue.popleft()


class RateGate:
    """Multi-rate sample gate allowing each sensor to update at its own rate_hz."""

    def __init__(self, rate_hz: float) -> None:
        self.period_s = (1.0 / rate_hz) if rate_hz > 0.0 else 0.0
        self._last_time_s: float | None = None

    def reset(self) -> None:
        self._last_time_s = None

    def should_sample(self, time_s: float) -> bool:
        if self.period_s <= 0.0 or self._last_time_s is None:
            self._last_time_s = time_s
            return True
        if (time_s - self._last_time_s) + 1e-9 >= self.period_s:
            self._last_time_s = time_s
            return True
        return False


@dataclass(slots=True)
class SensorContext:
    """Ground-truth physical context supplied to sensor plugins on each sample tick."""

    state: VehicleState
    accel_body_true_mps2: NDArray[np.float64]
    prop_rpm_true: float
    payload: PayloadState
    environment: EnvironmentState
    vehicle: VehicleConfig


class SensorPlugin(ABC):
    """Abstract base class for pluggable SARA sensors."""

    def __init__(self, config: SensorPluginConfig, dt_ref_s: float = 0.02) -> None:
        self.config = config
        self.dt_ref_s = dt_ref_s
        self._rate_gate = RateGate(config.rate_hz)
        self._delay = DelayBuffer(config.delay_s, dt_ref_s=dt_ref_s)
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._rate_gate.reset()
        self._delay.reset()

    @abstractmethod
    def update_frame(self, ctx: SensorContext, frame: SensorFrame, dt_s: float) -> None:
        """Populate relevant fields on ``frame`` from physical context ``ctx``."""
