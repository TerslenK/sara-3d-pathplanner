"""X/+ tail fin control allocation with pitch/roll-over-yaw priority saturation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import FinConfig


@dataclass(frozen=True, slots=True)
class AllocationResult:
    """Allocated 4-fin deflection vector and saturation diagnostics."""

    fin_deflections_cmd_rad: NDArray[np.float64]
    saturated: bool
    saturation_ratio: float
    yaw_scale_applied: float


class ControlAllocator:
    """Linear pseudoinverse X/+ fin mixer with priority saturation (pitch & roll over yaw).

    Normalized virtual commands u_virt = [u_roll_rad, u_pitch_rad, u_yaw_rad]:
    - u_roll_rad > 0  -> positive roll moment (+K, starboard down)
    - u_pitch_rad > 0 -> positive pitch moment (+M, nose UP)
    - u_yaw_rad > 0   -> positive yaw moment (+N, turn starboard)

    Both 'X' and '+' layouts are normalized to identical physical moment gain per unit
    virtual command, enabling layout hot-swapping without controller retuning.
    """

    def __init__(self, fin_cfg: FinConfig) -> None:
        self.layout: Literal["X", "+"] = fin_cfg.layout
        self.max_deflection_rad = math.radians(fin_cfg.max_deflection_deg)

        if self.layout == "+":
            self.B = np.array(
                [
                    [-1.0, 0.0, 1.0],
                    [-1.0, -1.0, 0.0],
                    [-1.0, 0.0, -1.0],
                    [-1.0, 1.0, 0.0],
                ],
                dtype=np.float64,
            )
        else:
            s = math.sqrt(0.5)
            self.B = np.array(
                [
                    [-1.0, -s, s],
                    [-1.0, -s, -s],
                    [-1.0, s, -s],
                    [-1.0, s, s],
                ],
                dtype=np.float64,
            )

    def allocate(
        self,
        u_roll_rad: float,
        u_pitch_rad: float,
        u_yaw_rad: float,
    ) -> AllocationResult:
        """Mix [u_roll, u_pitch, u_yaw] to 4 fin deflections, prioritizing pitch & roll over yaw."""
        d_max = self.max_deflection_rad
        u_pr = np.array([u_roll_rad, u_pitch_rad], dtype=np.float64)
        delta_pr = self.B[:, 0:2] @ u_pr
        delta_yaw = self.B[:, 2] * u_yaw_rad

        saturated = False
        max_pr = float(np.max(np.abs(delta_pr)))
        if max_pr > d_max and max_pr > 1e-12:
            # Uniformly scale pitch+roll inside [-d_max, d_max] so neither channel flips sign
            delta_pr = delta_pr * (d_max / max_pr)
            saturated = True

        # Find maximum yaw scale alpha in [0, 1] keeping |delta_pr + alpha * delta_yaw| <= d_max
        alpha_yaw = 1.0
        for i in range(4):
            dy = float(delta_yaw[i])
            if abs(dy) < 1e-12:
                continue
            headroom = (d_max - float(delta_pr[i])) if dy > 0.0 else (d_max + float(delta_pr[i]))
            max_alpha_i = max(0.0, headroom / abs(dy))
            if max_alpha_i < alpha_yaw:
                alpha_yaw = max_alpha_i
                saturated = True

        delta = np.clip(delta_pr + alpha_yaw * delta_yaw, -d_max, d_max)
        sat_ratio = float(np.max(np.abs(delta)) / d_max) if d_max > 1e-9 else 0.0
        return AllocationResult(
            fin_deflections_cmd_rad=delta,
            saturated=saturated,
            saturation_ratio=sat_ratio,
            yaw_scale_applied=alpha_yaw,
        )
