"""Fluid environment: density, 3D currents, depth shear, Gauss-Markov gusts, and Airy waves."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import EnvironmentConfig
from sara_sim.core.frames import GRAVITY_MPS2
from sara_sim.core.types import EnvironmentState


def _solve_dispersion_wavenumber(omega_rad_s: float, water_depth_m: float) -> float:
    """Solve linear Airy wave dispersion omega^2 = g * k * tanh(k * h) via Newton-Raphson."""
    if omega_rad_s <= 0.0:
        return 0.0
    k = (omega_rad_s * omega_rad_s) / GRAVITY_MPS2  # Deep-water initial guess
    for _ in range(25):
        kh = k * water_depth_m
        tanh_kh = math.tanh(kh)
        sech2_kh = 1.0 - tanh_kh * tanh_kh
        f = GRAVITY_MPS2 * k * tanh_kh - omega_rad_s * omega_rad_s
        df = GRAVITY_MPS2 * (tanh_kh + kh * sech2_kh)
        if abs(df) < 1e-12:
            break
        dk = f / df
        k = max(1e-6, k - dk)
        if abs(dk) < 1e-12:
            break
    return k


class EnvironmentModel:
    """Deterministic ocean/pool environment with currents, shear, gusts, and Airy waves."""

    def __init__(self, config: EnvironmentConfig | None = None, seed: int = 0) -> None:
        self.config = config if config is not None else EnvironmentConfig()
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._gust_ned_mps = np.zeros(3, dtype=np.float64)

        # Precompute sorted shear profile arrays for fast interpolation
        if self.config.depth_shear_profile:
            pts = sorted(self.config.depth_shear_profile, key=lambda p: p.depth_m)
            self._shear_depths = np.array([p.depth_m for p in pts], dtype=np.float64)
            self._shear_vels = np.array([p.current_ned_mps for p in pts], dtype=np.float64)
        else:
            self._shear_depths = np.zeros(0, dtype=np.float64)
            self._shear_vels = np.zeros((0, 3), dtype=np.float64)

        # Precompute Airy wave parameters
        self._wave_omega = (
            (2.0 * math.pi / self.config.wave_period_s) if self.config.enable_waves else 0.0
        )
        self._wave_k = (
            _solve_dispersion_wavenumber(self._wave_omega, self.config.water_depth_m)
            if self.config.enable_waves
            else 0.0
        )
        dir_rad = math.radians(self.config.wave_direction_deg)
        self._wave_dir_xy = np.array([math.cos(dir_rad), math.sin(dir_rad)], dtype=np.float64)

    def reset(self, seed: int | None = None) -> None:
        """Reset RNG and stochastic gust state deterministically."""
        if seed is not None:
            self._seed = seed
        self._rng = np.random.default_rng(self._seed)
        self._gust_ned_mps = np.zeros(3, dtype=np.float64)

    def step(self, dt_s: float) -> None:
        """Advance Gauss-Markov current gust process by ``dt_s`` [s]."""
        if not self.config.enable_gusts or dt_s <= 0.0:
            return
        tau = self.config.gust_time_constant_s
        phi = math.exp(-dt_s / tau)
        sigma = np.asarray(self.config.gust_sigma_ned_mps, dtype=np.float64)
        noise_std = sigma * math.sqrt(max(0.0, 1.0 - phi * phi))
        self._gust_ned_mps = phi * self._gust_ned_mps + self._rng.normal(0.0, noise_std, size=3)

    def surface_elevation_ned_m(self, x_m: float, y_m: float, time_s: float) -> float:
        """Return free-surface NED z-coordinate zeta [m] (negative zeta = wave crest above z=0)."""
        if not self.config.enable_waves or self.config.wave_amplitude_m <= 0.0:
            return 0.0
        phase = (
            self._wave_k * (self._wave_dir_xy[0] * x_m + self._wave_dir_xy[1] * y_m)
            - self._wave_omega * time_s
            + self.config.wave_phase_rad
        )
        # Positive wave crest is upward (-z_s in NED).
        return -self.config.wave_amplitude_m * math.cos(phase)

    def _current_at_depth(self, depth_m: float) -> NDArray[np.float64]:
        vel = np.zeros(3, dtype=np.float64)
        if self.config.enable_current:
            vel = vel + np.asarray(self.config.constant_current_ned_mps, dtype=np.float64)
        if self.config.enable_depth_shear and len(self._shear_depths) > 0:
            z_clamped = float(np.clip(depth_m, self._shear_depths[0], self._shear_depths[-1]))
            for axis in range(3):
                vel[axis] += float(
                    np.interp(z_clamped, self._shear_depths, self._shear_vels[:, axis])
                )
        if self.config.enable_gusts:
            vel = vel + self._gust_ned_mps
        return vel

    def _wave_orbital_kinematics(
        self, x_m: float, y_m: float, depth_m: float, time_s: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return exact linear Airy wave orbital (velocity [m/s], Eulerian accel [m/s^2]) in NED."""
        if not self.config.enable_waves or self.config.wave_amplitude_m <= 0.0:
            z = np.zeros(3, dtype=np.float64)
            return (z, z.copy())

        h = self.config.water_depth_m
        k = self._wave_k
        z_sub = max(0.0, min(depth_m, h))
        kh = k * h
        phase = (
            k * (self._wave_dir_xy[0] * x_m + self._wave_dir_xy[1] * y_m)
            - self._wave_omega * time_s
            + self.config.wave_phase_rad
        )

        # Avoid hyperbolic overflow in deep water (kh > 30)
        if kh > 30.0:
            atten_h = math.exp(-k * z_sub)
            atten_v = atten_h
        else:
            sinh_kh = math.sinh(kh)
            atten_h = math.cosh(k * (h - z_sub)) / sinh_kh
            atten_v = math.sinh(k * (h - z_sub)) / sinh_kh

        cp = math.cos(phase)
        sp = math.sin(phase)
        amp_vel = self.config.wave_amplitude_m * self._wave_omega
        u_horiz = amp_vel * atten_h * cp
        # Positive w_ned is downward; water rises ahead of crest (sin(phase) > 0 -> upward -> -z)
        w_ned = -amp_vel * atten_v * sp

        # Exact Eulerian acceleration dv_w/dt (d(phase)/dt = -omega) for Froude-Krylov + diffraction
        amp_acc = amp_vel * self._wave_omega
        du_horiz = amp_acc * atten_h * sp
        dw_ned = amp_acc * atten_v * cp

        vel = np.array(
            [u_horiz * self._wave_dir_xy[0], u_horiz * self._wave_dir_xy[1], w_ned],
            dtype=np.float64,
        )
        acc = np.array(
            [du_horiz * self._wave_dir_xy[0], du_horiz * self._wave_dir_xy[1], dw_ned],
            dtype=np.float64,
        )
        return (vel, acc)

    def sample(self, pos_ned_m: NDArray[np.float64], time_s: float) -> EnvironmentState:
        """Evaluate complete fluid environment state at NED position and simulation time."""
        x_m, y_m, z_m = float(pos_ned_m[0]), float(pos_ned_m[1]), float(pos_ned_m[2])
        zeta_ned_m = self.surface_elevation_ned_m(x_m, y_m, time_s)
        sub_depth = max(0.0, z_m - zeta_ned_m)
        current = self._current_at_depth(sub_depth)
        wave_vel, wave_acc = self._wave_orbital_kinematics(x_m, y_m, sub_depth, time_s)
        return EnvironmentState(
            water_density_kg_m3=self.config.water_density_kg_m3,
            current_ned_mps=current,
            wave_elevation_m=zeta_ned_m,
            wave_vel_ned_mps=wave_vel,
            wave_accel_ned_mps2=wave_acc,
            wind_ned_mps=np.asarray(self.config.wind_ned_mps, dtype=np.float64),
            air_density_kg_m3=self.config.air_density_kg_m3,
            water_depth_m=self.config.water_depth_m,
        )
