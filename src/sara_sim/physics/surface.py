"""Free-surface submergence model with smooth C^1 hull, fin, and propeller immersion tapering."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import VehicleConfig
from sara_sim.physics.actuators import compute_fin_geometries
from sara_sim.physics.hydrodynamics import myring_radius_m


def _circle_submergence_fraction(depth_below_surface_m: float, radius_m: float) -> float:
    """Exact C^1 submerged area fraction of a circle centered at ``depth_below_surface_m``.

    - depth >= +radius: fully submerged (1.0)
    - depth <= -radius: fully in air (0.0)
    - -radius < depth < +radius: exact circular segment area / (pi * r^2)
    """
    if radius_m <= 1e-9:
        return 1.0 if depth_below_surface_m >= 0.0 else 0.0
    if depth_below_surface_m >= radius_m:
        return 1.0
    if depth_below_surface_m <= -radius_m:
        return 0.0

    # Distance from circle center upward to water surface: h_c in (-r, r)
    # Submerged height from bottom of circle is s = r + depth in (0, 2r)
    u = max(-1.0, min(1.0, depth_below_surface_m / radius_m))
    # Area fraction below water: 0.5 + (1/pi) * (u*sqrt(1 - u^2) + arcsin(u))
    return 0.5 + (u * math.sqrt(max(0.0, 1.0 - u * u)) + math.asin(u)) / math.pi


@dataclass(slots=True)
class SurfaceMetrics:
    """Instantaneous free-surface submergence fractions, waterline geometry & shifted C_B."""

    volume_fraction: float
    effective_cb_b_m: NDArray[np.float64]
    fin_submergence: NDArray[np.float64]
    prop_submergence: float
    cg_depth_below_surface_m: float
    prop_depth_below_surface_m: float
    station_dx_m: float
    station_x_b_m: NDArray[np.float64]
    station_r_m: NDArray[np.float64]
    station_world_z_m: NDArray[np.float64]
    waterline_widths_m: NDArray[np.float64]


class FreeSurfaceModel:
    """Computes smooth free-surface submergence across longitudinal Myring stations."""

    def __init__(self, vehicle: VehicleConfig) -> None:
        self.vehicle = vehicle
        geom = vehicle.geometry
        if (
            geom.custom_station_x_b_m is not None
            and geom.custom_station_r_m is not None
            and len(geom.custom_station_x_b_m) >= 5
            and len(geom.custom_station_x_b_m) == len(geom.custom_station_r_m)
        ):
            self._station_x_b = np.asarray(geom.custom_station_x_b_m, dtype=np.float64)
            self._station_r = np.maximum(0.0, np.asarray(geom.custom_station_r_m, dtype=np.float64))
            n = len(self._station_x_b)
            self._station_dx = geom.length_m / n
        else:
            n = geom.surface_station_count
            dx = geom.length_m / n
            x_nose = (np.arange(n, dtype=np.float64) + 0.5) * dx
            self._station_dx = dx
            self._station_x_b = geom.cg_from_nose_m - x_nose
            self._station_r = np.array(
                [myring_radius_m(float(xn), geom) for xn in x_nose], dtype=np.float64
            )

        # Normalized cross-sectional area weights matching full displaced volume
        areas = math.pi * (self._station_r**2)
        total_area = float(np.sum(areas))
        self._weights = areas / total_area if total_area > 0.0 else np.full(n, 1.0 / n)

        # Longitudinal centroid offset so fully submerged effective_cb == configured r_cb_b_m
        self._full_x_centroid = float(np.sum(self._weights * self._station_x_b))
        self._base_cb_b = np.asarray(vehicle.mass_properties.r_cb_b_m, dtype=np.float64)

        self._fin_geoms = compute_fin_geometries(vehicle.fins)
        self._fin_radius_m = 0.5 * math.sqrt(vehicle.fins.fin_area_m2)
        self._prop_pos_b = np.array(
            [vehicle.propulsion.propeller_x_b_m, 0.0, 0.0], dtype=np.float64
        )
        self._prop_radius_m = 0.5 * vehicle.propulsion.propeller_diameter_m

    def evaluate(
        self,
        pos_ned_m: NDArray[np.float64],
        R_b_n: NDArray[np.float64],
        surface_elevation_fn: Callable[[float, float], float] | None = None,
    ) -> SurfaceMetrics:
        """Evaluate hull volume submergence, shifted C_B, and fin/propeller submergence."""
        sub_fracs = np.empty_like(self._station_x_b)
        station_world_z = np.empty_like(self._station_x_b)
        waterline_widths = np.zeros_like(self._station_x_b)
        for i, (xb, rad) in enumerate(zip(self._station_x_b, self._station_r, strict=True)):
            p_world = pos_ned_m + R_b_n[:, 0] * xb
            zeta = (
                surface_elevation_fn(float(p_world[0]), float(p_world[1]))
                if surface_elevation_fn is not None
                else 0.0
            )
            wz = float(p_world[2])
            d_rel = wz - zeta
            station_world_z[i] = wz
            sub_fracs[i] = _circle_submergence_fraction(d_rel, float(rad))
            if abs(d_rel) < float(rad):
                waterline_widths[i] = 2.0 * math.sqrt(
                    max(0.0, float(rad) * float(rad) - d_rel * d_rel)
                )

        zeta_cg = (
            surface_elevation_fn(float(pos_ned_m[0]), float(pos_ned_m[1]))
            if surface_elevation_fn is not None
            else 0.0
        )
        cg_depth_rel = float(pos_ned_m[2]) - zeta_cg

        weighted = self._weights * sub_fracs
        vol_frac = float(np.clip(np.sum(weighted), 0.0, 1.0))

        # Shift longitudinal C_B when partially emerged; exact r_cb_b when fully submerged
        cb_eff = self._base_cb_b.copy()
        if 1e-6 < vol_frac < 1.0 - 1e-9:
            sub_x_centroid = float(np.sum(weighted * self._station_x_b)) / vol_frac
            cb_eff[0] = self._base_cb_b[0] + (sub_x_centroid - self._full_x_centroid)

        # Individual fin submergence
        fin_sub = np.empty(4, dtype=np.float64)
        for idx, fg in enumerate(self._fin_geoms):
            p_fin = pos_ned_m + R_b_n @ fg.position_b_m
            zeta_f = (
                surface_elevation_fn(float(p_fin[0]), float(p_fin[1]))
                if surface_elevation_fn is not None
                else 0.0
            )
            fin_sub[idx] = _circle_submergence_fraction(
                float(p_fin[2]) - zeta_f, self._fin_radius_m
            )

        # Propeller submergence & depth below local free surface (for Smogeli ventilation)
        p_prop = pos_ned_m + R_b_n @ self._prop_pos_b
        zeta_p = (
            surface_elevation_fn(float(p_prop[0]), float(p_prop[1]))
            if surface_elevation_fn is not None
            else 0.0
        )
        prop_depth_rel = float(p_prop[2]) - zeta_p
        prop_sub = _circle_submergence_fraction(prop_depth_rel, self._prop_radius_m)

        return SurfaceMetrics(
            volume_fraction=vol_frac,
            effective_cb_b_m=cb_eff,
            fin_submergence=fin_sub,
            prop_submergence=prop_sub,
            cg_depth_below_surface_m=cg_depth_rel,
            prop_depth_below_surface_m=prop_depth_rel,
            station_dx_m=self._station_dx,
            station_x_b_m=self._station_x_b,
            station_r_m=self._station_r,
            station_world_z_m=station_world_z,
            waterline_widths_m=waterline_widths,
        )
