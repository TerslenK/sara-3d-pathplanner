"""Zero-dependency CAD .STL hull parser & longitudinal cross-section slicer for SARA.

Parses binary or ASCII STL meshes exported from SolidWorks / Fusion 360 / FreeCAD,
auto-detects mm vs. m units, computes exact closed-surface displaced volume & centroid
via the divergence theorem, and slices longitudinal equivalent-radius stations r(x_b)
for exact CAD free-surface hydrostatics in FreeSurfaceModel.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import VehicleConfig


@dataclass(slots=True)
class CadHullAnalysis:
    """Geometric & hydrostatic properties extracted directly from a CAD .STL mesh."""

    triangle_count: int
    unit_scale_applied: float
    auto_scaled_mm_to_m: bool
    length_m: float
    max_diameter_m: float
    enclosing_diameter_m: float
    displaced_volume_m3: float
    cg_from_nose_m: float
    centroid_b_m: tuple[float, float, float]
    station_x_b_m: list[float]
    station_r_m: list[float]


def parse_stl_bytes(data: bytes) -> NDArray[np.float64]:
    """Parse binary or ASCII STL bytes into an ``(N, 3, 3)`` float64 triangle vertex array."""
    if len(data) < 15:
        raise ValueError("STL file is too short to be valid.")

    # Binary STL exact size check: 80-byte header + 4-byte uint32 count + 50 bytes/triangle
    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        if tri_count > 0 and 84 + 50 * tri_count == len(data):
            dtype = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("v", "<f4", (3, 3)),
                    ("attr", "<u2"),
                ]
            )
            arr = np.frombuffer(data, dtype=dtype, offset=84, count=tri_count)
            return np.asarray(arr["v"], dtype=np.float64).copy()

    # ASCII STL parser
    text = data.decode("utf-8", errors="ignore")
    verts: list[tuple[float, float, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("vertex "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError("Could not parse valid binary or ASCII STL triangles.")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def analyze_stl_hull(
    data_or_path: bytes | str | Path,
    n_stations: int = 21,
    unit_scale: float | None = None,
    nose_positive_x: bool = True,
) -> CadHullAnalysis:
    """Extract displaced volume, dimensions, centroid, and cross-section stations from an STL."""
    raw = Path(data_or_path).read_bytes() if isinstance(data_or_path, (str, Path)) else data_or_path
    tris = parse_stl_bytes(raw)
    if tris.shape[0] < 4:
        raise ValueError("STL mesh must contain at least 4 triangles.")

    pts = tris.reshape(-1, 3)
    spans = pts.max(axis=0) - pts.min(axis=0)
    max_span = float(np.max(spans))
    if max_span <= 1e-9:
        raise ValueError("Degenerate zero-size STL mesh.")

    # Auto-detect millimeters (SolidWorks/Fusion default export) when length > 5.0
    auto_mm = False
    if unit_scale is None:
        if max_span > 5.0:
            scale = 0.001
            auto_mm = True
        else:
            scale = 1.0
    else:
        scale = float(unit_scale)

    tris = tris * scale
    pts = tris.reshape(-1, 3)
    spans = pts.max(axis=0) - pts.min(axis=0)

    # Align longest principal axis -> X (+x_b forward)
    long_axis = int(np.argmax(spans))
    if long_axis != 0:
        perm = [long_axis] + [ax for ax in range(3) if ax != long_axis]
        tris = tris[:, :, perm]
        pts = tris.reshape(-1, 3)
        spans = pts.max(axis=0) - pts.min(axis=0)

    if not nose_positive_x:
        tris[:, :, 0] *= -1.0
        pts = tris.reshape(-1, 3)

    # Exact closed-surface volume & centroid via signed tetrahedra (Divergence Theorem)
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    cross12 = np.cross(v1, v2)
    signed_v6 = np.einsum("ij,ij->i", v0, cross12)
    signed_vol = float(np.sum(signed_v6)) / 6.0
    volume_m3 = abs(signed_vol)

    if volume_m3 > 1e-12:
        tet_centroids = 0.25 * (v0 + v1 + v2)
        centroid = np.sum(tet_centroids * signed_v6[:, None], axis=0) / float(np.sum(signed_v6))
    else:
        centroid = np.mean(pts, axis=0)

    # Shift coordinates so origin sits at geometric centroid (reference O_b / C_B)
    tris_c = tris - centroid[None, None, :]
    pts_c = tris_c.reshape(-1, 3)

    x_min = float(np.min(pts_c[:, 0]))
    x_max = float(np.max(pts_c[:, 0]))
    length_m = x_max - x_min
    cg_from_nose_m = x_max  # Nose is at +x_max

    # Slice N longitudinal planes along x to extract exact cross-section equivalent radii
    n_st = max(5, int(n_stations))
    dx = length_m / n_st
    # Ordered nose -> tail matching FreeSurfaceModel convention
    x_stations = np.linspace(x_max - 0.5 * dx, x_min + 0.5 * dx, n_st)
    r_stations = np.zeros(n_st, dtype=np.float64)

    tx = tris_c[:, :, 0]
    tri_xmin = tx.min(axis=1)
    tri_xmax = tx.max(axis=1)

    for i, xs in enumerate(x_stations):
        mask = (tri_xmin <= xs) & (tri_xmax >= xs)
        if not np.any(mask):
            continue
        hit_tris = tris_c[mask]
        yz_pts: list[tuple[float, float]] = []
        for tri in hit_tris:
            for a_idx, b_idx in ((0, 1), (1, 2), (2, 0)):
                xa = float(tri[a_idx, 0])
                xb = float(tri[b_idx, 0])
                if (xa - xs) * (xb - xs) <= 0.0 and abs(xb - xa) > 1e-12:
                    t = (xs - xa) / (xb - xa)
                    y_int = float(tri[a_idx, 1] + t * (tri[b_idx, 1] - tri[a_idx, 1]))
                    z_int = float(tri[a_idx, 2] + t * (tri[b_idx, 2] - tri[a_idx, 2]))
                    yz_pts.append((y_int, z_int))
        if len(yz_pts) >= 3:
            arr_yz = np.asarray(yz_pts, dtype=np.float64)
            cy = float(np.mean(arr_yz[:, 0]))
            cz = float(np.mean(arr_yz[:, 1]))
            # Order around slice centroid and compute polygon area via shoelace formula
            ang = np.arctan2(arr_yz[:, 1] - cz, arr_yz[:, 0] - cy)
            order = np.argsort(ang)
            ys = arr_yz[order, 0] - cy
            zs = arr_yz[order, 1] - cz
            area = 0.5 * abs(float(np.sum(ys * np.roll(zs, -1) - np.roll(ys, -1) * zs)))
            r_stations[i] = math.sqrt(max(0.0, area) / math.pi)
        elif yz_pts:
            arr_yz = np.asarray(yz_pts, dtype=np.float64)
            r_stations[i] = float(np.max(np.hypot(arr_yz[:, 0], arr_yz[:, 1])))

    # Estimate hull diameter (median of middle body stations) and enclosing diameter (max radial)
    mid_slice = r_stations[max(1, n_st // 4) : min(n_st, 3 * n_st // 4)]
    max_body_r = float(np.max(mid_slice)) if len(mid_slice) > 0 else float(np.max(r_stations))
    enclosing_r = float(np.max(np.hypot(pts_c[:, 1], pts_c[:, 2])))

    if volume_m3 <= 1e-9:
        volume_m3 = float(np.sum(math.pi * (r_stations**2) * dx))

    return CadHullAnalysis(
        triangle_count=int(tris.shape[0]),
        unit_scale_applied=scale,
        auto_scaled_mm_to_m=auto_mm,
        length_m=float(length_m),
        max_diameter_m=float(max(1e-3, 2.0 * max_body_r)),
        enclosing_diameter_m=float(max(2.0 * max_body_r, 2.0 * enclosing_r)),
        displaced_volume_m3=float(volume_m3),
        cg_from_nose_m=float(np.clip(cg_from_nose_m, 0.1 * length_m, 0.9 * length_m)),
        centroid_b_m=(0.0, 0.0, 0.0),
        station_x_b_m=[round(float(x), 5) for x in x_stations],
        station_r_m=[round(float(r), 5) for r in r_stations],
    )


def apply_cad_hull_to_vehicle(
    base_vehicle: VehicleConfig,
    cad: CadHullAnalysis,
    vehicle_id: str | None = None,
    mesh_stl_path: str | None = None,
) -> VehicleConfig:
    """Create a validated VehicleConfig populated with CAD hull dimensions, volume & stations."""
    v = base_vehicle.model_dump()
    if vehicle_id:
        v["vehicle_id"] = vehicle_id
        v["name"] = f"SARA CAD ({vehicle_id})"
    g = v["geometry"]
    g["length_m"] = round(cad.length_m, 4)
    g["max_diameter_m"] = round(cad.max_diameter_m, 4)
    g["enclosing_diameter_m"] = round(max(cad.max_diameter_m, cad.enclosing_diameter_m), 4)
    g["nose_length_m"] = round(min(g["nose_length_m"], 0.35 * cad.length_m), 4)
    g["tail_length_m"] = round(min(g["tail_length_m"], 0.35 * cad.length_m), 4)
    g["cg_from_nose_m"] = round(cad.cg_from_nose_m, 4)
    g["displaced_volume_m3"] = round(cad.displaced_volume_m3, 6)
    g["surface_station_count"] = len(cad.station_x_b_m)
    g["custom_station_x_b_m"] = cad.station_x_b_m
    g["custom_station_r_m"] = cad.station_r_m
    g["mesh_stl_path"] = mesh_stl_path
    return VehicleConfig.model_validate(v)
