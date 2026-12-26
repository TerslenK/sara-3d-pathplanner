"""Unit & API tests for Auto System-ID, CAD .STL Hull Slicer, 2D CFD Table, & Live HIL Hub."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
from api.main import app
from fastapi.testclient import TestClient

from sara_sim.analysis import run_system_id
from sara_sim.config import load_vehicle_config
from sara_sim.config.schemas import EnvironmentConfig
from sara_sim.core.frames import euler_rad_to_quat
from sara_sim.core.types import ActuatorCmd, VehicleState, VehicleState3DOF
from sara_sim.physics import (
    CsvCfdHydrodynamics,
    EnvironmentModel,
    FreeSurfaceModel,
    Plant3DOF,
    Plant6DOF,
    analyze_stl_hull,
    apply_cad_hull_to_vehicle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_cylinder_triangles(
    length: float, radius: float, n_seg: int = 32
) -> list[
    tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
]:
    """Build a watertight triangulated cylinder along the Y axis (tests axis auto-alignment)."""
    half_l = 0.5 * length
    tris = []
    angles = [2.0 * math.pi * i / n_seg for i in range(n_seg)]
    for i in range(n_seg):
        a0 = angles[i]
        a1 = angles[(i + 1) % n_seg]
        x0, z0 = radius * math.cos(a0), radius * math.sin(a0)
        x1, z1 = radius * math.cos(a1), radius * math.sin(a1)

        p0_lo = (x0, -half_l, z0)
        p1_lo = (x1, -half_l, z1)
        p0_hi = (x0, half_l, z0)
        p1_hi = (x1, half_l, z1)

        # Side quad (2 triangles, outward normals)
        tris.append((p0_lo, p0_hi, p1_hi))
        tris.append((p0_lo, p1_hi, p1_lo))
        # Top cap (+half_l)
        tris.append(((0.0, half_l, 0.0), p1_hi, p0_hi))
        # Bottom cap (-half_l)
        tris.append(((0.0, -half_l, 0.0), p0_lo, p1_lo))
    return tris


def _encode_binary_stl(
    tris: list[
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    ],
) -> bytes:
    buf = bytearray(80)
    buf.extend(struct.pack("<I", len(tris)))
    for v0, v1, v2 in tris:
        buf.extend(struct.pack("<12fH", 0.0, 0.0, 0.0, *v0, *v1, *v2, 0))
    return bytes(buf)


def _encode_ascii_stl(
    tris: list[
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    ],
) -> bytes:
    lines = ["solid sara_hull"]
    for v0, v1, v2 in tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}")
        lines.append(f"      vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}")
        lines.append(f"      vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid sara_hull")
    return "\n".join(lines).encode("utf-8")


def test_stl_binary_and_ascii_hull_slicer_and_free_surface() -> None:
    # Watertight cylinder in MILLIMETERS (1100 mm long, 160 mm diameter)
    tris_mm = _make_cylinder_triangles(length=1100.0, radius=80.0, n_seg=36)
    bin_stl = _encode_binary_stl(tris_mm)
    asc_stl = _encode_ascii_stl(tris_mm)

    cad_bin = analyze_stl_hull(bin_stl, n_stations=19)
    cad_asc = analyze_stl_hull(asc_stl, n_stations=19)

    exact_vol = math.pi * (0.08**2) * 1.10
    for cad in (cad_bin, cad_asc):
        assert cad.auto_scaled_mm_to_m is True
        assert cad.unit_scale_applied == pytest.approx(0.001)
        assert cad.length_m == pytest.approx(1.10, abs=0.005)
        assert cad.max_diameter_m == pytest.approx(0.16, abs=0.006)
        assert cad.displaced_volume_m3 == pytest.approx(exact_vol, rel=0.02)
        assert len(cad.station_x_b_m) == 19
        assert len(cad.station_r_m) == 19

    # Apply CAD stations to VehicleConfig & verify FreeSurfaceModel uses exact CAD stations
    base = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh_cad = apply_cad_hull_to_vehicle(base, cad_bin, vehicle_id="cad_cyl_test")
    assert veh_cad.geometry.custom_station_r_m is not None

    fsm = FreeSurfaceModel(veh_cad)
    eye = np.eye(3, dtype=np.float64)
    deep = fsm.evaluate(np.array([5.0, 0.0, 2.0]), eye)
    half = fsm.evaluate(np.array([5.0, 0.0, 0.0]), eye)
    air = fsm.evaluate(np.array([5.0, 0.0, -1.0]), eye)
    assert deep.volume_fraction == pytest.approx(1.0, abs=1e-9)
    assert half.volume_fraction == pytest.approx(0.5, abs=0.03)
    assert air.volume_fraction == pytest.approx(0.0, abs=1e-9)


def test_2d_alpha_beta_cfd_table_and_3dof_symmetry() -> None:
    base = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    cfd_path = REPO_ROOT / "configs/cfd/cfd_2d_template.csv"
    veh = base.model_copy(
        update={
            "hydrodynamics": base.hydrodynamics.model_copy(
                update={
                    "provider": "csv_cfd_table",
                    "csv_cfd_table_path": str(cfd_path),
                }
            )
        }
    )

    hydro = CsvCfdHydrodynamics(veh)
    assert hydro._is_2d is True

    # Nonzero sideslip (v > 0 -> beta > 0) produces lateral force & yaw moment from 2D table
    w_lat = hydro.damping_wrench(np.array([2.0, 0.35, 0.0, 0.0, 0.0, 0.0]), 1025.0)
    assert abs(float(w_lat[1])) > 1.0
    assert abs(float(w_lat[5])) > 0.1

    # Pure vertical-plane motion (v=p=r=0 -> beta=0) preserves exact 3-DOF == 6-DOF parity!
    p6 = Plant6DOF(veh, EnvironmentModel(EnvironmentConfig()))
    p3 = Plant3DOF(veh, EnvironmentModel(EnvironmentConfig()))
    p6.reset(prop_rpm=1600.0)
    p3.reset(prop_rpm=1600.0)
    s6 = VehicleState(
        time_s=0.0,
        pos_ned_m=np.array([5.0, 0.0, 2.0]),
        quat_b_to_n=euler_rad_to_quat(0.0, 0.12, 0.0),
        vel_body_mps=np.array([1.9, 0.0, 0.25]),
        omega_body_rad_s=np.array([0.0, 0.08, 0.0]),
    )
    d6, _ = p6.state_derivative(s6, include_roll_torque=False)
    d3, _ = p3.state_derivative(VehicleState3DOF.from_6dof(s6))
    np.testing.assert_allclose(d3[3:6], d6[[7, 9, 11]], atol=1e-12, rtol=1e-12)


def test_auto_system_id_recovers_perturbed_vehicle_from_log(tmp_path: Path) -> None:
    base = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    # Synthetic "real" SARA has 35% more drag and +0.40 kg heavier trim ballast
    true_veh = base.model_copy(
        update={
            "hydrodynamics": base.hydrodynamics.model_copy(update={"drag_scale": 1.35}),
            "mass_properties": base.mass_properties.model_copy(
                update={"trim_mass_offset_kg": 0.40}
            ),
        }
    )

    plant = Plant6DOF(true_veh, EnvironmentModel(EnvironmentConfig()), dt_delay_ref_s=0.01)
    plant.reset(prop_rpm=1700.0)
    state = VehicleState(
        time_s=0.0,
        pos_ned_m=np.array([0.0, 0.0, 2.0]),
        quat_b_to_n=euler_rad_to_quat(0.0, 0.0, 0.0),
        vel_body_mps=np.array([1.2, 0.0, 0.0]),
    )

    # Record a 4-second real-format SD-card CSV pool log with an elevator pulse
    csv_lines = [
        "timestamp_ms,state,fault_code,baro_depth_mm,imu_roll_rad,imu_pitch_rad,imu_yaw_rad,"
        "nav_x_m,nav_y_m,nav_z_m,nav_u_mps,thruster_rpm_cmd,"
        "fin1_cmd_deg,fin2_cmd_deg,fin3_cmd_deg,fin4_cmd_deg,batt_v,leak_flag"
    ]
    dt = 0.04
    for step in range(100):
        t = step * dt
        elev_deg = 6.0 if 0.8 <= t <= 2.2 else (-4.0 if 2.2 < t <= 3.4 else 0.0)
        fins_deg = np.array([-elev_deg, -elev_deg, elev_deg, elev_deg], dtype=np.float64)
        rpm_cmd = 1900.0 if t < 2.5 else 1500.0
        csv_lines.append(
            f"{round(t * 1000)},PATH_FOLLOW,NONE,{state.depth_m * 1000.0:.2f},"
            f"{state.roll_rad:.6f},{state.pitch_rad:.6f},{state.yaw_rad:.6f},"
            f"{state.pos_ned_m[0]:.4f},{state.pos_ned_m[1]:.4f},{state.depth_m:.4f},"
            f"{state.vel_body_mps[0]:.4f},{rpm_cmd:.1f},"
            f"{fins_deg[0]:.2f},{fins_deg[1]:.2f},{fins_deg[2]:.2f},{fins_deg[3]:.2f},16.2,0"
        )
        cmd = ActuatorCmd(prop_rpm_cmd=rpm_cmd, fin_deflections_cmd_rad=np.radians(fins_deg))
        for _ in range(4):
            state, _, _, _ = plant.step(state, cmd, 0.01)

    pool_csv = tmp_path / "real_pool_log.csv"
    pool_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    report = run_system_id(
        vehicle=base,
        real_csv_path=pool_csv,
        mapping_path=REPO_ROOT / "configs/log_mappings/default_sd_mapping.yaml",
        params_to_fit=["drag_scale", "trim_mass_offset_kg"],
        sample_stride=1,
        dt_sim_s=0.01,
        max_nfev=30,
        output_dir=tmp_path / "out",
    )

    assert report.cost_improvement_pct > 95.0
    assert report.fitted_params["drag_scale"] == pytest.approx(1.35, abs=0.05)
    assert report.fitted_params["trim_mass_offset_kg"] == pytest.approx(0.40, abs=0.05)
    assert Path(report.artifacts["calibrated_vehicle_yaml"]).exists()
    assert Path(report.artifacts["calibration_report_json"]).exists()
    assert Path(report.artifacts["calibration_fit_png"]).exists()


def test_api_stl_import_and_live_hil_watch_broadcast() -> None:
    client = TestClient(app)

    # 1. Upload binary STL hull to /api/vehicles/import-stl
    bin_stl = _encode_binary_stl(_make_cylinder_triangles(length=1120.0, radius=78.0, n_seg=24))
    resp = client.post(
        "/api/vehicles/import-stl",
        files={"file": ("sara_hull.stl", bin_stl, "application/octet-stream")},
        data={"base_vehicle_id": "default_sara", "vehicle_id": "sara_test_stl", "n_stations": "15"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["analysis"]["length_m"] == pytest.approx(1.12, abs=0.01)
    assert len(body["vehicle"]["geometry"]["custom_station_r_m"]) == 15

    # 2. Live 3D HIL broadcast hub: WS /api/ws/hil/watch receives POST /api/hil/push frames
    with client.websocket_connect("/api/ws/hil/watch") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "connected"
        assert hello["watchers"] >= 1

        push = client.post(
            "/api/hil/push",
            json={"type": "frame", "frame": {"time_s": 1.2, "true_x_m": 4.5, "true_z_m": 2.0}},
        )
        assert push.status_code == 200
        assert push.json()["watchers"] >= 1

        received = ws.receive_json()
        assert received["type"] == "frame"
        assert received["frame"]["true_x_m"] == pytest.approx(4.5)
