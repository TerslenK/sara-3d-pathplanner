"""Unit tests for hydrodynamics, Fossen invariants, CFD swap-in, and surge headroom."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sara_sim.config import load_vehicle_config
from sara_sim.core.types import ActuatorCmd, VehicleState
from sara_sim.physics.hydrodynamics import (
    CsvCfdHydrodynamics,
    MyringRemusHydrodynamics,
    build_hydrodynamic_provider,
)
from sara_sim.physics.plant_6dof import Plant6DOF, coriolis_matrix_from_inertia, rigid_body_inertia

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_inertia_and_added_mass_spd_and_coriolis_skew_symmetry() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    hydro = MyringRemusHydrodynamics(veh)

    m_a = hydro.added_mass_matrix(1025.0)
    assert np.allclose(m_a, m_a.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(m_a))) > 0.0

    # Test with non-zero shifted C_G (post rocket release)
    r_cg_shifted = np.array([-0.01, 0.002, 0.003], dtype=np.float64)
    inertia = np.asarray(veh.mass_properties.inertia_tensor_kg_m2, dtype=np.float64)
    m_rb = rigid_body_inertia(veh.mass_properties.dry_mass_kg, r_cg_shifted, inertia)
    assert np.allclose(m_rb, m_rb.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(m_rb))) > 0.0

    m_tot = m_rb + m_a
    assert float(np.min(np.linalg.eigvalsh(m_tot))) > 0.0

    rng = np.random.default_rng(7)
    for _ in range(25):
        nu = rng.uniform(-3.0, 3.0, size=6)
        c_rb = coriolis_matrix_from_inertia(m_rb, nu)
        c_a = coriolis_matrix_from_inertia(m_a, nu)
        # Strict Fossen skew-symmetry and zero work property nu^T C(nu) nu == 0
        assert np.allclose(c_rb.T, -c_rb, atol=1e-12)
        assert np.allclose(c_a.T, -c_a, atol=1e-12)
        assert float(nu @ c_rb @ nu) == pytest.approx(0.0, abs=1e-11)
        assert float(nu @ c_a @ nu) == pytest.approx(0.0, abs=1e-11)


def test_damping_is_dissipative_and_vertically_decoupled() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    hydro = MyringRemusHydrodynamics(veh)
    rng = np.random.default_rng(19)

    for _ in range(30):
        nu_r = rng.uniform(-3.0, 3.0, size=6)
        D = hydro.damping_matrix(nu_r, 1025.0, submergence_fraction=1.0)
        wrench = hydro.damping_wrench(nu_r, 1025.0, submergence_fraction=1.0)
        assert np.allclose(D @ nu_r, wrench, atol=1e-12)
        assert float(nu_r @ wrench) >= 0.0

    # Strict vertical-plane decoupling when v = p = r = 0
    nu_vert = np.array([2.0, 0.0, 0.4, 0.0, -0.3, 0.0], dtype=np.float64)
    w_vert = hydro.damping_wrench(nu_vert, 1025.0, 1.0)
    assert w_vert[1] == pytest.approx(0.0, abs=1e-15)
    assert w_vert[3] == pytest.approx(0.0, abs=1e-15)
    assert w_vert[5] == pytest.approx(0.0, abs=1e-15)


def test_csv_cfd_provider_swap_in(tmp_path: Path) -> None:
    csv_file = tmp_path / "cfd_polars.csv"
    csv_file.write_text(
        "alpha_deg,C_D,C_L,C_M\n-15.0,0.45,-0.80,0.20\n0.0,0.35,0.00,0.00\n15.0,0.45,0.80,-0.20\n",
        encoding="utf-8",
    )
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh_cfd = veh.model_copy(
        update={
            "hydrodynamics": veh.hydrodynamics.model_copy(
                update={
                    "provider": "csv_cfd_table",
                    "csv_cfd_table_path": str(csv_file),
                }
            )
        }
    )
    provider = build_hydrodynamic_provider(veh_cfd)
    assert isinstance(provider, CsvCfdHydrodynamics)

    base = MyringRemusHydrodynamics(veh)
    nu_r = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # CFD C_D=0.35 > baseline 0.22 -> strictly larger axial drag
    assert provider.damping_wrench(nu_r, 1025.0)[0] > base.damping_wrench(nu_r, 1025.0)[0]


def test_default_sara_surge_speed_headroom_reaches_3mps() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    # Check horizontal submerged cruise thrust vs drag at max RPM
    plant = Plant6DOF(veh)
    plant.reset(prop_rpm=veh.propulsion.max_rpm)
    state = VehicleState(
        pos_ned_m=np.array([0.0, 0.0, 3.0], dtype=np.float64),
        vel_body_mps=np.array([3.0, 0.0, 0.0], dtype=np.float64),
    )
    mats = plant.evaluate_matrices(state, include_roll_torque=False)
    # At u = 3.0 m/s and max RPM, net forward thrust must exceed total axial drag (headroom > 0)
    assert mats.tau_act[0] > mats.damping_lhs[0]

    # Verify actual submerged forward acceleration from rest exceeds 3.0 m/s
    s = VehicleState(pos_ned_m=np.array([0.0, 0.0, 5.0], dtype=np.float64))
    cmd = ActuatorCmd(prop_rpm_cmd=veh.propulsion.max_rpm)
    for _ in range(1200):  # 6.0 s at 200 Hz
        s, _, _, _ = plant.step(s, cmd, dt_s=0.005, include_roll_torque=False)
    assert s.vel_body_mps[0] >= 3.0
