"""TEKNOFEST E2 (30 pts): 3-DOF longitudinal trim curves, poles, step responses & T2 ascent."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import root

from sara_sim.config.schemas import EnvironmentConfig, VehicleConfig
from sara_sim.core.types import VehicleState3DOF
from sara_sim.physics import EnvironmentModel, Plant3DOF

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True, slots=True)
class TrimPoint:
    """Steady horizontal level-flight trim solution in strict 3-DOF vertical plane."""

    speed_mps: float
    converged: bool
    residual_norm: float
    prop_rpm: float
    elevator_deg: float
    pitch_deg: float
    u_body_mps: float
    w_body_mps: float
    thrust_n: float


@dataclass(slots=True)
class E2Report:
    """Complete TEKNOFEST E2 3-DOF verification summary and generated artifact paths."""

    vehicle_id: str
    fin_layout: str
    water_density_kg_m3: float
    trim_points: list[TrimPoint]
    eigenvalues_by_speed: dict[str, list[dict[str, float]]]
    all_open_loop_stable: bool
    step_peak_pitch_deg: float
    t2_3dof_max_depth_m: float
    t2_3dof_breach_pitch_deg: float
    t2_3dof_ascent_time_s: float
    artifacts: dict[str, str]


def solve_level_trim_3dof(
    vehicle: VehicleConfig,
    speed_mps: float,
    depth_m: float = 2.0,
    water_density_kg_m3: float = 1025.0,
) -> TrimPoint:
    """Solve steady horizontal 3-DOF equilibrium (z_dot=0, u_dot=0, w_dot=0, q_dot=0)."""
    env = EnvironmentModel(EnvironmentConfig(water_density_kg_m3=water_density_kg_m3))
    plant = Plant3DOF(vehicle, environment=env)

    def residual(x: NDArray[np.float64]) -> NDArray[np.float64]:
        rpm = float(x[0])
        elev_rad = float(x[1])
        theta_rad = float(x[2])
        # Level horizontal flight: z_dot = -u*sin(theta) + w*cos(theta) = 0 => w = u*tan(theta)
        u_b = speed_mps * math.cos(theta_rad)
        w_b = speed_mps * math.sin(theta_rad)
        plant.reset(prop_rpm=rpm, elevator_rad=elev_rad)
        st = VehicleState3DOF(
            time_s=0.0, x_m=0.0, z_m=depth_m, theta_rad=theta_rad, u_mps=u_b, w_mps=w_b, q_rad_s=0.0
        )
        deriv, _ = plant.state_derivative(st)
        return np.array([deriv[3], deriv[4], deriv[5]], dtype=np.float64)

    x0 = np.array([max(400.0, 900.0 * speed_mps), math.radians(-2.0), math.radians(-2.0)])
    sol = root(residual, x0, method="hybr", tol=1e-10)
    res_vec = residual(sol.x)
    res_norm = float(np.linalg.norm(res_vec))

    rpm_sol = float(sol.x[0])
    elev_rad_sol = float(sol.x[1])
    theta_rad_sol = float(sol.x[2])
    u_b = speed_mps * math.cos(theta_rad_sol)
    w_b = speed_mps * math.sin(theta_rad_sol)
    plant.reset(prop_rpm=rpm_sol, elevator_rad=elev_rad_sol)
    st_eq = VehicleState3DOF(
        time_s=0.0, x_m=0.0, z_m=depth_m, theta_rad=theta_rad_sol, u_mps=u_b, w_mps=w_b, q_rad_s=0.0
    )
    mats = plant.evaluate_matrices(st_eq)

    return TrimPoint(
        speed_mps=speed_mps,
        converged=bool(sol.success and res_norm < 1e-4),
        residual_norm=res_norm,
        prop_rpm=rpm_sol,
        elevator_deg=math.degrees(elev_rad_sol),
        pitch_deg=math.degrees(theta_rad_sol),
        u_body_mps=u_b,
        w_body_mps=w_b,
        thrust_n=mats.actuator_state.prop_thrust_n,
    )


def compute_longitudinal_eigenvalues(
    vehicle: VehicleConfig,
    trim: TrimPoint,
    depth_m: float = 2.0,
    water_density_kg_m3: float = 1025.0,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Linearize 4-state longitudinal dynamics [u, w, q, theta] around trim via central diffs."""
    env = EnvironmentModel(EnvironmentConfig(water_density_kg_m3=water_density_kg_m3))
    plant = Plant3DOF(vehicle, environment=env)
    plant.reset(prop_rpm=trim.prop_rpm, elevator_rad=math.radians(trim.elevator_deg))

    x_eq = np.array(
        [trim.u_body_mps, trim.w_body_mps, 0.0, math.radians(trim.pitch_deg)], dtype=np.float64
    )
    eps = np.array([1e-4, 1e-4, 1e-4, 1e-4], dtype=np.float64)

    def f_dyn(x: NDArray[np.float64]) -> NDArray[np.float64]:
        st = VehicleState3DOF(
            time_s=0.0,
            x_m=0.0,
            z_m=depth_m,
            theta_rad=float(x[3]),
            u_mps=float(x[0]),
            w_mps=float(x[1]),
            q_rad_s=float(x[2]),
        )
        d, _ = plant.state_derivative(st)
        # Return [u_dot, w_dot, q_dot, theta_dot]
        return np.array([d[3], d[4], d[5], d[2]], dtype=np.float64)

    A = np.zeros((4, 4), dtype=np.float64)
    for j in range(4):
        xp = x_eq.copy()
        xm = x_eq.copy()
        xp[j] += eps[j]
        xm[j] -= eps[j]
        A[:, j] = (f_dyn(xp) - f_dyn(xm)) / (2.0 * eps[j])

    eigvals = np.linalg.eigvals(A)
    return (A, eigvals)


def run_e2_verification(
    vehicle: VehicleConfig,
    output_dir: str | Path,
    water_density_kg_m3: float = 1025.0,
    trim_speeds_mps: list[float] | None = None,
) -> E2Report:
    """Run full TEKNOFEST E2 3-DOF verification suite and write CSV, JSON, and PNG plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    speeds = trim_speeds_mps if trim_speeds_mps is not None else [0.8, 1.2, 1.5, 2.0, 2.5, 3.0]

    # 1. Trim sweep vs speed
    trim_points = [
        solve_level_trim_3dof(vehicle, spd, water_density_kg_m3=water_density_kg_m3)
        for spd in speeds
    ]

    # 2. Open-loop eigenvalues at cruise (1.5 m/s) and high speed (2.5 m/s)
    eig_map: dict[str, list[dict[str, float]]] = {}
    all_stable = True
    eig_plot_data: list[tuple[float, NDArray[np.complex128]]] = []
    for target_spd in (1.5, 2.5):
        tp = solve_level_trim_3dof(vehicle, target_spd, water_density_kg_m3=water_density_kg_m3)
        _, eigs = compute_longitudinal_eigenvalues(
            vehicle, tp, water_density_kg_m3=water_density_kg_m3
        )
        eig_plot_data.append((target_spd, eigs))
        if any(float(np.real(ev)) >= 0.0 for ev in eigs):
            all_stable = False
        eig_map[f"{target_spd:.1f}_mps"] = [
            {
                "real": float(np.real(ev)),
                "imag": float(np.imag(ev)),
                "damping_ratio": (float(-np.real(ev) / abs(ev)) if abs(ev) > 1e-12 else 1.0),
                "omega_n_rad_s": float(abs(ev)),
            }
            for ev in eigs
        ]

    # 3. Open-loop elevator step response (+5 deg from 1.5 m/s trim)
    tp_cruise = solve_level_trim_3dof(vehicle, 1.5, water_density_kg_m3=water_density_kg_m3)
    env = EnvironmentModel(EnvironmentConfig(water_density_kg_m3=water_density_kg_m3))
    p_step = Plant3DOF(vehicle, environment=env)
    p_step.reset(prop_rpm=tp_cruise.prop_rpm, elevator_rad=math.radians(tp_cruise.elevator_deg))
    st = VehicleState3DOF(
        time_s=0.0,
        x_m=0.0,
        z_m=3.0,
        theta_rad=math.radians(tp_cruise.pitch_deg),
        u_mps=tp_cruise.u_body_mps,
        w_mps=tp_cruise.w_body_mps,
        q_rad_s=0.0,
    )
    dt = 0.005
    step_t: list[float] = []
    step_pitch_deg: list[float] = []
    step_depth_m: list[float] = []
    for k in range(1000):  # 5.0 s
        elev_cmd = math.radians(tp_cruise.elevator_deg + (5.0 if st.time_s >= 0.5 else 0.0))
        st, _, _, _ = p_step.step(st, tp_cruise.prop_rpm, elev_cmd, dt)
        if k % 4 == 0:
            step_t.append(st.time_s)
            step_pitch_deg.append(st.theta_deg)
            step_depth_m.append(st.z_m)
    peak_pitch = max(step_pitch_deg)

    # 4. Closed-loop strict 3-DOF T2 dive-to-3 m + +30 deg ascent profile
    p_t2 = Plant3DOF(
        vehicle,
        environment=EnvironmentModel(EnvironmentConfig(water_density_kg_m3=water_density_kg_m3)),
    )
    p_t2.reset(prop_rpm=1800.0, elevator_rad=0.0)
    st2 = VehicleState3DOF(
        time_s=0.0, x_m=10.0, z_m=2.0, theta_rad=0.0, u_mps=1.8, w_mps=0.0, q_rad_s=0.0
    )
    t2_x: list[float] = []
    t2_z: list[float] = []
    t2_pitch: list[float] = []
    ascent_started = False
    t_ascent_start = 0.0
    breach_t: float | None = None
    breach_pitch = 0.0
    pitch_int = 0.0
    max_z = 2.0

    for k in range(3600):  # up to 18 s
        if not ascent_started and st2.x_m >= 35.0 and st2.z_m >= 2.95:
            ascent_started = True
            t_ascent_start = st2.time_s
        if ascent_started:
            theta_d = math.radians(30.0)
            rpm_cmd = 2650.0
        else:
            z_tgt = 2.0 if st2.x_m < 29.0 else 3.05
            theta_d = float(
                np.clip(math.atan2(st2.z_m - z_tgt, 3.0), math.radians(-22.0), math.radians(22.0))
            )
            rpm_cmd = 2100.0

        p_err = theta_d - st2.theta_rad
        pitch_int = float(np.clip(pitch_int + p_err * dt, -0.3, 0.3))
        elev = float(
            np.clip(
                1.6 * p_err + 0.3 * pitch_int - 0.55 * st2.q_rad_s,
                math.radians(-25.0),
                math.radians(25.0),
            )
        )
        st2, _, _, _ = p_t2.step(st2, rpm_cmd, elev, dt)
        max_z = max(max_z, st2.z_m)

        if k % 4 == 0:
            t2_x.append(st2.x_m)
            t2_z.append(st2.z_m)
            t2_pitch.append(st2.theta_deg)

        if ascent_started and breach_t is None and st2.z_m <= 0.25:
            breach_t = st2.time_s
            breach_pitch = st2.theta_deg
            break

    ascent_time_s = (breach_t - t_ascent_start) if breach_t is not None else float("nan")

    # Write trim CSV
    trim_csv = out / "e2_trim_table.csv"
    with trim_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(TrimPoint.__dataclass_fields__.keys()))
        writer.writeheader()
        for tp in trim_points:
            writer.writerow(asdict(tp))

    # Plot 1: Trim curves & Open-loop s-plane poles
    fig1, axes1 = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    spds = [tp.speed_mps for tp in trim_points]
    axes1[0].plot(spds, [tp.prop_rpm for tp in trim_points], "o-", linewidth=2)
    axes1[0].set_title("3-DOF Level Trim: Propeller RPM")
    axes1[0].set_xlabel("Surge speed u [m/s]")
    axes1[0].set_ylabel("Trim RPM")
    axes1[0].grid(True, alpha=0.3)

    axes1[1].plot(spds, [tp.elevator_deg for tp in trim_points], "s-", label="Elevator [deg]")
    axes1[1].plot(spds, [tp.pitch_deg for tp in trim_points], "^--", label="Trim pitch [deg]")
    axes1[1].set_title("3-DOF Level Trim: Elevator & Pitch")
    axes1[1].set_xlabel("Surge speed u [m/s]")
    axes1[1].set_ylabel("Angle [deg]")
    axes1[1].legend()
    axes1[1].grid(True, alpha=0.3)

    for spd, eigs in eig_plot_data:
        axes1[2].scatter(np.real(eigs), np.imag(eigs), s=60, label=f"u={spd:.1f} m/s")
    axes1[2].axvline(0.0, color="crimson", linestyle="--", linewidth=1.2)
    axes1[2].set_title("Open-Loop Longitudinal Poles")
    axes1[2].set_xlabel("Re(λ) [1/s]")
    axes1[2].set_ylabel("Im(λ) [rad/s]")
    axes1[2].legend()
    axes1[2].grid(True, alpha=0.3)

    fig1.tight_layout()
    plot1_path = out / "e2_trim_and_poles.png"
    fig1.savefig(plot1_path)
    plt.close(fig1)

    # Plot 2: Open-loop elevator step response & 3-DOF T2 dive + +30 deg ascent
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    axes2[0].plot(step_t, step_pitch_deg, linewidth=2, label="Pitch θ [deg]")
    axes2[0].axvline(0.5, color="gray", linestyle=":", label="+5° elevator step")
    axes2[0].set_title("3-DOF Open-Loop +5° Elevator Step Response")
    axes2[0].set_xlabel("Time [s]")
    axes2[0].set_ylabel("Pitch θ [deg]")
    axes2[0].legend()
    axes2[0].grid(True, alpha=0.3)

    axes2[1].plot(t2_x, t2_z, linewidth=2.2, label="3-DOF T2 trajectory")
    axes2[1].axhline(0.0, color="steelblue", linestyle="--", label="Surface (z=0)")
    axes2[1].axhline(3.0, color="darkorange", linestyle=":", label="Target dive (3 m)")
    axes2[1].invert_yaxis()
    axes2[1].set_title(
        f"3-DOF T2 Dive & +30° Ascent (θ_breach={breach_pitch:.1f}°, yt={ascent_time_s:.2f}s)"
    )
    axes2[1].set_xlabel("Shore distance x_s [m]")
    axes2[1].set_ylabel("Depth z_s [m] (down)")
    axes2[1].legend()
    axes2[1].grid(True, alpha=0.3)

    fig2.tight_layout()
    plot2_path = out / "e2_step_and_t2_ascent.png"
    fig2.savefig(plot2_path)
    plt.close(fig2)

    artifacts = {
        "trim_csv": str(trim_csv),
        "trim_and_poles_png": str(plot1_path),
        "step_and_t2_ascent_png": str(plot2_path),
    }

    report = E2Report(
        vehicle_id=vehicle.vehicle_id,
        fin_layout=vehicle.fins.layout,
        water_density_kg_m3=water_density_kg_m3,
        trim_points=trim_points,
        eigenvalues_by_speed=eig_map,
        all_open_loop_stable=all_stable,
        step_peak_pitch_deg=peak_pitch,
        t2_3dof_max_depth_m=max_z,
        t2_3dof_breach_pitch_deg=breach_pitch,
        t2_3dof_ascent_time_s=ascent_time_s,
        artifacts=artifacts,
    )
    summary_path = out / "e2_summary.json"
    summary_payload: dict[str, Any] = {
        "vehicle_id": report.vehicle_id,
        "fin_layout": report.fin_layout,
        "water_density_kg_m3": report.water_density_kg_m3,
        "all_open_loop_stable": report.all_open_loop_stable,
        "step_peak_pitch_deg": report.step_peak_pitch_deg,
        "t2_3dof_max_depth_m": report.t2_3dof_max_depth_m,
        "t2_3dof_breach_pitch_deg": report.t2_3dof_breach_pitch_deg,
        "t2_3dof_ascent_time_s": report.t2_3dof_ascent_time_s,
        "trim_points": [asdict(tp) for tp in report.trim_points],
        "eigenvalues_by_speed": report.eigenvalues_by_speed,
        "artifacts": artifacts,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    report.artifacts["summary_json"] = str(summary_path)
    return report
