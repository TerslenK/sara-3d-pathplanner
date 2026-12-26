"""Full 6-DOF Fossen underwater vehicle plant with internal quaternion propagation and RK4.

Governing equation (Fossen 2011):
    M_RB*nu_dot + C_RB(nu)*nu + M_A*nu_r_dot + C_A(nu_r)*nu_r + D(nu_r)*nu_r + g(eta) = tau
where nu_r = nu - nu_c, and nu_c = [R_b^n^T v_c^n; 0].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import VehicleConfig
from sara_sim.core.frames import (
    GRAVITY_MPS2,
    cross3,
    quat_derivative,
    quat_normalize,
    quat_to_rotation_matrix,
    skew,
)
from sara_sim.core.types import (
    ActuatorCmd,
    ActuatorState,
    EnvironmentState,
    PayloadState,
    VehicleState,
)
from sara_sim.physics.actuators import ActuatorModel
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.hydrodynamics import HydrodynamicProvider, build_hydrodynamic_provider
from sara_sim.physics.payload import PayloadModel
from sara_sim.physics.surface import FreeSurfaceModel, SurfaceMetrics


def rigid_body_inertia(
    mass_kg: float,
    r_cg_b_m: NDArray[np.float64],
    inertia_o_kg_m2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Assemble 6x6 symmetric positive-definite rigid-body inertia matrix M_RB about O_b."""
    m_rb = np.zeros((6, 6), dtype=np.float64)
    m_rb[0:3, 0:3] = mass_kg * np.eye(3)
    s_rg = skew(r_cg_b_m)
    m_rb[0:3, 3:6] = -mass_kg * s_rg
    m_rb[3:6, 0:3] = mass_kg * s_rg
    m_rb[3:6, 3:6] = inertia_o_kg_m2
    return m_rb


def coriolis_matrix_from_inertia(
    mass_matrix: NDArray[np.float64],
    nu: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build skew-symmetric 6x6 Coriolis matrix C(nu) from symmetric M (Fossen Thm 3.2)."""
    m11 = mass_matrix[0:3, 0:3]
    m12 = mass_matrix[0:3, 3:6]
    m21 = mass_matrix[3:6, 0:3]
    m22 = mass_matrix[3:6, 3:6]
    v1 = nu[0:3]
    v2 = nu[3:6]

    a = m11 @ v1 + m12 @ v2
    b = m21 @ v1 + m22 @ v2
    s_a = skew(a)
    s_b = skew(b)

    c = np.zeros((6, 6), dtype=np.float64)
    c[0:3, 3:6] = -s_a
    c[3:6, 0:3] = -s_a
    c[3:6, 3:6] = -s_b
    return c


def hydrostatic_restoring_vector(
    R_b_n: NDArray[np.float64],
    mass_kg: float,
    buoyancy_n: float,
    r_cg_b_m: NDArray[np.float64],
    r_cb_b_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute 6x1 LHS hydrostatic restoring vector g(eta) (Fossen 2011 Eq. 4.96).

    Weight force in NED is [0, 0, +W]; buoyancy force in NED is [0, 0, -B].
    On the LHS of M*nu_dot + ... + g(eta) = tau, g(eta) = -[f_hs^b; m_hs^b].
    """
    weight_n = mass_kg * GRAVITY_MPS2
    f_g_b = R_b_n.T @ np.array([0.0, 0.0, weight_n], dtype=np.float64)
    f_b_b = R_b_n.T @ np.array([0.0, 0.0, -buoyancy_n], dtype=np.float64)

    f_hs_b = f_g_b + f_b_b
    m_hs_b = cross3(r_cg_b_m, f_g_b) + cross3(r_cb_b_m, f_b_b)
    return -np.concatenate((f_hs_b, m_hs_b))


@dataclass(slots=True)
class PlantMatrices:
    """Snapshot of 6-DOF dynamic matrices and wrenches evaluated at an instantaneous state."""

    M_rb: NDArray[np.float64]
    M_a: NDArray[np.float64]
    M_total: NDArray[np.float64]
    C_rb: NDArray[np.float64]
    C_a: NDArray[np.float64]
    D: NDArray[np.float64]
    damping_lhs: NDArray[np.float64]
    g_eta: NDArray[np.float64]
    tau_act: NDArray[np.float64]
    tau_payload: NDArray[np.float64]
    tau_env_extra: NDArray[np.float64]
    nu_r: NDArray[np.float64]
    surface: SurfaceMetrics
    actuator_state: ActuatorState


class Plant6DOF:
    """Deterministic 6-DOF underwater vehicle plant with fixed-step RK4 integration."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        environment: EnvironmentModel | None = None,
        hydrodynamics: HydrodynamicProvider | None = None,
        dt_delay_ref_s: float = 0.005,
    ) -> None:
        self.vehicle = vehicle
        self.environment = environment if environment is not None else EnvironmentModel()
        self.hydro = (
            hydrodynamics if hydrodynamics is not None else build_hydrodynamic_provider(vehicle)
        )
        self.surface_model = FreeSurfaceModel(vehicle)
        self.actuators = ActuatorModel(vehicle, dt_delay_ref_s=dt_delay_ref_s)
        self.payload = PayloadModel(vehicle)
        self._last_hinge_moments_nm = np.zeros(4, dtype=np.float64)

    def reset(
        self,
        prop_rpm: float = 0.0,
        fin_deflections_rad: NDArray[np.float64] | None = None,
        env_seed: int | None = None,
    ) -> None:
        """Reset actuators, payload, and environment deterministically."""
        self.actuators.reset(prop_rpm=prop_rpm, fin_deflections_rad=fin_deflections_rad)
        self.payload.reset()
        self.environment.reset(seed=env_seed)
        self._last_hinge_moments_nm = np.zeros(4, dtype=np.float64)

    def evaluate_matrices(
        self,
        state: VehicleState,
        env_state: EnvironmentState | None = None,
        include_roll_torque: bool | None = None,
    ) -> PlantMatrices:
        """Evaluate all 6-DOF Fossen matrices and wrenches at the given state."""
        env = (
            env_state
            if env_state is not None
            else self.environment.sample(state.pos_ned_m, state.time_s)
        )
        R_b_n = quat_to_rotation_matrix(state.quat_b_to_n)
        surf = self.surface_model.evaluate(
            pos_ned_m=state.pos_ned_m,
            R_b_n=R_b_n,
            surface_elevation_fn=lambda x, y: self.environment.surface_elevation_ned_m(
                x, y, state.time_s
            ),
        )

        # Relative velocity nu_r = nu - [R_b^n^T v_fluid^n; 0]
        v_fluid_b = R_b_n.T @ env.total_fluid_vel_ned_mps
        nu = state.nu
        nu_r = nu.copy()
        nu_r[0:3] -= v_fluid_b

        mass_kg, r_cg_b, inertia_o = self.payload.current_mass_properties()
        M_rb = rigid_body_inertia(mass_kg, r_cg_b, inertia_o)
        # Scale added mass smoothly with hull submergence fraction
        M_a = (surf.volume_fraction * self.hydro.added_mass_matrix(env.water_density_kg_m3)).copy()
        # Near-seabed vertical ground-effect added-mass amplification (preserves M_a SPD & 3-DOF)
        if self.vehicle.hydrodynamics.enable_seabed_ground_effect and surf.volume_fraction > 0.5:
            d_max = self.vehicle.geometry.max_diameter_m
            h_bed = max(0.0, env.water_depth_m - float(state.pos_ned_m[2]) - 0.5 * d_max)
            if h_bed < 2.5 * d_max:
                k_ge = 1.0 + 0.35 * math.exp(-2.0 * h_bed / max(d_max, 0.05))
                s_ge = math.sqrt(k_ge)
                M_a[2, 2] *= k_ge
                M_a[4, 4] *= k_ge
                M_a[2, 4] *= s_ge
                M_a[4, 2] *= s_ge
        M_total = M_rb + M_a

        C_rb = coriolis_matrix_from_inertia(M_rb, nu)
        C_a = coriolis_matrix_from_inertia(M_a, nu_r)

        D = self.hydro.damping_matrix(nu_r, env.water_density_kg_m3, surf.volume_fraction)
        damping_lhs = self.hydro.damping_wrench(nu_r, env.water_density_kg_m3, surf.volume_fraction)

        buoyancy_n = (
            env.water_density_kg_m3
            * GRAVITY_MPS2
            * self.vehicle.geometry.displaced_volume_m3
            * surf.volume_fraction
        )
        g_eta = hydrostatic_restoring_vector(
            R_b_n=R_b_n,
            mass_kg=mass_kg,
            buoyancy_n=buoyancy_n,
            r_cg_b_m=r_cg_b,
            r_cb_b_m=surf.effective_cb_b_m,
        )

        act_state = self.actuators.evaluate_state(
            nu_r=nu_r,
            rho_kg_m3=env.water_density_kg_m3,
            prop_submergence=surf.prop_submergence,
            prop_depth_below_surface_m=surf.prop_depth_below_surface_m,
            fin_submergence=surf.fin_submergence,
            include_roll_torque=include_roll_torque,
        )
        tau_act = np.array(
            [
                act_state.prop_thrust_n + act_state.fin_forces_body_n[0],
                act_state.fin_forces_body_n[1],
                act_state.fin_forces_body_n[2],
                act_state.prop_roll_torque_nm + act_state.fin_moments_body_nm[0],
                act_state.fin_moments_body_nm[1],
                act_state.fin_moments_body_nm[2],
            ],
            dtype=np.float64,
        )

        tau_payload = self.payload.external_wrench_body(
            nu_r=nu_r,
            rho_kg_m3=env.water_density_kg_m3,
            submergence_fraction=surf.volume_fraction,
            time_s=state.time_s,
        )

        tau_env_extra = self._compute_high_fidelity_env_wrench(
            state=state,
            R_b_n=R_b_n,
            nu_r=nu_r,
            env=env,
            surf=surf,
            M_a=M_a,
        )

        return PlantMatrices(
            M_rb=M_rb,
            M_a=M_a,
            M_total=M_total,
            C_rb=C_rb,
            C_a=C_a,
            D=D,
            damping_lhs=damping_lhs,
            g_eta=g_eta,
            tau_act=tau_act,
            tau_payload=tau_payload,
            tau_env_extra=tau_env_extra,
            nu_r=nu_r,
            surface=surf,
            actuator_state=act_state,
        )

    def _compute_high_fidelity_env_wrench(
        self,
        state: VehicleState,
        R_b_n: NDArray[np.float64],
        nu_r: NDArray[np.float64],
        env: EnvironmentState,
        surf: SurfaceMetrics,
        M_a: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute RHS high-fidelity marine physics wrench (waves, surface, air, seabed).

        Preserves exact vertical-plane symmetry (Y=K=N=0 when v=p=r=phi=psi=0 and lateral
        fluid/wind components are zero) so Plant3DOF == Plant6DOF slice holds to 1e-12.
        """
        tau = np.zeros(6, dtype=np.float64)
        geom = self.vehicle.geometry
        hydro = self.vehicle.hydrodynamics
        rho = env.water_density_kg_m3
        vol_frac = surf.volume_fraction
        d_max = geom.max_diameter_m
        a_f = 0.25 * math.pi * (d_max * d_max)

        # 1. Froude-Krylov + added-mass diffraction inertia force from Airy wave acceleration
        if vol_frac > 1e-6 and float(np.dot(env.wave_accel_ned_mps2, env.wave_accel_ned_mps2)) > 0:
            a_wave_b = R_b_n.T @ env.wave_accel_ned_mps2
            m_fluid = rho * geom.displaced_volume_m3 * vol_frac
            tau[0:3] += (m_fluid * np.eye(3) + M_a[0:3, 0:3]) @ a_wave_b
            tau[3:6] += M_a[3:6, 0:3] @ a_wave_b

        # 2. Shallow-submergence Kelvin wave-making resistance (Alvarez 2009 / Hoerner)
        u_r = float(nu_r[0])
        z_sub = surf.cg_depth_below_surface_m
        if (
            hydro.enable_wave_making_drag
            and vol_frac > 0.05
            and z_sub < 3.5 * d_max
            and abs(u_r) > 1e-4
        ):
            fr_l = abs(u_r) / math.sqrt(GRAVITY_MPS2 * geom.length_m)
            depth_atten = math.exp(-1.4 * max(0.0, z_sub) / max(d_max, 0.05))
            fr_factor = (fr_l * fr_l) / (0.18 + fr_l * fr_l)
            cd_wm = 0.55 * hydro.axial_drag_coeff_frontal * depth_atten * fr_factor * vol_frac
            f_wm = 0.5 * rho * a_f * cd_wm * hydro.drag_scale * u_r * abs(u_r)
            tau[0] -= f_wm

        # 3. Near-surface Bernoulli suction & free-surface water-entry slamming / radiation damping
        if hydro.enable_surface_suction_and_slamming:
            # Subtle upward Bernoulli suction referenced to frontal area A_f (Hoerner / Newman)
            if 0.45 < vol_frac <= 1.0 and 0.0 < z_sub < 2.5 * d_max and abs(u_r) > 0.1:
                emerge_fade = min(1.0, (vol_frac - 0.45) / 0.35)
                suction_mag = (
                    0.08
                    * rho
                    * (u_r * u_r)
                    * a_f
                    * math.exp(-2.2 * z_sub / max(d_max, 0.05))
                    * emerge_fade
                )
                # Upward in NED is -z_ned
                f_suct_b = R_b_n.T @ np.array([0.0, 0.0, -suction_mag], dtype=np.float64)
                tau[0:3] += f_suct_b

            # Water-entry slamming & vertical free-surface radiation damping across waterline
            if 0.01 < vol_frac < 0.99:
                dx = surf.station_dx_m
                for xb, rad, b_wl in zip(
                    surf.station_x_b_m, surf.station_r_m, surf.waterline_widths_m, strict=True
                ):
                    if b_wl <= 1e-6:
                        continue
                    r_st = np.array([float(xb), 0.0, 0.0], dtype=np.float64)
                    v_st_b = nu_r[0:3] + cross3(nu_r[3:6], r_st)
                    w_ned = float((R_b_n @ v_st_b)[2])  # +downward = entry, -upward = exit
                    if abs(w_ned) < 1e-6:
                        continue
                    c_quad = 0.32 if w_ned > 0.0 else 0.12
                    c_lin = 0.05 * math.sqrt(GRAVITY_MPS2 * max(float(rad), 0.01))
                    fz_ned = -rho * (c_lin + c_quad * abs(w_ned)) * w_ned * float(b_wl) * dx
                    f_slam_b = R_b_n.T @ np.array([0.0, 0.0, fz_ned], dtype=np.float64)
                    tau[0:3] += f_slam_b
                    tau[3:6] += cross3(r_st, f_slam_b)

        # 4. Above-water aerodynamic drag on emerged hull fraction (1 - vol_frac)
        air_frac = 1.0 - vol_frac
        if air_frac > 1e-4:
            v_air_b = state.vel_body_mps - (R_b_n.T @ env.wind_ned_mps)
            rho_air = env.air_density_kg_m3
            # Axial + lateral projected areas in air
            s_lat = d_max * geom.length_m
            tau[0] -= (
                0.5 * rho_air * a_f * 0.35 * air_frac * float(v_air_b[0]) * abs(float(v_air_b[0]))
            )
            tau[1] -= (
                0.5 * rho_air * s_lat * 1.1 * air_frac * float(v_air_b[1]) * abs(float(v_air_b[1]))
            )
            tau[2] -= (
                0.5 * rho_air * s_lat * 1.1 * air_frac * float(v_air_b[2]) * abs(float(v_air_b[2]))
            )

        # 5. Near-seabed Bernoulli ground-effect squat suction within 1.5 * D of seabed
        if hydro.enable_seabed_ground_effect and vol_frac > 0.5 and abs(u_r) > 0.1:
            h_bed = max(0.0, env.water_depth_m - float(state.pos_ned_m[2]) - 0.5 * d_max)
            if h_bed < 1.5 * d_max:
                bed_suct = (
                    0.06 * rho * (u_r * u_r) * a_f * math.exp(-2.2 * h_bed / max(d_max, 0.05))
                )
                # Downward toward seabed is +z_ned (preserves Y=K=N=0 symmetry)
                tau[0:3] += R_b_n.T @ np.array([0.0, 0.0, bed_suct], dtype=np.float64)

        # 6. Physical seabed contact (normal spring-damper + Coulomb friction + pitching moment)
        if hydro.enable_seabed_contact:
            z_bed = env.water_depth_m
            n_st = max(1, len(surf.station_x_b_m))
            k_st = 4500.0 / max(1.0, n_st * 0.25)
            c_st = 520.0 / max(1.0, n_st * 0.25)
            mu_bed = 0.45
            for xb, rad, wz in zip(
                surf.station_x_b_m, surf.station_r_m, surf.station_world_z_m, strict=True
            ):
                pen = float(wz) + float(rad) - z_bed
                if pen <= 0.0:
                    continue
                r_pt_b = np.array([float(xb), 0.0, float(rad)], dtype=np.float64)
                v_pt_n = R_b_n @ (state.vel_body_mps + cross3(state.omega_body_rad_s, r_pt_b))
                fn_up = max(0.0, k_st * pen + c_st * float(v_pt_n[2]))
                if fn_up <= 0.0:
                    continue
                vh_x = float(v_pt_n[0])
                vh_y = float(v_pt_n[1])
                vh_norm = math.hypot(vh_x, vh_y)
                fric_scale = mu_bed * fn_up / math.sqrt(vh_norm * vh_norm + 0.02 * 0.02)
                f_bed_n = np.array(
                    [-fric_scale * vh_x, -fric_scale * vh_y, -fn_up], dtype=np.float64
                )
                f_bed_b = R_b_n.T @ f_bed_n
                tau[0:3] += f_bed_b
                tau[3:6] += cross3(r_pt_b, f_bed_b)

        return tau

    def state_derivative(
        self,
        state: VehicleState,
        env_state: EnvironmentState | None = None,
        include_roll_torque: bool | None = None,
    ) -> tuple[NDArray[np.float64], PlantMatrices]:
        """Compute 13-element state derivative [p_dot(3), q_dot(4), nu_dot(6)]."""
        env = (
            env_state
            if env_state is not None
            else self.environment.sample(state.pos_ned_m, state.time_s)
        )
        mats = self.evaluate_matrices(
            state=state, env_state=env, include_roll_torque=include_roll_torque
        )

        R_b_n = quat_to_rotation_matrix(state.quat_b_to_n)
        pos_dot = R_b_n @ state.vel_body_mps
        quat_dot = quat_derivative(state.quat_b_to_n, state.omega_body_rad_s)

        # Account for current body-frame rate dv_c^b/dt = -omega x v_c^b in M_A * nu_r_dot
        v_fluid_b = R_b_n.T @ env.total_fluid_vel_ned_mps
        nu_c_dot_corr = np.zeros(6, dtype=np.float64)
        nu_c_dot_corr[0:3] = cross3(state.omega_body_rad_s, v_fluid_b)

        rhs = (
            mats.tau_act
            + mats.tau_payload
            + mats.tau_env_extra
            - mats.C_rb @ state.nu
            - mats.C_a @ mats.nu_r
            - mats.damping_lhs
            - mats.g_eta
            - mats.M_a @ nu_c_dot_corr
        )
        nu_dot = np.linalg.solve(mats.M_total, rhs)
        return (np.concatenate((pos_dot, quat_dot, nu_dot)), mats)

    def step(
        self,
        state: VehicleState,
        cmd: ActuatorCmd,
        dt_s: float,
        include_roll_torque: bool | None = None,
        bus_voltage_v: float | None = None,
    ) -> tuple[VehicleState, ActuatorState, PayloadState, EnvironmentState]:
        """Advance environment, actuators, payload, and 6-DOF dynamics by ``dt_s`` via RK4."""
        self.environment.step(dt_s)
        self.actuators.step_dynamics(
            cmd,
            dt_s,
            bus_voltage_v=bus_voltage_v,
            hinge_moments_nm=self._last_hinge_moments_nm,
        )
        env_now = self.environment.sample(state.pos_ned_m, state.time_s)
        payload_state = self.payload.step(
            vehicle_state=state,
            hatch_open_cmd=cmd.hatch_open_cmd,
            rocket_release_cmd=cmd.rocket_release_cmd,
            dt_s=dt_s,
            surface_elevation_fn=lambda x, y: self.environment.surface_elevation_ned_m(
                x, y, state.time_s
            ),
            wind_ned_mps=env_now.wind_ned_mps,
        )

        t0 = state.time_s
        y0 = state.to_vector()

        k1, _ = self.state_derivative(state, include_roll_torque=include_roll_torque)

        s2 = VehicleState.from_vector(t0 + 0.5 * dt_s, y0 + 0.5 * dt_s * k1)
        k2, _ = self.state_derivative(s2, include_roll_torque=include_roll_torque)

        s3 = VehicleState.from_vector(t0 + 0.5 * dt_s, y0 + 0.5 * dt_s * k2)
        k3, _ = self.state_derivative(s3, include_roll_torque=include_roll_torque)

        s4 = VehicleState.from_vector(t0 + dt_s, y0 + dt_s * k3)
        k4, _ = self.state_derivative(s4, include_roll_torque=include_roll_torque)

        y_next = y0 + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y_next[3:7] = quat_normalize(y_next[3:7])
        next_state = VehicleState.from_vector(t0 + dt_s, y_next)

        env_next = self.environment.sample(next_state.pos_ned_m, next_state.time_s)
        mats_next = self.evaluate_matrices(
            next_state, env_state=env_next, include_roll_torque=include_roll_torque
        )
        self._last_hinge_moments_nm = mats_next.actuator_state.fin_hinge_moments_nm.copy()
        return (next_state, mats_next.actuator_state, payload_state, env_next)
