"""Strict 3-DOF longitudinal plant projected directly from 6-DOF matrices (TEKNOFEST E2).

States:
    nu_3 = [u, w, q]^T  (surge, heave, pitch rate)
    eta_3 = [x, z, theta]^T  (shore-to-sea x, depth z downward, pitch theta nose-up)
Lateral/roll/yaw states are identically constrained to zero (v = p = r = y = phi = psi = 0),
and all dynamic matrices M_3, C_3, D_3, g_3, tau_3 are extracted via the exact [0, 2, 4] slice
of the 6-DOF plant to guarantee single-source-of-truth equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import VehicleConfig
from sara_sim.core.types import (
    ActuatorCmd,
    ActuatorState,
    EnvironmentState,
    PayloadState,
    VehicleState3DOF,
)
from sara_sim.physics.actuators import symmetric_elevator_fins_rad
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.hydrodynamics import HydrodynamicProvider
from sara_sim.physics.plant_6dof import Plant6DOF

# Indices of [u, w, q] / [X, Z, M] inside the 6-DOF vector [u, v, w, p, q, r]
IDX_3DOF = np.array([0, 2, 4], dtype=np.intp)


@dataclass(slots=True)
class Plant3DOFMatrices:
    """Exact 3x3 vertical-plane slice of the 6-DOF Fossen dynamic matrices."""

    M_3: NDArray[np.float64]
    M_a_3: NDArray[np.float64]
    C_rb_3: NDArray[np.float64]
    C_a_3: NDArray[np.float64]
    D_3: NDArray[np.float64]
    damping_lhs_3: NDArray[np.float64]
    g_3: NDArray[np.float64]
    tau_act_3: NDArray[np.float64]
    tau_payload_3: NDArray[np.float64]
    tau_env_extra_3: NDArray[np.float64]
    nu_r_3: NDArray[np.float64]
    actuator_state: ActuatorState


class Plant3DOF:
    """Vertical-plane 3-DOF plant derived strictly by slicing Plant6DOF along [0, 2, 4]."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        environment: EnvironmentModel | None = None,
        hydrodynamics: HydrodynamicProvider | None = None,
        dt_delay_ref_s: float = 0.005,
    ) -> None:
        self.plant_6dof = Plant6DOF(
            vehicle=vehicle,
            environment=environment,
            hydrodynamics=hydrodynamics,
            dt_delay_ref_s=dt_delay_ref_s,
        )
        self.vehicle = vehicle

    def reset(
        self, prop_rpm: float = 0.0, elevator_rad: float = 0.0, env_seed: int | None = None
    ) -> None:
        """Reset underlying actuators, payload, and environment with symmetric elevator."""
        fins = symmetric_elevator_fins_rad(elevator_rad, self.vehicle.fins.layout)
        self.plant_6dof.reset(prop_rpm=prop_rpm, fin_deflections_rad=fins, env_seed=env_seed)

    def _project_env_vertical(self, env: EnvironmentState) -> EnvironmentState:
        """Zero lateral (y) fluid & wind velocity/acceleration in strict 3-DOF mode."""
        c = env.current_ned_mps.copy()
        w = env.wave_vel_ned_mps.copy()
        wa = env.wave_accel_ned_mps2.copy()
        wnd = env.wind_ned_mps.copy()
        c[1] = 0.0
        w[1] = 0.0
        wa[1] = 0.0
        wnd[1] = 0.0
        return EnvironmentState(
            water_density_kg_m3=env.water_density_kg_m3,
            current_ned_mps=c,
            wave_elevation_m=env.wave_elevation_m,
            wave_vel_ned_mps=w,
            wave_accel_ned_mps2=wa,
            wind_ned_mps=wnd,
            air_density_kg_m3=env.air_density_kg_m3,
            water_depth_m=env.water_depth_m,
        )

    def evaluate_matrices(
        self,
        state: VehicleState3DOF,
        env_state: EnvironmentState | None = None,
    ) -> Plant3DOFMatrices:
        """Project 6-DOF Fossen matrices onto the exact [0, 2, 4] vertical-plane slice."""
        s6 = state.to_6dof()
        raw_env = (
            env_state
            if env_state is not None
            else self.plant_6dof.environment.sample(s6.pos_ned_m, s6.time_s)
        )
        env = self._project_env_vertical(raw_env)
        m6 = self.plant_6dof.evaluate_matrices(s6, env_state=env, include_roll_torque=False)

        sl = np.ix_(IDX_3DOF, IDX_3DOF)
        return Plant3DOFMatrices(
            M_3=m6.M_total[sl].copy(),
            M_a_3=m6.M_a[sl].copy(),
            C_rb_3=m6.C_rb[sl].copy(),
            C_a_3=m6.C_a[sl].copy(),
            D_3=m6.D[sl].copy(),
            damping_lhs_3=m6.damping_lhs[IDX_3DOF].copy(),
            g_3=m6.g_eta[IDX_3DOF].copy(),
            tau_act_3=m6.tau_act[IDX_3DOF].copy(),
            tau_payload_3=m6.tau_payload[IDX_3DOF].copy(),
            tau_env_extra_3=m6.tau_env_extra[IDX_3DOF].copy(),
            nu_r_3=m6.nu_r[IDX_3DOF].copy(),
            actuator_state=m6.actuator_state,
        )

    def state_derivative(
        self,
        state: VehicleState3DOF,
        env_state: EnvironmentState | None = None,
    ) -> tuple[NDArray[np.float64], Plant3DOFMatrices]:
        """Compute longitudinal derivative [x_dot, z_dot, theta_dot, u_dot, w_dot, q_dot]."""
        s6 = state.to_6dof()
        raw_env = (
            env_state
            if env_state is not None
            else self.plant_6dof.environment.sample(s6.pos_ned_m, s6.time_s)
        )
        env = self._project_env_vertical(raw_env)
        mats3 = self.evaluate_matrices(state, env_state=env)

        ct = math.cos(state.theta_rad)
        st = math.sin(state.theta_rad)
        x_dot = state.u_mps * ct + state.w_mps * st
        z_dot = -state.u_mps * st + state.w_mps * ct
        theta_dot = state.q_rad_s

        # Vertical-plane fluid frame-rate correction (omega x v_fluid_b = [q*w_cb, 0, -q*u_cb])
        v_fluid_n = env.total_fluid_vel_ned_mps
        u_cb = ct * float(v_fluid_n[0]) - st * float(v_fluid_n[2])
        w_cb = st * float(v_fluid_n[0]) + ct * float(v_fluid_n[2])
        nu_c_corr_3 = np.array([state.q_rad_s * w_cb, -state.q_rad_s * u_cb, 0.0], dtype=np.float64)

        nu_3 = np.array([state.u_mps, state.w_mps, state.q_rad_s], dtype=np.float64)
        rhs_3 = (
            mats3.tau_act_3
            + mats3.tau_payload_3
            + mats3.tau_env_extra_3
            - mats3.C_rb_3 @ nu_3
            - mats3.C_a_3 @ mats3.nu_r_3
            - mats3.damping_lhs_3
            - mats3.g_3
            - mats3.M_a_3 @ nu_c_corr_3
        )
        nu_dot_3 = np.linalg.solve(mats3.M_3, rhs_3)
        return (
            np.array(
                [x_dot, z_dot, theta_dot, nu_dot_3[0], nu_dot_3[1], nu_dot_3[2]],
                dtype=np.float64,
            ),
            mats3,
        )

    def step(
        self,
        state: VehicleState3DOF,
        prop_rpm_cmd: float,
        elevator_cmd_rad: float,
        dt_s: float,
        hatch_open_cmd: bool = False,
        rocket_release_cmd: bool = False,
        emergency_cutoff: bool = False,
    ) -> tuple[VehicleState3DOF, ActuatorState, PayloadState, EnvironmentState]:
        """Advance strict 3-DOF longitudinal dynamics by ``dt_s`` via fixed-step RK4."""
        cmd = ActuatorCmd(
            prop_rpm_cmd=prop_rpm_cmd,
            fin_deflections_cmd_rad=symmetric_elevator_fins_rad(
                elevator_cmd_rad, self.vehicle.fins.layout
            ),
            hatch_open_cmd=hatch_open_cmd,
            rocket_release_cmd=rocket_release_cmd,
            emergency_cutoff=emergency_cutoff,
        )
        self.plant_6dof.environment.step(dt_s)
        self.plant_6dof.actuators.step_dynamics(cmd, dt_s)
        env_now = self._project_env_vertical(
            self.plant_6dof.environment.sample(state.to_6dof().pos_ned_m, state.time_s)
        )
        payload_state = self.plant_6dof.payload.step(
            vehicle_state=state.to_6dof(),
            hatch_open_cmd=hatch_open_cmd,
            rocket_release_cmd=rocket_release_cmd,
            dt_s=dt_s,
            surface_elevation_fn=lambda x, y: self.plant_6dof.environment.surface_elevation_ned_m(
                x, y, state.time_s
            ),
            wind_ned_mps=env_now.wind_ned_mps,
        )

        t0 = state.time_s
        y0 = state.to_vector()

        k1, _ = self.state_derivative(state)
        k2, _ = self.state_derivative(
            VehicleState3DOF.from_vector(t0 + 0.5 * dt_s, y0 + 0.5 * dt_s * k1)
        )
        k3, _ = self.state_derivative(
            VehicleState3DOF.from_vector(t0 + 0.5 * dt_s, y0 + 0.5 * dt_s * k2)
        )
        k4, _ = self.state_derivative(VehicleState3DOF.from_vector(t0 + dt_s, y0 + dt_s * k3))

        y_next = y0 + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        next_state = VehicleState3DOF.from_vector(t0 + dt_s, y_next)

        s6_next = next_state.to_6dof()
        env_next = self._project_env_vertical(
            self.plant_6dof.environment.sample(s6_next.pos_ned_m, next_state.time_s)
        )
        mats_next = self.evaluate_matrices(next_state, env_state=env_next)
        return (next_state, mats_next.actuator_state, payload_state, env_next)
