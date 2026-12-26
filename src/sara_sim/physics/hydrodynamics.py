"""Hydrodynamic models: Myring/strip-theory calibrated REMUS-100 baseline and CSV CFD provider."""

from __future__ import annotations

import csv
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import GeometryConfig, VehicleConfig
from sara_sim.core.registry import registry


def myring_radius_m(x_from_nose_m: float, geom: GeometryConfig) -> float:
    """Compute Myring axisymmetric torpedo hull radius R(x) [m] at distance ``x`` from nose."""
    L = geom.length_m
    a = geom.nose_length_m
    c = geom.tail_length_m
    b = L - a - c
    R_max = 0.5 * geom.max_diameter_m

    x = max(0.0, min(x_from_nose_m, L))
    if x <= a:
        xi = (x - a) / a
        val = max(0.0, 1.0 - abs(xi) ** geom.myring_n)
        return R_max * (val ** (1.0 / geom.myring_n))
    if x <= a + b:
        return R_max

    # Myring cubic tail contour
    s = x - (a + b)
    theta_rad = math.radians(geom.myring_theta_tail_deg)
    t_c = math.tan(theta_rad)
    c2 = (3.0 * R_max) / (c * c) - t_c / c
    c3 = (2.0 * R_max) / (c * c * c) - t_c / (c * c)
    r = R_max - c2 * (s * s) + c3 * (s * s * s)
    return max(0.0, r)


def _prolate_spheroid_lamb_factors(fineness_ratio: float) -> tuple[float, float, float]:
    """Compute Lamb's k1 (axial), k2 (lateral), k' (rotational) added-mass factors."""
    lam = max(1.05, fineness_ratio)
    e = math.sqrt(1.0 - 1.0 / (lam * lam))
    ln_term = math.log((1.0 + e) / (1.0 - e))
    alpha0 = (2.0 * (1.0 - e * e) / (e * e * e)) * (0.5 * ln_term - e)
    beta0 = (1.0 / (e * e)) - ((1.0 - e * e) / (2.0 * e * e * e)) * ln_term

    k1 = alpha0 / (2.0 - alpha0)
    k2 = beta0 / (2.0 - beta0)

    e4 = e**4
    denom = (2.0 - e * e) * (2.0 * e * e - (2.0 - e * e) * (beta0 - alpha0))
    k_prime = 0.8 if abs(denom) < 1e-12 else (e4 * (beta0 - alpha0)) / denom
    return (k1, k2, max(0.2, min(1.2, k_prime)))


def ittc_1957_cf(reynolds: float) -> float:
    """ITTC-1957 turbulent flat-plate skin friction line C_f(Re)."""
    re_eff = max(5.0e4, float(reynolds))
    denom = math.log10(re_eff) - 2.0
    return 0.075 / (denom * denom)


def effective_axial_drag_coeff_frontal(
    vehicle: VehicleConfig,
    u_abs_mps: float,
    wetted_area_m2: float | None = None,
) -> float:
    """Return effective frontal axial drag coefficient including ITTC-1957 Re scaling."""
    hydro = vehicle.hydrodynamics
    cd_nom = hydro.axial_drag_coeff_frontal
    if not hydro.enable_ittc_skin_friction:
        return cd_nom

    geom = vehicle.geometry
    a_frontal = 0.25 * math.pi * (geom.max_diameter_m**2)
    if wetted_area_m2 is None:
        # Accurate closed-form Myring wetted surface approximation (~0.78 * pi * D * L)
        s_wet = 0.78 * math.pi * geom.max_diameter_m * geom.length_m
    else:
        s_wet = wetted_area_m2

    dl = geom.max_diameter_m / geom.length_m
    form_factor = 1.0 + 1.5 * (dl**1.5) + 7.0 * (dl**3)
    nu_w = hydro.water_kinematic_viscosity_m2_s

    re_ref = max(5.0e4, (2.0 * geom.length_m) / nu_w)
    re_now = max(5.0e4, (abs(u_abs_mps) * geom.length_m) / nu_w)

    area_ratio = s_wet / max(a_frontal, 1e-9)
    cd_fric_ref = form_factor * ittc_1957_cf(re_ref) * area_ratio
    cd_fric_now = form_factor * ittc_1957_cf(re_now) * area_ratio
    cd_pressure = max(0.02, cd_nom - cd_fric_ref)
    return cd_pressure + cd_fric_now


def total_straight_axial_drag_quad_n_s2_m2(
    vehicle: VehicleConfig,
    u_abs_mps: float,
    rho_kg_m3: float,
    wetted_area_m2: float | None = None,
) -> float:
    """Return total quadratic axial drag coefficient [N*s^2/m^2] (hull ITTC + fins + shroud)."""
    geom = vehicle.geometry
    hydro = vehicle.hydrodynamics
    a_frontal = 0.25 * math.pi * (geom.max_diameter_m**2)
    cd_hull = effective_axial_drag_coeff_frontal(vehicle, u_abs_mps, wetted_area_m2=wetted_area_m2)
    fin_area_cd = 4.0 * vehicle.fins.fin_area_m2 * vehicle.fins.cd0
    shroud_area_cd = 2.0 * hydro.shroud_projected_area_m2 * hydro.shroud_cd0
    return 0.5 * rho_kg_m3 * hydro.drag_scale * (a_frontal * cd_hull + fin_area_cd + shroud_area_cd)


class HydrodynamicProvider(ABC):
    """Pluggable interface for bare-hull (or full-body CFD) hydrodynamic matrices."""

    def __init__(self, vehicle: VehicleConfig) -> None:
        self.vehicle = vehicle

    @abstractmethod
    def added_mass_matrix(self, rho_kg_m3: float) -> NDArray[np.float64]:
        """Return symmetric positive-semidefinite 6x6 added mass matrix M_A."""

    @abstractmethod
    def damping_matrix(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        submergence_fraction: float = 1.0,
    ) -> NDArray[np.float64]:
        """Return 6x6 damping matrix D(nu_r) such that D(nu_r) @ nu_r is the LHS damping wrench."""

    def damping_wrench(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        submergence_fraction: float = 1.0,
    ) -> NDArray[np.float64]:
        """Return 6x1 LHS damping wrench D(nu_r) @ nu_r."""
        return self.damping_matrix(nu_r, rho_kg_m3, submergence_fraction) @ nu_r


class MyringRemusHydrodynamics(HydrodynamicProvider):
    """Semi-empirical Myring/strip-theory hydrodynamics calibrated to scaled REMUS 100.

    - Added mass M_A uses Lamb prolate-spheroid factors plus strip-integrated tail
      added-mass coupling (M_wd = Z_qd < 0, N_vd = Y_rd > 0), strictly symmetric
      and positive definite.
    - Damping D(nu_r) uses axial frontal drag + linear viscous damping + strip-integrated
      cross-flow quadratic drag, guaranteeing nu_r^T D(nu_r) nu_r >= 0 everywhere and
      exact vertical-plane decoupling (zero sway/roll/yaw terms when v = p = r = 0).
    """

    def __init__(self, vehicle: VehicleConfig, n_strips: int = 40) -> None:
        super().__init__(vehicle)
        geom = vehicle.geometry
        self._n_strips = n_strips

        # Precompute strip midpoints in body x_b (+x_b forward from C_G) and hull diameters
        dx = geom.length_m / n_strips
        x_nose_centers = (np.arange(n_strips, dtype=np.float64) + 0.5) * dx
        self._strip_dx = dx
        self._strip_x_b = geom.cg_from_nose_m - x_nose_centers
        self._strip_r = np.array(
            [myring_radius_m(float(xn), geom) for xn in x_nose_centers], dtype=np.float64
        )
        self._strip_d = 2.0 * self._strip_r

        # Precompute geometry-only added-mass factors (scaled by rho at runtime)
        fineness = geom.length_m / geom.max_diameter_m
        k1, k2, k_prime = _prolate_spheroid_lamb_factors(fineness)
        vol = geom.displaced_volume_m3
        a_semi = 0.5 * geom.length_m
        b_semi = 0.5 * geom.max_diameter_m

        # Hull added mass per unit water density [m^3 or m^5]
        self._m_ax_per_rho = k1 * vol
        # Strip-integrated lateral added mass + fin contribution calibrated to REMUS 100
        hull_lat_per_rho = k2 * vol
        fin_span = max(0.02, 2.0 * (geom.enclosing_diameter_m * 0.5 - geom.max_diameter_m * 0.25))
        fin_chord = vehicle.fins.fin_area_m2 / fin_span
        # Two fins oppose sway (or 4*sin^2(45) = 2 in X layout -> layout-invariant!)
        fin_lat_per_rho = 2.0 * (math.pi * 0.25 * fin_chord * fin_chord * fin_span)

        self._m_ay_per_rho = hull_lat_per_rho + fin_lat_per_rho
        self._m_az_per_rho = hull_lat_per_rho + fin_lat_per_rho

        # Rotational added inertia per unit density [m^5]
        i_spheroid_per_rho = 0.2 * vol * (a_semi * a_semi + b_semi * b_semi)
        x_f = vehicle.fins.fin_x_b_m
        r_f = vehicle.fins.fin_radial_center_m
        self._i_aq_per_rho = k_prime * i_spheroid_per_rho + fin_lat_per_rho * (x_f * x_f)
        self._i_ar_per_rho = self._i_aq_per_rho
        # Roll added inertia primarily from the 4 tail fins
        self._i_ap_per_rho = 4.0 * (math.pi * 0.25 * fin_chord * fin_chord * fin_span) * (r_f * r_f)

        # Symmetric off-diagonal added-mass coupling from asymmetric hull + tail fins.
        # In NED body frame, M_A = -d(Force)/d(accel):
        #   Z_qdot = M_wdot < 0  =>  M_A[2, 4] = M_A[4, 2] = -Z_qdot > 0
        #   Y_rdot = N_vdot > 0  =>  M_A[1, 5] = M_A[5, 1] = -Y_rdot < 0
        hull_moment_1st = float(
            np.sum(math.pi * (self._strip_r**2) * self._strip_x_b) * self._strip_dx
        )
        # Note x_f < 0: fin_lat * (-x_f) > 0 => Z_qdot < 0 => M_A[2,4] = -Z_qdot > 0
        raw_coupling = abs(fin_lat_per_rho * (-x_f) - 0.35 * hull_moment_1st)
        # Guarantee strict SPD via Cauchy-Schwarz margin (<= 0.6 * sqrt(m_a * i_a))
        max_safe = 0.60 * math.sqrt(self._m_az_per_rho * self._i_aq_per_rho)
        self._ma_zw_q_per_rho = min(raw_coupling, max_safe)

        self._frontal_area_m2 = 0.25 * math.pi * (geom.max_diameter_m**2)
        # Exact wetted surface area integrated across Myring hull frusta
        dr = np.gradient(self._strip_r)
        slant = np.sqrt(self._strip_dx * self._strip_dx + dr * dr)
        self._wetted_area_m2 = float(np.sum(2.0 * math.pi * self._strip_r * slant))
        self._body_lift_x_b_m = -0.20 * geom.length_m

    def added_mass_matrix(self, rho_kg_m3: float) -> NDArray[np.float64]:
        scale = rho_kg_m3 * self.vehicle.hydrodynamics.added_mass_scale
        ma = np.zeros((6, 6), dtype=np.float64)
        ma[0, 0] = scale * self._m_ax_per_rho
        ma[1, 1] = scale * self._m_ay_per_rho
        ma[2, 2] = scale * self._m_az_per_rho
        ma[3, 3] = scale * self._i_ap_per_rho
        ma[4, 4] = scale * self._i_aq_per_rho
        ma[5, 5] = scale * self._i_ar_per_rho

        # M_A[2, 4] = M_A[4, 2] = -Z_qdot > 0; M_A[1, 5] = M_A[5, 1] = -Y_rdot < 0
        c = scale * self._ma_zw_q_per_rho
        ma[2, 4] = c
        ma[4, 2] = c
        ma[1, 5] = -c
        ma[5, 1] = -c
        return ma

    def damping_matrix(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        submergence_fraction: float = 1.0,
    ) -> NDArray[np.float64]:
        hydro = self.vehicle.hydrodynamics
        sub = float(np.clip(submergence_fraction, 0.0, 1.0))
        d_scale = hydro.drag_scale * sub

        u, v, w, p, q, r = (
            float(nu_r[0]),
            float(nu_r[1]),
            float(nu_r[2]),
            float(nu_r[3]),
            float(nu_r[4]),
            float(nu_r[5]),
        )

        D = np.zeros((6, 6), dtype=np.float64)

        # Linear viscous damping (positive diagonal)
        D[0, 0] = d_scale * hydro.linear_surge_damping_n_s_m
        D[1, 1] = d_scale * hydro.linear_sway_damping_n_s_m
        D[2, 2] = d_scale * hydro.linear_heave_damping_n_s_m
        D[3, 3] = d_scale * hydro.linear_roll_damping_nm_s_rad
        D[4, 4] = d_scale * hydro.linear_pitch_damping_nm_s_rad
        D[5, 5] = d_scale * hydro.linear_yaw_damping_nm_s_rad

        # Axial quadratic drag: ITTC-1957 Re-dependent skin friction + Hoerner form + shroud drag
        cd_hull_eff = effective_axial_drag_coeff_frontal(
            self.vehicle, abs(u), wetted_area_m2=self._wetted_area_m2
        )
        shroud_axial = 2.0 * hydro.shroud_projected_area_m2 * hydro.shroud_cd0
        D[0, 0] += (
            d_scale
            * 0.5
            * rho_kg_m3
            * (self._frontal_area_m2 * cd_hull_eff + shroud_axial)
            * abs(u)
        )

        # Viscous slender-body cross-flow lift & aft separation damping (symmetric PSD)
        if hydro.body_viscous_lift_coeff > 0.0 and abs(u) > 1e-6:
            xb_l = self._body_lift_x_b_m
            k_bl = (
                d_scale
                * 0.5
                * rho_kg_m3
                * self._frontal_area_m2
                * hydro.body_viscous_lift_coeff
                * abs(u)
            )
            D[1, 1] += k_bl
            D[1, 5] += k_bl * xb_l
            D[5, 1] += k_bl * xb_l
            D[5, 5] += k_bl * xb_l * xb_l

            D[2, 2] += k_bl
            D[2, 4] -= k_bl * xb_l
            D[4, 2] -= k_bl * xb_l
            D[4, 4] += k_bl * xb_l * xb_l

        # Quadratic roll damping
        D[3, 3] += d_scale * hydro.quadratic_roll_damping_nm_s2_rad2 * abs(p)

        # Strip-theory cross-flow quadratic damping (symmetric PSD in (v, r) and (w, q))
        strip_coeff = (
            d_scale * 0.5 * rho_kg_m3 * hydro.crossflow_drag_coeff * self._strip_d * self._strip_dx
        )

        # Horizontal plane: v_k = v + x_k * r
        v_local = v + self._strip_x_b * r
        w_hor = strip_coeff * np.abs(v_local)
        d_vv = float(np.sum(w_hor))
        d_vr = float(np.sum(w_hor * self._strip_x_b))
        d_rr = float(np.sum(w_hor * self._strip_x_b * self._strip_x_b))
        D[1, 1] += d_vv
        D[1, 5] += d_vr
        D[5, 1] += d_vr
        D[5, 5] += d_rr

        # Vertical plane: w_k = w - x_k * q
        w_local = w - self._strip_x_b * q
        w_ver = strip_coeff * np.abs(w_local)
        d_ww = float(np.sum(w_ver))
        d_wq = float(-np.sum(w_ver * self._strip_x_b))
        d_qq = float(np.sum(w_ver * self._strip_x_b * self._strip_x_b))
        D[2, 2] += d_ww
        D[2, 4] += d_wq
        D[4, 2] += d_wq
        D[4, 4] += d_qq

        # Tail propeller shroud/duct ring lift (Rule 3.4.22): symmetric PSD stabilizing block
        if hydro.shroud_projected_area_m2 > 0.0 and abs(u) > 1e-6:
            xs = hydro.shroud_x_b_m
            k_shroud_base = (
                d_scale
                * 0.5
                * rho_kg_m3
                * hydro.shroud_projected_area_m2
                * hydro.shroud_cl_alpha_per_rad
            )
            v_s = v + xs * r
            w_s = w - xs * q
            k_shroud_h = k_shroud_base * (u * u) / math.hypot(u, v_s)
            k_shroud_v = k_shroud_base * (u * u) / math.hypot(u, w_s)

            D[1, 1] += k_shroud_h
            D[1, 5] += k_shroud_h * xs
            D[5, 1] += k_shroud_h * xs
            D[5, 5] += k_shroud_h * xs * xs

            D[2, 2] += k_shroud_v
            D[2, 4] -= k_shroud_v * xs
            D[4, 2] -= k_shroud_v * xs
            D[4, 4] += k_shroud_v * xs * xs

        return D


class CsvCfdHydrodynamics(MyringRemusHydrodynamics):
    """1D (alpha) or 2D (alpha, beta) 6-DOF CFD polar table provider (ANSYS / OpenFOAM).

    Supported CSV schemas (referenced to frontal area A_f and total length L):
    - 1D longitudinal: ``alpha_deg, C_D, C_L, C_M``
    - 2D full 6-DOF:   ``alpha_deg, beta_deg, C_D, C_L, C_M`` + optional ``C_Y, C_K, C_N``
    Inherits added mass & rotational damping while replacing static hydrodynamic forces
    and moments with interpolated CFD coefficients. Preserves exact 3-DOF symmetry at beta=0.
    """

    def __init__(self, vehicle: VehicleConfig) -> None:
        super().__init__(vehicle)
        csv_path = vehicle.hydrodynamics.csv_cfd_table_path
        if not csv_path:
            raise ValueError(
                "CsvCfdHydrodynamics requires hydrodynamics.csv_cfd_table_path to be set."
            )
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CFD lookup CSV not found: {path}")

        rows: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            for row in reader:
                if not row or not row.get("alpha_deg"):
                    continue
                rows.append(row)

        if len(rows) < 2:
            raise ValueError(f"CFD lookup table must contain at least 2 rows: {path}")

        self._is_2d = "beta_deg" in fieldnames
        if not self._is_2d:
            alphas = np.array([float(r["alpha_deg"]) for r in rows], dtype=np.float64)
            order = np.argsort(alphas)
            self._alpha_deg = alphas[order]
            self._cd = np.array([float(r["C_D"]) for r in rows], dtype=np.float64)[order]
            self._cl = np.array([float(r["C_L"]) for r in rows], dtype=np.float64)[order]
            self._cm = np.array([float(r["C_M"]) for r in rows], dtype=np.float64)[order]
            self._interp_2d: dict[str, Any] = {}
        else:
            from scipy.interpolate import RegularGridInterpolator

            a_vals = sorted({float(r["alpha_deg"]) for r in rows})
            b_vals = sorted({float(r["beta_deg"]) for r in rows})
            if len(a_vals) < 2 or len(b_vals) < 2:
                raise ValueError("2D CFD CSV must have >= 2 unique alpha_deg and beta_deg values.")
            a_idx = {v: i for i, v in enumerate(a_vals)}
            b_idx = {v: i for i, v in enumerate(b_vals)}
            shape = (len(a_vals), len(b_vals))

            grids: dict[str, NDArray[np.float64]] = {
                k: np.zeros(shape, dtype=np.float64)
                for k in ("C_D", "C_Y", "C_L", "C_K", "C_M", "C_N")
            }
            for r in rows:
                ia = a_idx[float(r["alpha_deg"])]
                ib = b_idx[float(r["beta_deg"])]
                grids["C_D"][ia, ib] = float(r["C_D"])
                grids["C_L"][ia, ib] = float(r["C_L"])
                grids["C_M"][ia, ib] = float(r["C_M"])
                grids["C_Y"][ia, ib] = float(r["C_Y"]) if r.get("C_Y") else 0.0
                grids["C_K"][ia, ib] = float(r["C_K"]) if r.get("C_K") else 0.0
                grids["C_N"][ia, ib] = float(r["C_N"]) if r.get("C_N") else 0.0

            self._alpha_bounds = (a_vals[0], a_vals[-1])
            self._beta_bounds = (b_vals[0], b_vals[-1])
            self._interp_2d = {
                k: RegularGridInterpolator(
                    (np.asarray(a_vals, dtype=np.float64), np.asarray(b_vals, dtype=np.float64)),
                    grid,
                    bounds_error=False,
                    fill_value=None,
                )
                for k, grid in grids.items()
            }

    def damping_wrench(
        self,
        nu_r: NDArray[np.float64],
        rho_kg_m3: float,
        submergence_fraction: float = 1.0,
    ) -> NDArray[np.float64]:
        base = super().damping_wrench(nu_r, rho_kg_m3, submergence_fraction)
        sub = float(np.clip(submergence_fraction, 0.0, 1.0))
        d_scale = self.vehicle.hydrodynamics.drag_scale * sub

        u, v, w = float(nu_r[0]), float(nu_r[1]), float(nu_r[2])
        speed = math.sqrt(u * u + v * v + w * w)
        if speed < 1e-6:
            return base

        alpha_rad = math.atan2(w, abs(u) + 1e-9)
        alpha_deg = math.degrees(alpha_rad)
        ca = math.cos(alpha_rad)
        sa = math.sin(alpha_rad)
        sign_u = 1.0 if u >= 0.0 else -1.0

        if not self._is_2d:
            speed_xz = math.hypot(u, w)
            if speed_xz < 1e-6:
                return base
            cd = float(np.interp(abs(alpha_deg), np.abs(self._alpha_deg), self._cd))
            cl = float(np.interp(alpha_deg, self._alpha_deg, self._cl))
            cm = float(np.interp(alpha_deg, self._alpha_deg, self._cm))

            q_dyn = 0.5 * rho_kg_m3 * speed_xz * speed_xz * self._frontal_area_m2 * d_scale
            f_drag_x_lhs = q_dyn * (cd * ca - cl * sa) * sign_u
            f_lift_z_lhs = q_dyn * (cd * sa + cl * ca)
            m_pitch_lhs = -q_dyn * self.vehicle.geometry.length_m * cm

            wrench = base.copy()
            wrench[0] = (
                f_drag_x_lhs + d_scale * self.vehicle.hydrodynamics.linear_surge_damping_n_s_m * u
            )
            wrench[2] = (
                f_lift_z_lhs + d_scale * self.vehicle.hydrodynamics.linear_heave_damping_n_s_m * w
            )
            wrench[4] += m_pitch_lhs
            return wrench

        # 2D (alpha, beta) full 6-DOF CFD polar lookup
        beta_rad = math.atan2(v, math.hypot(u, w) + 1e-9)
        beta_deg = math.degrees(beta_rad)
        a_q = float(np.clip(alpha_deg, self._alpha_bounds[0], self._alpha_bounds[1]))
        b_q = float(np.clip(beta_deg, self._beta_bounds[0], self._beta_bounds[1]))
        pt = np.array([[a_q, b_q]], dtype=np.float64)

        cd = float(self._interp_2d["C_D"](pt)[0])
        cy = float(self._interp_2d["C_Y"](pt)[0])
        cl = float(self._interp_2d["C_L"](pt)[0])
        ck = float(self._interp_2d["C_K"](pt)[0])
        cm = float(self._interp_2d["C_M"](pt)[0])
        cn = float(self._interp_2d["C_N"](pt)[0])

        q_dyn = 0.5 * rho_kg_m3 * speed * speed * self._frontal_area_m2 * d_scale
        length = self.vehicle.geometry.length_m

        f_drag_x_lhs = q_dyn * (cd * ca - cl * sa) * sign_u
        f_lift_z_lhs = q_dyn * (cd * sa + cl * ca)
        f_side_y_lhs = -q_dyn * cy

        wrench = base.copy()
        wrench[0] = (
            f_drag_x_lhs + d_scale * self.vehicle.hydrodynamics.linear_surge_damping_n_s_m * u
        )
        if abs(beta_deg) > 1e-9 or abs(cy) > 1e-12:
            wrench[1] = (
                f_side_y_lhs + d_scale * self.vehicle.hydrodynamics.linear_sway_damping_n_s_m * v
            )
        wrench[2] = (
            f_lift_z_lhs + d_scale * self.vehicle.hydrodynamics.linear_heave_damping_n_s_m * w
        )
        wrench[3] += -q_dyn * length * ck
        wrench[4] += -q_dyn * length * cm
        wrench[5] += -q_dyn * length * cn
        return wrench


def build_hydrodynamic_provider(vehicle: VehicleConfig) -> HydrodynamicProvider:
    """Instantiate configured hydrodynamic provider from registry or dynamic module path."""
    cls = registry.resolve("hydrodynamics", vehicle.hydrodynamics.provider)
    return cls(vehicle)


registry.register("hydrodynamics", "myring_remus_baseline", MyringRemusHydrodynamics)
registry.register("hydrodynamics", "csv_cfd_table", CsvCfdHydrodynamics)
