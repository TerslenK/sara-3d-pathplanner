"""Pydantic v2 schemas for SARA vehicles, competition rules, environment, sensors, and missions."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Vehicle Configuration Schema
# ---------------------------------------------------------------------------


class GeometryConfig(BaseModel):
    length_m: float = Field(gt=0.0, description="Total vehicle length [m].")
    max_diameter_m: float = Field(gt=0.0, description="Maximum hull body diameter [m].")
    enclosing_diameter_m: float = Field(
        gt=0.0, description="Enclosing circular cross-section diameter including fins/shroud [m]."
    )
    nose_length_m: float = Field(gt=0.0, description="Myring nose section length [m].")
    tail_length_m: float = Field(gt=0.0, description="Myring tail section length [m].")
    myring_n: float = Field(default=2.0, gt=0.0, description="Myring nose power parameter n.")
    myring_theta_tail_deg: float = Field(
        default=22.0, gt=0.0, lt=85.0, description="Myring tail half-angle [deg]."
    )
    cg_from_nose_m: float = Field(
        gt=0.0, description="Longitudinal C_G distance aft of nose tip [m] (Spec Rule 3.4.10)."
    )
    displaced_volume_m3: float = Field(
        gt=0.0, description="Fully submerged displaced volume [m^3]."
    )
    surface_station_count: int = Field(
        default=15,
        ge=5,
        le=101,
        description="Number of longitudinal strips for free-surface model.",
    )
    custom_station_x_b_m: list[float] | None = Field(
        default=None,
        description="Optional CAD-sliced longitudinal station x_b coordinates [m].",
    )
    custom_station_r_m: list[float] | None = Field(
        default=None,
        description="Optional CAD-sliced cross-section equivalent radii r(x_b) [m].",
    )
    mesh_stl_path: str | None = Field(
        default=None,
        description="Optional path to external CAD .STL mesh for 3D visualization.",
    )

    @model_validator(mode="after")
    def _validate_hull_sections(self) -> GeometryConfig:
        if self.nose_length_m + self.tail_length_m >= self.length_m:
            raise ValueError("nose_length_m + tail_length_m must be strictly less than length_m.")
        if self.max_diameter_m > self.enclosing_diameter_m:
            raise ValueError("max_diameter_m cannot exceed enclosing_diameter_m.")
        if self.cg_from_nose_m >= self.length_m:
            raise ValueError("cg_from_nose_m must lie inside hull length_m.")
        return self


class MassPropertiesConfig(BaseModel):
    dry_mass_kg: float = Field(gt=0.0, description="Full-mission dry mass in air [kg].")
    trim_mass_offset_kg: float = Field(
        default=0.0,
        description="Optional trim ballast [kg] for freshwater/seawater tuning (Rule 3.4.1).",
    )
    r_cg_b_m: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0),
        description="Initial C_G vector in body frame relative to origin O_b [m].",
    )
    r_cb_b_m: tuple[float, float, float] = Field(
        default=(0.0, 0.0, -0.015),
        description="Center of buoyancy vector in body frame relative to O_b [m] (-z_b is up).",
    )
    inertia_tensor_kg_m2: list[list[float]] = Field(
        description="Full 3x3 symmetric positive-definite inertia tensor about O_b [kg*m^2]."
    )

    @field_validator("inertia_tensor_kg_m2")
    @classmethod
    def _validate_inertia(cls, value: list[list[float]]) -> list[list[float]]:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (3, 3):
            raise ValueError("inertia_tensor_kg_m2 must have shape (3, 3).")
        if not np.allclose(arr, arr.T, atol=1e-9):
            raise ValueError("inertia_tensor_kg_m2 must be symmetric.")
        eigvals = np.linalg.eigvalsh(arr)
        if float(np.min(eigvals)) <= 0.0:
            raise ValueError("inertia_tensor_kg_m2 must be strictly positive definite.")
        return value

    @property
    def total_mass_kg(self) -> float:
        return self.dry_mass_kg + self.trim_mass_offset_kg


class HydrodynamicsConfig(BaseModel):
    provider: str = Field(
        default="myring_remus_baseline",
        description="Registered hydrodynamic provider name or 'module.path:ClassName' plugin.",
    )
    includes_neutral_fins: bool = Field(
        default=False,
        description="True if external CFD table already includes bare-hull + neutral tail fins.",
    )
    axial_drag_coeff_frontal: float = Field(gt=0.0, default=0.22)
    crossflow_drag_coeff: float = Field(gt=0.0, default=1.10)
    linear_surge_damping_n_s_m: float = Field(ge=0.0, default=0.40)
    linear_sway_damping_n_s_m: float = Field(ge=0.0, default=4.50)
    linear_heave_damping_n_s_m: float = Field(ge=0.0, default=4.50)
    linear_roll_damping_nm_s_rad: float = Field(ge=0.0, default=0.18)
    linear_pitch_damping_nm_s_rad: float = Field(ge=0.0, default=1.20)
    linear_yaw_damping_nm_s_rad: float = Field(ge=0.0, default=1.20)
    quadratic_roll_damping_nm_s2_rad2: float = Field(ge=0.0, default=0.12)
    shroud_projected_area_m2: float = Field(
        ge=0.0,
        default=0.0095,
        description="Projected area of tail propeller shroud/guard [m^2] (Spec Rule 3.4.22).",
    )
    shroud_cl_alpha_per_rad: float = Field(ge=0.0, default=3.5)
    shroud_cd0: float = Field(
        ge=0.0,
        default=0.035,
        description="Parasitic axial drag coefficient of tail propeller shroud.",
    )
    shroud_x_b_m: float = Field(lt=0.0, default=-0.57)
    enable_ittc_skin_friction: bool = Field(
        default=True,
        description="Scale axial hull drag with Re via ITTC-1957 + Hoerner form factor.",
    )
    water_kinematic_viscosity_m2_s: float = Field(
        gt=0.0,
        default=1.19e-6,
        description="Kinematic viscosity of seawater (~15 degC) [m^2/s] for Reynolds number.",
    )
    body_viscous_lift_coeff: float = Field(
        ge=0.0,
        default=0.32,
        description="Hoerner/Jorgensen viscous slender-body cross-flow lift coefficient.",
    )
    enable_wave_making_drag: bool = Field(
        default=True,
        description="Include Alvarez/Hoerner shallow-submergence Kelvin wave-making drag.",
    )
    enable_surface_suction_and_slamming: bool = Field(
        default=True,
        description="Include near-surface Bernoulli suction & free-surface water-entry slamming.",
    )
    enable_seabed_contact: bool = Field(
        default=True,
        description="Enforce solid seabed contact normal force and bottom sliding friction.",
    )
    enable_seabed_ground_effect: bool = Field(
        default=True,
        description="Include near-bottom vertical added-mass amplification and squat suction.",
    )
    added_mass_scale: float = Field(gt=0.0, default=1.0)
    drag_scale: float = Field(gt=0.0, default=1.0)
    csv_cfd_table_path: str | None = Field(
        default=None, description="Optional path to CFD polar CSV lookup table."
    )


class PropulsionConfig(BaseModel):
    propeller_x_b_m: float = Field(lt=0.0, description="Propeller disk x_b coordinate [m].")
    propeller_diameter_m: float = Field(gt=0.0, description="Propeller diameter D_p [m].")
    wake_fraction: float = Field(ge=0.0, lt=0.6, default=0.15)
    thrust_deduction: float = Field(ge=0.0, lt=0.6, default=0.10)
    kt_coeffs: tuple[float, float, float] = Field(
        default=(0.42, -0.28, 0.0), description="K_T(J) = c0 + c1*J + c2*J^2."
    )
    kq_coeffs: tuple[float, float, float] = Field(
        default=(0.055, -0.032, 0.0), description="K_Q(J) = c0 + c1*J + c2*J^2."
    )
    handedness: Literal[1, -1] = Field(
        default=1, description="+1 right-hand propeller, -1 left-hand propeller."
    )
    max_rpm: float = Field(gt=0.0, default=2700.0)
    min_rpm: float = Field(le=0.0, default=-1800.0)
    motor_time_constant_s: float = Field(gt=0.0, default=0.12)
    enable_roll_reaction_torque: bool = Field(default=True)
    enable_surface_ventilation: bool = Field(
        default=True,
        description="Model Smogeli free-surface propeller air-drawing thrust/torque loss.",
    )
    fin_suction_inflow_factor: float = Field(
        ge=0.0,
        le=0.5,
        default=0.22,
        description="Fraction of propeller axial induced inflow seen by upstream tail fins.",
    )
    max_shaft_power_w: float = Field(
        gt=0.0,
        default=260.0,
        description="ESC/motor peak mechanical shaft power ceiling [W] preventing bollard spikes.",
    )
    esc_deadband_rpm: float = Field(
        ge=0.0,
        default=0.0,
        description="ESC zero/startup deadband below which commanded RPM outputs 0 [RPM].",
    )
    nominal_bus_voltage_v: float = Field(
        gt=0.0,
        default=16.4,
        description="Nominal 4S LiPo bus voltage for BLDC RPM and ESC power scaling [V].",
    )
    enable_voltage_coupling: bool = Field(
        default=True,
        description="Scale ceiling RPM & ESC shaft power with live battery bus voltage sag.",
    )
    swirl_inflow_factor: float = Field(
        ge=0.0,
        le=0.5,
        default=0.0,
        description="Tangential propeller slipstream swirl coupling onto tail fins.",
    )


class FinConfig(BaseModel):
    layout: Literal["X", "+"] = Field(
        default="X", description="Tail fin layout: 'X' or '+' (Spec Rule 3.3.12)."
    )
    fin_x_b_m: float = Field(lt=0.0, description="Fin aerodynamic center x_b coordinate [m].")
    fin_radial_center_m: float = Field(
        gt=0.0, description="Radial distance of fin center of pressure from centerline [m]."
    )
    fin_area_m2: float = Field(gt=0.0, description="Planform area of each individual fin [m^2].")
    fin_aspect_ratio: float = Field(gt=0.2, default=2.2)
    cl_alpha_per_rad: float = Field(gt=0.0, default=3.1)
    cd0: float = Field(ge=0.0, default=0.02)
    oswald_efficiency: float = Field(gt=0.1, le=1.0, default=0.80)
    stall_angle_deg: float = Field(gt=5.0, lt=45.0, default=18.0)
    max_deflection_deg: float = Field(gt=1.0, lt=60.0, default=25.0)
    slew_rate_deg_s: float = Field(gt=10.0, default=250.0)
    servo_time_constant_s: float = Field(ge=0.0, default=0.05)
    servo_delay_s: float = Field(ge=0.0, default=0.02)
    effectiveness_scale: float = Field(gt=0.0, default=1.0)
    body_interference_factor: float = Field(
        ge=0.5,
        le=2.0,
        default=1.0,
        description="Slender-body fin upwash interference factor K_W(B) (>1 amplifies crossflow).",
    )
    fin_hinge_offset_chord_frac: float = Field(
        ge=0.0,
        le=0.5,
        default=0.12,
        description="Aerodynamic center offset aft of fin hinge shaft as fraction of mean chord.",
    )
    servo_max_torque_nm: float = Field(
        ge=0.0,
        default=0.0,
        description="Servo stall torque at nominal voltage [N*m] (0 = unlimited ideal servo).",
    )
    servo_backlash_deg: float = Field(
        ge=0.0,
        le=5.0,
        default=0.0,
        description="Mechanical gear backlash deadband width [deg] (peak-to-peak).",
    )
    fin_trim_bias_deg: tuple[float, float, float, float] = Field(
        default=(0.0, 0.0, 0.0, 0.0),
        description="Fixed mechanical mounting misalignment bias per fin [deg].",
    )


class PayloadConfig(BaseModel):
    hatch_open_duration_s: float = Field(gt=0.0, default=0.40)
    hatch_drag_increment_n_s2_m2: float = Field(ge=0.0, default=1.80)
    hatch_pitch_moment_coeff_nm_s2_m2: float = Field(default=0.18)
    rocket_length_m: float = Field(gt=0.0, default=0.300)
    rocket_diameter_m: float = Field(gt=0.0, default=0.060)
    rocket_mass_kg: float = Field(gt=0.0, default=0.45)
    rocket_cg_b_m: tuple[float, float, float] = Field(default=(0.32, 0.0, 0.0))
    rocket_exit_nose_b_m: tuple[float, float, float] = Field(default=(0.59, 0.0, 0.0))
    rocket_exit_speed_mps: float = Field(gt=0.0, default=13.0)
    rocket_launch_stroke_s: float = Field(gt=0.0, default=0.08)
    rocket_air_drag_coeff: float = Field(ge=0.0, default=0.45)
    rocket_air_density_kg_m3: float = Field(gt=0.0, default=1.225)
    rocket_tube_friction_n: float = Field(
        ge=0.0,
        default=1.5,
        description="Launch tube guide-rail sliding friction force [N].",
    )
    rocket_tipoff_rate_scale: float = Field(
        ge=0.0,
        le=3.0,
        default=1.0,
        description="Coupling scale of SARA angular rates onto rocket tip-off at rail exit.",
    )
    rocket_cl_alpha_per_rad: float = Field(
        ge=0.0,
        default=1.6,
        description="Fin-stabilized model rocket normal-force slope C_N_alpha [1/rad].",
    )
    rocket_cm_alpha_per_rad: float = Field(
        ge=0.0,
        default=0.55,
        description="Static weathercocking stability derivative C_m_alpha [1/rad] (>0 stable).",
    )
    rocket_cm_q_per_rad: float = Field(
        ge=0.0,
        default=12.0,
        description="Aerodynamic pitch/yaw rate damping coefficient C_mq [1/rad].",
    )
    rocket_inertia_transverse_kg_m2: float = Field(
        gt=0.0,
        default=0.0035,
        description="Rocket transverse pitch/yaw moment of inertia I_yy = I_zz [kg*m^2].",
    )
    rocket_inertia_axial_kg_m2: float = Field(
        gt=0.0,
        default=0.00022,
        description="Rocket axial roll moment of inertia I_xx [kg*m^2].",
    )
    tube_flood_water_mass_kg: float = Field(
        ge=0.0,
        default=0.0,
        description="Max entrained water mass flooding open nose launch tube when submerged [kg].",
    )
    tube_flood_time_constant_s: float = Field(
        gt=0.0,
        default=0.60,
        description="First-order flooding/draining time constant of nose launch tube [s].",
    )
    tube_flood_cg_b_m: tuple[float, float, float] = Field(
        default=(0.36, 0.0, 0.0),
        description="Centroid of entrained water in nose launch tube in body frame [m].",
    )


class VehicleLimitsConfig(BaseModel):
    u_min_mps: float = Field(gt=0.0, default=0.5)
    u_cruise_mps: float = Field(gt=0.0, default=1.5)
    u_max_mps: float = Field(gt=0.0, default=3.0)
    min_turning_radius_m: float = Field(gt=0.0, default=2.5)
    max_cruise_pitch_deg: float = Field(gt=0.0, lt=80.0, default=25.0)
    launch_pitch_deg: float = Field(gt=0.0, lt=85.0, default=30.0)
    min_depth_m: float = Field(ge=0.0, default=0.0)
    max_depth_m: float = Field(gt=0.0, default=6.0)

    @model_validator(mode="after")
    def _validate_speed_order(self) -> VehicleLimitsConfig:
        if not (self.u_min_mps <= self.u_cruise_mps <= self.u_max_mps):
            raise ValueError("Require u_min_mps <= u_cruise_mps <= u_max_mps.")
        if self.min_depth_m >= self.max_depth_m:
            raise ValueError("min_depth_m must be less than max_depth_m.")
        return self


class VehicleConfig(BaseModel):
    schema_version: str = Field(default="1.0.0")
    vehicle_id: str
    name: str
    description: str = ""
    enforce_teknofest_envelope: bool = Field(
        default=True,
        description="Enforce TEKNOFEST 2027 geometric, mass, and model rocket limits.",
    )
    geometry: GeometryConfig
    mass_properties: MassPropertiesConfig
    hydrodynamics: HydrodynamicsConfig = Field(default_factory=HydrodynamicsConfig)
    propulsion: PropulsionConfig
    fins: FinConfig = Field(default_factory=FinConfig)
    payload: PayloadConfig = Field(default_factory=PayloadConfig)
    limits: VehicleLimitsConfig = Field(default_factory=VehicleLimitsConfig)

    @model_validator(mode="after")
    def _validate_teknofest_limits(self) -> VehicleConfig:
        if not self.enforce_teknofest_envelope:
            return self
        if self.geometry.length_m > 1.20:
            raise ValueError("TEKNOFEST Rule 3.3.1: length_m must be <= 1.20 m.")
        if self.geometry.enclosing_diameter_m > 0.20:
            raise ValueError("TEKNOFEST Rule 3.3.1: enclosing_diameter_m must be <= 0.20 m.")
        if self.mass_properties.total_mass_kg > 25.0:
            raise ValueError("TEKNOFEST Rule 3.3.23: total mass must be <= 25.0 kg.")
        if not (0.290 <= self.payload.rocket_length_m <= 0.310):
            raise ValueError("TEKNOFEST Rule 3.7.4: rocket_length_m must be 300 +/- 10 mm.")
        if not (0.055 <= self.payload.rocket_diameter_m <= 0.065):
            raise ValueError("TEKNOFEST Rule 3.7.4: rocket_diameter_m must be 60 +/- 5 mm.")
        return self


# ---------------------------------------------------------------------------
# Competition Rules Configuration Schema (TEKNOFEST 2027)
# ---------------------------------------------------------------------------


class ScoringBand(BaseModel):
    ranges: list[tuple[float, float]]
    points: int = Field(ge=0)


class TimeBand(BaseModel):
    max_time_s: float = Field(gt=0.0)
    points: int = Field(ge=0)


class ArenaBoundsConfig(BaseModel):
    x_min_m: float = 0.0
    x_max_m: float = Field(gt=0.0)
    y_min_m: float
    y_max_m: float
    centerline_y_m: float = 0.0
    seabed_depth_m: float = Field(gt=0.0)
    structural_design_depth_m: float = Field(default=10.0, gt=0.0)
    water_density_kg_m3: float = Field(default=1025.0, gt=900.0, lt=1100.0)
    rocket_safety_radius_m: float = Field(default=25.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ArenaBoundsConfig:
        if self.x_min_m >= self.x_max_m:
            raise ValueError("x_min_m must be < x_max_m.")
        if self.y_min_m >= self.y_max_m:
            raise ValueError("y_min_m must be < y_max_m.")
        return self


class CommonStartRulesConfig(BaseModel):
    corridor_length_m: float = 10.0
    target_depth_m: float = 2.0
    exclude_first_10m_from_timer: bool = True
    exclude_first_10m_from_cruise_depth: bool = True
    full_depth_range_m: tuple[float, float] = (1.5, 2.5)
    full_heading_dev_max_deg: float = 10.0
    full_single_criterion_pts: int = 10
    full_both_criteria_pts: int = 30
    partial_depth_range_literal_m: tuple[float, float] = (2.5, 3.0)
    partial_depth_range_shallow_m: tuple[float, float] = (1.0, 1.5)
    partial_heading_dev_range_deg: tuple[float, float] = (10.0, 20.0)
    partial_single_criterion_pts: int = 5
    partial_both_criteria_pts: int = 15


class T1ReturnHeadingBands(BaseModel):
    full_range_continuous_deg: tuple[float, float] = (0.0, 10.0)
    full_range_literal_deg: tuple[float, float] = (5.0, 10.0)
    full_points: int = 50
    partial_bands: list[ScoringBand]


class T1FinishZoneRules(BaseModel):
    require_surfacing_and_safe_shutdown: bool = True
    negative_buoyancy_penalty_pts: int = 5
    x_bands_m: list[ScoringBand]


class T1CruiseDepthRules(BaseModel):
    target_depth_m: float = 2.0
    aggregation: Literal["time_weighted_mae", "max_abs"] = "time_weighted_mae"
    continuous_abs_error_bands_m: list[ScoringBand]
    literal_depth_bands_m: list[ScoringBand]


class T1RulesConfig(BaseModel):
    max_points: int = 300
    pass_threshold_points: int = 150
    max_duration_s: float = 180.0
    default_turn_direction: Literal["port", "starboard"] = "starboard"
    outbound_turn_x_bands: list[ScoringBand]
    return_heading_dev_bands_deg: T1ReturnHeadingBands
    finish_zone: T1FinishZoneRules
    cruise_depth: T1CruiseDepthRules


class T2OutboundRules(BaseModel):
    full_x_range_m: tuple[float, float] = (25.0, 35.0)
    full_abs_ez_max_m: float = 0.5
    full_points: int = 40
    partial1_x_range_m: tuple[float, float] = (30.0, 40.0)
    partial1_abs_ez_literal_m: tuple[float, float] = (0.75, 1.25)
    partial1_abs_ez_continuous_m: tuple[float, float] = (0.5, 1.25)
    partial1_points: int = 30
    partial2_x_range_m: tuple[float, float] = (35.0, 45.0)
    partial2_abs_ez_range_m: tuple[float, float] = (0.75, 1.75)
    partial2_points: int = 20


class T2DiveRules(BaseModel):
    target_depth_m: float = 3.0
    abs_diff_bands_m: list[ScoringBand]


class T2PitchRules(BaseModel):
    target_pitch_deg: float = 30.0
    bands_deg: list[ScoringBand]


class T2AscentTimeRules(BaseModel):
    literal_bands_s: list[ScoringBand]
    continuous_bands_s: list[ScoringBand]


class T2HatchPoints(BaseModel):
    full_open: int = 15
    partial_open: int = 10


class T2SeparationPoints(BaseModel):
    clean_separation: int = 50
    partial_motion: int = 25


class T2RulesConfig(BaseModel):
    max_points: int = 300
    pass_threshold_points: int = 150
    max_duration_s: float = 180.0
    outbound_dive_start: T2OutboundRules
    dive_depth: T2DiveRules
    surfacing_pitch_deg: T2PitchRules
    ascent_time_s: T2AscentTimeRules
    hatch_points: T2HatchPoints
    separation_points: T2SeparationPoints
    rocket_flight_distance_m: list[ScoringBand]


class Z1ARulesConfig(BaseModel):
    max_points: int = 100
    pass_threshold_solo_points: int = 75
    pass_threshold_chained_points: int = 50
    max_duration_solo_s: float = 150.0
    target_dive_depth_m: float = 4.0
    target_return_depth_m: float = 2.0
    finish_zone_x_m: float = 30.0
    negative_buoyancy_penalty_pts: int = 5
    dive_abs_diff_bands_continuous_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(0.0, 0.75)], points=30),
            ScoringBand(ranges=[(0.75, 1.25)], points=20),
            ScoringBand(ranges=[(1.25, 1.75)], points=15),
        ]
    )
    dive_abs_diff_bands_literal_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(0.25, 0.75)], points=30),
            ScoringBand(ranges=[(0.75, 1.25)], points=20),
            ScoringBand(ranges=[(1.25, 1.75)], points=15),
        ]
    )
    return_depth_abs_diff_bands_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(0.0, 0.5)], points=30),
            ScoringBand(ranges=[(0.5, 1.0)], points=20),
            ScoringBand(ranges=[(1.0, 1.5)], points=15),
        ]
    )
    finish_x_bands_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(25.0, 35.0)], points=25),
            ScoringBand(ranges=[(15.0, 25.0)], points=20),
            ScoringBand(ranges=[(10.0, 20.0)], points=15),
        ]
    )


class Z1BRulesConfig(BaseModel):
    max_points: int = 200
    pass_threshold_solo_points: int = 150
    pass_threshold_chained_points: int = 100
    max_duration_solo_s: float = 180.0
    max_duration_chained_s: float = 300.0
    entry_x_m: float = 30.0
    buoy1_xy_m: tuple[float, float] = (40.0, 0.0)
    buoy2_xy_m: tuple[float, float] = (50.0, 0.0)
    forward_boundary_x_m: float = 70.0
    target_depth_m: float = 2.0
    finish_zone_x_m: float = 20.0
    route_dev_full_max_m: float = 2.0
    route_dev_partial_max_m: float = 6.0
    loop_diam_full_max_m: float = 12.0
    loop_diam_partial_max_m: float = 20.0
    depth_full_max_err_m: float = 0.5
    depth_partial_max_err_m: float = 1.5
    finish_x_bands_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(17.0, 23.0)], points=20),
            ScoringBand(ranges=[(11.0, 17.0)], points=15),
            ScoringBand(ranges=[(5.0, 11.0)], points=10),
        ]
    )


class Z2RulesConfig(BaseModel):
    max_points: int = 300
    pass_threshold_points: int = 150
    max_duration_s: float = 180.0
    dive_start_x_m: float = 30.0
    target_dive_depth_m: float = 5.0
    hard_max_depth_m: float = 6.0
    target_pitch_deg: float = 45.0
    target_square_center_xy_m: tuple[float, float] = (46.0, 0.0)
    target_square_full_side_m: float = 4.0
    target_square_partial1_side_m: float = 6.0
    target_square_partial2_side_m: float = 8.0
    smooth_surface_roll_full_deg: float = 12.0
    smooth_surface_roll_partial_deg: float = 25.0
    approach_depth_bands_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(0.0, 0.5)], points=30),
            ScoringBand(ranges=[(0.5, 1.5)], points=20),
            ScoringBand(ranges=[(1.5, 2.5)], points=15),
        ]
    )
    dive_abs_diff_bands_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(0.0, 0.5)], points=40),
            ScoringBand(ranges=[(0.5, 1.0)], points=30),
            ScoringBand(ranges=[(1.0, 1.5)], points=20),
        ]
    )
    surfacing_pitch_bands_literal_deg: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(40.0, 50.0)], points=40),
            ScoringBand(ranges=[(20.0, 40.0)], points=30),
            ScoringBand(ranges=[(10.0, 30.0)], points=20),
        ]
    )
    surfacing_pitch_bands_continuous_deg: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(40.0, 50.0)], points=40),
            ScoringBand(ranges=[(20.0, 40.0), (50.0, 56.0)], points=30),
            ScoringBand(ranges=[(10.0, 30.0), (56.0, 62.0)], points=20),
        ]
    )
    hatch_full_points: int = 20
    hatch_partial_points: int = 15
    hatch_obstructed_points: int = 10
    separation_clean_points: int = 20
    separation_partial_points: int = 15
    separation_obstructed_points: int = 10
    rocket_flight_bands_literal_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(10.0, 15.0)], points=35),
            ScoringBand(ranges=[(0.0, 10.0)], points=20),
            ScoringBand(ranges=[(0.0, 5.0)], points=15),
        ]
    )
    rocket_flight_bands_continuous_m: list[ScoringBand] = Field(
        default_factory=lambda: [
            ScoringBand(ranges=[(10.0, 15.0)], points=35),
            ScoringBand(ranges=[(0.0, 10.0), (15.0, 20.0)], points=20),
            ScoringBand(ranges=[(0.0, 5.0)], points=15),
        ]
    )


class CompetitionRulesConfig(BaseModel):
    schema_version: str = "1.0.0"
    preset_id: str
    description: str = ""
    strict_literal_table: bool = Field(
        default=False,
        description=(
            "When True, enforce literal PDF Table 6.3-6.7 intervals (including table gaps "
            "and asymmetric bounds). When False, apply continuous engineering band extensions."
        ),
    )
    arena: ArenaBoundsConfig
    common_start: CommonStartRulesConfig
    time_bands_temel: list[TimeBand]
    time_bands_z1a: list[TimeBand] = Field(
        default_factory=lambda: [
            TimeBand(max_time_s=45.0, points=25),
            TimeBand(max_time_s=60.0, points=20),
            TimeBand(max_time_s=90.0, points=15),
            TimeBand(max_time_s=120.0, points=10),
            TimeBand(max_time_s=150.0, points=5),
        ]
    )
    time_bands_z1_chained: list[TimeBand] = Field(
        default_factory=lambda: [
            TimeBand(max_time_s=180.0, points=25),
            TimeBand(max_time_s=210.0, points=20),
            TimeBand(max_time_s=240.0, points=15),
            TimeBand(max_time_s=270.0, points=10),
            TimeBand(max_time_s=300.0, points=5),
        ]
    )
    t1: T1RulesConfig
    t2: T2RulesConfig
    z1a: Z1ARulesConfig = Field(default_factory=Z1ARulesConfig)
    z1b: Z1BRulesConfig = Field(default_factory=Z1BRulesConfig)
    z2: Z2RulesConfig = Field(default_factory=Z2RulesConfig)
    extensions: dict[str, Any] = Field(
        default_factory=dict, description="Reserved extension map for venue-specific overrides."
    )


# ---------------------------------------------------------------------------
# Environment, Sensor Suite & Mission Schemas
# ---------------------------------------------------------------------------


class DepthShearPoint(BaseModel):
    depth_m: float = Field(ge=0.0)
    current_ned_mps: tuple[float, float, float]


class EnvironmentConfig(BaseModel):
    water_density_kg_m3: float = Field(default=1025.0, gt=900.0, lt=1100.0)
    enable_current: bool = False
    constant_current_ned_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    enable_depth_shear: bool = False
    depth_shear_profile: list[DepthShearPoint] = Field(default_factory=list)
    enable_gusts: bool = False
    gust_sigma_ned_mps: tuple[float, float, float] = (0.05, 0.05, 0.01)
    gust_time_constant_s: float = Field(default=10.0, gt=0.1)
    enable_waves: bool = False
    wave_model: Literal["airy", "jonswap"] = Field(
        default="airy",
        description="Regular monochromatic Airy wave or multi-directional JONSWAP sea spectrum.",
    )
    wave_amplitude_m: float = Field(default=0.15, ge=0.0)
    wave_period_s: float = Field(default=4.5, gt=0.5)
    wave_direction_deg: float = Field(default=0.0)
    wave_phase_rad: float = Field(default=0.0)
    significant_wave_height_m: float = Field(
        default=0.25,
        ge=0.0,
        description="JONSWAP significant wave height H_s = 4 * sigma_zeta [m].",
    )
    peak_period_s: float = Field(
        default=4.5,
        gt=0.5,
        description="JONSWAP spectral peak period T_p [s].",
    )
    jonswap_gamma: float = Field(
        default=3.3,
        ge=1.0,
        le=7.0,
        description="JONSWAP peak enhancement factor gamma (3.3 = standard North Sea / Marmara).",
    )
    wave_components: int = Field(
        default=12,
        ge=1,
        le=64,
        description="Number of discrete wave components in JONSWAP superposition.",
    )
    wave_directional_spread_deg: float = Field(
        default=25.0,
        ge=0.0,
        le=85.0,
        description="Directional spreading half-width around wave_direction_deg [deg].",
    )
    water_depth_m: float = Field(default=8.0, gt=0.5)
    wind_ned_mps: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0),
        description="Ambient surface wind velocity in NED [m/s] affecting emerged hull & rocket.",
    )
    air_density_kg_m3: float = Field(default=1.225, gt=0.5, lt=2.0)


class SensorPluginConfig(BaseModel):
    sensor_id: str
    plugin: str
    enabled: bool = True
    rate_hz: float = Field(gt=0.0, default=50.0)
    delay_s: float = Field(ge=0.0, default=0.0)
    params: dict[str, Any] = Field(default_factory=dict)


class SensorSuiteConfig(BaseModel):
    schema_version: str = "1.0.0"
    suite_id: str = "default_suite"
    sensors: list[SensorPluginConfig] = Field(default_factory=list)


class Waypoint3DConfig(BaseModel):
    x_m: float
    y_m: float
    z_m: float = Field(ge=0.0)
    heading_deg: float = 0.0
    pitch_deg: float = 0.0
    tangent_in_scale_m: float = Field(gt=0.0, default=3.0)
    tangent_out_scale_m: float = Field(gt=0.0, default=3.0)
    target_speed_mps: float = Field(gt=0.0, default=1.5)


class EventMarkerConfig(BaseModel):
    name: str
    event_type: Literal[
        "CUSTOM",
        "SET_SPEED",
        "HOLD_DEPTH",
        "START_LAUNCH_ASCENT",
        "OPEN_HATCH",
        "RELEASE_ROCKET",
        "LOG_TAG",
        "MISSION_STOP",
    ]
    command_name: str | None = Field(
        default=None,
        description="External named command/function identifier invoked when this marker fires.",
    )
    color: str | None = Field(
        default=None,
        description="Optional hex accent color for 3D mission editor visualization.",
    )
    trigger_mode: Literal["arc_length", "sphere", "plane"] = "arc_length"
    arc_length_m: float | None = None
    center_ned_m: tuple[float, float, float] | None = None
    radius_m: float | None = None
    plane_normal_ned: tuple[float, float, float] | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class MissionSafetyLimitsConfig(BaseModel):
    max_duration_s: float = Field(gt=0.0, default=180.0)
    max_depth_m: float = Field(gt=0.0, default=6.0)
    max_roll_deg: float = Field(gt=0.0, default=65.0)
    max_pitch_deg: float = Field(gt=0.0, default=75.0)
    min_battery_voltage_v: float = Field(gt=0.0, default=13.2)
    surface_depth_threshold_m: float = Field(gt=0.0, default=0.35)
    surface_dwell_s: float = Field(
        ge=0.0,
        default=0.25,
        description="Brief configurable surface dwell before hatch open to preserve launch pitch.",
    )
    hatch_pitch_min_deg: float = Field(default=15.0)
    hatch_pitch_max_deg: float = Field(default=48.0)


class MissionConfig(BaseModel):
    schema_version: str = "1.0.0"
    mission_id: str
    mission_type: Literal["T1", "T2", "Z1-A", "Z1-B", "Z1", "Z2", "CUSTOM"]
    description: str = ""
    arena_preset: str = "teknofest_2027_sea"
    vehicle_config: str = "configs/vehicles/default_sara.yaml"
    sensor_config: str = "configs/sensors/default_suite.yaml"
    turn_direction: Literal["port", "starboard"] = "starboard"
    waypoints: list[Waypoint3DConfig] = Field(min_length=2)
    event_markers: list[EventMarkerConfig] = Field(default_factory=list)
    safety_limits: MissionSafetyLimitsConfig = Field(default_factory=MissionSafetyLimitsConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
