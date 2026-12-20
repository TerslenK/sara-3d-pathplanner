"""Pydantic v2 request and response DTOs for the SARA FastAPI service (strict NED SI)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sara_sim.config.schemas import MissionConfig, Waypoint3DConfig


class PresetsResponse(BaseModel):
    missions: list[str]
    vehicles: list[str]
    rules: list[str]
    sensors: list[str]
    log_mappings: list[str]


class SplineEvaluateRequest(BaseModel):
    waypoints: list[Waypoint3DConfig] = Field(min_length=2)
    vehicle_id: str = "default_sara"
    arena_preset: str = "teknofest_2027_sea"
    sample_step_m: float = Field(default=0.4, ge=0.05, le=2.0)


class SplinePointDTO(BaseModel):
    s_m: float
    x_m: float
    y_m: float
    z_m: float
    heading_deg: float
    pitch_deg: float
    curvature_1_m: float
    target_speed_mps: float
    violation_kinds: list[str] = Field(default_factory=list)


class SplineEvaluateResponse(BaseModel):
    feasible: bool
    total_length_m: float
    max_curvature_1_m: float
    min_turn_radius_m: float | None
    max_abs_pitch_deg: float
    min_depth_m: float
    max_depth_m: float
    violation_count: int
    violations: list[dict[str, Any]]
    points: list[SplinePointDTO]


class MirrorMissionRequest(BaseModel):
    mission: MissionConfig
    target_direction: Literal["port", "starboard"]


class CodegenRequest(BaseModel):
    mission: MissionConfig
    language: Literal["python", "cpp"] = "python"


class CodegenResponse(BaseModel):
    language: Literal["python", "cpp"]
    filename: str
    command_count: int
    code: str


class VehicleOverridesDTO(BaseModel):
    dry_mass_kg: float | None = Field(default=None, gt=1.0, le=25.0)
    trim_mass_offset_kg: float | None = Field(default=None, ge=-5.0, le=5.0)
    cg_x_m: float | None = Field(default=None, ge=-0.20, le=0.20)
    cb_z_m: float | None = Field(default=None, ge=-0.08, le=0.02)
    length_m: float | None = Field(default=None, gt=0.55, le=1.20)
    max_diameter_m: float | None = Field(default=None, gt=0.06, le=0.20)
    displaced_volume_m3: float | None = Field(default=None, gt=0.005, le=0.035)
    drag_scale: float | None = Field(default=None, gt=0.2, le=3.0)
    fin_effectiveness_scale: float | None = Field(default=None, gt=0.2, le=3.0)
    max_rpm: float | None = Field(default=None, gt=500.0, le=5000.0)
    max_shaft_power_w: float | None = Field(default=None, gt=40.0, le=1500.0)
    rocket_mass_kg: float | None = Field(default=None, gt=0.05, le=2.5)
    rocket_exit_speed_mps: float | None = Field(default=None, gt=2.0, le=25.0)


class SaveVehicleRequest(BaseModel):
    vehicle_overrides: VehicleOverridesDTO = Field(default_factory=VehicleOverridesDTO)
    fin_layout: Literal["X", "+"] | None = None


class SimulateRequest(BaseModel):
    mission: MissionConfig
    vehicle_id: str = "default_sara"
    fin_layout: Literal["X", "+"] | None = None
    vehicle_overrides: VehicleOverridesDTO | None = None
    arena_preset: str | None = None
    sensor_suite_id: str = "default_suite"
    perfect_state: bool = False
    strict_literal_table: bool = False
    current_ned_mps: tuple[float, float, float] | None = None
    enable_waves: bool = False
    wave_model: Literal["airy", "jonswap"] = "airy"
    significant_wave_height_m: float = Field(default=0.25, ge=0.0, le=1.5)
    wind_ned_mps: tuple[float, float, float] | None = None
    seed: int = 42
    run_id: str = "gui_sil_run"
    frame_stride: int = Field(default=2, ge=1, le=10)


class SimulateResponse(BaseModel):
    run_id: str
    mission_id: str
    mission_type: str
    vehicle_id: str
    fin_layout: Literal["X", "+"]
    metadata: dict[str, Any]
    evaluation: dict[str, Any] | None
    events: list[dict[str, Any]]
    frames: list[dict[str, Any]]


class E2AnalyticsRequest(BaseModel):
    vehicle_id: str = "default_sara"
    fin_layout: Literal["X", "+"] | None = None
    vehicle_overrides: VehicleOverridesDTO | None = None
    water_density_kg_m3: float = Field(default=1025.0, gt=900.0, lt=1100.0)


class E5AnalyticsRequest(BaseModel):
    mission: MissionConfig
    vehicle_id: str = "default_sara"
    fin_layout: Literal["X", "+"] | None = None
    vehicle_overrides: VehicleOverridesDTO | None = None
    arena_preset: str | None = None
    sensor_suite_id: str = "default_suite"
    perfect_state: bool = True
    parameters: dict[str, tuple[float, float]] | None = None
    seed: int = 2027


class ImportedLogResponse(BaseModel):
    filename: str
    metadata: dict[str, str]
    mapped_fields: list[str]
    frame_count: int
    frames: list[dict[str, Any]]
