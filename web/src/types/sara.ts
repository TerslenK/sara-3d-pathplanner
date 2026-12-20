/** Strict NED SI TypeScript contracts mirroring SARA Pydantic v2 backend schemas. */

export type FinLayout = "X" | "+";
export type TurnDirection = "port" | "starboard";
export type CameraPreset = "orbit" | "top" | "side" | "front";
export type GizmoTarget = "anchor" | "handleIn" | "handleOut";
export type WaveModel = "airy" | "jonswap";

export interface Waypoint3D {
  x_m: number;
  y_m: number;
  z_m: number;
  heading_deg: number;
  pitch_deg: number;
  tangent_in_scale_m: number;
  tangent_out_scale_m: number;
  target_speed_mps: number;
}

export interface EventMarker {
  name: string;
  event_type:
    | "CUSTOM"
    | "SET_SPEED"
    | "HOLD_DEPTH"
    | "START_LAUNCH_ASCENT"
    | "OPEN_HATCH"
    | "RELEASE_ROCKET"
    | "LOG_TAG"
    | "MISSION_STOP";
  command_name?: string | null;
  color?: string | null;
  trigger_mode: "arc_length" | "sphere" | "plane";
  arc_length_m: number | null;
  center_ned_m: [number, number, number] | null;
  radius_m: number | null;
  plane_normal_ned: [number, number, number] | null;
  params: Record<string, unknown>;
}

export interface MissionSafetyLimits {
  max_duration_s: number;
  max_depth_m: number;
  max_roll_deg: number;
  max_pitch_deg: number;
  min_battery_voltage_v: number;
  surface_depth_threshold_m: number;
  surface_dwell_s: number;
  hatch_pitch_min_deg: number;
  hatch_pitch_max_deg: number;
}

export interface EnvironmentConfig {
  water_density_kg_m3: number;
  enable_current?: boolean;
  constant_current_ned_mps?: [number, number, number];
  enable_waves?: boolean;
  wave_model?: WaveModel;
  wave_amplitude_m?: number;
  wave_period_s?: number;
  significant_wave_height_m?: number;
  peak_period_s?: number;
  jonswap_gamma?: number;
  wind_ned_mps?: [number, number, number];
}

export interface MissionConfig {
  schema_version: string;
  mission_id: string;
  mission_type: "T1" | "T2" | "Z1-A" | "Z1-B" | "Z1" | "Z2" | "CUSTOM";
  description: string;
  arena_preset: string;
  vehicle_config: string;
  sensor_config: string;
  turn_direction: TurnDirection;
  waypoints: Waypoint3D[];
  event_markers: EventMarker[];
  safety_limits: MissionSafetyLimits;
  environment: EnvironmentConfig;
}

export interface ArenaBounds {
  x_min_m: number;
  x_max_m: number;
  y_min_m: number;
  y_max_m: number;
  centerline_y_m: number;
  seabed_depth_m: number;
  structural_design_depth_m: number;
  water_density_kg_m3: number;
  rocket_safety_radius_m: number;
}

export interface CompetitionRulesConfig {
  schema_version: string;
  preset_id: string;
  description: string;
  strict_literal_table: boolean;
  arena: ArenaBounds;
  common_start: {
    corridor_length_m: number;
    target_depth_m: number;
  };
  z1a?: {
    target_dive_depth_m: number;
    target_return_depth_m: number;
    finish_zone_x_m: number;
  };
  z1b?: {
    entry_x_m: number;
    buoy1_xy_m: [number, number];
    buoy2_xy_m: [number, number];
    forward_boundary_x_m: number;
    target_depth_m: number;
    finish_zone_x_m: number;
  };
  z2?: {
    dive_start_x_m: number;
    target_dive_depth_m: number;
    hard_max_depth_m: number;
    target_pitch_deg: number;
    target_square_center_xy_m: [number, number];
    target_square_full_side_m: number;
    target_square_partial1_side_m: number;
    target_square_partial2_side_m: number;
  };
}

export interface VehicleConfig {
  vehicle_id: string;
  name: string;
  geometry: {
    length_m: number;
    max_diameter_m: number;
    enclosing_diameter_m: number;
    displaced_volume_m3: number;
  };
  mass_properties: {
    dry_mass_kg: number;
    trim_mass_offset_kg: number;
    r_cg_b_m: [number, number, number];
    r_cb_b_m: [number, number, number];
  };
  hydrodynamics: {
    drag_scale: number;
    added_mass_scale: number;
  };
  propulsion: {
    max_rpm: number;
    max_shaft_power_w: number;
  };
  fins: {
    layout: FinLayout;
    max_deflection_deg: number;
    effectiveness_scale: number;
  };
  payload: {
    rocket_mass_kg: number;
    rocket_exit_speed_mps: number;
    rocket_tube_friction_n: number;
  };
  limits: {
    u_min_mps: number;
    u_cruise_mps: number;
    u_max_mps: number;
    min_turning_radius_m: number;
    max_cruise_pitch_deg: number;
    launch_pitch_deg: number;
    min_depth_m: number;
    max_depth_m: number;
  };
}

export interface VehicleOverrides {
  dry_mass_kg?: number;
  trim_mass_offset_kg?: number;
  cg_x_m?: number;
  cb_z_m?: number;
  length_m?: number;
  max_diameter_m?: number;
  displaced_volume_m3?: number;
  drag_scale?: number;
  fin_effectiveness_scale?: number;
  max_rpm?: number;
  max_shaft_power_w?: number;
  rocket_mass_kg?: number;
  rocket_exit_speed_mps?: number;
}

export interface PresetsResponse {
  missions: string[];
  vehicles: string[];
  rules: string[];
  sensors: string[];
  log_mappings: string[];
}

export interface SplinePoint {
  s_m: number;
  x_m: number;
  y_m: number;
  z_m: number;
  heading_deg: number;
  pitch_deg: number;
  curvature_1_m: number;
  target_speed_mps: number;
  violation_kinds: string[];
}

export interface SplineViolation {
  s_m: number;
  kind: string;
  value: number;
  limit: number;
  message: string;
}

export interface SplineEvaluateResponse {
  feasible: boolean;
  total_length_m: number;
  max_curvature_1_m: number;
  min_turn_radius_m: number | null;
  max_abs_pitch_deg: number;
  min_depth_m: number;
  max_depth_m: number;
  violation_count: number;
  violations: SplineViolation[];
  points: SplinePoint[];
}

export interface TelemetryFrame {
  time_s: number;
  fsm_state: string;
  active_fault: string;
  true_x_m: number | null;
  true_y_m: number | null;
  true_z_m: number | null;
  true_roll_deg: number | null;
  true_pitch_deg: number | null;
  true_yaw_deg: number | null;
  true_u_mps: number | null;
  meas_depth_m: number | null;
  est_x_m: number | null;
  est_y_m: number | null;
  est_z_m: number | null;
  est_roll_deg: number | null;
  est_pitch_deg: number | null;
  est_yaw_deg: number | null;
  est_u_mps: number | null;
  est_innov_norm: number | null;
  ref_x_m: number | null;
  ref_y_m: number | null;
  ref_z_m: number | null;
  ref_u_mps: number | null;
  ref_pitch_deg: number | null;
  ref_yaw_deg: number | null;
  ref_cross_track_err_m: number | null;
  ref_depth_err_m: number | null;
  cmd_prop_rpm: number | null;
  cmd_fin1_deg: number | null;
  cmd_fin2_deg: number | null;
  cmd_fin3_deg: number | null;
  cmd_fin4_deg: number | null;
  act_prop_rpm: number | null;
  act_thrust_n: number | null;
  act_fin1_deg: number | null;
  act_fin2_deg: number | null;
  act_fin3_deg: number | null;
  act_fin4_deg: number | null;
  fin_saturated: number;
  submergence_frac: number | null;
  hatch_open_frac: number | null;
  rocket_attached: number;
  hatch_collision: number;
  rocket_impacted: number;
  rocket_mr_x_m: number | null;
  rocket_pos_x_m: number | null;
  rocket_pos_y_m: number | null;
  rocket_pos_z_m: number | null;
  rocket_roll_deg?: number | null;
  rocket_pitch_deg?: number | null;
  rocket_yaw_deg?: number | null;
}

export interface CriterionScore {
  code: string;
  points: number;
  max_points: number;
  metric_value: number | null;
  metric_unit: string;
  detail: string;
}

export interface MissionEvaluation {
  mission_type: string;
  valid: boolean;
  passed: boolean;
  aborted: boolean;
  timed_out: boolean;
  total_score: number;
  max_score: number;
  pass_threshold: number;
  scored_duration_s: number;
  strict_literal_table: boolean;
  abort_fault: string;
  criteria: CriterionScore[];
  notes: string[];
}

export interface SimulateResponse {
  run_id: string;
  mission_id: string;
  mission_type: string;
  vehicle_id: string;
  fin_layout: FinLayout;
  metadata: Record<string, unknown>;
  evaluation: MissionEvaluation | null;
  events: Array<{
    time_s: number;
    code: string;
    detail: string;
    fault: string;
    action_taken: string;
  }>;
  frames: TelemetryFrame[];
}

export interface ImportedLogResponse {
  filename: string;
  metadata: Record<string, string>;
  mapped_fields: string[];
  frame_count: number;
  frames: TelemetryFrame[];
}

export interface E2TrimPoint {
  speed_mps: number;
  converged: boolean;
  residual_norm: number;
  prop_rpm: number;
  elevator_deg: number;
  pitch_deg: number;
  thrust_n: number;
}

export interface E2Eigenvalue {
  real: number;
  imag: number;
  damping_ratio: number;
  omega_n_rad_s: number;
}

export interface E2AnalyticsResponse {
  vehicle_id: string;
  fin_layout: FinLayout;
  water_density_kg_m3: number;
  all_open_loop_stable: boolean;
  step_peak_pitch_deg: number;
  t2_3dof_max_depth_m: number;
  t2_3dof_breach_pitch_deg: number;
  t2_3dof_ascent_time_s: number;
  trim_points: E2TrimPoint[];
  eigenvalues_by_speed: Record<string, E2Eigenvalue[]>;
  step_series: {
    time_s: number[];
    pitch_deg: number[];
    depth_m: number[];
  };
  t2_ascent_series: {
    x_m: number[];
    z_m: number[];
    pitch_deg: number[];
  };
}

export interface E5TornadoItem {
  parameter: string;
  low_val: number;
  high_val: number;
  baseline_score: number;
  low_score: number;
  high_score: number;
  delta_low: number;
  delta_high: number;
  score_swing: number;
  depth_mae_low_m: number | null;
  depth_mae_high_m: number | null;
}

export interface E5RunRecord {
  case_id: string;
  sweep_mode: string;
  varied_param: string;
  passed: boolean;
  valid: boolean;
  aborted: boolean;
  abort_fault: string;
  total_score: number;
  scored_duration_s: number;
  depth_mae_m: number | null;
  cross_track_rmse_m: number | null;
  max_roll_deg: number;
  rocket_mr_x_m: number;
}

export interface E5AnalyticsResponse {
  sweep_id: string;
  mode: string;
  n_runs: number;
  pass_rate: number;
  mean_score: number;
  min_score: number;
  max_score: number;
  max_possible_score: number;
  oat_sensitivity: E5TornadoItem[];
  records: E5RunRecord[];
}

export interface CodegenResponse {
  language: "python" | "cpp";
  filename: string;
  command_count: number;
  code: string;
}
