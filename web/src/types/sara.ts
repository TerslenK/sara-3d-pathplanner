/** Strict NED SI TypeScript contracts mirroring SARA Pydantic v2 backend schemas. */

export type FinLayout = "X" | "+";
export type TurnDirection = "port" | "starboard";
export type CameraPreset = "orbit" | "top" | "side" | "front";
export type GizmoTarget = "anchor" | "handleIn" | "handleOut";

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
    | "SET_SPEED"
    | "HOLD_DEPTH"
    | "START_LAUNCH_ASCENT"
    | "OPEN_HATCH"
    | "RELEASE_ROCKET"
    | "LOG_TAG"
    | "MISSION_STOP";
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
  wave_amplitude_m?: number;
  wave_period_s?: number;
}

export interface MissionConfig {
  schema_version: string;
  mission_id: string;
  mission_type: "T1" | "T2" | "Z1-A" | "Z1-B" | "Z2" | "CUSTOM";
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
}

export interface VehicleConfig {
  vehicle_id: string;
  name: string;
  geometry: {
    length_m: number;
    max_diameter_m: number;
    enclosing_diameter_m: number;
  };
  fins: {
    layout: FinLayout;
    max_deflection_deg: number;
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
