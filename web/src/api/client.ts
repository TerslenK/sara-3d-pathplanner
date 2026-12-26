/** Typed REST & WebSocket API client for the SARA FastAPI backend. */

import type {
  CodegenResponse,
  CompetitionRulesConfig,
  E2AnalyticsResponse,
  E5AnalyticsResponse,
  FinLayout,
  ImportedLogResponse,
  MissionConfig,
  PresetsResponse,
  SimulateResponse,
  SplineEvaluateResponse,
  TurnDirection,
  VehicleConfig,
  VehicleOverrides,
  WaveModel,
  Waypoint3D
} from "../types/sara";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {})
    }
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`HTTP ${res.status}: ${body}`);
  }
  return (await res.json()) as T;
}

export const saraApi = {
  getPresets: () => jsonFetch<PresetsResponse>("/api/presets"),
  getRules: (presetId: string) => jsonFetch<CompetitionRulesConfig>(`/api/rules/${presetId}`),
  getVehicle: (vehicleId: string) => jsonFetch<VehicleConfig>(`/api/vehicles/${vehicleId}`),
  getMission: (missionId: string) => jsonFetch<MissionConfig>(`/api/missions/${missionId}`),

  saveVehicle: (vehicleId: string, overrides: VehicleOverrides, finLayout?: FinLayout) =>
    jsonFetch<{ saved: boolean; vehicle_id: string; vehicle: VehicleConfig }>(
      `/api/vehicles/${vehicleId}`,
      {
        method: "POST",
        body: JSON.stringify({ vehicle_overrides: overrides, fin_layout: finLayout ?? null })
      }
    ),

  saveMission: (missionId: string, mission: MissionConfig) =>
    jsonFetch<{ saved: boolean; mission_id: string }>(`/api/missions/${missionId}`, {
      method: "POST",
      body: JSON.stringify(mission)
    }),

  mirrorMission: (mission: MissionConfig, targetDirection: TurnDirection) =>
    jsonFetch<MissionConfig>("/api/missions/mirror", {
      method: "POST",
      body: JSON.stringify({ mission, target_direction: targetDirection })
    }),

  generateCommandCode: (mission: MissionConfig, language: "python" | "cpp") =>
    jsonFetch<CodegenResponse>("/api/missions/codegen", {
      method: "POST",
      body: JSON.stringify({ mission, language })
    }),

  evaluateSpline: (waypoints: Waypoint3D[], vehicleId: string, arenaPreset: string) =>
    jsonFetch<SplineEvaluateResponse>("/api/spline/evaluate", {
      method: "POST",
      body: JSON.stringify({
        waypoints,
        vehicle_id: vehicleId,
        arena_preset: arenaPreset,
        sample_step_m: 0.4
      })
    }),

  simulate: (payload: {
    mission: MissionConfig;
    vehicle_id: string;
    fin_layout: FinLayout;
    vehicle_overrides?: VehicleOverrides | null;
    arena_preset: string;
    sensor_suite_id?: string;
    perfect_state: boolean;
    strict_literal_table: boolean;
    current_ned_mps: [number, number, number] | null;
    enable_waves: boolean;
    wave_model?: WaveModel;
    significant_wave_height_m?: number;
    wind_ned_mps?: [number, number, number] | null;
    seed: number;
    frame_stride?: number;
  }) =>
    jsonFetch<SimulateResponse>("/api/simulate", {
      method: "POST",
      body: JSON.stringify(payload)
    }),

  runE2Analytics: (payload: {
    vehicle_id: string;
    fin_layout?: FinLayout | null;
    vehicle_overrides?: VehicleOverrides | null;
    water_density_kg_m3?: number;
  }) =>
    jsonFetch<E2AnalyticsResponse>("/api/analytics/e2", {
      method: "POST",
      body: JSON.stringify(payload)
    }),

  runE5Analytics: (payload: {
    mission: MissionConfig;
    vehicle_id: string;
    fin_layout?: FinLayout | null;
    vehicle_overrides?: VehicleOverrides | null;
    arena_preset: string;
    sensor_suite_id?: string;
    perfect_state?: boolean;
    parameters?: Record<string, [number, number]>;
    seed?: number;
  }) =>
    jsonFetch<E5AnalyticsResponse>("/api/analytics/e5", {
      method: "POST",
      body: JSON.stringify(payload)
    }),

  importRealLog: async (file: File, mappingId: string | null): Promise<ImportedLogResponse> => {
    const form = new FormData();
    form.append("file", file);
    if (mappingId) form.append("mapping_id", mappingId);
    form.append("frame_stride", "1");
    const res = await fetch("/api/logs/import", { method: "POST", body: form });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return (await res.json()) as ImportedLogResponse;
  },

  importVehicleStl: async (
    file: File,
    baseVehicleId: string
  ): Promise<{
    filename: string;
    analysis: {
      triangle_count: number;
      length_m: number;
      max_diameter_m: number;
      enclosing_diameter_m: number;
      displaced_volume_m3: number;
      auto_scaled_mm_to_m: boolean;
    };
    vehicle: VehicleConfig;
  }> => {
    const form = new FormData();
    form.append("file", file);
    form.append("base_vehicle_id", baseVehicleId);
    const res = await fetch("/api/vehicles/import-stl", { method: "POST", body: form });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return (await res.json()) as {
      filename: string;
      analysis: {
        triangle_count: number;
        length_m: number;
        max_diameter_m: number;
        enclosing_diameter_m: number;
        displaced_volume_m3: number;
        auto_scaled_mm_to_m: boolean;
      };
      vehicle: VehicleConfig;
    };
  },

  openLiveSimSocket: (): WebSocket => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    return new WebSocket(`${proto}://${window.location.host}/api/ws/simulate`);
  },

  openHilWatchSocket: (): WebSocket => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    return new WebSocket(`${proto}://${window.location.host}/api/ws/hil/watch`);
  }
};
