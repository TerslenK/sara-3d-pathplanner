/** Typed REST & WebSocket API client for the SARA FastAPI backend. */

import type {
  CompetitionRulesConfig,
  FinLayout,
  ImportedLogResponse,
  MissionConfig,
  PresetsResponse,
  SimulateResponse,
  SplineEvaluateResponse,
  TurnDirection,
  VehicleConfig,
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
    arena_preset: string;
    perfect_state: boolean;
    strict_literal_table: boolean;
    current_ned_mps: [number, number, number] | null;
    enable_waves: boolean;
    seed: number;
    frame_stride?: number;
  }) =>
    jsonFetch<SimulateResponse>("/api/simulate", {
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

  openLiveSimSocket: (): WebSocket => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    return new WebSocket(`${proto}://${window.location.host}/api/ws/simulate`);
  }
};
