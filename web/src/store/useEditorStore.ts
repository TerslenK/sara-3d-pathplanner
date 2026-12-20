import { create } from "zustand";
import { saraApi } from "../api/client";
import type {
  CameraPreset,
  CompetitionRulesConfig,
  EventMarker,
  FinLayout,
  GizmoTarget,
  ImportedLogResponse,
  MissionConfig,
  PresetsResponse,
  SimulateResponse,
  SplineEvaluateResponse,
  TelemetryFrame,
  TurnDirection,
  VehicleConfig,
  Waypoint3D
} from "../types/sara";

export type UiMode = "basic" | "advanced";
export type GizmoMode = "translate" | "rotate";

interface EditorState {
  loading: boolean;
  simulating: boolean;
  liveStreaming: boolean;
  error: string | null;

  // UI progressive-disclosure mode & workspace visibility
  uiMode: UiMode;
  inspectorOpen: boolean;
  chartsOpen: boolean;
  lockedWaypoints: Record<number, boolean>;

  presets: PresetsResponse | null;
  rules: CompetitionRulesConfig | null;
  vehicle: VehicleConfig | null;
  mission: MissionConfig | null;
  splineEval: SplineEvaluateResponse | null;

  selectedWpIndex: number | null;
  gizmoTarget: GizmoTarget;
  gizmoMode: GizmoMode;
  cameraPreset: CameraPreset;
  cameraPresetNonce: number;

  // Simulation parameters
  finLayout: FinLayout;
  perfectState: boolean;
  strictLiteralTable: boolean;
  currentX: number;
  currentY: number;
  enableWaves: boolean;
  seed: number;

  // Simulation result & playback
  simResult: SimulateResponse | null;
  liveSocket: WebSocket | null;
  frameIndex: number;
  playing: boolean;
  playbackSpeed: number;

  // Phase 2.1 multi-track overlay & imported real CSV log
  realLog: ImportedLogResponse | null;
  showPlanned: boolean;
  showSilTrue: boolean;
  showSilEst: boolean;
  showRealLog: boolean;
  showOverlays: boolean;
  showHandles: boolean;
  showGhostAuvs: boolean;

  // Actions
  bootstrap: () => Promise<void>;
  loadMissionPreset: (missionId: string) => Promise<void>;
  loadArenaPreset: (presetId: string) => Promise<void>;
  setMission: (mission: MissionConfig) => void;
  updateWaypoint: (index: number, patch: Partial<Waypoint3D>) => void;
  addWaypointAfter: (index: number) => void;
  deleteWaypoint: (index: number) => void;
  updateEventMarker: (index: number, patch: Partial<EventMarker>) => void;
  addEventMarker: () => void;
  deleteEventMarker: (index: number) => void;
  mirrorTurnDirection: (dir: TurnDirection) => Promise<void>;
  refreshSpline: () => Promise<void>;
  saveCurrentMission: () => Promise<void>;

  setSelectedWp: (idx: number | null, target?: GizmoTarget) => void;
  setGizmoMode: (mode: GizmoMode) => void;
  setUiMode: (mode: UiMode) => void;
  setInspectorOpen: (open: boolean) => void;
  setChartsOpen: (open: boolean) => void;
  toggleWaypointLock: (idx: number) => void;
  setCameraPreset: (preset: CameraPreset) => void;
  setSimParam: <K extends "finLayout" | "perfectState" | "strictLiteralTable" | "currentX" | "currentY" | "enableWaves" | "seed">(
    key: K,
    val: EditorState[K]
  ) => void;
  toggleLayer: (
    key:
      | "showPlanned"
      | "showSilTrue"
      | "showSilEst"
      | "showRealLog"
      | "showOverlays"
      | "showHandles"
      | "showGhostAuvs"
  ) => void;

  runSimulation: () => Promise<void>;
  startLiveSimulation: () => void;
  stopLiveSimulation: () => void;
  setFrameIndex: (idx: number) => void;
  setPlaying: (playing: boolean) => void;
  setPlaybackSpeed: (speed: number) => void;
  importRealCsv: (file: File, mappingId: string | null) => Promise<void>;
  clearRealLog: () => void;
}

export const useEditorStore = create<EditorState>((set, get) => ({
  loading: true,
  simulating: false,
  liveStreaming: false,
  error: null,

  uiMode: "basic",
  inspectorOpen: true,
  chartsOpen: false,
  lockedWaypoints: { 0: true },

  presets: null,
  rules: null,
  vehicle: null,
  mission: null,
  splineEval: null,

  selectedWpIndex: 1,
  gizmoTarget: "anchor",
  gizmoMode: "translate",
  cameraPreset: "orbit",
  cameraPresetNonce: 0,

  finLayout: "X",
  perfectState: false,
  strictLiteralTable: false,
  currentX: 0.0,
  currentY: 0.0,
  enableWaves: false,
  seed: 42,

  simResult: null,
  liveSocket: null,
  frameIndex: 0,
  playing: false,
  playbackSpeed: 1.0,

  realLog: null,
  showPlanned: true,
  showSilTrue: true,
  showSilEst: true,
  showRealLog: true,
  showOverlays: true,
  showHandles: true,
  showGhostAuvs: true,

  bootstrap: async () => {
    set({ loading: true, error: null });
    try {
      const presets = await saraApi.getPresets();
      const missionId = presets.missions.includes("t1_basic_nav")
        ? "t1_basic_nav"
        : presets.missions[0];
      const vehicleId = presets.vehicles.includes("default_sara")
        ? "default_sara"
        : presets.vehicles[0];
      const mission = await saraApi.getMission(missionId);
      const [rules, vehicle] = await Promise.all([
        saraApi.getRules(mission.arena_preset),
        saraApi.getVehicle(vehicleId)
      ]);
      const splineEval = await saraApi.evaluateSpline(
        mission.waypoints,
        vehicle.vehicle_id,
        rules.preset_id
      );
      set({
        loading: false,
        presets,
        mission,
        rules,
        vehicle,
        finLayout: vehicle.fins.layout,
        splineEval,
        selectedWpIndex: 1
      });
    } catch (err) {
      set({
        loading: false,
        error: err instanceof Error ? err.message : String(err)
      });
    }
  },

  loadMissionPreset: async (missionId: string) => {
    set({ error: null });
    try {
      const mission = await saraApi.getMission(missionId);
      const rules = await saraApi.getRules(mission.arena_preset);
      set({
        mission,
        rules,
        selectedWpIndex: 1,
        gizmoTarget: "anchor",
        lockedWaypoints: { 0: true },
        simResult: null,
        frameIndex: 0,
        playing: false
      });
      await get().refreshSpline();
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  loadArenaPreset: async (presetId: string) => {
    try {
      const rules = await saraApi.getRules(presetId);
      const m = get().mission;
      set({ rules, mission: m ? { ...m, arena_preset: presetId } : null });
      await get().refreshSpline();
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  setMission: (mission: MissionConfig) => {
    set({ mission, simResult: null, frameIndex: 0, playing: false });
    void get().refreshSpline();
  },

  updateWaypoint: (index: number, patch: Partial<Waypoint3D>) => {
    const m = get().mission;
    if (!m || index < 0 || index >= m.waypoints.length) return;
    const nextWps = m.waypoints.map((wp, i) => (i === index ? { ...wp, ...patch } : wp));
    set({ mission: { ...m, waypoints: nextWps } });
    void get().refreshSpline();
  },

  addWaypointAfter: (index: number) => {
    const m = get().mission;
    if (!m) return;
    const base = m.waypoints[Math.min(index, m.waypoints.length - 1)];
    const next = m.waypoints[index + 1];
    const newWp: Waypoint3D = next
      ? {
          x_m: Number(((base.x_m + next.x_m) / 2).toFixed(2)),
          y_m: Number(((base.y_m + next.y_m) / 2).toFixed(2)),
          z_m: Number(((base.z_m + next.z_m) / 2).toFixed(2)),
          heading_deg: base.heading_deg,
          pitch_deg: 0,
          tangent_in_scale_m: 4.0,
          tangent_out_scale_m: 4.0,
          target_speed_mps: base.target_speed_mps
        }
      : {
          ...base,
          x_m: Number((base.x_m + 5.0).toFixed(2))
        };
    const nextWps = [...m.waypoints];
    nextWps.splice(index + 1, 0, newWp);
    const nextLocks: Record<number, boolean> = {};
    for (const [k, v] of Object.entries(get().lockedWaypoints)) {
      const idxNum = Number(k);
      if (v) nextLocks[idxNum > index ? idxNum + 1 : idxNum] = true;
    }
    set({
      mission: { ...m, waypoints: nextWps },
      selectedWpIndex: index + 1,
      gizmoTarget: "anchor",
      lockedWaypoints: nextLocks
    });
    void get().refreshSpline();
  },

  deleteWaypoint: (index: number) => {
    const m = get().mission;
    if (!m || m.waypoints.length <= 2) return;
    const nextWps = m.waypoints.filter((_, i) => i !== index);
    const nextLocks: Record<number, boolean> = {};
    for (const [k, v] of Object.entries(get().lockedWaypoints)) {
      const idxNum = Number(k);
      if (!v || idxNum === index) continue;
      nextLocks[idxNum > index ? idxNum - 1 : idxNum] = true;
    }
    set({
      mission: { ...m, waypoints: nextWps },
      selectedWpIndex: Math.max(0, Math.min(index, nextWps.length - 1)),
      lockedWaypoints: nextLocks
    });
    void get().refreshSpline();
  },

  updateEventMarker: (index: number, patch: Partial<EventMarker>) => {
    const m = get().mission;
    if (!m) return;
    const next = m.event_markers.map((mk, i) => (i === index ? { ...mk, ...patch } : mk));
    set({ mission: { ...m, event_markers: next } });
  },

  addEventMarker: () => {
    const m = get().mission;
    if (!m) return;
    const mk: EventMarker = {
      name: `marker_${m.event_markers.length + 1}`,
      event_type: "LOG_TAG",
      trigger_mode: "arc_length",
      arc_length_m: 15.0,
      center_ned_m: null,
      radius_m: null,
      plane_normal_ned: null,
      params: {}
    };
    set({ mission: { ...m, event_markers: [...m.event_markers, mk] } });
  },

  deleteEventMarker: (index: number) => {
    const m = get().mission;
    if (!m) return;
    set({ mission: { ...m, event_markers: m.event_markers.filter((_, i) => i !== index) } });
  },

  mirrorTurnDirection: async (dir: TurnDirection) => {
    const m = get().mission;
    if (!m) return;
    try {
      const mirrored = await saraApi.mirrorMission(m, dir);
      set({ mission: mirrored, simResult: null, frameIndex: 0, playing: false });
      await get().refreshSpline();
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  refreshSpline: async () => {
    const { mission, vehicle, rules } = get();
    if (!mission || !vehicle || !rules) return;
    try {
      const splineEval = await saraApi.evaluateSpline(
        mission.waypoints,
        vehicle.vehicle_id,
        rules.preset_id
      );
      set({ splineEval, error: null });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  saveCurrentMission: async () => {
    const m = get().mission;
    if (!m) return;
    try {
      await saraApi.saveMission(m.mission_id, m);
      set({ error: null });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  setSelectedWp: (idx, target = "anchor") =>
    set((s) => ({
      selectedWpIndex: idx,
      gizmoTarget: target,
      gizmoMode: target === "anchor" ? s.gizmoMode : "translate"
    })),
  setGizmoMode: (gizmoMode) =>
    set({
      gizmoMode,
      gizmoTarget: "anchor"
    }),
  setUiMode: (uiMode) =>
    set((s) => ({
      uiMode,
      gizmoTarget: uiMode === "basic" ? "anchor" : s.gizmoTarget
    })),
  setInspectorOpen: (inspectorOpen) => set({ inspectorOpen }),
  setChartsOpen: (chartsOpen) => set({ chartsOpen }),
  toggleWaypointLock: (idx) =>
    set((s) => ({
      lockedWaypoints: { ...s.lockedWaypoints, [idx]: !s.lockedWaypoints[idx] }
    })),
  setCameraPreset: (preset) =>
    set((s) => ({ cameraPreset: preset, cameraPresetNonce: s.cameraPresetNonce + 1 })),
  setSimParam: (key, val) => set({ [key]: val } as Partial<EditorState>),
  toggleLayer: (key) => set((s) => ({ [key]: !s[key] } as Partial<EditorState>)),

  runSimulation: async () => {
    const st = get();
    if (!st.mission || !st.vehicle || !st.rules) return;
    set({ simulating: true, error: null, playing: false });
    try {
      const hasCurrent = Math.abs(st.currentX) > 1e-6 || Math.abs(st.currentY) > 1e-6;
      const result = await saraApi.simulate({
        mission: st.mission,
        vehicle_id: st.vehicle.vehicle_id,
        fin_layout: st.finLayout,
        arena_preset: st.rules.preset_id,
        perfect_state: st.perfectState,
        strict_literal_table: st.strictLiteralTable,
        current_ned_mps: hasCurrent ? [st.currentX, st.currentY, 0.0] : null,
        enable_waves: st.enableWaves,
        seed: st.seed,
        frame_stride: 2
      });
      set({
        simulating: false,
        simResult: result,
        frameIndex: 0,
        playing: true
      });
    } catch (err) {
      set({
        simulating: false,
        error: err instanceof Error ? err.message : String(err)
      });
    }
  },

  startLiveSimulation: () => {
    const st = get();
    if (!st.mission || !st.vehicle || !st.rules) return;
    st.stopLiveSimulation();
    const ws = saraApi.openLiveSimSocket();
    const liveFrames: TelemetryFrame[] = [];
    const baseResult: SimulateResponse = {
      run_id: "live_ws_run",
      mission_id: st.mission.mission_id,
      mission_type: st.mission.mission_type,
      vehicle_id: st.vehicle.vehicle_id,
      fin_layout: st.finLayout,
      metadata: { mode: "live_websocket" },
      evaluation: null,
      events: [],
      frames: liveFrames
    };
    set({ liveStreaming: true, liveSocket: ws, simResult: baseResult, frameIndex: 0, playing: false, error: null });

    ws.onopen = () => {
      const hasCurrent = Math.abs(st.currentX) > 1e-6 || Math.abs(st.currentY) > 1e-6;
      ws.send(
        JSON.stringify({
          mission: st.mission,
          vehicle_id: st.vehicle!.vehicle_id,
          fin_layout: st.finLayout,
          arena_preset: st.rules!.preset_id,
          perfect_state: st.perfectState,
          strict_literal_table: st.strictLiteralTable,
          current_ned_mps: hasCurrent ? [st.currentX, st.currentY, 0.0] : null,
          enable_waves: st.enableWaves,
          seed: st.seed,
          frame_stride: 3,
          step_delay_ms: 15
        })
      );
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data as string) as {
        type: string;
        frame?: TelemetryFrame;
        evaluation?: SimulateResponse["evaluation"];
      };
      if (msg.type === "frame" && msg.frame) {
        liveFrames.push(msg.frame);
        set((curr) => ({
          simResult: curr.simResult ? { ...curr.simResult, frames: [...liveFrames] } : null,
          frameIndex: liveFrames.length - 1
        }));
      } else if (msg.type === "complete") {
        set((curr) => ({
          liveStreaming: false,
          liveSocket: null,
          simResult: curr.simResult
            ? { ...curr.simResult, evaluation: msg.evaluation ?? null, frames: [...liveFrames] }
            : null
        }));
        ws.close();
      }
    };
    ws.onerror = () => {
      set({ liveStreaming: false, liveSocket: null, error: "WebSocket SIL connection error." });
    };
  },

  stopLiveSimulation: () => {
    const ws = get().liveSocket;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "stop" }));
      ws.close();
    }
    set({ liveStreaming: false, liveSocket: null });
  },

  setFrameIndex: (idx) => set({ frameIndex: idx }),
  setPlaying: (playing) => set({ playing }),
  setPlaybackSpeed: (playbackSpeed) => set({ playbackSpeed }),

  importRealCsv: async (file, mappingId) => {
    set({ error: null });
    try {
      const imported = await saraApi.importRealLog(file, mappingId);
      set({ realLog: imported, showRealLog: true });
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  clearRealLog: () => set({ realLog: null })
}));
