import * as THREE from "three";
import { create } from "zustand";
import { saraApi } from "../api/client";
import { parseStlToBufferGeometry } from "../math/stlParser";
import type {
  CameraPreset,
  CompetitionRulesConfig,
  E2AnalyticsResponse,
  E5AnalyticsResponse,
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
  VehicleOverrides,
  WaveModel,
  Waypoint3D
} from "../types/sara";

export type UiMode = "basic" | "advanced";
export type GizmoMode = "translate" | "rotate";

const MAX_UNDO_STEPS = 50;

function cloneMission(m: MissionConfig): MissionConfig {
  return JSON.parse(JSON.stringify(m)) as MissionConfig;
}

function pushHistory(past: MissionConfig[], current: MissionConfig | null): MissionConfig[] {
  if (!current) return past;
  const next = [...past, cloneMission(current)];
  return next.length > MAX_UNDO_STEPS ? next.slice(next.length - MAX_UNDO_STEPS) : next;
}

interface EditorState {
  loading: boolean;
  simulating: boolean;
  liveStreaming: boolean;
  error: string | null;

  // UI progressive-disclosure mode & workspace visibility
  uiMode: UiMode;
  inspectorOpen: boolean;
  chartsOpen: boolean;
  analyticsOpen: boolean;
  codeModalOpen: boolean;
  lockedWaypoints: Record<number, boolean>;

  presets: PresetsResponse | null;
  rules: CompetitionRulesConfig | null;
  vehicle: VehicleConfig | null;
  vehicleOverrides: VehicleOverrides;
  savingVehicle: boolean;
  mission: MissionConfig | null;
  missionPast: MissionConfig[];
  missionFuture: MissionConfig[];
  splineEval: SplineEvaluateResponse | null;

  selectedWpIndex: number | null;
  selectedMarkerIndex: number | null;
  gizmoTarget: GizmoTarget;
  gizmoMode: GizmoMode;
  cameraPreset: CameraPreset;
  cameraPresetNonce: number;

  // Simulation parameters
  sensorSuiteId: string;
  finLayout: FinLayout;
  perfectState: boolean;
  strictLiteralTable: boolean;
  currentX: number;
  currentY: number;
  enableWaves: boolean;
  waveModel: WaveModel;
  significantWaveHeightM: number;
  windX: number;
  windY: number;
  seed: number;

  // Simulation result & playback
  simResult: SimulateResponse | null;
  liveSocket: WebSocket | null;
  hilWatching: boolean;
  hilSocket: WebSocket | null;
  customCadGeometry: THREE.BufferGeometry | null;
  customCadFilename: string | null;
  customCadSummary: string | null;
  frameIndex: number;
  playing: boolean;
  playbackSpeed: number;

  // In-GUI E2 / E5 Analytics state
  e2Loading: boolean;
  e5Loading: boolean;
  e2Data: E2AnalyticsResponse | null;
  e5Data: E5AnalyticsResponse | null;

  // Phase 2.1 multi-track overlay & imported real CSV log
  realLog: ImportedLogResponse | null;
  showPlanned: boolean;
  showSilTrue: boolean;
  showSilEst: boolean;
  showRealLog: boolean;
  showOverlays: boolean;
  showHandles: boolean;
  showGhostAuvs: boolean;
  showMarkers: boolean;

  // Actions
  bootstrap: () => Promise<void>;
  loadMissionPreset: (missionId: string) => Promise<void>;
  loadArenaPreset: (presetId: string) => Promise<void>;
  loadVehiclePreset: (vehicleId: string) => Promise<void>;
  importCadStl: (file: File) => Promise<void>;
  clearCadStl: () => void;
  setMission: (mission: MissionConfig) => void;
  updateWaypoint: (index: number, patch: Partial<Waypoint3D>) => void;
  addWaypointAfter: (index: number) => void;
  deleteWaypoint: (index: number) => void;
  updateEventMarker: (index: number, patch: Partial<EventMarker>) => void;
  addEventMarker: () => void;
  deleteEventMarker: (index: number) => void;
  mirrorTurnDirection: (dir: TurnDirection) => Promise<void>;
  undo: () => void;
  redo: () => void;
  refreshSpline: () => Promise<void>;
  saveCurrentMission: () => Promise<void>;

  setVehicleOverride: <K extends keyof VehicleOverrides>(key: K, val: VehicleOverrides[K]) => void;
  resetVehicleOverrides: () => void;
  saveVehicleDesign: () => Promise<void>;

  setSelectedWp: (idx: number | null, target?: GizmoTarget) => void;
  setSelectedMarker: (idx: number | null) => void;
  setGizmoMode: (mode: GizmoMode) => void;
  setUiMode: (mode: UiMode) => void;
  setInspectorOpen: (open: boolean) => void;
  setChartsOpen: (open: boolean) => void;
  setAnalyticsOpen: (open: boolean) => void;
  setCodeModalOpen: (open: boolean) => void;
  toggleWaypointLock: (idx: number) => void;
  setCameraPreset: (preset: CameraPreset) => void;
  setSimParam: <
    K extends
      | "sensorSuiteId"
      | "finLayout"
      | "perfectState"
      | "strictLiteralTable"
      | "currentX"
      | "currentY"
      | "enableWaves"
      | "waveModel"
      | "significantWaveHeightM"
      | "windX"
      | "windY"
      | "seed"
  >(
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
      | "showMarkers"
  ) => void;

  runSimulation: () => Promise<void>;
  startLiveSimulation: () => void;
  stopLiveSimulation: () => void;
  startHilWatch: () => void;
  stopHilWatch: () => void;
  runE2Analytics: () => Promise<void>;
  runE5Analytics: (parameters?: Record<string, [number, number]>) => Promise<void>;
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
  analyticsOpen: false,
  codeModalOpen: false,
  lockedWaypoints: { 0: true },

  presets: null,
  rules: null,
  vehicle: null,
  vehicleOverrides: {},
  savingVehicle: false,
  mission: null,
  missionPast: [],
  missionFuture: [],
  splineEval: null,

  selectedWpIndex: 1,
  selectedMarkerIndex: null,
  gizmoTarget: "anchor",
  gizmoMode: "translate",
  cameraPreset: "orbit",
  cameraPresetNonce: 0,

  sensorSuiteId: "default_suite",
  finLayout: "X",
  perfectState: false,
  strictLiteralTable: false,
  currentX: 0.0,
  currentY: 0.0,
  enableWaves: false,
  waveModel: "airy",
  significantWaveHeightM: 0.25,
  windX: 0.0,
  windY: 0.0,
  seed: 42,

  simResult: null,
  liveSocket: null,
  hilWatching: false,
  hilSocket: null,
  customCadGeometry: null,
  customCadFilename: null,
  customCadSummary: null,
  frameIndex: 0,
  playing: false,
  playbackSpeed: 1.0,

  e2Loading: false,
  e5Loading: false,
  e2Data: null,
  e5Data: null,

  realLog: null,
  showPlanned: true,
  showSilTrue: true,
  showSilEst: true,
  showRealLog: true,
  showOverlays: true,
  showHandles: true,
  showGhostAuvs: true,
  showMarkers: true,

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
        missionPast: [],
        missionFuture: [],
        rules,
        vehicle,
        vehicleOverrides: {},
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
        missionPast: [],
        missionFuture: [],
        rules,
        selectedWpIndex: 1,
        selectedMarkerIndex: null,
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

  loadVehiclePreset: async (vehicleId: string) => {
    set({ error: null });
    try {
      const vehicle = await saraApi.getVehicle(vehicleId);
      set({
        vehicle,
        vehicleOverrides: {},
        finLayout: vehicle.fins.layout
      });
      await get().refreshSpline();
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  importCadStl: async (file: File) => {
    const st = get();
    set({ error: null });
    try {
      const buf = await file.arrayBuffer();
      const geom = parseStlToBufferGeometry(buf);
      const baseId = st.vehicle?.vehicle_id ?? "default_sara";
      const resp = await saraApi.importVehicleStl(file, baseId);
      const a = resp.analysis;
      const prev = get().customCadGeometry;
      if (prev) prev.dispose();
      set((curr) => ({
        customCadGeometry: geom,
        customCadFilename: resp.filename,
        customCadSummary: `L=${a.length_m.toFixed(2)}m · D=${a.max_diameter_m.toFixed(2)}m · ${(a.displaced_volume_m3 * 1000).toFixed(1)}L (${a.triangle_count} tris)`,
        vehicleOverrides: {
          ...curr.vehicleOverrides,
          length_m: Number(a.length_m.toFixed(3)),
          max_diameter_m: Number(a.max_diameter_m.toFixed(3)),
          displaced_volume_m3: Number(a.displaced_volume_m3.toFixed(5))
        }
      }));
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  clearCadStl: () => {
    const prev = get().customCadGeometry;
    if (prev) prev.dispose();
    set({ customCadGeometry: null, customCadFilename: null, customCadSummary: null });
  },

  setMission: (mission: MissionConfig) => {
    set((s) => ({
      mission,
      missionPast: pushHistory(s.missionPast, s.mission),
      missionFuture: [],
      simResult: null,
      frameIndex: 0,
      playing: false
    }));
    void get().refreshSpline();
  },

  updateWaypoint: (index: number, patch: Partial<Waypoint3D>) => {
    const m = get().mission;
    if (!m || index < 0 || index >= m.waypoints.length) return;
    const nextWps = m.waypoints.map((wp, i) => (i === index ? { ...wp, ...patch } : wp));
    set((s) => ({
      missionPast: pushHistory(s.missionPast, s.mission),
      missionFuture: [],
      mission: { ...m, waypoints: nextWps }
    }));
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
    set((s) => ({
      missionPast: pushHistory(s.missionPast, s.mission),
      missionFuture: [],
      mission: { ...m, waypoints: nextWps },
      selectedWpIndex: index + 1,
      gizmoTarget: "anchor",
      lockedWaypoints: nextLocks
    }));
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
    set((s) => ({
      missionPast: pushHistory(s.missionPast, s.mission),
      missionFuture: [],
      mission: { ...m, waypoints: nextWps },
      selectedWpIndex: Math.max(0, Math.min(index, nextWps.length - 1)),
      lockedWaypoints: nextLocks
    }));
    void get().refreshSpline();
  },

  updateEventMarker: (index: number, patch: Partial<EventMarker>) => {
    const m = get().mission;
    if (!m) return;
    const next = m.event_markers.map((mk, i) => (i === index ? { ...mk, ...patch } : mk));
    set((s) => ({
      missionPast: pushHistory(s.missionPast, s.mission),
      missionFuture: [],
      mission: { ...m, event_markers: next }
    }));
  },

  addEventMarker: () => {
    const m = get().mission;
    const sp = get().splineEval;
    if (!m) return;
    const n = m.event_markers.length + 1;
    const defaultS = sp ? Number((sp.total_length_m * 0.45).toFixed(1)) : 15.0;
    const mk: EventMarker = {
      name: `custom_marker_${n}`,
      event_type: "CUSTOM",
      command_name: `custom_action_${n}`,
      color: "#ec4899",
      trigger_mode: "arc_length",
      arc_length_m: defaultS,
      center_ned_m: null,
      radius_m: null,
      plane_normal_ned: null,
      params: {}
    };
    const nextMarkers = [...m.event_markers, mk];
    set((s) => ({
      missionPast: pushHistory(s.missionPast, s.mission),
      missionFuture: [],
      mission: { ...m, event_markers: nextMarkers },
      selectedMarkerIndex: nextMarkers.length - 1,
      selectedWpIndex: null,
      showMarkers: true
    }));
  },

  deleteEventMarker: (index: number) => {
    const m = get().mission;
    if (!m) return;
    const nextMarkers = m.event_markers.filter((_, i) => i !== index);
    set((s) => ({
      missionPast: pushHistory(s.missionPast, s.mission),
      missionFuture: [],
      mission: { ...m, event_markers: nextMarkers },
      selectedMarkerIndex:
        s.selectedMarkerIndex === null
          ? null
          : s.selectedMarkerIndex === index
            ? null
            : s.selectedMarkerIndex > index
              ? s.selectedMarkerIndex - 1
              : s.selectedMarkerIndex
    }));
  },

  mirrorTurnDirection: async (dir: TurnDirection) => {
    const m = get().mission;
    if (!m) return;
    try {
      const mirrored = await saraApi.mirrorMission(m, dir);
      set((s) => ({
        missionPast: pushHistory(s.missionPast, s.mission),
        missionFuture: [],
        mission: mirrored,
        simResult: null,
        frameIndex: 0,
        playing: false
      }));
      await get().refreshSpline();
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  undo: () => {
    const { missionPast, missionFuture, mission, selectedWpIndex } = get();
    if (missionPast.length === 0 || !mission) return;
    const prev = missionPast[missionPast.length - 1];
    const nextPast = missionPast.slice(0, -1);
    const nextFuture = [cloneMission(mission), ...missionFuture].slice(0, MAX_UNDO_STEPS);
    const safeIdx =
      selectedWpIndex !== null
        ? Math.min(selectedWpIndex, Math.max(0, prev.waypoints.length - 1))
        : null;
    set({
      mission: prev,
      missionPast: nextPast,
      missionFuture: nextFuture,
      selectedWpIndex: safeIdx
    });
    void get().refreshSpline();
  },

  redo: () => {
    const { missionPast, missionFuture, mission, selectedWpIndex } = get();
    if (missionFuture.length === 0 || !mission) return;
    const [next, ...restFuture] = missionFuture;
    const nextPast = pushHistory(missionPast, mission);
    const safeIdx =
      selectedWpIndex !== null
        ? Math.min(selectedWpIndex, Math.max(0, next.waypoints.length - 1))
        : null;
    set({
      mission: next,
      missionPast: nextPast,
      missionFuture: restFuture,
      selectedWpIndex: safeIdx
    });
    void get().refreshSpline();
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

  setVehicleOverride: (key, val) =>
    set((s) => ({
      vehicleOverrides: { ...s.vehicleOverrides, [key]: val }
    })),

  resetVehicleOverrides: () => set({ vehicleOverrides: {} }),

  saveVehicleDesign: async () => {
    const { vehicle, vehicleOverrides, finLayout } = get();
    if (!vehicle) return;
    set({ savingVehicle: true, error: null });
    try {
      const res = await saraApi.saveVehicle(vehicle.vehicle_id, vehicleOverrides, finLayout);
      set({
        savingVehicle: false,
        vehicle: res.vehicle,
        vehicleOverrides: {},
        finLayout: res.vehicle.fins.layout
      });
    } catch (err) {
      set({
        savingVehicle: false,
        error: err instanceof Error ? err.message : String(err)
      });
    }
  },

  setSelectedWp: (idx, target = "anchor") =>
    set((s) => ({
      selectedWpIndex: idx,
      selectedMarkerIndex: idx !== null ? null : s.selectedMarkerIndex,
      gizmoTarget: target,
      gizmoMode: target === "anchor" ? s.gizmoMode : "translate"
    })),
  setSelectedMarker: (idx) =>
    set((s) => ({
      selectedMarkerIndex: idx,
      selectedWpIndex: idx !== null ? null : s.selectedWpIndex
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
  setAnalyticsOpen: (analyticsOpen) => set({ analyticsOpen }),
  setCodeModalOpen: (codeModalOpen) => set({ codeModalOpen }),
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
      const hasWind = Math.abs(st.windX) > 1e-6 || Math.abs(st.windY) > 1e-6;
      const hasOverrides = Object.keys(st.vehicleOverrides).length > 0;
      const result = await saraApi.simulate({
        mission: st.mission,
        vehicle_id: st.vehicle.vehicle_id,
        fin_layout: st.finLayout,
        vehicle_overrides: hasOverrides ? st.vehicleOverrides : null,
        arena_preset: st.rules.preset_id,
        sensor_suite_id: st.sensorSuiteId,
        perfect_state: st.perfectState,
        strict_literal_table: st.strictLiteralTable,
        current_ned_mps: hasCurrent ? [st.currentX, st.currentY, 0.0] : null,
        enable_waves: st.enableWaves,
        wave_model: st.waveModel,
        significant_wave_height_m: st.significantWaveHeightM,
        wind_ned_mps: hasWind ? [st.windX, st.windY, 0.0] : null,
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
    set({
      liveStreaming: true,
      liveSocket: ws,
      simResult: baseResult,
      frameIndex: 0,
      playing: false,
      error: null
    });

    ws.onopen = () => {
      const hasCurrent = Math.abs(st.currentX) > 1e-6 || Math.abs(st.currentY) > 1e-6;
      const hasWind = Math.abs(st.windX) > 1e-6 || Math.abs(st.windY) > 1e-6;
      const hasOverrides = Object.keys(st.vehicleOverrides).length > 0;
      ws.send(
        JSON.stringify({
          mission: st.mission,
          vehicle_id: st.vehicle!.vehicle_id,
          fin_layout: st.finLayout,
          vehicle_overrides: hasOverrides ? st.vehicleOverrides : null,
          arena_preset: st.rules!.preset_id,
          sensor_suite_id: st.sensorSuiteId,
          perfect_state: st.perfectState,
          strict_literal_table: st.strictLiteralTable,
          current_ned_mps: hasCurrent ? [st.currentX, st.currentY, 0.0] : null,
          enable_waves: st.enableWaves,
          wave_model: st.waveModel,
          significant_wave_height_m: st.significantWaveHeightM,
          wind_ned_mps: hasWind ? [st.windX, st.windY, 0.0] : null,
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

  startHilWatch: () => {
    const st = get();
    st.stopLiveSimulation();
    st.stopHilWatch();
    const ws = saraApi.openHilWatchSocket();
    const hilFrames: TelemetryFrame[] = [];
    set({
      hilWatching: true,
      hilSocket: ws,
      playing: false,
      error: null,
      simResult: {
        run_id: "live_hil_watch",
        mission_id: st.mission?.mission_id ?? "hil",
        mission_type: st.mission?.mission_type ?? "T1",
        vehicle_id: st.vehicle?.vehicle_id ?? "sara_realistic_field",
        fin_layout: st.finLayout,
        metadata: { mode: "live_hil_watch" },
        evaluation: null,
        events: [],
        frames: hilFrames
      },
      frameIndex: 0
    });
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data as string) as {
        type: string;
        frame?: TelemetryFrame;
        mission_id?: string;
        vehicle_id?: string;
      };
      if (msg.type === "reset") {
        hilFrames.length = 0;
        set((curr) => ({
          simResult: curr.simResult
            ? {
                ...curr.simResult,
                mission_id: msg.mission_id ?? curr.simResult.mission_id,
                vehicle_id: msg.vehicle_id ?? curr.simResult.vehicle_id,
                frames: []
              }
            : null,
          frameIndex: 0
        }));
      } else if (msg.type === "frame" && msg.frame) {
        hilFrames.push(msg.frame);
        set((curr) => ({
          simResult: curr.simResult ? { ...curr.simResult, frames: [...hilFrames] } : null,
          frameIndex: hilFrames.length - 1
        }));
      }
    };
    ws.onclose = () => {
      set({ hilWatching: false, hilSocket: null });
    };
    ws.onerror = () => {
      set({ hilWatching: false, hilSocket: null, error: "Live HIL watch WebSocket error." });
    };
  },

  stopHilWatch: () => {
    const ws = get().hilSocket;
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
    set({ hilWatching: false, hilSocket: null });
  },

  runE2Analytics: async () => {
    const st = get();
    if (!st.vehicle || !st.rules) return;
    set({ e2Loading: true, error: null });
    try {
      const hasOverrides = Object.keys(st.vehicleOverrides).length > 0;
      const data = await saraApi.runE2Analytics({
        vehicle_id: st.vehicle.vehicle_id,
        fin_layout: st.finLayout,
        vehicle_overrides: hasOverrides ? st.vehicleOverrides : null,
        water_density_kg_m3: st.rules.arena.water_density_kg_m3
      });
      set({ e2Loading: false, e2Data: data });
    } catch (err) {
      set({ e2Loading: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  runE5Analytics: async (parameters) => {
    const st = get();
    if (!st.mission || !st.vehicle || !st.rules) return;
    set({ e5Loading: true, error: null });
    try {
      const hasOverrides = Object.keys(st.vehicleOverrides).length > 0;
      const data = await saraApi.runE5Analytics({
        mission: st.mission,
        vehicle_id: st.vehicle.vehicle_id,
        fin_layout: st.finLayout,
        vehicle_overrides: hasOverrides ? st.vehicleOverrides : null,
        arena_preset: st.rules.preset_id,
        sensor_suite_id: st.sensorSuiteId,
        perfect_state: st.perfectState,
        parameters,
        seed: st.seed
      });
      set({ e5Loading: false, e5Data: data });
    } catch (err) {
      set({ e5Loading: false, error: err instanceof Error ? err.message : String(err) });
    }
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
