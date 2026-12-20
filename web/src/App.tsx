import { useEffect, useRef } from "react";
import { AnalyticsModal } from "./components/AnalyticsModal";
import { CodeExportModal } from "./components/CodeExportModal";
import {
  AnalyticsIcon,
  DownloadIcon,
  MoveIcon,
  PanelIcon,
  PlayIcon,
  RedoIcon,
  RotateIcon,
  SaveIcon,
  SlidersIcon,
  UndoIcon,
  UploadIcon
} from "./components/Icons";
import { InspectorPanel } from "./components/InspectorPanel";
import { Scene3D } from "./components/Scene3D";
import { TelemetryCharts } from "./components/TelemetryCharts";
import { useEditorStore } from "./store/useEditorStore";
import type { CameraPreset, MissionConfig } from "./types/sara";

function friendlyMissionLabel(id: string): string {
  if (id === "t1_basic_nav") return "T1 · Basic Navigation";
  if (id === "t2_basic_launch") return "T2 · Basic Rocket Launch";
  if (id === "z1a_depth_maneuver") return "Z1-A · 4m Depth Maneuver";
  if (id === "z1b_figure8") return "Z1-B · Buoy Figure-8";
  if (id === "z1_chained_nav") return "Z1 · Chained Depth + Fig-8";
  if (id === "z2_advanced_launch") return "Z2 · Advanced 45° Launch";
  return id;
}

export function App() {
  const bootstrap = useEditorStore((s) => s.bootstrap);
  const presets = useEditorStore((s) => s.presets);
  const mission = useEditorStore((s) => s.mission);
  const error = useEditorStore((s) => s.error);
  const simulating = useEditorStore((s) => s.simulating);
  const liveStreaming = useEditorStore((s) => s.liveStreaming);
  const cameraPreset = useEditorStore((s) => s.cameraPreset);
  const uiMode = useEditorStore((s) => s.uiMode);
  const gizmoMode = useEditorStore((s) => s.gizmoMode);
  const inspectorOpen = useEditorStore((s) => s.inspectorOpen);
  const analyticsOpen = useEditorStore((s) => s.analyticsOpen);
  const canUndo = useEditorStore((s) => s.missionPast.length > 0);
  const canRedo = useEditorStore((s) => s.missionFuture.length > 0);
  const playing = useEditorStore((s) => s.playing);
  const playbackSpeed = useEditorStore((s) => s.playbackSpeed);
  const simResult = useEditorStore((s) => s.simResult);

  const loadMissionPreset = useEditorStore((s) => s.loadMissionPreset);
  const setMission = useEditorStore((s) => s.setMission);
  const saveCurrentMission = useEditorStore((s) => s.saveCurrentMission);
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);
  const setCameraPreset = useEditorStore((s) => s.setCameraPreset);
  const setUiMode = useEditorStore((s) => s.setUiMode);
  const setGizmoMode = useEditorStore((s) => s.setGizmoMode);
  const setInspectorOpen = useEditorStore((s) => s.setInspectorOpen);
  const setAnalyticsOpen = useEditorStore((s) => s.setAnalyticsOpen);
  const runSimulation = useEditorStore((s) => s.runSimulation);
  const setFrameIndex = useEditorStore((s) => s.setFrameIndex);
  const setPlaying = useEditorStore((s) => s.setPlaying);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  // Keyboard shortcuts: Ctrl+Z / Ctrl+Y = Undo/Redo, T/G = Move, R = Rotate AUV at node
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const key = e.key.toLowerCase();
      if (e.ctrlKey || e.metaKey) {
        if (key === "z" && !e.shiftKey) {
          e.preventDefault();
          undo();
        } else if (key === "y" || (key === "z" && e.shiftKey)) {
          e.preventDefault();
          redo();
        }
        return;
      }
      if (e.altKey) return;
      if (key === "t" || key === "g") {
        setGizmoMode("translate");
      } else if (key === "r") {
        setGizmoMode("rotate");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [setGizmoMode, undo, redo]);

  // Wall-clock accurate playback loop driven by actual telemetry frame.time_s (1x == real time)
  useEffect(() => {
    if (!playing || !simResult || simResult.frames.length < 2) return;
    const frames = simResult.frames;
    let rafId = 0;
    let lastWallMs = performance.now();
    let lastKnownIdx = Math.min(useEditorStore.getState().frameIndex, frames.length - 1);
    let simClockS = frames[lastKnownIdx].time_s;

    const tick = (nowMs: number) => {
      const dtWallS = Math.min(0.1, Math.max(0, (nowMs - lastWallMs) / 1000));
      lastWallMs = nowMs;

      const storeIdx = Math.min(useEditorStore.getState().frameIndex, frames.length - 1);
      if (storeIdx !== lastKnownIdx) {
        simClockS = frames[storeIdx].time_s;
        lastKnownIdx = storeIdx;
      }

      simClockS += dtWallS * playbackSpeed;
      const tEnd = frames[frames.length - 1].time_s;
      if (simClockS >= tEnd) {
        setFrameIndex(frames.length - 1);
        setPlaying(false);
        return;
      }

      let idx = lastKnownIdx;
      while (idx + 1 < frames.length && frames[idx + 1].time_s <= simClockS) {
        idx++;
      }
      if (idx !== lastKnownIdx) {
        lastKnownIdx = idx;
        setFrameIndex(idx);
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, playbackSpeed, simResult, setFrameIndex, setPlaying]);

  const handleExportJson = () => {
    if (!mission) return;
    const blob = new Blob([JSON.stringify(mission, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${mission.mission_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportJson = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as MissionConfig;
        setMission(parsed);
      } catch (err) {
        useEditorStore.setState({
          error: `Invalid Mission JSON: ${err instanceof Error ? err.message : String(err)}`
        });
      }
    };
    reader.readAsText(file);
  };

  return (
    <div className="app-canvas-shell">
      {/* Full-bleed edge-to-edge 3D arena canvas */}
      <Scene3D />

      {/* Floating PathPlanner-style top pills */}
      <header className="floating-top-row">
        {/* Top-left: Brand + Mission picker + Primary Run button */}
        <div className="floating-pill glass">
          <div className="brand-mark">
            <span className="brand-dot" />
            <span className="brand-title">SARA</span>
          </div>

          <select
            className="pill-select"
            aria-label="Mission preset"
            value={mission?.mission_id ?? ""}
            onChange={(e) => void loadMissionPreset(e.target.value)}
          >
            {(presets?.missions ?? []).map((id) => (
              <option key={id} value={id}>
                {friendlyMissionLabel(id)}
              </option>
            ))}
          </select>

          <button
            className="btn-run"
            disabled={simulating || liveStreaming}
            onClick={() => void runSimulation()}
          >
            <PlayIcon size={13} />
            {simulating ? "Simulating..." : "Run"}
          </button>

          <span className="divider-v" />

          <button
            className="icon-btn"
            title="Undo edit (Ctrl+Z)"
            disabled={!canUndo}
            onClick={undo}
          >
            <UndoIcon />
          </button>
          <button
            className="icon-btn"
            title="Redo edit (Ctrl+Y)"
            disabled={!canRedo}
            onClick={redo}
          >
            <RedoIcon />
          </button>

          <span className="divider-v" />

          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleImportJson(f);
              e.target.value = "";
            }}
          />
          <button
            className="icon-btn"
            title="Import Mission JSON"
            onClick={() => fileInputRef.current?.click()}
          >
            <UploadIcon />
          </button>
          <button className="icon-btn" title="Export Mission JSON" onClick={handleExportJson}>
            <DownloadIcon />
          </button>
          <button
            className="icon-btn"
            title="Save Mission Preset"
            onClick={() => void saveCurrentMission()}
          >
            <SaveIcon />
          </button>
        </div>

        {/* Top-center: Move/Rotate gizmo pill + Basic/Advanced mode toggle */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, pointerEvents: "auto" }}>
          <div className="floating-pill glass" style={{ padding: 4 }}>
            <div className="segmented" style={{ border: "none", background: "transparent", padding: 0 }}>
              <button
                className={gizmoMode === "translate" ? "seg-btn active" : "seg-btn"}
                title="Move waypoint position (Shortcut: T)"
                onClick={() => setGizmoMode("translate")}
                style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
              >
                <MoveIcon size={12} />
                Move
              </button>
              <button
                className={gizmoMode === "rotate" ? "seg-btn active" : "seg-btn"}
                title="Rotate AUV heading & pitch at node (Shortcut: R)"
                onClick={() => setGizmoMode("rotate")}
                style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
              >
                <RotateIcon size={12} />
                Rotate
              </button>
            </div>
          </div>

          <div className="floating-pill glass" style={{ padding: 4 }}>
            <div className="segmented" style={{ border: "none", background: "transparent", padding: 0 }}>
              <button
                className={uiMode === "basic" ? "seg-btn active" : "seg-btn"}
                onClick={() => setUiMode("basic")}
              >
                Basic
              </button>
              <button
                className={uiMode === "advanced" ? "seg-btn active" : "seg-btn"}
                onClick={() => setUiMode("advanced")}
                style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
              >
                <SlidersIcon size={12} />
                Advanced
              </button>
            </div>
          </div>
        </div>

        {/* Top-right: Minimal camera presets + panel collapse toggle */}
        <div className="floating-pill glass" style={{ padding: "4px 6px" }}>
          <div className="segmented" style={{ border: "none", background: "transparent", padding: 0 }}>
            {(
              [
                ["orbit", "3D"],
                ["top", "Top"],
                ["side", "Side"],
                ["front", "Front"]
              ] as Array<[CameraPreset, string]>
            ).map(([preset, label]) => (
              <button
                key={preset}
                className={cameraPreset === preset ? "seg-btn active" : "seg-btn"}
                onClick={() => setCameraPreset(preset)}
              >
                {label}
              </button>
            ))}
          </div>
          <span className="divider-v" />
          {uiMode === "advanced" && (
            <button
              className={analyticsOpen ? "icon-btn active" : "icon-btn"}
              title="TEKNOFEST E2 (3-DOF) & E5 Sensitivity Analytics"
              onClick={() => setAnalyticsOpen(!analyticsOpen)}
            >
              <AnalyticsIcon />
            </button>
          )}
          <button
            className={inspectorOpen ? "icon-btn active" : "icon-btn"}
            title={inspectorOpen ? "Hide panel" : "Show panel"}
            onClick={() => setInspectorOpen(!inspectorOpen)}
          >
            <PanelIcon />
          </button>
        </div>
      </header>

      {error && <div className="error-toast">{error}</div>}

      {/* Right floating collapsible PathPlanner drawer */}
      <InspectorPanel />

      {/* Bottom floating playback pill + on-demand telemetry chart drawer */}
      <TelemetryCharts />

      {/* On-demand E2 & E5 Analytics modal */}
      <AnalyticsModal />

      {/* On-demand Python / C++ Named Command Code Export modal */}
      <CodeExportModal />
    </div>
  );
}

export default App;
