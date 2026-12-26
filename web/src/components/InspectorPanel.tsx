import { useState } from "react";
import { useEditorStore } from "../store/useEditorStore";
import type { EventMarker, FinLayout, TurnDirection, WaveModel } from "../types/sara";
import {
  AnalyticsIcon,
  ChevronIcon,
  CloseIcon,
  CodeIcon,
  LockIcon,
  MoveIcon,
  PlusIcon,
  ResetIcon,
  RotateIcon,
  SaveIcon,
  TrashIcon,
  UnlockIcon,
  UploadIcon
} from "./Icons";
import { markerAccentColor, sampleSplineNedAtS } from "./Scene3D";

function ToggleSwitch({
  label,
  checked,
  dotColor,
  onChange
}: {
  label: string;
  checked: boolean;
  dotColor?: string;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="toggle-row">
      <span>
        {dotColor && <span className="color-dot" style={{ background: dotColor }} />}
        {label}
      </span>
      <span className="toggle-switch">
        <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
        <span className="toggle-track" />
      </span>
    </label>
  );
}

function AccordionCard({
  title,
  badge,
  defaultOpen = false,
  action,
  children
}: {
  title: string;
  badge?: string;
  defaultOpen?: boolean;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="section-card">
      <div style={{ display: "flex", alignItems: "center" }}>
        <button className="section-header" onClick={() => setOpen((v) => !v)}>
          <span>{title}</span>
          <span className="section-header-right">
            {badge && <span>{badge}</span>}
            <ChevronIcon open={open} />
          </span>
        </button>
        {action && <div style={{ paddingRight: 10 }}>{action}</div>}
      </div>
      {open && <div className="section-body">{children}</div>}
    </div>
  );
}

function waypointFriendlyName(idx: number, total: number): string {
  if (idx === 0) return "Start";
  if (idx === total - 1) return "Finish";
  return `Waypoint ${idx}`;
}

function parseParamInput(raw: string): unknown {
  const trimmed = raw.trim();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (trimmed !== "" && !Number.isNaN(Number(trimmed))) return Number(trimmed);
  return raw;
}

export function InspectorPanel() {
  const [mappingId, setMappingId] = useState<string>("default_sd_mapping");
  const [newParamKey, setNewParamKey] = useState<string>("");
  const [newParamVal, setNewParamVal] = useState<string>("");

  const uiMode = useEditorStore((s) => s.uiMode);
  const inspectorOpen = useEditorStore((s) => s.inspectorOpen);
  const presets = useEditorStore((s) => s.presets);
  const rules = useEditorStore((s) => s.rules);
  const vehicle = useEditorStore((s) => s.vehicle);
  const vehicleOverrides = useEditorStore((s) => s.vehicleOverrides);
  const savingVehicle = useEditorStore((s) => s.savingVehicle);
  const mission = useEditorStore((s) => s.mission);
  const splineEval = useEditorStore((s) => s.splineEval);
  const selectedIdx = useEditorStore((s) => s.selectedWpIndex);
  const selectedMarkerIdx = useEditorStore((s) => s.selectedMarkerIndex);
  const gizmoTarget = useEditorStore((s) => s.gizmoTarget);
  const gizmoMode = useEditorStore((s) => s.gizmoMode);
  const lockedWaypoints = useEditorStore((s) => s.lockedWaypoints);

  const sensorSuiteId = useEditorStore((s) => s.sensorSuiteId);
  const finLayout = useEditorStore((s) => s.finLayout);
  const perfectState = useEditorStore((s) => s.perfectState);
  const strictLiteralTable = useEditorStore((s) => s.strictLiteralTable);
  const currentX = useEditorStore((s) => s.currentX);
  const currentY = useEditorStore((s) => s.currentY);
  const enableWaves = useEditorStore((s) => s.enableWaves);
  const waveModel = useEditorStore((s) => s.waveModel);
  const significantWaveHeightM = useEditorStore((s) => s.significantWaveHeightM);
  const windX = useEditorStore((s) => s.windX);
  const windY = useEditorStore((s) => s.windY);
  const seed = useEditorStore((s) => s.seed);
  const simulating = useEditorStore((s) => s.simulating);
  const liveStreaming = useEditorStore((s) => s.liveStreaming);
  const hilWatching = useEditorStore((s) => s.hilWatching);
  const customCadFilename = useEditorStore((s) => s.customCadFilename);
  const customCadSummary = useEditorStore((s) => s.customCadSummary);
  const simResult = useEditorStore((s) => s.simResult);
  const realLog = useEditorStore((s) => s.realLog);

  const showPlanned = useEditorStore((s) => s.showPlanned);
  const showSilTrue = useEditorStore((s) => s.showSilTrue);
  const showSilEst = useEditorStore((s) => s.showSilEst);
  const showRealLog = useEditorStore((s) => s.showRealLog);
  const showOverlays = useEditorStore((s) => s.showOverlays);
  const showHandles = useEditorStore((s) => s.showHandles);
  const showGhostAuvs = useEditorStore((s) => s.showGhostAuvs);
  const showMarkers = useEditorStore((s) => s.showMarkers);

  const setUiMode = useEditorStore((s) => s.setUiMode);
  const setAnalyticsOpen = useEditorStore((s) => s.setAnalyticsOpen);
  const setCodeModalOpen = useEditorStore((s) => s.setCodeModalOpen);
  const loadArenaPreset = useEditorStore((s) => s.loadArenaPreset);
  const loadVehiclePreset = useEditorStore((s) => s.loadVehiclePreset);
  const importCadStl = useEditorStore((s) => s.importCadStl);
  const clearCadStl = useEditorStore((s) => s.clearCadStl);
  const setVehicleOverride = useEditorStore((s) => s.setVehicleOverride);
  const resetVehicleOverrides = useEditorStore((s) => s.resetVehicleOverrides);
  const saveVehicleDesign = useEditorStore((s) => s.saveVehicleDesign);
  const setSelectedWp = useEditorStore((s) => s.setSelectedWp);
  const setSelectedMarker = useEditorStore((s) => s.setSelectedMarker);
  const setGizmoMode = useEditorStore((s) => s.setGizmoMode);
  const toggleWaypointLock = useEditorStore((s) => s.toggleWaypointLock);
  const updateWaypoint = useEditorStore((s) => s.updateWaypoint);
  const addWaypointAfter = useEditorStore((s) => s.addWaypointAfter);
  const deleteWaypoint = useEditorStore((s) => s.deleteWaypoint);
  const addEventMarker = useEditorStore((s) => s.addEventMarker);
  const updateEventMarker = useEditorStore((s) => s.updateEventMarker);
  const deleteEventMarker = useEditorStore((s) => s.deleteEventMarker);
  const mirrorTurnDirection = useEditorStore((s) => s.mirrorTurnDirection);
  const setSimParam = useEditorStore((s) => s.setSimParam);
  const toggleLayer = useEditorStore((s) => s.toggleLayer);
  const runSimulation = useEditorStore((s) => s.runSimulation);
  const startLiveSimulation = useEditorStore((s) => s.startLiveSimulation);
  const stopLiveSimulation = useEditorStore((s) => s.stopLiveSimulation);
  const startHilWatch = useEditorStore((s) => s.startHilWatch);
  const stopHilWatch = useEditorStore((s) => s.stopHilWatch);
  const importRealCsv = useEditorStore((s) => s.importRealCsv);
  const clearRealLog = useEditorStore((s) => s.clearRealLog);

  if (!mission || !inspectorOpen) return null;
  const ev = simResult?.evaluation ?? null;
  const isAdvanced = uiMode === "advanced";
  const maxSplineS = Math.max(1, splineEval?.total_length_m ?? 60);

  const switchMarkerTriggerMode = (
    idx: number,
    mk: EventMarker,
    nextMode: EventMarker["trigger_mode"]
  ) => {
    const pts = splineEval?.points ?? [];
    const fallbackCenter =
      mk.center_ned_m ?? sampleSplineNedAtS(pts, mk.arc_length_m ?? maxSplineS * 0.45);
    if (nextMode === "arc_length") {
      updateEventMarker(idx, {
        trigger_mode: "arc_length",
        arc_length_m: mk.arc_length_m ?? Number((maxSplineS * 0.45).toFixed(1))
      });
    } else if (nextMode === "sphere") {
      updateEventMarker(idx, {
        trigger_mode: "sphere",
        center_ned_m: [
          Number(fallbackCenter[0].toFixed(2)),
          Number(fallbackCenter[1].toFixed(2)),
          Number(fallbackCenter[2].toFixed(2))
        ],
        radius_m: mk.radius_m ?? 1.8
      });
    } else {
      updateEventMarker(idx, {
        trigger_mode: "plane",
        center_ned_m: [
          Number(fallbackCenter[0].toFixed(2)),
          Number(fallbackCenter[1].toFixed(2)),
          Number(fallbackCenter[2].toFixed(2))
        ],
        plane_normal_ned: mk.plane_normal_ned ?? [1, 0, 0]
      });
    }
  };

  const markersTree = (
    <div className="wp-tree">
      {mission.event_markers.length === 0 && (
        <div style={{ fontSize: 12, color: "var(--muted)", padding: "2px 0" }}>
          No markers yet. Click <strong>+</strong> to drop a custom command marker onto the 3D path.
        </div>
      )}
      {mission.event_markers.map((mk, idx) => {
        const isSel = idx === selectedMarkerIdx;
        const accent = markerAccentColor(mk);
        const cmdLabel = (mk.command_name || mk.name || "marker").trim();
        const trigLabel =
          mk.trigger_mode === "arc_length"
            ? `s = ${(mk.arc_length_m ?? 0).toFixed(1)} m`
            : mk.trigger_mode === "sphere"
              ? `3D Zone r=${(mk.radius_m ?? 1.5).toFixed(1)}m`
              : `Gate x=${(mk.center_ned_m?.[0] ?? 0).toFixed(1)}m`;

        const updateParam = (key: string, val: unknown) => {
          updateEventMarker(idx, { params: { ...mk.params, [key]: val } });
        };
        const removeParam = (key: string) => {
          const next = { ...mk.params };
          delete next[key];
          updateEventMarker(idx, { params: next });
        };

        return (
          <div key={idx} className={isSel ? "wp-card selected" : "wp-card"}>
            <div
              className="wp-row"
              onClick={() => setSelectedMarker(isSel ? null : idx)}
            >
              <div className="wp-row-main">
                <span
                  className="wp-badge"
                  style={{ background: `${accent}26`, color: accent, border: `1px solid ${accent}66` }}
                >
                  ★
                </span>
                <div className="wp-title-col">
                  <span className="wp-name">{cmdLabel}</span>
                  <span className="wp-coords">
                    {mk.event_type} · {trigLabel}
                  </span>
                </div>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 2 }}>
                <button
                  className="icon-btn-xs"
                  title="Remove marker"
                  onClick={(e) => {
                    e.stopPropagation();
                    deleteEventMarker(idx);
                  }}
                >
                  <TrashIcon />
                </button>
                <ChevronIcon size={13} open={isSel} />
              </div>
            </div>

            {isSel && (
              <div className="wp-editor-body">
                <div style={{ display: "flex", alignItems: "flex-end", gap: 6 }}>
                  <label className="field-label" style={{ flex: 1 }}>
                    Command / Function Name
                    <input
                      className="field-input"
                      type="text"
                      placeholder="e.g. deploy_beacon"
                      value={mk.command_name ?? mk.name}
                      onChange={(e) =>
                        updateEventMarker(idx, {
                          name: e.target.value,
                          command_name: e.target.value
                        })
                      }
                    />
                  </label>
                  <div style={{ display: "flex", gap: 3, paddingBottom: 6 }} title="Marker color">
                    {["#ec4899", "#22d3ee", "#a855f7", "#f97316", "#10b981", "#fbbf24"].map(
                      (swatch) => (
                        <button
                          key={swatch}
                          type="button"
                          onClick={() => updateEventMarker(idx, { color: swatch })}
                          style={{
                            width: 14,
                            height: 14,
                            borderRadius: "50%",
                            border: accent === swatch ? "2px solid #ffffff" : "1px solid rgba(255,255,255,0.22)",
                            background: swatch,
                            cursor: "pointer",
                            padding: 0
                          }}
                          title={`Set marker color ${swatch}`}
                        />
                      )
                    )}
                  </div>
                </div>

                <label className="field-label">
                  Action Type
                  <select
                    className="field-select"
                    value={mk.event_type}
                    onChange={(e) => {
                      const nextType = e.target.value as EventMarker["event_type"];
                      const nextParams = { ...mk.params };
                      if (nextType === "SET_SPEED" && nextParams.speed_mps === undefined) {
                        nextParams.speed_mps = 1.6;
                      } else if (nextType === "HOLD_DEPTH" && nextParams.depth_m === undefined) {
                        nextParams.depth_m = 2.5;
                      } else if (
                        nextType === "START_LAUNCH_ASCENT" &&
                        nextParams.target_pitch_deg === undefined
                      ) {
                        nextParams.target_pitch_deg = 30.0;
                        nextParams.ascent_speed_mps = 2.6;
                      }
                      updateEventMarker(idx, { event_type: nextType, params: nextParams });
                    }}
                  >
                    <option value="CUSTOM">CUSTOM (External Function)</option>
                    <option value="SET_SPEED">SET_SPEED (Override Surge)</option>
                    <option value="HOLD_DEPTH">HOLD_DEPTH (Override Depth)</option>
                    <option value="START_LAUNCH_ASCENT">START_LAUNCH_ASCENT</option>
                    <option value="OPEN_HATCH">OPEN_HATCH</option>
                    <option value="RELEASE_ROCKET">RELEASE_ROCKET</option>
                    <option value="LOG_TAG">LOG_TAG (Telemetry Event)</option>
                    <option value="MISSION_STOP">MISSION_STOP (Safe Shutdown)</option>
                  </select>
                </label>

                {/* Trigger Mode selector */}
                <div className="segmented block">
                  {(
                    [
                      ["arc_length", "Path s"],
                      ["sphere", "3D Zone"],
                      ["plane", "Gate"]
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      className={mk.trigger_mode === mode ? "seg-btn active" : "seg-btn"}
                      onClick={() => switchMarkerTriggerMode(idx, mk, mode)}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {mk.trigger_mode === "arc_length" && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    <div className="field-inline" style={{ fontSize: 11 }}>
                      <span>Path Position s (drag pin in 3D)</span>
                      <span style={{ fontVariantNumeric: "tabular-nums" }}>
                        {(mk.arc_length_m ?? 0).toFixed(1)} / {maxSplineS.toFixed(1)} m
                      </span>
                    </div>
                    <input
                      className="path-slider"
                      type="range"
                      min={0}
                      max={Number(maxSplineS.toFixed(1))}
                      step={0.2}
                      value={mk.arc_length_m ?? 0}
                      onChange={(e) =>
                        updateEventMarker(idx, { arc_length_m: Number(e.target.value) })
                      }
                    />
                  </div>
                )}

                {(mk.trigger_mode === "sphere" || mk.trigger_mode === "plane") && (() => {
                  const c = mk.center_ned_m ?? [10, 0, 2];
                  return (
                    <div className="field-grid-2">
                      <label className="field-label">
                        Center X (m)
                        <input
                          className="field-input"
                          type="number"
                          step="0.5"
                          value={c[0]}
                          onChange={(e) =>
                            updateEventMarker(idx, {
                              center_ned_m: [Number(e.target.value), c[1], c[2]]
                            })
                          }
                        />
                      </label>
                      <label className="field-label">
                        Center Y (m)
                        <input
                          className="field-input"
                          type="number"
                          step="0.5"
                          value={c[1]}
                          onChange={(e) =>
                            updateEventMarker(idx, {
                              center_ned_m: [c[0], Number(e.target.value), c[2]]
                            })
                          }
                        />
                      </label>
                      <label className="field-label">
                        Depth Z (m)
                        <input
                          className="field-input"
                          type="number"
                          step="0.2"
                          min="0"
                          value={c[2]}
                          onChange={(e) =>
                            updateEventMarker(idx, {
                              center_ned_m: [c[0], c[1], Math.max(0, Number(e.target.value))]
                            })
                          }
                        />
                      </label>
                      {mk.trigger_mode === "sphere" ? (
                        <label className="field-label">
                          Radius (m)
                          <input
                            className="field-input"
                            type="number"
                            step="0.2"
                            min="0.3"
                            value={mk.radius_m ?? 1.8}
                            onChange={(e) =>
                              updateEventMarker(idx, {
                                radius_m: Math.max(0.3, Number(e.target.value))
                              })
                            }
                          />
                        </label>
                      ) : (
                        <label className="field-label">
                          Gate Direction
                          <select
                            className="field-select"
                            value={(mk.plane_normal_ned ?? [1, 0, 0]).join(",")}
                            onChange={(e) => {
                              const parts = e.target.value.split(",").map(Number) as [
                                number,
                                number,
                                number
                              ];
                              updateEventMarker(idx, { plane_normal_ned: parts });
                            }}
                          >
                            <option value="1,0,0">+X (Outbound)</option>
                            <option value="-1,0,0">-X (Return)</option>
                            <option value="0,1,0">+Y (Starboard)</option>
                            <option value="0,-1,0">-Y (Port)</option>
                          </select>
                        </label>
                      )}
                    </div>
                  );
                })()}

                {/* Smart typed controls for built-in action params */}
                {mk.event_type === "SET_SPEED" && (
                  <label className="field-label">
                    Target Speed (m/s)
                    <input
                      className="field-input"
                      type="number"
                      step="0.1"
                      min="0.5"
                      max="3.0"
                      value={Number(mk.params.speed_mps ?? 1.6)}
                      onChange={(e) => updateParam("speed_mps", Number(e.target.value))}
                    />
                  </label>
                )}
                {mk.event_type === "HOLD_DEPTH" && (
                  <label className="field-label">
                    Hold Depth (m)
                    <input
                      className="field-input"
                      type="number"
                      step="0.1"
                      min="0.2"
                      max="6.0"
                      value={Number(mk.params.depth_m ?? 2.0)}
                      onChange={(e) => updateParam("depth_m", Number(e.target.value))}
                    />
                  </label>
                )}
                {mk.event_type === "START_LAUNCH_ASCENT" && (
                  <div className="field-grid-2">
                    <label className="field-label">
                      Launch Pitch (°)
                      <input
                        className="field-input"
                        type="number"
                        step="1"
                        min="15"
                        max="60"
                        value={Number(mk.params.target_pitch_deg ?? 30)}
                        onChange={(e) => updateParam("target_pitch_deg", Number(e.target.value))}
                      />
                    </label>
                    <label className="field-label">
                      Ascent Speed (m/s)
                      <input
                        className="field-input"
                        type="number"
                        step="0.1"
                        min="1.2"
                        max="3.0"
                        value={Number(mk.params.ascent_speed_mps ?? 2.6)}
                        onChange={(e) => updateParam("ascent_speed_mps", Number(e.target.value))}
                      />
                    </label>
                  </div>
                )}

                {/* Arbitrary custom Key-Value Parameters passed straight to your external function */}
                <div style={{ display: "flex", flexDirection: "column", gap: 5, marginTop: 2 }}>
                  <span style={{ fontSize: 11, color: "var(--muted)" }}>
                    Parameters passed to function (<code>ctx.params</code>)
                  </span>
                  {Object.entries(mk.params).map(([k, v]) => (
                    <div key={k} className="kv-row">
                      <code className="kv-key">{k}</code>
                      <input
                        className="field-input"
                        style={{ padding: "4px 7px", fontSize: 11.5 }}
                        value={String(v)}
                        onChange={(e) => updateParam(k, parseParamInput(e.target.value))}
                      />
                      <button
                        className="icon-btn-xs"
                        title={`Remove ${k}`}
                        onClick={() => removeParam(k)}
                      >
                        <CloseIcon size={12} />
                      </button>
                    </div>
                  ))}
                  <div className="kv-row">
                    <input
                      className="field-input"
                      style={{ padding: "4px 7px", fontSize: 11.5 }}
                      placeholder="key (e.g. pwm)"
                      value={newParamKey}
                      onChange={(e) => setNewParamKey(e.target.value)}
                    />
                    <input
                      className="field-input"
                      style={{ padding: "4px 7px", fontSize: 11.5 }}
                      placeholder="value"
                      value={newParamVal}
                      onChange={(e) => setNewParamVal(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          const key = newParamKey.trim();
                          if (!key) return;
                          updateParam(key, parseParamInput(newParamVal));
                          setNewParamKey("");
                          setNewParamVal("");
                        }
                      }}
                    />
                    <button
                      className="icon-btn-xs"
                      title="Add parameter"
                      onClick={() => {
                        const key = newParamKey.trim();
                        if (!key) return;
                        updateParam(key, parseParamInput(newParamVal));
                        setNewParamKey("");
                        setNewParamVal("");
                      }}
                    >
                      <PlusIcon size={12} />
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        );
      })}

      <button
        className="btn-soft"
        style={{ width: "100%", marginTop: 4 }}
        onClick={() => setCodeModalOpen(true)}
      >
        <CodeIcon size={13} /> Export Python / C++ Command Stubs
      </button>
    </div>
  );

  const waypointsTree = (
    <div className="wp-tree">
      {mission.waypoints.map((w, idx) => {
        const isSel = idx === selectedIdx;
        const isLocked = Boolean(lockedWaypoints[idx]);
        return (
          <div key={idx} className={isSel ? "wp-card selected" : "wp-card"}>
            <div
              className="wp-row"
              onClick={() => setSelectedWp(isSel ? null : idx, "anchor")}
            >
              <div className="wp-row-main">
                <span className="wp-badge">{idx}</span>
                <div className="wp-title-col">
                  <span className="wp-name">
                    {waypointFriendlyName(idx, mission.waypoints.length)}
                  </span>
                  <span className="wp-coords">
                    {w.x_m.toFixed(1)}m · {w.y_m.toFixed(1)}m · depth {w.z_m.toFixed(1)}m
                  </span>
                </div>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 2 }}>
                <button
                  className={isLocked ? "icon-btn-xs locked" : "icon-btn-xs"}
                  title={isLocked ? "Unlock waypoint" : "Lock waypoint"}
                  onClick={(e) => {
                    e.stopPropagation();
                    toggleWaypointLock(idx);
                  }}
                >
                  {isLocked ? <LockIcon /> : <UnlockIcon />}
                </button>
                <ChevronIcon size={13} open={isSel} />
              </div>
            </div>

            {isSel && (
              <div className="wp-editor-body">
                {isLocked ? (
                  <div className="field-inline" style={{ fontSize: 11.5 }}>
                    <span>Locked to prevent accidental edits.</span>
                    <button className="link-btn" onClick={() => toggleWaypointLock(idx)}>
                      Unlock
                    </button>
                  </div>
                ) : (
                  <>
                    {/* 3D Gizmo Move vs. Rotate switcher right inside the node card */}
                    <div className="segmented block">
                      <button
                        className={
                          gizmoTarget === "anchor" && gizmoMode === "translate"
                            ? "seg-btn active"
                            : "seg-btn"
                        }
                        style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", gap: 5 }}
                        onClick={() => setGizmoMode("translate")}
                      >
                        <MoveIcon size={12} /> Move (T)
                      </button>
                      <button
                        className={
                          gizmoTarget === "anchor" && gizmoMode === "rotate"
                            ? "seg-btn active"
                            : "seg-btn"
                        }
                        style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", gap: 5 }}
                        onClick={() => setGizmoMode("rotate")}
                      >
                        <RotateIcon size={12} /> Rotate (R)
                      </button>
                    </div>

                    {/* Essential 3D position, orientation (heading/pitch) & speed */}
                    <div className="field-grid-2">
                      <label className="field-label">
                        Forward X (m)
                        <input
                          className="field-input"
                          type="number"
                          step="0.5"
                          value={w.x_m}
                          onChange={(e) => updateWaypoint(idx, { x_m: Number(e.target.value) })}
                        />
                      </label>
                      <label className="field-label">
                        Lateral Y (m)
                        <input
                          className="field-input"
                          type="number"
                          step="0.5"
                          value={w.y_m}
                          onChange={(e) => updateWaypoint(idx, { y_m: Number(e.target.value) })}
                        />
                      </label>
                      <label className="field-label">
                        Depth Z (m)
                        <input
                          className="field-input"
                          type="number"
                          step="0.1"
                          min="0"
                          value={w.z_m}
                          onChange={(e) =>
                            updateWaypoint(idx, { z_m: Math.max(0, Number(e.target.value)) })
                          }
                        />
                      </label>
                      <label className="field-label">
                        Speed (m/s)
                        <input
                          className="field-input"
                          type="number"
                          step="0.1"
                          min="0.5"
                          max="3.0"
                          value={w.target_speed_mps}
                          onChange={(e) =>
                            updateWaypoint(idx, { target_speed_mps: Number(e.target.value) })
                          }
                        />
                      </label>
                      <label className="field-label">
                        Heading / Yaw (°)
                        <input
                          className="field-input"
                          type="number"
                          step="5"
                          value={w.heading_deg}
                          onChange={(e) =>
                            updateWaypoint(idx, { heading_deg: Number(e.target.value) })
                          }
                        />
                      </label>
                      <label className="field-label">
                        Pitch Nose-Up (°)
                        <input
                          className="field-input"
                          type="number"
                          step="2"
                          min="-85"
                          max="85"
                          value={w.pitch_deg}
                          onChange={(e) =>
                            updateWaypoint(idx, {
                              pitch_deg: Math.max(-85, Math.min(85, Number(e.target.value)))
                            })
                          }
                        />
                      </label>
                    </div>

                    {/* Advanced-only 3D Bezier tangent handle scales & handle selection */}
                    {isAdvanced && (
                      <>
                        <div className="segmented block" style={{ marginTop: 2 }}>
                          {(
                            [
                              ["anchor", "AUV Node"],
                              ["handleIn", "In Handle"],
                              ["handleOut", "Out Handle"]
                            ] as const
                          ).map(([target, label]) => (
                            <button
                              key={target}
                              className={gizmoTarget === target ? "seg-btn active" : "seg-btn"}
                              onClick={() => setSelectedWp(idx, target)}
                            >
                              {label}
                            </button>
                          ))}
                        </div>
                        <div className="field-grid-2">
                          <label className="field-label">
                            In Tangent (m)
                            <input
                              className="field-input"
                              type="number"
                              step="0.5"
                              min="0.5"
                              value={w.tangent_in_scale_m}
                              onChange={(e) =>
                                updateWaypoint(idx, {
                                  tangent_in_scale_m: Math.max(0.5, Number(e.target.value))
                                })
                              }
                            />
                          </label>
                          <label className="field-label">
                            Out Tangent (m)
                            <input
                              className="field-input"
                              type="number"
                              step="0.5"
                              min="0.5"
                              value={w.tangent_out_scale_m}
                              onChange={(e) =>
                                updateWaypoint(idx, {
                                  tangent_out_scale_m: Math.max(0.5, Number(e.target.value))
                                })
                              }
                            />
                          </label>
                        </div>
                      </>
                    )}

                    {/* Quick waypoint row actions */}
                    <div style={{ display: "flex", justifyContent: "space-between", gap: 6, marginTop: 2 }}>
                      <button
                        className="btn-soft"
                        style={{ flex: 1 }}
                        onClick={() => addWaypointAfter(idx)}
                      >
                        <PlusIcon /> Insert After
                      </button>
                      {mission.waypoints.length > 2 && (
                        <button
                          className="btn-danger-ghost"
                          onClick={() => deleteWaypoint(idx)}
                          title="Delete waypoint"
                        >
                          <TrashIcon />
                        </button>
                      )}
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );

  return (
    <aside className={`floating-drawer glass ${isAdvanced ? "advanced" : ""}`}>
      <div className="drawer-scroll">
        {/* Clean 1-line Path Status Pill */}
        {splineEval && (
          <div className={`status-pill ${splineEval.feasible ? "ok" : "err"}`}>
            <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="status-dot" />
              {splineEval.feasible
                ? "Path Ready"
                : `${splineEval.violation_count} Constraint Warning${splineEval.violation_count > 1 ? "s" : ""}`}
            </span>
            <span style={{ fontVariantNumeric: "tabular-nums", opacity: 0.9 }}>
              {splineEval.total_length_m.toFixed(1)} m
            </span>
          </div>
        )}

        {/* BASIC MODE — Calm, focused PathPlanner workflow */}
        {!isAdvanced && (
          <>
            {/* Quick Mission Controls */}
            <div className="section-card">
              <div className="section-body" style={{ paddingTop: 12 }}>
                {mission.mission_type === "T1" && (
                  <div className="field-inline">
                    <span>Turn Direction</span>
                    <div className="segmented">
                      {(["port", "starboard"] as TurnDirection[]).map((dir) => (
                        <button
                          key={dir}
                          className={mission.turn_direction === dir ? "seg-btn active" : "seg-btn"}
                          onClick={() => void mirrorTurnDirection(dir)}
                        >
                          {dir === "port" ? "Port" : "Starboard"}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                <ToggleSwitch
                  label="Competition Zones"
                  checked={showOverlays}
                  onChange={() => toggleLayer("showOverlays")}
                />
                <ToggleSwitch
                  label="AUV Preview at Nodes"
                  checked={showGhostAuvs}
                  onChange={() => toggleLayer("showGhostAuvs")}
                />
              </div>
            </div>

            {/* Expandable Waypoints Tree */}
            <AccordionCard
              title="Waypoints"
              badge={`${mission.waypoints.length}`}
              defaultOpen
              action={
                <button
                  className="icon-btn-xs"
                  title="Add waypoint"
                  onClick={() => addWaypointAfter(selectedIdx ?? mission.waypoints.length - 1)}
                >
                  <PlusIcon />
                </button>
              }
            >
              {waypointsTree}
            </AccordionCard>

            {/* Custom Markers & Named Commands right in Basic Mode */}
            <AccordionCard
              title="Markers & Commands"
              badge={`${mission.event_markers.length}`}
              action={
                <button
                  className="icon-btn-xs"
                  title="Add custom command marker"
                  onClick={addEventMarker}
                >
                  <PlusIcon />
                </button>
              }
            >
              {markersTree}
            </AccordionCard>

            {/* Compact Score Hero (only after simulation runs) */}
            {ev && (
              <div className="score-hero">
                <div className="score-hero-top">
                  <span className="score-big">
                    {ev.total_score}
                    <span style={{ fontSize: 13, color: "var(--muted)", fontWeight: 500 }}>
                      {" "}
                      / {ev.max_score}
                    </span>
                  </span>
                  <span className={`score-tag ${ev.passed ? "pass" : "fail"}`}>
                    {ev.passed ? "PASS" : "FAIL"} · {ev.scored_duration_s.toFixed(1)}s
                  </span>
                </div>
                <button className="link-btn" onClick={() => setUiMode("advanced")}>
                  Inspect detailed scorecard &amp; tuning →
                </button>
              </div>
            )}
          </>
        )}

        {/* ADVANCED MODE — Every setting cleanly organized in collapsible accordions */}
        {isAdvanced && (
          <>
            {/* Feasibility violations list (only when warnings exist) */}
            {splineEval && splineEval.violations.length > 0 && (
              <AccordionCard
                title="Path Violations"
                badge={`${splineEval.violations.length}`}
                defaultOpen
              >
                {splineEval.violations.slice(0, 6).map((v, i) => (
                  <div key={i} className="viol-item">
                    s={v.s_m.toFixed(1)}m [{v.kind}]: {v.message}
                  </div>
                ))}
              </AccordionCard>
            )}

            {/* 1. Waypoints & 3D Tangents */}
            <AccordionCard
              title="Waypoints & 3D Tangents"
              badge={`${mission.waypoints.length}`}
              defaultOpen
              action={
                <button
                  className="icon-btn-xs"
                  title="Add waypoint"
                  onClick={() => addWaypointAfter(selectedIdx ?? mission.waypoints.length - 1)}
                >
                  <PlusIcon />
                </button>
              }
            >
              {mission.mission_type === "T1" && (
                <div className="field-inline">
                  <span>Turn Direction (Rule 4.2.1)</span>
                  <div className="segmented">
                    {(["port", "starboard"] as TurnDirection[]).map((dir) => (
                      <button
                        key={dir}
                        className={mission.turn_direction === dir ? "seg-btn active" : "seg-btn"}
                        onClick={() => void mirrorTurnDirection(dir)}
                      >
                        {dir}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {waypointsTree}
            </AccordionCard>

            {/* 2. Custom Markers & Named Commands */}
            <AccordionCard
              title="Markers & Commands"
              badge={`${mission.event_markers.length}`}
              action={
                <button
                  className="icon-btn-xs"
                  title="Add custom command marker"
                  onClick={addEventMarker}
                >
                  <PlusIcon />
                </button>
              }
            >
              {markersTree}
            </AccordionCard>

            {/* 3. Physics, Sensors & Environment */}
            <AccordionCard title="Physics & SIL Settings" badge={`${finLayout}-fins`}>
              <label className="field-label">
                Vehicle Profile
                <select
                  className="field-select"
                  value={vehicle?.vehicle_id ?? ""}
                  onChange={(e) => void loadVehiclePreset(e.target.value)}
                >
                  {(presets?.vehicles ?? []).map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-label">
                Sensor Suite
                <select
                  className="field-select"
                  value={sensorSuiteId}
                  onChange={(e) => setSimParam("sensorSuiteId", e.target.value)}
                >
                  {(presets?.sensors ?? []).map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-label">
                Arena Preset
                <select
                  className="field-select"
                  value={rules?.preset_id ?? ""}
                  onChange={(e) => void loadArenaPreset(e.target.value)}
                >
                  {(presets?.rules ?? []).map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>
              </label>

              <div className="field-inline">
                <span>Tail Fin Layout</span>
                <div className="segmented">
                  {(["X", "+"] as FinLayout[]).map((layout) => (
                    <button
                      key={layout}
                      className={finLayout === layout ? "seg-btn active" : "seg-btn"}
                      onClick={() => setSimParam("finLayout", layout)}
                    >
                      {layout}
                    </button>
                  ))}
                </div>
              </div>

              <ToggleSwitch
                label="Ideal State (bypass EKF)"
                checked={perfectState}
                onChange={(v) => setSimParam("perfectState", v)}
              />
              <ToggleSwitch
                label="Strict PDF Table 6.3 / 6.4"
                checked={strictLiteralTable}
                onChange={(v) => setSimParam("strictLiteralTable", v)}
              />
              <ToggleSwitch
                label="Surface Waves"
                checked={enableWaves}
                onChange={(v) => setSimParam("enableWaves", v)}
              />

              {enableWaves && (
                <>
                  <div className="field-inline">
                    <span>Sea Spectrum</span>
                    <div className="segmented">
                      {(["airy", "jonswap"] as WaveModel[]).map((wm) => (
                        <button
                          key={wm}
                          className={waveModel === wm ? "seg-btn active" : "seg-btn"}
                          onClick={() => setSimParam("waveModel", wm)}
                        >
                          {wm === "airy" ? "Airy" : "JONSWAP"}
                        </button>
                      ))}
                    </div>
                  </div>
                  {waveModel === "jonswap" && (
                    <label className="field-label">
                      Significant Wave Height H_s (m)
                      <input
                        className="field-input"
                        type="number"
                        step="0.05"
                        min="0.05"
                        max="1.2"
                        value={significantWaveHeightM}
                        onChange={(e) =>
                          setSimParam(
                            "significantWaveHeightM",
                            Math.max(0.05, Number(e.target.value))
                          )
                        }
                      />
                    </label>
                  )}
                </>
              )}

              <div className="field-grid-2">
                <label className="field-label">
                  Current u_c (m/s)
                  <input
                    className="field-input"
                    type="number"
                    step="0.02"
                    value={currentX}
                    onChange={(e) => setSimParam("currentX", Number(e.target.value))}
                  />
                </label>
                <label className="field-label">
                  Current v_c (m/s)
                  <input
                    className="field-input"
                    type="number"
                    step="0.02"
                    value={currentY}
                    onChange={(e) => setSimParam("currentY", Number(e.target.value))}
                  />
                </label>
                <label className="field-label">
                  Wind u_w (m/s)
                  <input
                    className="field-input"
                    type="number"
                    step="0.5"
                    value={windX}
                    onChange={(e) => setSimParam("windX", Number(e.target.value))}
                  />
                </label>
                <label className="field-label">
                  Wind v_w (m/s)
                  <input
                    className="field-input"
                    type="number"
                    step="0.5"
                    value={windY}
                    onChange={(e) => setSimParam("windY", Number(e.target.value))}
                  />
                </label>
                <label className="field-label">
                  RNG Seed
                  <input
                    className="field-input"
                    type="number"
                    value={seed}
                    onChange={(e) => setSimParam("seed", Number(e.target.value))}
                  />
                </label>
              </div>

              <div style={{ display: "flex", gap: 6, marginTop: 2 }}>
                <button
                  className="btn-soft"
                  style={{ flex: 1 }}
                  disabled={simulating || liveStreaming || hilWatching}
                  onClick={() => void runSimulation()}
                >
                  {simulating ? "Running..." : "Fast SIL"}
                </button>
                {!liveStreaming ? (
                  <button
                    className="btn-soft"
                    style={{ flex: 1 }}
                    disabled={simulating || hilWatching}
                    onClick={startLiveSimulation}
                  >
                    Live WS
                  </button>
                ) : (
                  <button
                    className="btn-danger-ghost"
                    style={{ flex: 1 }}
                    onClick={stopLiveSimulation}
                  >
                    Stop WS
                  </button>
                )}
              </div>
              {!hilWatching ? (
                <button
                  className="btn-soft"
                  style={{ width: "100%", marginTop: 2 }}
                  disabled={simulating || liveStreaming}
                  onClick={startHilWatch}
                  title="Listen for live frames from `sara-sim hil --gui-url http://127.0.0.1:8000`"
                >
                  Watch Live HIL Board (3D)
                </button>
              ) : (
                <button
                  className="btn-danger-ghost"
                  style={{ width: "100%", marginTop: 2 }}
                  onClick={stopHilWatch}
                >
                  Listening Live HIL · Click to Stop
                </button>
              )}
              <button
                className="btn-soft"
                style={{ width: "100%", marginTop: 2 }}
                onClick={() => setAnalyticsOpen(true)}
              >
                <AnalyticsIcon size={13} /> Open E2 (3-DOF) &amp; E5 Analytics
              </button>
            </AccordionCard>

            {/* 3B. Modular Vehicle & Rocket Designer */}
            {vehicle && (() => {
              const rho = rules?.arena.water_density_kg_m3 ?? 1025.0;
              const dryMass = vehicleOverrides.dry_mass_kg ?? vehicle.mass_properties.dry_mass_kg;
              const trimOffset =
                vehicleOverrides.trim_mass_offset_kg ?? vehicle.mass_properties.trim_mass_offset_kg;
              const dispVol =
                vehicleOverrides.displaced_volume_m3 ?? vehicle.geometry.displaced_volume_m3;
              const fNet = (rho * dispVol - (dryMass + trimOffset)) * 9.80665;
              const overrideCount = Object.keys(vehicleOverrides).length;

              return (
                <AccordionCard
                  title="Vehicle & Rocket Designer"
                  badge={overrideCount > 0 ? `${overrideCount} edited` : `F_net ${fNet >= 0 ? "+" : ""}${fNet.toFixed(1)}N`}
                >
                  <div className={`status-pill ${fNet >= 0 && fNet <= 10 ? "ok" : "err"}`}>
                    <span>Net Buoyancy F_net</span>
                    <span style={{ fontVariantNumeric: "tabular-nums" }}>
                      {fNet >= 0 ? "+" : ""}
                      {fNet.toFixed(2)} N
                    </span>
                  </div>
                  <div className="field-grid-2">
                    <label className="field-label">
                      Dry Mass (kg)
                      <input
                        className="field-input"
                        type="number"
                        step="0.1"
                        min="5"
                        max="25"
                        value={dryMass}
                        onChange={(e) =>
                          setVehicleOverride("dry_mass_kg", Number(e.target.value))
                        }
                      />
                    </label>
                    <label className="field-label">
                      Trim Ballast (kg)
                      <input
                        className="field-input"
                        type="number"
                        step="0.05"
                        min="-3"
                        max="3"
                        value={trimOffset}
                        onChange={(e) =>
                          setVehicleOverride("trim_mass_offset_kg", Number(e.target.value))
                        }
                      />
                    </label>
                    <label className="field-label">
                      C_G X-Offset (m)
                      <input
                        className="field-input"
                        type="number"
                        step="0.005"
                        min="-0.15"
                        max="0.15"
                        value={vehicleOverrides.cg_x_m ?? vehicle.mass_properties.r_cg_b_m[0]}
                        onChange={(e) => setVehicleOverride("cg_x_m", Number(e.target.value))}
                      />
                    </label>
                    <label className="field-label">
                      C_B Z-Offset (m)
                      <input
                        className="field-input"
                        type="number"
                        step="0.002"
                        min="-0.06"
                        max="0.0"
                        value={vehicleOverrides.cb_z_m ?? vehicle.mass_properties.r_cb_b_m[2]}
                        onChange={(e) => setVehicleOverride("cb_z_m", Number(e.target.value))}
                      />
                    </label>
                    <label className="field-label">
                      Hull Length (m)
                      <input
                        className="field-input"
                        type="number"
                        step="0.02"
                        min="0.6"
                        max="1.2"
                        value={vehicleOverrides.length_m ?? vehicle.geometry.length_m}
                        onChange={(e) => setVehicleOverride("length_m", Number(e.target.value))}
                      />
                    </label>
                    <label className="field-label">
                      Hull Diameter (m)
                      <input
                        className="field-input"
                        type="number"
                        step="0.005"
                        min="0.08"
                        max="0.2"
                        value={vehicleOverrides.max_diameter_m ?? vehicle.geometry.max_diameter_m}
                        onChange={(e) =>
                          setVehicleOverride("max_diameter_m", Number(e.target.value))
                        }
                      />
                    </label>
                    <label className="field-label">
                      Drag Scale (×)
                      <input
                        className="field-input"
                        type="number"
                        step="0.05"
                        min="0.4"
                        max="2.5"
                        value={vehicleOverrides.drag_scale ?? vehicle.hydrodynamics.drag_scale}
                        onChange={(e) => setVehicleOverride("drag_scale", Number(e.target.value))}
                      />
                    </label>
                    <label className="field-label">
                      Fin Effectiveness (×)
                      <input
                        className="field-input"
                        type="number"
                        step="0.05"
                        min="0.4"
                        max="2.0"
                        value={
                          vehicleOverrides.fin_effectiveness_scale ??
                          vehicle.fins.effectiveness_scale
                        }
                        onChange={(e) =>
                          setVehicleOverride("fin_effectiveness_scale", Number(e.target.value))
                        }
                      />
                    </label>
                    <label className="field-label">
                      Max Prop RPM
                      <input
                        className="field-input"
                        type="number"
                        step="100"
                        min="1200"
                        max="4500"
                        value={vehicleOverrides.max_rpm ?? vehicle.propulsion.max_rpm}
                        onChange={(e) => setVehicleOverride("max_rpm", Number(e.target.value))}
                      />
                    </label>
                    <label className="field-label">
                      ESC Power Cap (W)
                      <input
                        className="field-input"
                        type="number"
                        step="20"
                        min="60"
                        max="1200"
                        value={
                          vehicleOverrides.max_shaft_power_w ??
                          vehicle.propulsion.max_shaft_power_w
                        }
                        onChange={(e) =>
                          setVehicleOverride("max_shaft_power_w", Number(e.target.value))
                        }
                      />
                    </label>
                    <label className="field-label">
                      Rocket Mass (kg)
                      <input
                        className="field-input"
                        type="number"
                        step="0.05"
                        min="0.1"
                        max="2.0"
                        value={vehicleOverrides.rocket_mass_kg ?? vehicle.payload.rocket_mass_kg}
                        onChange={(e) =>
                          setVehicleOverride("rocket_mass_kg", Number(e.target.value))
                        }
                      />
                    </label>
                    <label className="field-label">
                      Rocket Muzzle (m/s)
                      <input
                        className="field-input"
                        type="number"
                        step="0.5"
                        min="4"
                        max="22"
                        value={
                          vehicleOverrides.rocket_exit_speed_mps ??
                          vehicle.payload.rocket_exit_speed_mps
                        }
                        onChange={(e) =>
                          setVehicleOverride("rocket_exit_speed_mps", Number(e.target.value))
                        }
                      />
                    </label>
                  </div>
                  <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
                    <label
                      className="btn-soft"
                      style={{ flex: 1, textAlign: "center", cursor: "pointer" }}
                      title="Upload SolidWorks / Fusion360 .STL hull to slice volume & render in 3D"
                    >
                      <UploadIcon size={12} /> {customCadFilename ? "Replace .STL" : "Import CAD .STL"}
                      <input
                        type="file"
                        accept=".stl"
                        style={{ display: "none" }}
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) void importCadStl(f);
                          e.target.value = "";
                        }}
                      />
                    </label>
                    {customCadFilename && (
                      <button
                        className="btn-danger-ghost"
                        style={{ padding: "5px 9px" }}
                        onClick={clearCadStl}
                        title="Revert to procedural torpedo hull"
                      >
                        <CloseIcon size={12} />
                      </button>
                    )}
                  </div>
                  {customCadSummary && (
                    <div className="status-pill ok" style={{ fontSize: 10.5, marginTop: 2 }}>
                      <span>CAD: {customCadFilename}</span>
                      <span>{customCadSummary}</span>
                    </div>
                  )}
                  <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
                    <button
                      className="btn-soft"
                      style={{ flex: 1 }}
                      disabled={overrideCount === 0}
                      onClick={resetVehicleOverrides}
                    >
                      <ResetIcon size={12} /> Reset
                    </button>
                    <button
                      className="btn-soft"
                      style={{ flex: 1 }}
                      disabled={savingVehicle}
                      onClick={() => void saveVehicleDesign()}
                    >
                      <SaveIcon size={12} /> {savingVehicle ? "Saving..." : "Save YAML"}
                    </button>
                  </div>
                </AccordionCard>
              );
            })()}

            {/* 4. TEKNOFEST 2027 Scorecard */}
            {ev && (
              <AccordionCard
                title="TEKNOFEST 2027 Scorecard"
                badge={`${ev.total_score}/${ev.max_score}`}
                defaultOpen
              >
                <div className={`status-pill ${ev.passed ? "ok" : "err"}`}>
                  <span>
                    {ev.passed ? "PASS" : "FAIL"} · {ev.mission_type}
                  </span>
                  <span>t = {ev.scored_duration_s.toFixed(1)} s</span>
                </div>
                <table className="score-table">
                  <thead>
                    <tr>
                      <th>Rule</th>
                      <th>Pts</th>
                      <th>Detail</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ev.criteria.map((c) => (
                      <tr key={c.code}>
                        <td>
                          <code>{c.code}</code>
                        </td>
                        <td className="num-col">
                          {c.points}/{c.max_points}
                        </td>
                        <td style={{ color: "var(--text-soft)" }}>{c.detail}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </AccordionCard>
            )}

            {/* 5. Multi-Track Layers & Real CSV Log Replay (Phase 2.1) */}
            <AccordionCard
              title="Tracks & Real CSV Replay"
              badge={realLog ? "CSV Loaded" : undefined}
            >
              <ToggleSwitch
                label="Planned 3D Spline"
                dotColor="#10b981"
                checked={showPlanned}
                onChange={() => toggleLayer("showPlanned")}
              />
              <ToggleSwitch
                label="SIL Ground Truth"
                dotColor="#38bdf8"
                checked={showSilTrue}
                onChange={() => toggleLayer("showSilTrue")}
              />
              <ToggleSwitch
                label="SIL EKF Estimate"
                dotColor="#c084fc"
                checked={showSilEst}
                onChange={() => toggleLayer("showSilEst")}
              />
              <ToggleSwitch
                label="Real Pool / Sea CSV"
                dotColor="#f59e0b"
                checked={showRealLog}
                onChange={() => toggleLayer("showRealLog")}
              />
              <ToggleSwitch
                label="Competition Zones"
                checked={showOverlays}
                onChange={() => toggleLayer("showOverlays")}
              />
              <ToggleSwitch
                label="AUV Preview at Nodes"
                checked={showGhostAuvs}
                onChange={() => toggleLayer("showGhostAuvs")}
              />
              <ToggleSwitch
                label="3D Event Markers"
                dotColor="#ec4899"
                checked={showMarkers}
                onChange={() => toggleLayer("showMarkers")}
              />
              <ToggleSwitch
                label="3D Tangent Handles"
                checked={showHandles}
                onChange={() => toggleLayer("showHandles")}
              />

              <label className="field-label" style={{ marginTop: 4 }}>
                CSV Column Adapter
                <select
                  className="field-select"
                  value={mappingId}
                  onChange={(e) => setMappingId(e.target.value)}
                >
                  <option value="">Canonical SIL CSV (no mapping)</option>
                  {(presets?.log_mappings ?? []).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>

              <label className="file-drop">
                <UploadIcon />
                <span>{realLog ? `Replace ${realLog.filename}` : "Upload SD-Card / SIL CSV"}</span>
                <input
                  type="file"
                  accept=".csv,text/csv"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void importRealCsv(file, mappingId || null);
                    e.target.value = "";
                  }}
                />
              </label>

              {realLog && (
                <div className="field-inline">
                  <span style={{ fontSize: 11.5, color: "#6ee7b7" }}>
                    {realLog.frame_count} samples overlaid
                  </span>
                  <button className="btn-danger-ghost" onClick={clearRealLog}>
                    Clear Log
                  </button>
                </div>
              )}
            </AccordionCard>
          </>
        )}
      </div>
    </aside>
  );
}
