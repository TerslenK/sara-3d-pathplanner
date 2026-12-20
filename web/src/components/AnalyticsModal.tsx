import { useState } from "react";
import { useEditorStore } from "../store/useEditorStore";
import type { E2AnalyticsResponse, E5AnalyticsResponse } from "../types/sara";
import { CloseIcon, PlayIcon } from "./Icons";

const E5_PARAM_OPTIONS: Array<{ key: string; label: string; range: [number, number] }> = [
  { key: "net_buoyancy_delta_n", label: "Net Buoyancy Δ (-1.5..+2.5 N)", range: [-1.5, 2.5] },
  { key: "drag_scale", label: "Hull Drag Scale (0.85..1.20×)", range: [0.85, 1.2] },
  { key: "fin_effectiveness_scale", label: "Fin Effectiveness (0.80..1.20×)", range: [0.8, 1.2] },
  { key: "current_speed_mps", label: "Sea Current (0.00..0.14 m/s)", range: [0.0, 0.14] },
  { key: "cg_x_shift_m", label: "C_G X-Shift (±10 mm)", range: [-0.01, 0.01] },
  { key: "cb_z_offset_m", label: "C_B Z-Offset (-20..-10 mm)", range: [-0.02, -0.01] }
];

function SvgLinePlot({
  title,
  xLabel,
  yLabel,
  xVals,
  series,
  invertY = false
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  xVals: number[];
  series: Array<{ label: string; color: string; dashed?: boolean; vals: number[] }>;
  invertY?: boolean;
}) {
  const W = 340;
  const H = 165;
  const pL = 40;
  const pR = 14;
  const pT = 16;
  const pB = 26;

  const xMin = Math.min(...xVals, 0);
  const xMax = Math.max(...xVals, 1);
  const allY = series.flatMap((s) => s.vals);
  let yMin = Math.min(...allY, 0);
  let yMax = Math.max(...allY, 1);
  if (Math.abs(yMax - yMin) < 1e-4) {
    yMin -= 1;
    yMax += 1;
  }
  const padY = (yMax - yMin) * 0.1;
  yMin -= padY;
  yMax += padY;

  const sx = (x: number) => pL + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - pL - pR);
  const sy = (y: number) => {
    const f = (y - yMin) / (yMax - yMin);
    return invertY ? pT + f * (H - pT - pB) : H - pB - f * (H - pT - pB);
  };

  return (
    <div className="analytics-chart-card">
      <div className="mini-chart-head">
        <span>{title}</span>
        <span className="chart-legend">
          {series.map((s) => (
            <span key={s.label} style={{ color: s.color }}>
              {s.label}
            </span>
          ))}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height="165">
        <line x1={pL} x2={W - pR} y1={pT} y2={pT} stroke="rgba(255,255,255,0.06)" />
        <line x1={pL} x2={W - pR} y1={H - pB} y2={H - pB} stroke="rgba(255,255,255,0.16)" />
        <line x1={pL} x2={pL} y1={pT} y2={H - pB} stroke="rgba(255,255,255,0.16)" />
        <text x={pL - 5} y={pT + 4} textAnchor="end" fontSize="9.5" fill="#94a3b8">
          {(invertY ? yMin : yMax).toFixed(1)}
        </text>
        <text x={pL - 5} y={H - pB + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8">
          {(invertY ? yMax : yMin).toFixed(1)}
        </text>
        <text x={(pL + W - pR) / 2} y={H - 5} textAnchor="middle" fontSize="9.5" fill="#7f89a0">
          {xLabel}
        </text>
        <text x={11} y={(pT + H - pB) / 2} textAnchor="middle" fontSize="9" fill="#7f89a0" transform={`rotate(-90 11 ${(pT + H - pB) / 2})`}>
          {yLabel}
        </text>
        {series.map((s) => {
          const pts = xVals
            .map((x, i) => `${sx(x).toFixed(1)},${sy(s.vals[i] ?? 0).toFixed(1)}`)
            .join(" ");
          return (
            <polyline
              key={s.label}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={s.dashed ? "5 3" : undefined}
              points={pts}
            />
          );
        })}
      </svg>
    </div>
  );
}

function PoleZeroPlot({ e2 }: { e2: E2AnalyticsResponse }) {
  const W = 340;
  const H = 165;
  const pL = 38;
  const pR = 14;
  const pT = 16;
  const pB = 26;

  const entries = Object.entries(e2.eigenvalues_by_speed);
  const allPoles = entries.flatMap(([, list]) => list);
  const reMin = Math.min(-3.5, ...allPoles.map((p) => p.real - 0.4));
  const reMax = Math.max(0.6, ...allPoles.map((p) => p.real + 0.4));
  const imAbs = Math.max(2.0, ...allPoles.map((p) => Math.abs(p.imag) + 0.4));

  const sx = (re: number) => pL + ((re - reMin) / (reMax - reMin)) * (W - pL - pR);
  const sy = (im: number) => H - pB - ((im + imAbs) / (2 * imAbs)) * (H - pT - pB);
  const xZero = sx(0);
  const yZero = sy(0);
  const colors = ["#38bdf8", "#f97316", "#a855f7"];

  return (
    <div className="analytics-chart-card">
      <div className="mini-chart-head">
        <span>Open-Loop s-Plane Poles</span>
        <span className="chart-legend">
          {entries.map(([k], idx) => (
            <span key={k} style={{ color: colors[idx % colors.length] }}>
              {k.replace("_", " ")}
            </span>
          ))}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height="165">
        {/* Stable LHP green tint, Unstable RHP red tint */}
        <rect x={pL} y={pT} width={Math.max(0, xZero - pL)} height={H - pT - pB} fill="rgba(16,185,129,0.08)" />
        <rect x={xZero} y={pT} width={Math.max(0, W - pR - xZero)} height={H - pT - pB} fill="rgba(239,68,68,0.10)" />
        <line x1={xZero} x2={xZero} y1={pT} y2={H - pB} stroke="#ef4444" strokeDasharray="4 3" strokeWidth={1.2} />
        <line x1={pL} x2={W - pR} y1={yZero} y2={yZero} stroke="rgba(255,255,255,0.16)" />
        <text x={pL + 4} y={pT + 11} fontSize="9" fill="#6ee7b7">
          Stable (LHP)
        </text>
        <text x={(pL + W - pR) / 2} y={H - 5} textAnchor="middle" fontSize="9.5" fill="#7f89a0">
          Re(λ) [1/s]
        </text>
        {entries.map(([k, poles], idx) =>
          poles.map((p, j) => (
            <g key={`${k}-${j}`} transform={`translate(${sx(p.real).toFixed(1)}, ${sy(p.imag).toFixed(1)})`}>
              <line x1={-4} y1={-4} x2={4} y2={4} stroke={colors[idx % colors.length]} strokeWidth={2} />
              <line x1={-4} y1={4} x2={4} y2={-4} stroke={colors[idx % colors.length]} strokeWidth={2} />
            </g>
          ))
        )}
      </svg>
    </div>
  );
}

function TornadoChart({ e5 }: { e5: E5AnalyticsResponse }) {
  const items = e5.oat_sensitivity;
  if (items.length === 0) return null;
  const maxAbs = Math.max(
    10,
    ...items.flatMap((it) => [Math.abs(it.delta_low), Math.abs(it.delta_high)])
  );
  const W = 540;
  const rowH = 34;
  const H = items.length * rowH + 36;
  const labelW = 155;
  const plotW = W - labelW - 24;
  const xZero = labelW + plotW * 0.5;
  const scale = (plotW * 0.46) / maxAbs;

  return (
    <div className="analytics-chart-card">
      <div className="mini-chart-head">
        <span>OAT Score Tornado (Δ vs. Baseline {items[0].baseline_score}/{e5.max_possible_score})</span>
        <span className="chart-legend">
          <span style={{ color: "#38bdf8" }}>Low Perturbation</span>
          <span style={{ color: "#f97316" }}>High Perturbation</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={Math.max(150, H)}>
        <line x1={xZero} x2={xZero} y1={8} y2={H - 22} stroke="rgba(255,255,255,0.28)" strokeWidth={1.2} />
        {items.map((it, idx) => {
          const y = 14 + idx * rowH;
          const loW = Math.abs(it.delta_low) * scale;
          const hiW = Math.abs(it.delta_high) * scale;
          const loX = it.delta_low >= 0 ? xZero : xZero - loW;
          const hiX = it.delta_high >= 0 ? xZero : xZero - hiW;
          return (
            <g key={it.parameter}>
              <text x={labelW - 8} y={y + 14} textAnchor="end" fontSize="11" fill="#cbd5e1">
                {it.parameter}
              </text>
              <rect x={loX} y={y} width={Math.max(2, loW)} height={10} rx={3} fill="#38bdf8" opacity={0.9} />
              <rect x={hiX} y={y + 12} width={Math.max(2, hiW)} height={10} rx={3} fill="#f97316" opacity={0.9} />
              <text x={loX + (it.delta_low >= 0 ? loW + 4 : -4)} y={y + 9} textAnchor={it.delta_low >= 0 ? "start" : "end"} fontSize="9.5" fill="#7dd3fc">
                {it.delta_low >= 0 ? `+${it.delta_low}` : it.delta_low}
              </text>
              <text x={hiX + (it.delta_high >= 0 ? hiW + 4 : -4)} y={y + 21} textAnchor={it.delta_high >= 0 ? "start" : "end"} fontSize="9.5" fill="#fdba74">
                {it.delta_high >= 0 ? `+${it.delta_high}` : it.delta_high}
              </text>
            </g>
          );
        })}
        <text x={xZero} y={H - 6} textAnchor="middle" fontSize="9.5" fill="#7f89a0">
          0 (Baseline)
        </text>
      </svg>
    </div>
  );
}

/** Floating PathPlanner-style modal providing in-GUI TEKNOFEST E2 (3-DOF) & E5 (Sensitivity) dashboards. */
export function AnalyticsModal() {
  const analyticsOpen = useEditorStore((s) => s.analyticsOpen);
  const setAnalyticsOpen = useEditorStore((s) => s.setAnalyticsOpen);
  const mission = useEditorStore((s) => s.mission);
  const vehicle = useEditorStore((s) => s.vehicle);
  const finLayout = useEditorStore((s) => s.finLayout);
  const e2Loading = useEditorStore((s) => s.e2Loading);
  const e5Loading = useEditorStore((s) => s.e5Loading);
  const e2Data = useEditorStore((s) => s.e2Data);
  const e5Data = useEditorStore((s) => s.e5Data);
  const runE2Analytics = useEditorStore((s) => s.runE2Analytics);
  const runE5Analytics = useEditorStore((s) => s.runE5Analytics);

  const [tab, setTab] = useState<"e2" | "e5">("e2");
  const [selectedParams, setSelectedParams] = useState<Record<string, boolean>>({
    net_buoyancy_delta_n: true,
    drag_scale: true,
    fin_effectiveness_scale: true,
    current_speed_mps: true,
    cg_x_shift_m: false,
    cb_z_offset_m: false
  });

  if (!analyticsOpen) return null;

  const handleRunE5 = () => {
    const active: Record<string, [number, number]> = {};
    for (const opt of E5_PARAM_OPTIONS) {
      if (selectedParams[opt.key]) {
        active[opt.key] = opt.range;
      }
    }
    if (Object.keys(active).length === 0) return;
    void runE5Analytics(active);
  };

  return (
    <div className="modal-backdrop" onClick={() => setAnalyticsOpen(false)}>
      <div className="analytics-modal glass" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span className="brand-title" style={{ fontSize: 15 }}>
              TEKNOFEST 2027 Analytics
            </span>
            <div className="segmented">
              <button className={tab === "e2" ? "seg-btn active" : "seg-btn"} onClick={() => setTab("e2")}>
                E2 · 3-DOF Model
              </button>
              <button className={tab === "e5" ? "seg-btn active" : "seg-btn"} onClick={() => setTab("e5")}>
                E5 · Sensitivity Sweep
              </button>
            </div>
          </div>
          <button className="icon-btn" title="Close" onClick={() => setAnalyticsOpen(false)}>
            <CloseIcon />
          </button>
        </div>

        <div className="modal-body">
          {tab === "e2" && (
            <>
              <div className="analytics-toolbar">
                <span style={{ color: "var(--text-soft)", fontSize: 12 }}>
                  Vehicle: <strong>{vehicle?.vehicle_id ?? "default_sara"}</strong> ({finLayout}-fins) · Strict 3-DOF vertical-plane trim, eigenvalues, step &amp; T2 ascent
                </span>
                <button className="btn-run" disabled={e2Loading} onClick={() => void runE2Analytics()}>
                  <PlayIcon size={12} />
                  {e2Loading ? "Computing 3-DOF..." : "Run E2 Verification"}
                </button>
              </div>

              {e2Data ? (
                <>
                  <div className="kpi-grid">
                    <div className="kpi-card">
                      <span className="kpi-label">Open-Loop Stability</span>
                      <span className="kpi-val" style={{ color: e2Data.all_open_loop_stable ? "#6ee7b7" : "#fca5a5" }}>
                        {e2Data.all_open_loop_stable ? "STABLE (LHP)" : "UNSTABLE"}
                      </span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">+5° Step Peak θ</span>
                      <span className="kpi-val">{e2Data.step_peak_pitch_deg.toFixed(1)}°</span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">3-DOF T2 Breach θ</span>
                      <span className="kpi-val">+{e2Data.t2_3dof_breach_pitch_deg.toFixed(1)}°</span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">3-DOF Ascent yt</span>
                      <span className="kpi-val">{(e2Data.t2_3dof_ascent_time_s ?? 0).toFixed(2)} s</span>
                    </div>
                  </div>

                  <div className="analytics-grid-2">
                    <SvgLinePlot
                      title="3-DOF Level Trim: Elevator & Pitch vs Speed"
                      xLabel="Speed u [m/s]"
                      yLabel="Angle [deg]"
                      xVals={e2Data.trim_points.map((t) => t.speed_mps)}
                      series={[
                        { label: "Elev°", color: "#38bdf8", vals: e2Data.trim_points.map((t) => t.elevator_deg) },
                        { label: "Pitch°", color: "#f97316", dashed: true, vals: e2Data.trim_points.map((t) => t.pitch_deg) }
                      ]}
                    />
                    <PoleZeroPlot e2={e2Data} />
                    <SvgLinePlot
                      title="Open-Loop +5° Elevator Step Response"
                      xLabel="Time [s]"
                      yLabel="Pitch θ [deg]"
                      xVals={e2Data.step_series.time_s}
                      series={[{ label: "Pitch θ", color: "#a855f7", vals: e2Data.step_series.pitch_deg }]}
                    />
                    <SvgLinePlot
                      title="3-DOF T2 Dive (3 m) & +30° Launch Ascent"
                      xLabel="Shore distance x_s [m]"
                      yLabel="Depth z [m]"
                      invertY
                      xVals={e2Data.t2_ascent_series.x_m}
                      series={[{ label: "Depth z", color: "#10b981", vals: e2Data.t2_ascent_series.z_m }]}
                    />
                  </div>
                </>
              ) : (
                <div className="analytics-empty">
                  Click <strong>Run E2 Verification</strong> to compute live 3-DOF trim curves, longitudinal s-plane poles, step response, and breach profile for your current vehicle design.
                </div>
              )}
            </>
          )}

          {tab === "e5" && (
            <>
              <div className="analytics-toolbar">
                <span style={{ color: "var(--text-soft)", fontSize: 12 }}>
                  Mission: <strong>{mission?.mission_id ?? "—"}</strong> ({mission?.mission_type}) · Parallel OAT parameter perturbation sweep
                </span>
                <button className="btn-run" disabled={e5Loading} onClick={handleRunE5}>
                  <PlayIcon size={12} />
                  {e5Loading ? "Sweeping (parallel)..." : "Run E5 Sweep"}
                </button>
              </div>

              <div className="param-chip-row">
                {E5_PARAM_OPTIONS.map((opt) => (
                  <label key={opt.key} className={`param-chip ${selectedParams[opt.key] ? "on" : ""}`}>
                    <input
                      type="checkbox"
                      checked={Boolean(selectedParams[opt.key])}
                      onChange={(e) =>
                        setSelectedParams((prev) => ({ ...prev, [opt.key]: e.target.checked }))
                      }
                    />
                    <span>{opt.label}</span>
                  </label>
                ))}
              </div>

              {e5Data ? (
                <>
                  <div className="kpi-grid">
                    <div className="kpi-card">
                      <span className="kpi-label">Pass Rate</span>
                      <span className="kpi-val" style={{ color: e5Data.pass_rate >= 0.8 ? "#6ee7b7" : "#fbbf24" }}>
                        {(e5Data.pass_rate * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Mean Score</span>
                      <span className="kpi-val">
                        {e5Data.mean_score.toFixed(1)} / {e5Data.max_possible_score}
                      </span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Min / Max Score</span>
                      <span className="kpi-val">
                        {e5Data.min_score} – {e5Data.max_score}
                      </span>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Total Cases</span>
                      <span className="kpi-val">{e5Data.n_runs}</span>
                    </div>
                  </div>

                  <TornadoChart e5={e5Data} />

                  <table className="score-table" style={{ marginTop: 6 }}>
                    <thead>
                      <tr>
                        <th>Case</th>
                        <th>Status</th>
                        <th>Score</th>
                        <th>Duration</th>
                        <th>Depth MAE</th>
                        <th>CT RMSE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {e5Data.records.map((r) => (
                        <tr key={r.case_id}>
                          <td><code>{r.case_id}</code></td>
                          <td style={{ color: r.passed ? "#6ee7b7" : "#fca5a5", fontWeight: 600 }}>
                            {r.passed ? "PASS" : r.aborted ? r.abort_fault : "FAIL"}
                          </td>
                          <td className="num-col">{r.total_score}/{e5Data.max_possible_score}</td>
                          <td className="num-col">{r.scored_duration_s.toFixed(1)}s</td>
                          <td className="num-col">{r.depth_mae_m !== null ? `${r.depth_mae_m.toFixed(3)}m` : "—"}</td>
                          <td className="num-col">{r.cross_track_rmse_m !== null ? `${r.cross_track_rmse_m.toFixed(3)}m` : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              ) : (
                <div className="analytics-empty">
                  Select uncertainty parameters above and click <strong>Run E5 Sweep</strong> to run parallel 6-DOF sensitivity trials and generate a Tornado robustness chart.
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
