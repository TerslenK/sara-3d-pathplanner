import { useMemo } from "react";
import { useEditorStore } from "../store/useEditorStore";
import type { TelemetryFrame } from "../types/sara";
import { ChartIcon, PauseIcon, PlayIcon, ResetIcon } from "./Icons";

interface SeriesSpec {
  label: string;
  color: string;
  dashed?: boolean;
  values: Array<number | null>;
}

const SPEEDS = [0.25, 0.5, 1, 2, 4] as const;

function MiniChart({
  title,
  unit,
  times,
  series,
  activeIndex,
  invertY,
  onSelectIndex
}: {
  title: string;
  unit: string;
  times: number[];
  series: SeriesSpec[];
  activeIndex: number;
  invertY?: boolean;
  onSelectIndex: (idx: number) => void;
}) {
  const W = 260;
  const H = 96;
  const pL = 32;
  const pR = 8;
  const pT = 10;
  const pB = 16;

  const { minVal, maxVal, maxT } = useMemo(() => {
    let mn = Infinity;
    let mx = -Infinity;
    for (const s of series) {
      for (const v of s.values) {
        if (v !== null && Number.isFinite(v)) {
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
    }
    if (!Number.isFinite(mn) || !Number.isFinite(mx)) {
      mn = 0;
      mx = 1;
    }
    if (Math.abs(mx - mn) < 1e-4) {
      mn -= 1;
      mx += 1;
    }
    const pad = 0.08 * (mx - mn);
    return {
      minVal: mn - pad,
      maxVal: mx + pad,
      maxT: Math.max(times[times.length - 1] ?? 1, 0.1)
    };
  }, [series, times]);

  const sx = (t: number) => pL + (t / maxT) * (W - pL - pR);
  const sy = (v: number) => {
    const frac = (v - minVal) / (maxVal - minVal);
    return invertY ? pT + frac * (H - pT - pB) : H - pB - frac * (H - pT - pB);
  };

  const cursorX = times.length > 0 ? sx(times[Math.min(activeIndex, times.length - 1)]) : pL;

  return (
    <div className="mini-chart">
      <div className="mini-chart-head">
        <span>
          {title} ({unit})
        </span>
        <span className="chart-legend">
          {series.map((s) => (
            <span key={s.label} style={{ color: s.color }}>
              {s.label}
            </span>
          ))}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        height="96"
        onClick={(e) => {
          if (times.length < 2) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * W;
          const frac = Math.max(0, Math.min(1, (relX - pL) / (W - pL - pR)));
          onSelectIndex(Math.round(frac * (times.length - 1)));
        }}
      >
        <line x1={pL} x2={W - pR} y1={pT} y2={pT} stroke="rgba(255,255,255,0.06)" />
        <line x1={pL} x2={W - pR} y1={H - pB} y2={H - pB} stroke="rgba(255,255,255,0.12)" />
        <text x={pL - 4} y={pT + 4} textAnchor="end" fontSize="9" fill="#7f89a0">
          {(invertY ? minVal : maxVal).toFixed(1)}
        </text>
        <text x={pL - 4} y={H - pB + 3} textAnchor="end" fontSize="9" fill="#7f89a0">
          {(invertY ? maxVal : minVal).toFixed(1)}
        </text>

        {series.map((s) => {
          const pts: string[] = [];
          for (let i = 0; i < times.length; i++) {
            const v = s.values[i];
            if (v !== null && Number.isFinite(v)) {
              pts.push(`${sx(times[i]).toFixed(1)},${sy(v).toFixed(1)}`);
            }
          }
          return (
            <polyline
              key={s.label}
              fill="none"
              stroke={s.color}
              strokeWidth={1.6}
              strokeDasharray={s.dashed ? "4 3" : undefined}
              points={pts.join(" ")}
            />
          );
        })}

        <line x1={cursorX} x2={cursorX} y1={pT} y2={H - pB} stroke="#a5b4fc" strokeWidth={1.5} />
      </svg>
    </div>
  );
}

/** Floating PathPlanner-style playback pill + collapsible synchronized telemetry chart drawer. */
export function TelemetryCharts() {
  const simResult = useEditorStore((s) => s.simResult);
  const frameIndex = useEditorStore((s) => s.frameIndex);
  const playing = useEditorStore((s) => s.playing);
  const playbackSpeed = useEditorStore((s) => s.playbackSpeed);
  const inspectorOpen = useEditorStore((s) => s.inspectorOpen);
  const uiMode = useEditorStore((s) => s.uiMode);
  const chartsOpen = useEditorStore((s) => s.chartsOpen);

  const setFrameIndex = useEditorStore((s) => s.setFrameIndex);
  const setPlaying = useEditorStore((s) => s.setPlaying);
  const setPlaybackSpeed = useEditorStore((s) => s.setPlaybackSpeed);
  const setChartsOpen = useEditorStore((s) => s.setChartsOpen);

  const frames: TelemetryFrame[] = simResult?.frames ?? [];
  const times = useMemo(() => frames.map((f) => f.time_s), [frames]);

  if (frames.length === 0) return null;

  const cur = frames[Math.min(frameIndex, frames.length - 1)];
  const totalTime = times[times.length - 1] ?? 0;

  const cycleSpeed = () => {
    const idx = SPEEDS.indexOf(playbackSpeed as (typeof SPEEDS)[number]);
    setPlaybackSpeed(SPEEDS[(idx + 1) % SPEEDS.length]);
  };

  const stackClass = !inspectorOpen
    ? "floating-bottom-stack wide"
    : uiMode === "advanced"
      ? "floating-bottom-stack advanced-open"
      : "floating-bottom-stack";

  return (
    <div className={stackClass}>
      {/* Collapsible 4-chart drawer (on-demand so 3D viewport stays huge!) */}
      {chartsOpen && (
        <div className="charts-drawer glass">
          <div className="charts-grid">
            <MiniChart
              title="Depth (+z down)"
              unit="m"
              times={times}
              activeIndex={frameIndex}
              invertY
              onSelectIndex={setFrameIndex}
              series={[
                { label: "True", color: "#38bdf8", values: frames.map((f) => f.true_z_m) },
                { label: "Est", color: "#c084fc", dashed: true, values: frames.map((f) => f.est_z_m) },
                { label: "Ref", color: "#10b981", dashed: true, values: frames.map((f) => f.ref_z_m) }
              ]}
            />
            <MiniChart
              title="Pitch & Roll"
              unit="deg"
              times={times}
              activeIndex={frameIndex}
              onSelectIndex={setFrameIndex}
              series={[
                { label: "Pitch", color: "#f97316", values: frames.map((f) => f.true_pitch_deg) },
                {
                  label: "Ref",
                  color: "#10b981",
                  dashed: true,
                  values: frames.map((f) => f.ref_pitch_deg)
                },
                { label: "Roll", color: "#94a3b8", values: frames.map((f) => f.true_roll_deg) }
              ]}
            />
            <MiniChart
              title="Propulsion"
              unit="RPM/N"
              times={times}
              activeIndex={frameIndex}
              onSelectIndex={setFrameIndex}
              series={[
                {
                  label: "RPM/100",
                  color: "#38bdf8",
                  values: frames.map((f) => (f.act_prop_rpm !== null ? f.act_prop_rpm / 100 : null))
                },
                { label: "Thrust", color: "#facc15", values: frames.map((f) => f.act_thrust_n) }
              ]}
            />
            <MiniChart
              title="Tail Fins"
              unit="deg"
              times={times}
              activeIndex={frameIndex}
              onSelectIndex={setFrameIndex}
              series={[
                { label: "F1", color: "#38bdf8", values: frames.map((f) => f.cmd_fin1_deg) },
                { label: "F2", color: "#f97316", values: frames.map((f) => f.cmd_fin2_deg) },
                { label: "F3", color: "#10b981", values: frames.map((f) => f.cmd_fin3_deg) },
                { label: "F4", color: "#c084fc", values: frames.map((f) => f.cmd_fin4_deg) }
              ]}
            />
          </div>
        </div>
      )}

      {/* Sleek Floating Playback Pill */}
      <div className="playback-pill glass">
        <button
          className="play-circle"
          title={playing ? "Pause" : "Play"}
          onClick={() => {
            if (!playing && frameIndex >= frames.length - 1) setFrameIndex(0);
            setPlaying(!playing);
          }}
        >
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>

        <button className="icon-btn" title="Reset playback" onClick={() => setFrameIndex(0)}>
          <ResetIcon />
        </button>

        <span className="readout-chip">
          {cur.time_s.toFixed(1)}s / {totalTime.toFixed(1)}s
        </span>

        <input
          className="timeline-slider"
          type="range"
          min={0}
          max={Math.max(0, frames.length - 1)}
          value={Math.min(frameIndex, frames.length - 1)}
          onChange={(e) => {
            setPlaying(false);
            setFrameIndex(Number(e.target.value));
          }}
        />

        <span className="readout-chip">
          z={(cur.true_z_m ?? 0).toFixed(2)}m · {(cur.true_u_mps ?? 0).toFixed(1)}m/s
        </span>

        <button className="speed-pill" title="Cycle playback speed" onClick={cycleSpeed}>
          {playbackSpeed}x
        </button>

        <button
          className={chartsOpen ? "icon-btn active" : "icon-btn"}
          title={chartsOpen ? "Hide telemetry charts" : "Show telemetry charts"}
          onClick={() => setChartsOpen(!chartsOpen)}
        >
          <ChartIcon />
        </button>
      </div>
    </div>
  );
}
