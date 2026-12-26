import { Html, Line, OrbitControls, Text, TransformControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import {
  nedEulerDegToThreeQuaternion,
  nedToThreeVec,
  tangentParamsFromNedDelta,
  threeQuaternionToNedHeadingPitchDeg,
  threeToNedVec,
  unitTangentNedFromDeg
} from "../math/frames";
import { useEditorStore } from "../store/useEditorStore";
import type {
  ArenaBounds,
  CompetitionRulesConfig,
  EventMarker,
  FinLayout,
  SplinePoint,
  TelemetryFrame,
  WaveModel,
  Waypoint3D
} from "../types/sara";
import { extractSplashEvents, HydroParticles, type SplashEvent } from "./HydroEffects";
import { WaterAndGrid } from "./WaterAndGrid";

/** Camera rig supporting Orbit + orthogonal presets (Top X-Y, Side X-Z, Front Y-Z). */
function CameraRig({
  dragging,
  arena
}: {
  dragging: boolean;
  arena: ArenaBounds;
}) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera } = useThree();
  const cameraPreset = useEditorStore((s) => s.cameraPreset);
  const nonce = useEditorStore((s) => s.cameraPresetNonce);

  useEffect(() => {
    const cx = 0.5 * (arena.x_min_m + arena.x_max_m);
    const czDepth = 0.35 * arena.seabed_depth_m;
    const target = nedToThreeVec(cx, 0, czDepth);

    if (cameraPreset === "top") {
      camera.position.set(cx, 62, 0.01);
    } else if (cameraPreset === "side") {
      camera.position.set(cx, -czDepth, 46);
    } else if (cameraPreset === "front") {
      camera.position.set(-22, -czDepth, 0);
    } else {
      camera.position.set(cx - 26, 20, 34);
    }
    camera.lookAt(target[0], target[1], target[2]);
    if (controlsRef.current) {
      controlsRef.current.target.set(target[0], target[1], target[2]);
      controlsRef.current.update();
    }
  }, [cameraPreset, nonce, camera, arena]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enabled={!dragging}
      enableDamping
      dampingFactor={0.08}
      maxDistance={160}
      minDistance={3}
    />
  );
}

/** Floating moored competition buoy for Zorlu Z1-B / Z1 figure-8 maneuvers. */
function CompetitionBuoy({
  x,
  y,
  seabedDepth,
  label
}: {
  x: number;
  y: number;
  seabedDepth: number;
  label: string;
}) {
  return (
    <group>
      {/* Mooring cable from seabed anchor to surface float */}
      <Line
        points={[nedToThreeVec(x, y, 0), nedToThreeVec(x, y, seabedDepth)]}
        color="#fbbf24"
        transparent
        opacity={0.55}
        lineWidth={1.6}
      />
      {/* Seabed anchor block */}
      <mesh position={nedToThreeVec(x, y, seabedDepth - 0.15)}>
        <boxGeometry args={[0.5, 0.3, 0.5]} />
        <meshStandardMaterial color="#475569" roughness={0.8} />
      </mesh>
      {/* Surface high-vis buoy body */}
      <mesh position={nedToThreeVec(x, y, -0.18)}>
        <sphereGeometry args={[0.42, 16, 16]} />
        <meshStandardMaterial color="#f97316" emissive="#7c2d12" roughness={0.3} />
      </mesh>
      {/* White reflective equatorial band */}
      <mesh position={nedToThreeVec(x, y, -0.18)} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[0.43, 0.05, 8, 20]} />
        <meshStandardMaterial color="#f8fafc" />
      </mesh>
      {/* Underwater 2 m cruise-depth clearance ring */}
      <mesh position={nedToThreeVec(x, y, 2.0)} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.55, 0.72, 24]} />
        <meshBasicMaterial color="#fbbf24" transparent opacity={0.65} side={THREE.DoubleSide} />
      </mesh>
      <Text position={nedToThreeVec(x, y, -0.95)} fontSize={0.55} color="#fde68a">
        {label}
      </Text>
    </group>
  );
}

/** 3D competition sea/pool volume with realistic water, calibrated NED grid & Temel/Zorlu overlays. */
function CompetitionArena({
  rules,
  missionType,
  showOverlays,
  enableWaves,
  waveModel,
  significantWaveHeightM,
  activeFrame,
  splashes
}: {
  rules: CompetitionRulesConfig;
  missionType: string;
  showOverlays: boolean;
  enableWaves: boolean;
  waveModel: WaveModel;
  significantWaveHeightM: number;
  activeFrame: TelemetryFrame | null;
  splashes: SplashEvent[];
}) {
  const arena = rules.arena;
  const widY = arena.y_max_m - arena.y_min_m;
  const depth = arena.seabed_depth_m;
  const midY = 0.5 * (arena.y_min_m + arena.y_max_m);

  // Clean outer geofence perimeter lines (surface + seabed frames + 4 corner depth pillars)
  const x0 = arena.x_min_m;
  const x1 = arena.x_max_m;
  const y0 = arena.y_min_m;
  const y1 = arena.y_max_m;

  const showZ1A = missionType === "Z1-A" || missionType === "Z1";
  const showZ1B = missionType === "Z1-B" || missionType === "Z1";
  const b1 = rules.z1b?.buoy1_xy_m ?? [40, 0];
  const b2 = rules.z1b?.buoy2_xy_m ?? [50, 0];
  const z2Center = rules.z2?.target_square_center_xy_m ?? [46, 0];
  const z2HardMax = rules.z2?.hard_max_depth_m ?? 6.0;
  const z2Full = rules.z2?.target_square_full_side_m ?? 4.0;
  const z2P1 = rules.z2?.target_square_partial1_side_m ?? 6.0;
  const z2P2 = rules.z2?.target_square_partial2_side_m ?? 8.0;

  return (
    <group>
      {/* Realistic Fresnel animated water surface, dynamic Kelvin wake, breach splash rings & NED grid */}
      <WaterAndGrid
        arena={arena}
        enableWaves={enableWaves}
        waveModel={waveModel}
        significantWaveHeightM={significantWaveHeightM}
        activeFrame={activeFrame}
        splashes={splashes}
      />

      {/* Crisp geofence corner edges (no noisy triangulated wireframe diagonals) */}
      <Line
        points={[
          nedToThreeVec(x0, y0, 0),
          nedToThreeVec(x1, y0, 0),
          nedToThreeVec(x1, y1, 0),
          nedToThreeVec(x0, y1, 0),
          nedToThreeVec(x0, y0, 0)
        ]}
        color="#38bdf8"
        transparent
        opacity={0.35}
        lineWidth={1.1}
      />
      {(
        [
          [x0, y0],
          [x1, y0],
          [x1, y1],
          [x0, y1]
        ] as const
      ).map(([cx, cy], idx) => (
        <Line
          key={`pillar-${idx}`}
          points={[nedToThreeVec(cx, cy, 0), nedToThreeVec(cx, cy, depth)]}
          color="#6366f1"
          transparent
          opacity={0.28}
          lineWidth={1}
        />
      ))}

      {/* Competition task overlays */}
      {showOverlays && (
        <group>
          {/* Common 10 m start corridor & 2 m target gate */}
          <Line
            points={[
              nedToThreeVec(10, arena.y_min_m, 0),
              nedToThreeVec(10, arena.y_max_m, 0),
              nedToThreeVec(10, arena.y_max_m, depth),
              nedToThreeVec(10, arena.y_min_m, depth),
              nedToThreeVec(10, arena.y_min_m, 0)
            ]}
            color="#22d3ee"
            lineWidth={1.4}
          />
          <Line
            points={[nedToThreeVec(10, -4, 2), nedToThreeVec(10, 4, 2)]}
            color="#10b981"
            lineWidth={2.5}
          />

          {/* T1 overlays: 50 m turnaround band (48-52 m) & 15 m finish zone (12.5-17.5 m) */}
          {missionType === "T1" && (
            <>
              <mesh position={nedToThreeVec(50, midY, 2.0)} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[4.0, widY * 0.85]} />
                <meshBasicMaterial
                  color="#f59e0b"
                  transparent
                  opacity={0.14}
                  side={THREE.DoubleSide}
                  depthWrite={false}
                />
              </mesh>
              <mesh position={nedToThreeVec(15, midY, 0.05)} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[5.0, widY * 0.85]} />
                <meshBasicMaterial
                  color="#10b981"
                  transparent
                  opacity={0.18}
                  side={THREE.DoubleSide}
                  depthWrite={false}
                />
              </mesh>
            </>
          )}

          {/* T2 overlays: 30 m dive band (25-35 m) & 3 m target dive plane */}
          {missionType === "T2" && (
            <>
              <mesh position={nedToThreeVec(30, midY, 2.0)} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[10.0, 8.0]} />
                <meshBasicMaterial
                  color="#a855f7"
                  transparent
                  opacity={0.13}
                  side={THREE.DoubleSide}
                  depthWrite={false}
                />
              </mesh>
              <Line
                points={[
                  nedToThreeVec(28, -4, 3),
                  nedToThreeVec(38, -4, 3),
                  nedToThreeVec(38, 4, 3),
                  nedToThreeVec(28, 4, 3),
                  nedToThreeVec(28, -4, 3)
                ]}
                color="#f97316"
                lineWidth={1.8}
              />
            </>
          )}

          {/* Z1-A / Z1 overlays: 4 m target dive plane & 30 m return-to-2 m gate */}
          {showZ1A && (
            <>
              <mesh position={nedToThreeVec(21, 0, 4.0)} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[10.0, 7.0]} />
                <meshBasicMaterial
                  color="#a855f7"
                  transparent
                  opacity={0.16}
                  side={THREE.DoubleSide}
                  depthWrite={false}
                />
              </mesh>
              <Line
                points={[
                  nedToThreeVec(16, -3.5, 4.0),
                  nedToThreeVec(26, -3.5, 4.0),
                  nedToThreeVec(26, 3.5, 4.0),
                  nedToThreeVec(16, 3.5, 4.0),
                  nedToThreeVec(16, -3.5, 4.0)
                ]}
                color="#c084fc"
                lineWidth={1.8}
              />
              <Line
                points={[nedToThreeVec(30, -4, 2.0), nedToThreeVec(30, 4, 2.0)]}
                color="#10b981"
                lineWidth={2.5}
              />
              {missionType === "Z1-A" && (
                <mesh position={nedToThreeVec(30, midY, 0.05)} rotation={[-Math.PI / 2, 0, 0]}>
                  <planeGeometry args={[10.0, widY * 0.65]} />
                  <meshBasicMaterial
                    color="#10b981"
                    transparent
                    opacity={0.14}
                    side={THREE.DoubleSide}
                    depthWrite={false}
                  />
                </mesh>
              )}
            </>
          )}

          {/* Z1-B / Z1 overlays: 40 m & 50 m moored buoys, 20 m finish zone & 70 m forward limit */}
          {showZ1B && (
            <>
              <CompetitionBuoy x={b1[0]} y={b1[1]} seabedDepth={depth} label={`B1 (${b1[0]}m)`} />
              <CompetitionBuoy x={b2[0]} y={b2[1]} seabedDepth={depth} label={`B2 (${b2[0]}m)`} />
              <mesh position={nedToThreeVec(20, midY, 0.05)} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[6.0, widY * 0.7]} />
                <meshBasicMaterial
                  color="#10b981"
                  transparent
                  opacity={0.16}
                  side={THREE.DoubleSide}
                  depthWrite={false}
                />
              </mesh>
              <Line
                points={[
                  nedToThreeVec(rules.z1b?.forward_boundary_x_m ?? 70, y0, 0),
                  nedToThreeVec(rules.z1b?.forward_boundary_x_m ?? 70, y1, 0),
                  nedToThreeVec(rules.z1b?.forward_boundary_x_m ?? 70, y1, depth),
                  nedToThreeVec(rules.z1b?.forward_boundary_x_m ?? 70, y0, depth),
                  nedToThreeVec(rules.z1b?.forward_boundary_x_m ?? 70, y0, 0)
                ]}
                color="#ef4444"
                lineWidth={1.6}
              />
            </>
          )}

          {/* Z2 overlays: 5 m target dive box, 6 m HARD MAX danger plane, concentric 4x4/6x6/8x8 m target squares */}
          {missionType === "Z2" && (
            <>
              <Line
                points={[
                  nedToThreeVec(33, -4, 5.0),
                  nedToThreeVec(44, -4, 5.0),
                  nedToThreeVec(44, 4, 5.0),
                  nedToThreeVec(33, 4, 5.0),
                  nedToThreeVec(33, -4, 5.0)
                ]}
                color="#a855f7"
                lineWidth={1.8}
              />
              {/* Hard 6.0 m max depth ceiling warning plane (Rule 4.6.2) */}
              <mesh position={nedToThreeVec(38, 0, z2HardMax)} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[24.0, 12.0]} />
                <meshBasicMaterial
                  color="#ef4444"
                  transparent
                  opacity={0.12}
                  side={THREE.DoubleSide}
                  depthWrite={false}
                />
              </mesh>
              {/* Concentric surface breach target squares: 8x8 (cyan), 6x6 (amber), 4x4 (emerald) */}
              {(
                [
                  [z2P2, "#38bdf8", 0.08],
                  [z2P1, "#f59e0b", 0.12],
                  [z2Full, "#10b981", 0.22]
                ] as const
              ).map(([side, color, op], idx) => {
                const half = side * 0.5;
                return (
                  <group key={`z2sq-${idx}`}>
                    <mesh
                      position={nedToThreeVec(z2Center[0], z2Center[1], -0.02 - idx * 0.01)}
                      rotation={[-Math.PI / 2, 0, 0]}
                    >
                      <planeGeometry args={[side, side]} />
                      <meshBasicMaterial
                        color={color}
                        transparent
                        opacity={op}
                        side={THREE.DoubleSide}
                        depthWrite={false}
                      />
                    </mesh>
                    <Line
                      points={[
                        nedToThreeVec(z2Center[0] - half, z2Center[1] - half, -0.03),
                        nedToThreeVec(z2Center[0] + half, z2Center[1] - half, -0.03),
                        nedToThreeVec(z2Center[0] + half, z2Center[1] + half, -0.03),
                        nedToThreeVec(z2Center[0] - half, z2Center[1] + half, -0.03),
                        nedToThreeVec(z2Center[0] - half, z2Center[1] - half, -0.03)
                      ]}
                      color={color}
                      lineWidth={idx === 2 ? 2.4 : 1.4}
                    />
                  </group>
                );
              })}
              <Text
                position={nedToThreeVec(z2Center[0], z2Center[1], -0.9)}
                fontSize={0.58}
                color="#6ee7b7"
              >
                {`4×4m Target (${z2Center[0]}m)`}
              </Text>
            </>
          )}
        </group>
      )}
    </group>
  );
}

/** Semi-transparent 3D ghost SARA torpedo preview placed at each waypoint node. */
function GhostAuvMesh({
  finLayout,
  isSelected,
  isLocked,
  onClick
}: {
  finLayout: FinLayout;
  isSelected: boolean;
  isLocked: boolean;
  onClick?: () => void;
}) {
  const hullColor = isLocked ? "#94a3b8" : isSelected ? "#818cf8" : "#38bdf8";
  const noseColor = isLocked ? "#cbd5e1" : isSelected ? "#e0e7ff" : "#7dd3fc";
  const opacity = isSelected ? 0.68 : isLocked ? 0.3 : 0.42;
  const finAnglesDeg = finLayout === "X" ? [45, 135, 225, 315] : [0, 90, 180, 270];
  const scale = isSelected ? 1.85 : 1.55;

  return (
    <group
      scale={[scale, scale, scale]}
      onClick={(e) => {
        if (!onClick) return;
        e.stopPropagation();
        onClick();
      }}
    >
      {/* Main cylindrical hull */}
      <mesh rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.078, 0.078, 0.64, 16]} />
        <meshStandardMaterial
          color={hullColor}
          emissive={isSelected ? "#312e81" : "#000000"}
          transparent
          opacity={opacity}
          roughness={0.35}
          depthWrite={false}
        />
      </mesh>
      {/* Nose cone (+X forward) */}
      <mesh position={[0.43, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[0.078, 0.24, 16]} />
        <meshStandardMaterial
          color={noseColor}
          emissive={isSelected ? "#4338ca" : "#000000"}
          transparent
          opacity={Math.min(0.92, opacity + 0.22)}
          depthWrite={false}
        />
      </mesh>
      {/* Forward nose direction pointer */}
      <mesh position={[0.72, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[0.045, 0.16, 12]} />
        <meshBasicMaterial color={noseColor} transparent opacity={isSelected ? 0.95 : 0.6} />
      </mesh>
      {/* Top (+Y) dorsal ridge stripe so upright/pitch attitude reads clearly */}
      <mesh position={[0.05, 0.088, 0]}>
        <boxGeometry args={[0.42, 0.018, 0.024]} />
        <meshBasicMaterial color={noseColor} transparent opacity={isSelected ? 0.9 : 0.55} />
      </mesh>
      {/* Tail cone */}
      <mesh position={[-0.42, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
        <coneGeometry args={[0.078, 0.2, 16]} />
        <meshStandardMaterial
          color={hullColor}
          transparent
          opacity={opacity * 0.85}
          depthWrite={false}
        />
      </mesh>
      {/* Tail propeller shroud ring */}
      <mesh position={[-0.54, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
        <torusGeometry args={[0.066, 0.01, 8, 18]} />
        <meshStandardMaterial color={noseColor} transparent opacity={opacity} depthWrite={false} />
      </mesh>
      {/* 4 Tail fins in active X/+ layout */}
      {finAnglesDeg.map((azDeg, idx) => {
        const azRad = (azDeg * Math.PI) / 180;
        return (
          <group
            key={idx}
            position={[-0.44, Math.cos(azRad) * 0.082, Math.sin(azRad) * 0.082]}
            rotation={[azRad, 0, 0]}
          >
            <mesh>
              <boxGeometry args={[0.085, 0.07, 0.01]} />
              <meshStandardMaterial
                color={noseColor}
                transparent
                opacity={opacity}
                depthWrite={false}
              />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

/** Interactive 3D spline with feasibility heat coloring, ghost AUV previews & Move/Rotate gizmos. */
function PlannedSplineEditor({
  waypoints,
  onDraggingChange
}: {
  waypoints: Waypoint3D[];
  onDraggingChange: (dragging: boolean) => void;
}) {
  const splineEval = useEditorStore((s) => s.splineEval);
  const selectedIdx = useEditorStore((s) => s.selectedWpIndex);
  const gizmoTarget = useEditorStore((s) => s.gizmoTarget);
  const gizmoMode = useEditorStore((s) => s.gizmoMode);
  const uiMode = useEditorStore((s) => s.uiMode);
  const finLayout = useEditorStore((s) => s.finLayout);
  const showHandles = useEditorStore((s) => s.showHandles);
  const showGhostAuvs = useEditorStore((s) => s.showGhostAuvs);
  const lockedWaypoints = useEditorStore((s) => s.lockedWaypoints);
  const setSelectedWp = useEditorStore((s) => s.setSelectedWp);
  const updateWaypoint = useEditorStore((s) => s.updateWaypoint);

  const proxyRef = useRef<THREE.Group | null>(null);
  const [proxyObj, setProxyObj] = useState<THREE.Object3D | null>(null);
  const draggingRef = useRef(false);
  const [liveDragBadge, setLiveDragBadge] = useState<string | null>(null);

  const selectedWp = selectedIdx !== null ? waypoints[selectedIdx] : null;
  const selectedLocked = selectedIdx !== null ? Boolean(lockedWaypoints[selectedIdx]) : false;
  const handlesVisible = uiMode === "advanced" && showHandles;
  const effectiveMode = gizmoTarget === "anchor" ? gizmoMode : "translate";
  const selectedRidesProxy = Boolean(selectedWp && !selectedLocked && gizmoTarget === "anchor");

  // Compute active gizmo position & attitude in Three.js coordinates
  const activeGizmoPos = useMemo<[number, number, number] | null>(() => {
    if (!selectedWp) return null;
    if (gizmoTarget === "anchor") {
      return nedToThreeVec(selectedWp.x_m, selectedWp.y_m, selectedWp.z_m);
    }
    const t = unitTangentNedFromDeg(selectedWp.heading_deg, selectedWp.pitch_deg);
    if (gizmoTarget === "handleOut") {
      const s = selectedWp.tangent_out_scale_m / 3.0;
      return nedToThreeVec(
        selectedWp.x_m + t[0] * s,
        selectedWp.y_m + t[1] * s,
        selectedWp.z_m + t[2] * s
      );
    }
    const s = selectedWp.tangent_in_scale_m / 3.0;
    return nedToThreeVec(
      selectedWp.x_m - t[0] * s,
      selectedWp.y_m - t[1] * s,
      selectedWp.z_m - t[2] * s
    );
  }, [selectedWp, gizmoTarget]);

  const activeGizmoQuat = useMemo(() => {
    if (!selectedWp || gizmoTarget !== "anchor") {
      return new THREE.Quaternion();
    }
    return nedEulerDegToThreeQuaternion(0, selectedWp.pitch_deg, selectedWp.heading_deg);
  }, [selectedWp, gizmoTarget]);

  useEffect(() => {
    if (proxyRef.current && activeGizmoPos && !draggingRef.current) {
      proxyRef.current.position.set(activeGizmoPos[0], activeGizmoPos[1], activeGizmoPos[2]);
      proxyRef.current.quaternion.copy(activeGizmoQuat);
      setProxyObj(proxyRef.current);
    }
  }, [activeGizmoPos, activeGizmoQuat]);

  const { linePoints, vertexColors } = useMemo(() => {
    if (!splineEval || splineEval.points.length < 2) {
      return { linePoints: [] as [number, number, number][], vertexColors: [] as [number, number, number][] };
    }
    const pts: [number, number, number][] = [];
    const cols: [number, number, number][] = [];
    for (const p of splineEval.points) {
      pts.push(nedToThreeVec(p.x_m, p.y_m, p.z_m));
      if (p.violation_kinds.length > 0) {
        cols.push([0.94, 0.27, 0.27]); // Crimson violation highlight
      } else if (p.curvature_1_m > 0.25) {
        cols.push([0.96, 0.62, 0.04]); // Amber high-curvature caution
      } else {
        cols.push([0.06, 0.85, 0.65]); // Emerald feasible path
      }
    }
    return { linePoints: pts, vertexColors: cols };
  }, [splineEval]);

  const updateLiveDragBadge = () => {
    if (!proxyRef.current || !selectedWp || !draggingRef.current) return;
    if (effectiveMode === "rotate") {
      const { heading_deg, pitch_deg } = threeQuaternionToNedHeadingPitchDeg(
        proxyRef.current.quaternion,
        selectedWp.heading_deg
      );
      setLiveDragBadge(`Hdg ${heading_deg.toFixed(1)}° · Pitch ${pitch_deg >= 0 ? "+" : ""}${pitch_deg.toFixed(1)}°`);
    } else if (gizmoTarget === "anchor") {
      const p = proxyRef.current.position;
      const [nx, ny, nz] = threeToNedVec(p.x, p.y, p.z);
      setLiveDragBadge(`X ${nx.toFixed(1)} · Y ${ny.toFixed(1)} · Z ${Math.max(0, nz).toFixed(1)}m`);
    }
  };

  const commitDragTransform = () => {
    if (!proxyRef.current || selectedIdx === null || !selectedWp) return;
    if (effectiveMode === "rotate") {
      const { heading_deg, pitch_deg } = threeQuaternionToNedHeadingPitchDeg(
        proxyRef.current.quaternion,
        selectedWp.heading_deg
      );
      // Immediately normalize visual proxy to zero-roll attitude
      proxyRef.current.quaternion.copy(nedEulerDegToThreeQuaternion(0, pitch_deg, heading_deg));
      updateWaypoint(selectedIdx, { heading_deg, pitch_deg });
      return;
    }

    const p = proxyRef.current.position;
    const [nx, ny, nz] = threeToNedVec(p.x, p.y, p.z);
    if (gizmoTarget === "anchor") {
      updateWaypoint(selectedIdx, {
        x_m: Number(nx.toFixed(2)),
        y_m: Number(ny.toFixed(2)),
        z_m: Number(Math.max(0.0, nz).toFixed(2))
      });
    } else if (gizmoTarget === "handleOut") {
      const tp = tangentParamsFromNedDelta(
        nx - selectedWp.x_m,
        ny - selectedWp.y_m,
        nz - selectedWp.z_m
      );
      updateWaypoint(selectedIdx, {
        heading_deg: tp.heading_deg,
        pitch_deg: tp.pitch_deg,
        tangent_out_scale_m: tp.scale_m
      });
    } else {
      // handleIn points opposite tangent direction
      const tp = tangentParamsFromNedDelta(
        selectedWp.x_m - nx,
        selectedWp.y_m - ny,
        selectedWp.z_m - nz
      );
      updateWaypoint(selectedIdx, {
        heading_deg: tp.heading_deg,
        pitch_deg: tp.pitch_deg,
        tangent_in_scale_m: tp.scale_m
      });
    }
  };

  return (
    <group>
      {linePoints.length >= 2 && (
        <Line points={linePoints} vertexColors={vertexColors} lineWidth={3.2} />
      )}

      {/* Waypoint nodes & 3D Ghost AUV previews */}
      {waypoints.map((wp, idx) => {
        const pos = nedToThreeVec(wp.x_m, wp.y_m, wp.z_m);
        const quat = nedEulerDegToThreeQuaternion(0, wp.pitch_deg, wp.heading_deg);
        const isSel = idx === selectedIdx;
        const isLocked = Boolean(lockedWaypoints[idx]);
        const ridesProxy = isSel && selectedRidesProxy;
        const t = unitTangentNedFromDeg(wp.heading_deg, wp.pitch_deg);
        const outPos = nedToThreeVec(
          wp.x_m + (t[0] * wp.tangent_out_scale_m) / 3,
          wp.y_m + (t[1] * wp.tangent_out_scale_m) / 3,
          wp.z_m + (t[2] * wp.tangent_out_scale_m) / 3
        );
        const inPos = nedToThreeVec(
          wp.x_m - (t[0] * wp.tangent_in_scale_m) / 3,
          wp.y_m - (t[1] * wp.tangent_in_scale_m) / 3,
          wp.z_m - (t[2] * wp.tangent_in_scale_m) / 3
        );

        return (
          <group key={idx}>
            {/* Render static node + ghost AUV for every waypoint not currently riding the live gizmo proxy */}
            {!ridesProxy && (
              <group position={pos}>
                <mesh
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedWp(idx, "anchor");
                  }}
                >
                  <sphereGeometry args={[isSel ? 0.34 : 0.26, 16, 16]} />
                  <meshStandardMaterial
                    color={isLocked ? "#94a3b8" : isSel ? "#818cf8" : "#38bdf8"}
                    emissive={isSel ? "#312e81" : "#000000"}
                  />
                </mesh>
                {showGhostAuvs && (
                  <group quaternion={quat}>
                    <GhostAuvMesh
                      finLayout={finLayout}
                      isSelected={isSel}
                      isLocked={isLocked}
                      onClick={() => setSelectedWp(idx, "anchor")}
                    />
                  </group>
                )}
                <Text
                  position={[0, 1.0, 0]}
                  fontSize={0.56}
                  color={isSel ? "#eef2ff" : "#94a3b8"}
                >
                  {`WP${idx}`}
                </Text>
              </group>
            )}

            {/* Tangent handle markers (Advanced mode only for calm Basic UX) */}
            {isSel && handlesVisible && !isLocked && (
              <>
                <Line points={[inPos, pos, outPos]} color="#fbbf24" lineWidth={1.5} />
                <mesh
                  position={outPos}
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedWp(idx, "handleOut");
                  }}
                >
                  <octahedronGeometry args={[0.32]} />
                  <meshStandardMaterial
                    color={gizmoTarget === "handleOut" ? "#fb923c" : "#fcd34d"}
                  />
                </mesh>
                <mesh
                  position={inPos}
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedWp(idx, "handleIn");
                  }}
                >
                  <octahedronGeometry args={[0.28]} />
                  <meshStandardMaterial
                    color={gizmoTarget === "handleIn" ? "#fb923c" : "#fde68a"}
                  />
                </mesh>
              </>
            )}
          </group>
        );
      })}

      {/* Live interactive proxy group: moves & rotates the selected Ghost AUV smoothly at 60 FPS */}
      <group ref={proxyRef}>
        {selectedRidesProxy && (
          <>
            <mesh>
              <sphereGeometry args={[0.32, 16, 16]} />
              <meshStandardMaterial color="#818cf8" emissive="#312e81" />
            </mesh>
            {showGhostAuvs && (
              <GhostAuvMesh finLayout={finLayout} isSelected isLocked={false} />
            )}
            <Text position={[0, 1.05, 0]} fontSize={0.58} color="#eef2ff">
              {`WP${selectedIdx}`}
            </Text>
            {liveDragBadge && (
              <Html position={[0, 1.8, 0]} center>
                <div className="hud-tag">{liveDragBadge}</div>
              </Html>
            )}
          </>
        )}
      </group>

      {proxyObj && activeGizmoPos && !selectedLocked && (
        <TransformControls
          key={`gizmo-${effectiveMode}`}
          object={proxyObj}
          mode={effectiveMode}
          space={effectiveMode === "rotate" ? "local" : "world"}
          showX={effectiveMode !== "rotate"}
          showY
          showZ
          size={effectiveMode === "rotate" ? 0.92 : 0.78}
          onObjectChange={updateLiveDragBadge}
          onMouseDown={() => {
            draggingRef.current = true;
            onDraggingChange(true);
            updateLiveDragBadge();
          }}
          onMouseUp={() => {
            draggingRef.current = false;
            onDraggingChange(false);
            setLiveDragBadge(null);
            commitDragTransform();
          }}
        />
      )}
    </group>
  );
}

/** Color palette for event marker types in 3D viewport & Inspector. */
export function markerAccentColor(mk: EventMarker): string {
  if (mk.color) return mk.color;
  switch (mk.event_type) {
    case "CUSTOM":
      return "#ec4899";
    case "SET_SPEED":
      return "#22d3ee";
    case "HOLD_DEPTH":
      return "#a855f7";
    case "START_LAUNCH_ASCENT":
      return "#f97316";
    case "OPEN_HATCH":
    case "RELEASE_ROCKET":
      return "#ef4444";
    case "MISSION_STOP":
      return "#10b981";
    default:
      return "#fbbf24";
  }
}

/** Interpolate exact NED (x, y, z) along evaluated spline points at arc length s_m. */
export function sampleSplineNedAtS(
  points: SplinePoint[],
  sM: number
): [number, number, number] {
  if (points.length === 0) return [0, 0, 2];
  if (sM <= points[0].s_m) return [points[0].x_m, points[0].y_m, points[0].z_m];
  const last = points[points.length - 1];
  if (sM >= last.s_m) return [last.x_m, last.y_m, last.z_m];
  for (let i = 1; i < points.length; i++) {
    const p1 = points[i];
    if (p1.s_m >= sM) {
      const p0 = points[i - 1];
      const ds = p1.s_m - p0.s_m;
      const frac = ds > 1e-6 ? (sM - p0.s_m) / ds : 0;
      return [
        p0.x_m + frac * (p1.x_m - p0.x_m),
        p0.y_m + frac * (p1.y_m - p0.y_m),
        p0.z_m + frac * (p1.z_m - p0.z_m)
      ];
    }
  }
  return [last.x_m, last.y_m, last.z_m];
}

/** Project any 3D NED point onto the nearest arc-length s_m along evaluated spline points. */
function projectNedToSplineS(points: SplinePoint[], x: number, y: number, z: number): number {
  if (points.length === 0) return 0;
  let bestS = points[0].s_m;
  let bestD2 = Infinity;
  for (const p of points) {
    const dx = p.x_m - x;
    const dy = p.y_m - y;
    const dz = p.z_m - z;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestS = p.s_m;
    }
  }
  return Number(bestS.toFixed(2));
}

/** Interactive 3D Event Markers (Path pins, 3D spheres & crossing gates) with drag gizmo. */
function EventMarkers3D({
  markers,
  onDraggingChange
}: {
  markers: EventMarker[];
  onDraggingChange: (dragging: boolean) => void;
}) {
  const splineEval = useEditorStore((s) => s.splineEval);
  const selectedMarkerIdx = useEditorStore((s) => s.selectedMarkerIndex);
  const setSelectedMarker = useEditorStore((s) => s.setSelectedMarker);
  const updateEventMarker = useEditorStore((s) => s.updateEventMarker);

  const proxyRef = useRef<THREE.Group | null>(null);
  const [proxyObj, setProxyObj] = useState<THREE.Object3D | null>(null);
  const draggingRef = useRef(false);
  const [liveBadge, setLiveBadge] = useState<string | null>(null);

  const pts = splineEval?.points ?? [];

  const markerPositionsNed = useMemo<Array<[number, number, number]>>(
    () =>
      markers.map((mk) => {
        if (mk.trigger_mode === "arc_length") {
          return sampleSplineNedAtS(pts, mk.arc_length_m ?? 0);
        }
        return mk.center_ned_m ?? [10, 0, 2];
      }),
    [markers, pts]
  );

  const selectedMk = selectedMarkerIdx !== null ? markers[selectedMarkerIdx] ?? null : null;
  const selectedPosThree = useMemo<[number, number, number] | null>(() => {
    if (selectedMarkerIdx === null || !markerPositionsNed[selectedMarkerIdx]) return null;
    const [nx, ny, nz] = markerPositionsNed[selectedMarkerIdx];
    return nedToThreeVec(nx, ny, nz);
  }, [selectedMarkerIdx, markerPositionsNed]);

  useEffect(() => {
    if (proxyRef.current && selectedPosThree && !draggingRef.current) {
      proxyRef.current.position.set(selectedPosThree[0], selectedPosThree[1], selectedPosThree[2]);
      setProxyObj(proxyRef.current);
    }
  }, [selectedPosThree]);

  const updateBadge = () => {
    if (!proxyRef.current || !selectedMk || !draggingRef.current) return;
    const p = proxyRef.current.position;
    const [nx, ny, nz] = threeToNedVec(p.x, p.y, p.z);
    if (selectedMk.trigger_mode === "arc_length") {
      const sProj = projectNedToSplineS(pts, nx, ny, Math.max(0, nz));
      setLiveBadge(`s = ${sProj.toFixed(1)} m`);
    } else {
      setLiveBadge(`X ${nx.toFixed(1)} · Y ${ny.toFixed(1)} · Z ${Math.max(0, nz).toFixed(1)}m`);
    }
  };

  const commitDrag = () => {
    if (!proxyRef.current || selectedMarkerIdx === null || !selectedMk) return;
    const p = proxyRef.current.position;
    const [nx, ny, nz] = threeToNedVec(p.x, p.y, p.z);
    const zClamped = Number(Math.max(0, nz).toFixed(2));
    if (selectedMk.trigger_mode === "arc_length") {
      const sProj = projectNedToSplineS(pts, nx, ny, zClamped);
      const [sx, sy, sz] = sampleSplineNedAtS(pts, sProj);
      const [tx, ty, tz] = nedToThreeVec(sx, sy, sz);
      proxyRef.current.position.set(tx, ty, tz);
      updateEventMarker(selectedMarkerIdx, { arc_length_m: sProj });
    } else {
      updateEventMarker(selectedMarkerIdx, {
        center_ned_m: [Number(nx.toFixed(2)), Number(ny.toFixed(2)), zClamped]
      });
    }
  };

  const planeQuatFromNormal = (normalNed: [number, number, number] | null) => {
    const n = normalNed ?? [1, 0, 0];
    const [tx, ty, tz] = nedToThreeVec(n[0], n[1], n[2]);
    const v = new THREE.Vector3(tx, ty, tz);
    if (v.lengthSq() < 1e-6) return new THREE.Quaternion();
    v.normalize();
    return new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), v);
  };

  const renderMarkerBody = (mk: EventMarker, isSel: boolean) => {
    const color = markerAccentColor(mk);
    const label = (mk.command_name || mk.name || "marker").trim();
    return (
      <>
        {/* Central diamond beacon */}
        <mesh>
          <octahedronGeometry args={[isSel ? 0.42 : 0.32]} />
          <meshStandardMaterial
            color={color}
            emissive={color}
            emissiveIntensity={isSel ? 0.55 : 0.28}
            roughness={0.25}
          />
        </mesh>
        {/* Flagpole & pennant for crisp visibility in 3D */}
        <mesh position={[0, 0.72, 0]}>
          <cylinderGeometry args={[0.03, 0.03, 1.15, 8]} />
          <meshBasicMaterial color={color} />
        </mesh>
        <mesh position={[0.28, 1.12, 0]}>
          <boxGeometry args={[0.52, 0.28, 0.04]} />
          <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.35} />
        </mesh>
        {/* 3D proximity sphere volume */}
        {mk.trigger_mode === "sphere" && (
          <mesh>
            <sphereGeometry args={[Math.max(0.3, mk.radius_m ?? 1.5), 20, 14]} />
            <meshBasicMaterial
              color={color}
              transparent
              opacity={isSel ? 0.22 : 0.12}
              wireframe={!isSel}
              depthWrite={false}
            />
          </mesh>
        )}
        {/* 3D crossing gate plane */}
        {mk.trigger_mode === "plane" && (
          <mesh quaternion={planeQuatFromNormal(mk.plane_normal_ned)}>
            <planeGeometry args={[5.5, 3.5]} />
            <meshBasicMaterial
              color={color}
              transparent
              opacity={isSel ? 0.28 : 0.16}
              side={THREE.DoubleSide}
              depthWrite={false}
            />
          </mesh>
        )}
        <Text position={[0, 1.62, 0]} fontSize={0.5} color={isSel ? "#ffffff" : color}>
          {label}
        </Text>
      </>
    );
  };

  return (
    <group>
      {markers.map((mk, idx) => {
        const isSel = idx === selectedMarkerIdx;
        if (isSel) return null;
        const [nx, ny, nz] = markerPositionsNed[idx];
        return (
          <group
            key={`mk-${idx}`}
            position={nedToThreeVec(nx, ny, nz)}
            onClick={(e) => {
              e.stopPropagation();
              setSelectedMarker(idx);
            }}
          >
            {renderMarkerBody(mk, false)}
          </group>
        );
      })}

      {/* Live draggable proxy for selected marker */}
      <group ref={proxyRef}>
        {selectedMk && (
          <>
            {renderMarkerBody(selectedMk, true)}
            {liveBadge && (
              <Html position={[0, 2.25, 0]} center>
                <div className="hud-tag">{liveBadge}</div>
              </Html>
            )}
          </>
        )}
      </group>

      {proxyObj && selectedPosThree && selectedMk && (
        <TransformControls
          key={`marker-gizmo-${selectedMarkerIdx}`}
          object={proxyObj}
          mode="translate"
          space="world"
          size={0.74}
          onObjectChange={updateBadge}
          onMouseDown={() => {
            draggingRef.current = true;
            onDraggingChange(true);
            updateBadge();
          }}
          onMouseUp={() => {
            draggingRef.current = false;
            onDraggingChange(false);
            setLiveBadge(null);
            commitDrag();
          }}
        />
      )}
    </group>
  );
}

/** 3D SARA torpedo hull + opening nose hatch + X/+ tail fins + model rocket mesh. */
function SaraVehicleAndRocket({
  frame,
  finLayout
}: {
  frame: TelemetryFrame;
  finLayout: FinLayout;
}) {
  const hullRef = useRef<THREE.Group | null>(null);
  const propRef = useRef<THREE.Mesh | null>(null);
  const customCadGeometry = useEditorStore((s) => s.customCadGeometry);

  const x = frame.true_x_m ?? frame.est_x_m ?? 0;
  const y = frame.true_y_m ?? frame.est_y_m ?? 0;
  const z = frame.true_z_m ?? frame.est_z_m ?? 0;
  const roll = frame.true_roll_deg ?? frame.est_roll_deg ?? 0;
  const pitch = frame.true_pitch_deg ?? frame.est_pitch_deg ?? 0;
  const yaw = frame.true_yaw_deg ?? frame.est_yaw_deg ?? 0;
  const hatchFrac = frame.hatch_open_frac ?? 0;

  const posThree = nedToThreeVec(x, y, z);
  const quatThree = useMemo(
    () => nedEulerDegToThreeQuaternion(roll, pitch, yaw),
    [roll, pitch, yaw]
  );

  useFrame((_, delta) => {
    if (hullRef.current) {
      hullRef.current.quaternion.copy(quatThree);
    }
    if (propRef.current) {
      const rpm = frame.act_prop_rpm ?? 0;
      propRef.current.rotation.x += (rpm / 60) * 0.4 * delta;
    }
  });

  // Visual scale 1.8x so 1.15 m torpedo is clearly legible in 70 m arena
  const visScale = 1.8;
  const finAnglesDeg = finLayout === "X" ? [45, 135, 225, 315] : [0, 90, 180, 270];
  const finDefs = [
    frame.act_fin1_deg ?? 0,
    frame.act_fin2_deg ?? 0,
    frame.act_fin3_deg ?? 0,
    frame.act_fin4_deg ?? 0
  ];

  const hasRocket =
    frame.rocket_attached === 0 &&
    frame.rocket_pos_x_m !== null &&
    frame.rocket_pos_y_m !== null &&
    frame.rocket_pos_z_m !== null;

  return (
    <group>
      {/* SARA Torpedo Hull (+X nose, +Y up, +Z starboard) */}
      <group
        ref={hullRef}
        position={posThree}
        quaternion={quatThree}
        scale={[visScale, visScale, visScale]}
      >
        {customCadGeometry ? (
          /* Imported team CAD .STL mesh aligned to SARA body frame */
          <mesh geometry={customCadGeometry}>
            <meshStandardMaterial color="#f97316" roughness={0.32} metalness={0.18} />
          </mesh>
        ) : (
          <>
            {/* Main cylindrical body (TEKNOFEST Rule 3.3.15 high-visibility orange) */}
            <mesh rotation={[0, 0, Math.PI / 2]}>
              <cylinderGeometry args={[0.08, 0.08, 0.68, 20]} />
              <meshStandardMaterial color="#f97316" roughness={0.35} metalness={0.15} />
            </mesh>
            {/* Tapered nose */}
            <mesh position={[0.45, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
              <coneGeometry args={[0.08, 0.24, 20]} />
              <meshStandardMaterial color="#fb923c" roughness={0.35} />
            </mesh>
            {/* Tapered tail cone */}
            <mesh position={[-0.44, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
              <coneGeometry args={[0.08, 0.22, 20]} />
              <meshStandardMaterial color="#ea580c" roughness={0.4} />
            </mesh>
            {/* Mandatory tail propeller shroud ring (Rule 3.4.22) */}
            <mesh position={[-0.56, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
              <torusGeometry args={[0.068, 0.012, 10, 24]} />
              <meshStandardMaterial color="#cbd5e1" metalness={0.5} roughness={0.3} />
            </mesh>
          </>
        )}
        {/* Articulated nose hatch flap */}
        <group position={[0.46, 0.06, 0]} rotation={[0, 0, hatchFrac * 1.45]}>
          <mesh position={[0.06, 0.01, 0]}>
            <boxGeometry args={[0.14, 0.02, 0.08]} />
            <meshStandardMaterial color="#facc15" />
          </mesh>
        </group>
        {/* Spinning propeller blades */}
        <mesh ref={propRef} position={[-0.56, 0, 0]}>
          <boxGeometry args={[0.015, 0.11, 0.024]} />
          <meshStandardMaterial color="#38bdf8" />
        </mesh>
        {/* 4 Tail fins in live X or + layout */}
        {finAnglesDeg.map((azDeg, idx) => {
          const azRad = (azDeg * Math.PI) / 180;
          // Clockwise from top (+Y) looking forward along +X -> y = cos(az), z = sin(az)
          const fy = Math.cos(azRad) * 0.085;
          const fz = Math.sin(azRad) * 0.085;
          return (
            <group
              key={idx}
              position={[-0.46, fy, fz]}
              rotation={[azRad, (finDefs[idx] * Math.PI) / 180, 0]}
            >
              <mesh>
                <boxGeometry args={[0.09, 0.075, 0.01]} />
                <meshStandardMaterial color="#e2e8f0" />
              </mesh>
            </group>
          );
        })}

        {/* Floating live HUD tag */}
        <Html position={[0, 0.24, 0]} center distanceFactor={24}>
          <div className="hud-tag">
            {frame.fsm_state} · z={z.toFixed(2)}m · θ={pitch.toFixed(1)}°
          </div>
        </Html>
      </group>

      {/* Oriented 6-DOF 3D Model Rocket Mesh (fuselage + ogive nose + 4 stabilizing fins) */}
      {hasRocket && (
        <group
          position={nedToThreeVec(
            frame.rocket_pos_x_m!,
            frame.rocket_pos_y_m!,
            frame.rocket_pos_z_m!
          )}
          quaternion={nedEulerDegToThreeQuaternion(
            frame.rocket_roll_deg ?? 0,
            frame.rocket_pitch_deg ?? (frame.rocket_impacted ? -30 : 30),
            frame.rocket_yaw_deg ?? 0
          )}
          scale={[2.4, 2.4, 2.4]}
        >
          {/* Main 300x60 mm rocket body (+X forward along nose) */}
          <mesh rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.03, 0.03, 0.21, 16]} />
            <meshStandardMaterial
              color={frame.rocket_impacted ? "#10b981" : "#f8fafc"}
              emissive={frame.rocket_impacted ? "#065f46" : "#334155"}
              roughness={0.3}
            />
          </mesh>
          {/* Red nose cone */}
          <mesh position={[0.145, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
            <coneGeometry args={[0.03, 0.09, 16]} />
            <meshStandardMaterial
              color={frame.rocket_impacted ? "#34d399" : "#ef4444"}
              emissive={frame.rocket_impacted ? "#047857" : "#991b1b"}
              roughness={0.3}
            />
          </mesh>
          {/* Red tail stripe */}
          <mesh position={[-0.085, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.031, 0.031, 0.04, 16]} />
            <meshStandardMaterial color="#ef4444" roughness={0.35} />
          </mesh>
          {/* 4 stabilizing tail fins */}
          {[0, 90, 180, 270].map((azDeg, idx) => {
            const azRad = (azDeg * Math.PI) / 180;
            return (
              <group
                key={`rfin-${idx}`}
                position={[-0.085, Math.cos(azRad) * 0.036, Math.sin(azRad) * 0.036]}
                rotation={[azRad, 0, 0]}
              >
                <mesh>
                  <boxGeometry args={[0.05, 0.036, 0.005]} />
                  <meshStandardMaterial color="#ef4444" />
                </mesh>
              </group>
            );
          })}
        </group>
      )}
    </group>
  );
}

/** Multi-track trajectory overlay: SIL Ground Truth, SIL EKF Estimate, Rocket Arc & Real CSV Log. */
function MultiTrackOverlay() {
  const simResult = useEditorStore((s) => s.simResult);
  const realLog = useEditorStore((s) => s.realLog);
  const showSilTrue = useEditorStore((s) => s.showSilTrue);
  const showSilEst = useEditorStore((s) => s.showSilEst);
  const showRealLog = useEditorStore((s) => s.showRealLog);

  const { truePts, estPts, rocketPts } = useMemo(() => {
    if (!simResult) return { truePts: [], estPts: [], rocketPts: [] };
    const tPts: [number, number, number][] = [];
    const ePts: [number, number, number][] = [];
    const rPts: [number, number, number][] = [];
    for (const f of simResult.frames) {
      if (f.true_x_m !== null && f.true_y_m !== null && f.true_z_m !== null) {
        tPts.push(nedToThreeVec(f.true_x_m, f.true_y_m, f.true_z_m));
      }
      if (f.est_x_m !== null && f.est_y_m !== null && f.est_z_m !== null) {
        ePts.push(nedToThreeVec(f.est_x_m, f.est_y_m, f.est_z_m));
      }
      if (
        f.rocket_attached === 0 &&
        f.rocket_pos_x_m !== null &&
        f.rocket_pos_y_m !== null &&
        f.rocket_pos_z_m !== null
      ) {
        rPts.push(nedToThreeVec(f.rocket_pos_x_m, f.rocket_pos_y_m, f.rocket_pos_z_m));
      }
    }
    return { truePts: tPts, estPts: ePts, rocketPts: rPts };
  }, [simResult]);

  const realPts = useMemo(() => {
    if (!realLog) return [];
    const pts: [number, number, number][] = [];
    for (const f of realLog.frames) {
      const x = f.true_x_m ?? f.est_x_m;
      const y = f.true_y_m ?? f.est_y_m;
      const z = f.true_z_m ?? f.est_z_m ?? f.meas_depth_m;
      if (x !== null && y !== null && z !== null) {
        pts.push(nedToThreeVec(x, y, z));
      }
    }
    return pts;
  }, [realLog]);

  return (
    <group>
      {showSilTrue && truePts.length >= 2 && (
        <Line points={truePts} color="#38bdf8" lineWidth={2.4} />
      )}
      {showSilEst && estPts.length >= 2 && (
        <Line points={estPts} color="#c084fc" lineWidth={1.6} dashed dashSize={0.6} gapSize={0.35} />
      )}
      {rocketPts.length >= 2 && (
        <Line points={rocketPts} color="#ef4444" lineWidth={2.2} />
      )}
      {showRealLog && realPts.length >= 2 && (
        <Line points={realPts} color="#f59e0b" lineWidth={2.4} />
      )}
    </group>
  );
}

/** Main React Three Fiber 3D competition viewport. */
export function Scene3D() {
  const rules = useEditorStore((s) => s.rules);
  const mission = useEditorStore((s) => s.mission);
  const simResult = useEditorStore((s) => s.simResult);
  const frameIndex = useEditorStore((s) => s.frameIndex);
  const finLayout = useEditorStore((s) => s.finLayout);
  const showPlanned = useEditorStore((s) => s.showPlanned);
  const showOverlays = useEditorStore((s) => s.showOverlays);
  const showMarkers = useEditorStore((s) => s.showMarkers);
  const enableWaves = useEditorStore((s) => s.enableWaves);
  const waveModel = useEditorStore((s) => s.waveModel);
  const significantWaveHeightM = useEditorStore((s) => s.significantWaveHeightM);
  const uiMode = useEditorStore((s) => s.uiMode);
  const [dragging, setDragging] = useState(false);

  const splashes = useMemo(
    () => (simResult ? extractSplashEvents(simResult.frames) : []),
    [simResult]
  );

  if (!rules || !mission) {
    return <div className="viewport-placeholder">Loading 3D arena...</div>;
  }

  const activeFrame =
    simResult && simResult.frames.length > 0
      ? simResult.frames[Math.min(frameIndex, simResult.frames.length - 1)]
      : null;

  return (
    <div className="scene-container">
      <Canvas camera={{ fov: 45, near: 0.1, far: 500 }}>
        <color attach="background" args={["#0f1522"]} />
        <fog attach="fog" args={["#0f1522", 110, 240]} />
        <hemisphereLight args={["#7dd3fc", "#0c1524", 0.72]} />
        <directionalLight position={[28, 52, 24]} intensity={1.15} color="#f0f9ff" />
        <directionalLight position={[-18, 22, -24]} intensity={0.45} color="#93c5fd" />

        <CameraRig dragging={dragging} arena={rules.arena} />
        <CompetitionArena
          rules={rules}
          missionType={mission.mission_type}
          showOverlays={showOverlays}
          enableWaves={enableWaves}
          waveModel={waveModel}
          significantWaveHeightM={significantWaveHeightM}
          activeFrame={activeFrame}
          splashes={splashes}
        />

        {showPlanned && (
          <PlannedSplineEditor waypoints={mission.waypoints} onDraggingChange={setDragging} />
        )}

        {showMarkers && mission.event_markers.length > 0 && (
          <EventMarkers3D markers={mission.event_markers} onDraggingChange={setDragging} />
        )}

        <MultiTrackOverlay />

        {simResult && simResult.frames.length > 0 && (
          <HydroParticles
            frames={simResult.frames}
            frameIndex={frameIndex}
            splashes={splashes}
          />
        )}

        {activeFrame && (
          <SaraVehicleAndRocket
            frame={activeFrame}
            finLayout={simResult?.fin_layout ?? finLayout}
          />
        )}
      </Canvas>

      {/* Subtle bottom-left coordinate convention badge in Advanced mode */}
      {uiMode === "advanced" && (
        <div className="coord-badge">
          NED (+x_s out · +y_s stbd · +z_s depth)
        </div>
      )}
    </div>
  );
}
