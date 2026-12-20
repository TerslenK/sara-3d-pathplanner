import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { nedEulerDegToThreeQuaternion, nedToThreeVec } from "../math/frames";
import type { TelemetryFrame } from "../types/sara";

export interface SplashEvent {
  simTime: number;
  xThree: number;
  zThree: number;
  strength: number;
  kind: "breach" | "rocket_impact";
}

/**
 * Deterministically extract surface-breach, re-entry, and rocket-impact splash events
 * from a simulation trajectory so waves & spray remain exact even when scrubbing playback.
 */
export function extractSplashEvents(frames: TelemetryFrame[]): SplashEvent[] {
  if (frames.length < 2) return [];
  const events: SplashEvent[] = [];
  let lastBreachTime = -10;
  let rocketImpactedSeen = false;

  for (let i = 1; i < frames.length; i++) {
    const prev = frames[i - 1];
    const curr = frames[i];
    const zPrev = prev.true_z_m ?? prev.est_z_m ?? 0;
    const zCurr = curr.true_z_m ?? curr.est_z_m ?? 0;
    const xCurr = curr.true_x_m ?? curr.est_x_m ?? 0;
    const yCurr = curr.true_y_m ?? curr.est_y_m ?? 0;
    const speed = Math.abs(curr.true_u_mps ?? curr.est_u_mps ?? 0);

    // Detect SARA emerging through or plunging across the water surface (z = 0.28 m threshold)
    const crossedUp = zPrev > 0.28 && zCurr <= 0.28;
    const crossedDown = zPrev <= 0.18 && zCurr > 0.18 && curr.time_s > 0.4;
    if ((crossedUp || crossedDown) && curr.time_s - lastBreachTime > 1.2) {
      const [xt, , zt] = nedToThreeVec(xCurr, yCurr, 0);
      events.push({
        simTime: curr.time_s,
        xThree: xt,
        zThree: zt,
        strength: Math.min(1.6, 0.65 + speed * 0.42),
        kind: "breach"
      });
      lastBreachTime = curr.time_s;
    }

    // Detect T2 model rocket water impact splash
    if (!rocketImpactedSeen && curr.rocket_impacted === 1 && curr.rocket_pos_x_m !== null && curr.rocket_pos_y_m !== null) {
      const [rx, , rz] = nedToThreeVec(curr.rocket_pos_x_m, curr.rocket_pos_y_m, 0);
      events.push({
        simTime: curr.time_s,
        xThree: rx,
        zThree: rz,
        strength: 1.35,
        kind: "rocket_impact"
      });
      rocketImpactedSeen = true;
    }
  }

  return events;
}

/** Deterministic pseudo-random helper in [0, 1) for scrub-safe particle positioning. */
function hash01(seed: number): number {
  const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

const MAX_BUBBLES = 110;
const MAX_SPRAY = 96;

/**
 * Scrub-safe 3D underwater propeller bubble trail + ballistic surface-breach / impact water spray.
 * Driven purely from telemetry frame history so pausing or scrubbing freezes splashes crisply.
 */
export function HydroParticles({
  frames,
  frameIndex,
  splashes
}: {
  frames: TelemetryFrame[];
  frameIndex: number;
  splashes: SplashEvent[];
}) {
  const bubbleRef = useRef<THREE.InstancedMesh | null>(null);
  const sprayRef = useRef<THREE.InstancedMesh | null>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const sternLocal = useMemo(() => new THREE.Vector3(-0.98, 0, 0), []);

  useFrame(() => {
    if (frames.length === 0) return;
    const clampedIdx = Math.min(frameIndex, frames.length - 1);
    const cur = frames[clampedIdx];
    const nowT = cur.time_s;

    // 1. Underwater propeller cavitation & wake bubble stream behind stern
    if (bubbleRef.current) {
      let bCount = 0;
      const lookbackFrames = Math.min(clampedIdx, 42);
      for (let k = 0; k <= lookbackFrames && bCount < MAX_BUBBLES; k++) {
        const fIdx = clampedIdx - k;
        const f = frames[fIdx];
        const age = nowT - f.time_s;
        if (age < 0 || age > 2.6) continue;

        const rpm = Math.abs(f.act_prop_rpm ?? 0);
        const speed = Math.abs(f.true_u_mps ?? 0);
        const zNed = f.true_z_m ?? f.est_z_m ?? 0;
        // Only emit underwater bubbles when propeller is spinning and submerged
        if (rpm < 300 || zNed < 0.08) continue;

        const xNed = f.true_x_m ?? f.est_x_m ?? 0;
        const yNed = f.true_y_m ?? f.est_y_m ?? 0;
        const roll = f.true_roll_deg ?? f.est_roll_deg ?? 0;
        const pitch = f.true_pitch_deg ?? f.est_pitch_deg ?? 0;
        const yaw = f.true_yaw_deg ?? f.est_yaw_deg ?? 0;

        const [px, py, pz] = nedToThreeVec(xNed, yNed, zNed);
        const q = nedEulerDegToThreeQuaternion(roll, pitch, yaw);
        const stern = sternLocal.clone().applyQuaternion(q);

        // Emit 2-3 bubbles per frame proportional to speed/RPM
        const perFrame = speed > 1.7 || rpm > 2000 ? 3 : 2;
        for (let j = 0; j < perFrame && bCount < MAX_BUBBLES; j++) {
          const seed = fIdx * 17 + j * 53;
          const spread = 0.06 + age * (0.14 + speed * 0.06);
          const ox = (hash01(seed + 1) - 0.5) * spread;
          const oz = (hash01(seed + 2) - 0.5) * spread;
          // Bubbles gently rise toward water surface Y = 0 and never float into air
          const rise = age * (0.28 + hash01(seed + 3) * 0.22);
          const by = Math.min(-0.04, py + stern.y + rise);
          const life = 1.0 - age / 2.6;
          const rad = (0.04 + hash01(seed + 4) * 0.055) * Math.max(0.15, life);

          dummy.position.set(px + stern.x + ox, by, pz + stern.z + oz);
          dummy.scale.setScalar(rad);
          dummy.updateMatrix();
          bubbleRef.current.setMatrixAt(bCount, dummy.matrix);
          bCount++;
        }
      }

      // Hide unused instances cleanly
      dummy.scale.setScalar(0);
      dummy.updateMatrix();
      for (let i = bCount; i < MAX_BUBBLES; i++) {
        bubbleRef.current.setMatrixAt(i, dummy.matrix);
      }
      bubbleRef.current.instanceMatrix.needsUpdate = true;
    }

    // 2. Ballistic 3D water spray droplets on surface breach, fast surface skimming & rocket impact
    if (sprayRef.current) {
      let sCount = 0;
      const g = 9.81;

      // Active discrete breach & rocket-impact splashes
      for (let eIdx = 0; eIdx < splashes.length && sCount < MAX_SPRAY; eIdx++) {
        const ev = splashes[eIdx];
        const age = nowT - ev.simTime;
        if (age < 0 || age > 1.35) continue;

        const droplets = ev.kind === "breach" ? 36 : 28;
        for (let j = 0; j < droplets && sCount < MAX_SPRAY; j++) {
          const seed = eIdx * 313 + j * 29;
          const theta = hash01(seed + 1) * Math.PI * 2;
          const horizV = (0.8 + hash01(seed + 2) * 2.2) * ev.strength;
          const upV = (2.1 + hash01(seed + 3) * 3.1) * ev.strength;
          const y = upV * age - 0.5 * g * age * age;
          if (y < -0.05) continue;

          const x = ev.xThree + Math.cos(theta) * horizV * age;
          const z = ev.zThree + Math.sin(theta) * horizV * age;
          const fade = Math.max(0, 1.0 - age / 1.35);
          const rad = (0.055 + hash01(seed + 4) * 0.065) * fade;

          dummy.position.set(x, y, z);
          dummy.scale.setScalar(rad);
          dummy.updateMatrix();
          sprayRef.current.setMatrixAt(sCount, dummy.matrix);
          sCount++;
        }
      }

      // Continuous bow spray when riding fast right at/above the surface (z < 0.45 m)
      const zCur = cur.true_z_m ?? cur.est_z_m ?? 2;
      const speedCur = Math.abs(cur.true_u_mps ?? cur.est_u_mps ?? 0);
      if (zCur < 0.45 && speedCur > 0.65 && sCount < MAX_SPRAY) {
        const xCur = cur.true_x_m ?? cur.est_x_m ?? 0;
        const yCur = cur.true_y_m ?? cur.est_y_m ?? 0;
        const yawRad = ((cur.true_yaw_deg ?? cur.est_yaw_deg ?? 0) * Math.PI) / 180;
        const [ax, , az] = nedToThreeVec(xCur, yCur, 0);
        const dirX = Math.cos(yawRad);
        const dirZ = Math.sin(yawRad);
        const rightX = -dirZ;
        const rightZ = dirX;

        const bowSprayCount = Math.min(24, MAX_SPRAY - sCount);
        for (let j = 0; j < bowSprayCount; j++) {
          const seed = clampedIdx * 11 + j * 37;
          const localAge = hash01(seed + 1) * 0.48;
          const side = j % 2 === 0 ? 1 : -1;
          const latV = side * (0.65 + hash01(seed + 2) * 1.15) * (0.6 + speedCur * 0.35);
          const backV = -speedCur * (0.25 + hash01(seed + 3) * 0.4);
          const upV = (1.1 + hash01(seed + 4) * 1.45) * (0.55 + speedCur * 0.3);
          const y = upV * localAge - 0.5 * g * localAge * localAge;
          if (y < 0) continue;

          const dx = dirX * (0.55 + backV * localAge) + rightX * (latV * localAge);
          const dz = dirZ * (0.55 + backV * localAge) + rightZ * (latV * localAge);
          const rad = (0.045 + hash01(seed + 5) * 0.045) * (1 - localAge / 0.48);

          dummy.position.set(ax + dx, y, az + dz);
          dummy.scale.setScalar(rad);
          dummy.updateMatrix();
          sprayRef.current.setMatrixAt(sCount, dummy.matrix);
          sCount++;
        }
      }

      dummy.scale.setScalar(0);
      dummy.updateMatrix();
      for (let i = sCount; i < MAX_SPRAY; i++) {
        sprayRef.current.setMatrixAt(i, dummy.matrix);
      }
      sprayRef.current.instanceMatrix.needsUpdate = true;
    }
  });

  return (
    <group>
      {/* Underwater rising propeller bubbles */}
      <instancedMesh ref={bubbleRef} args={[undefined, undefined, MAX_BUBBLES]} frustumCulled={false}>
        <sphereGeometry args={[1, 8, 8]} />
        <meshStandardMaterial
          color="#bae6fd"
          emissive="#38bdf8"
          emissiveIntensity={0.25}
          transparent
          opacity={0.55}
          roughness={0.15}
          depthWrite={false}
        />
      </instancedMesh>

      {/* Above-surface breach & rocket-impact spray droplets */}
      <instancedMesh ref={sprayRef} args={[undefined, undefined, MAX_SPRAY]} frustumCulled={false}>
        <sphereGeometry args={[1, 8, 8]} />
        <meshBasicMaterial color="#e0f2fe" transparent opacity={0.85} depthWrite={false} />
      </instancedMesh>
    </group>
  );
}
