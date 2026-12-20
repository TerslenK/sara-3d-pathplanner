import { Text } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { nedToThreeVec } from "../math/frames";
import type { ArenaBounds, TelemetryFrame, WaveModel } from "../types/sara";
import type { SplashEvent } from "./HydroEffects";

const WATER_VERT = /* glsl */ `
  uniform float uTime;
  uniform float uWaveAmp;

  // Dynamic AUV Kelvin wake uniforms (Three.js world XZ, unit heading XZ, speed m/s, NED depth m)
  uniform vec2 uAuvXZ;
  uniform vec2 uAuvDirXZ;
  uniform float uAuvSpeed;
  uniform float uAuvDepth;
  uniform float uAuvActive;

  // Up to 4 simultaneous expanding circular splash waves: (xThree, zThree, age_s, strength)
  uniform vec4 uSplash0;
  uniform vec4 uSplash1;
  uniform vec4 uSplash2;
  uniform vec4 uSplash3;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vCrest;
  varying float vWakeFoam;
  varying float vSplashFoam;

  // Evaluate ambient + Kelvin V-wake + circular breach splash height at world (x, z)
  float evalSurfaceHeight(vec2 xz, out float wakeFoam, out float splashFoam) {
    float x = xz.x;
    float z = xz.y;

    // 1. Ambient directional ocean swells + capillary ripples
    float a1 = uWaveAmp * 0.52;
    float a2 = uWaveAmp * 0.28;
    float a3 = uWaveAmp * 0.14;
    float a4 = uWaveAmp * 0.08;
    float h = a1 * sin(0.42 * x + 0.16 * z - uTime * 1.35)
            + a2 * sin(-0.25 * x + 0.58 * z - uTime * 1.75)
            + a3 * sin(0.95 * x - 0.72 * z - uTime * 2.40)
            + a4 * sin(1.65 * x + 1.35 * z - uTime * 3.10);

    wakeFoam = 0.0;
    splashFoam = 0.0;

    // 2. Dynamic AUV bow wave & Kelvin V-wake when riding fast or shallow/surfacing
    if (uAuvActive > 0.5 && uAuvSpeed > 0.25) {
      float depthFactor = exp(-max(0.0, uAuvDepth) * 0.72);
      float speedFactor = smoothstep(0.25, 2.6, uAuvSpeed);
      float wakeGain = depthFactor * speedFactor;

      if (wakeGain > 0.02) {
        vec2 rel = xz - uAuvXZ;
        vec2 fwd = normalize(uAuvDirXZ + vec2(1e-5, 0.0));
        vec2 right = vec2(-fwd.y, fwd.x);
        float along = dot(rel, fwd); // > 0 ahead of bow, < 0 behind stern
        float perp = abs(dot(rel, right));

        // Bow pressure crest right ahead of nose
        float bowDist = length(rel - fwd * 0.65);
        float bowCrest = exp(-bowDist * bowDist * 0.85) * 0.24 * wakeGain;
        h += bowCrest;
        wakeFoam += exp(-bowDist * bowDist * 1.35) * 0.75 * wakeGain;

        // Trailing Kelvin V-wedge (half-angle ~19.5 deg -> tan ~ 0.36)
        if (along < 0.4 && along > -22.0) {
          float back = max(0.0, -along);
          float armPos = 0.36 * back + 0.22;
          float distToArm = abs(perp - armPos);
          float decay = exp(-back * 0.115) * smoothstep(0.0, 0.7, back);

          // Diverging Kelvin wave arms
          float armEnv = exp(-distToArm * distToArm * (1.25 / (1.0 + back * 0.14)));
          float armWave = cos(distToArm * 3.8 - back * 0.9 + uTime * 2.2) * armEnv * 0.26 * decay * wakeGain;

          // Transverse stern ripples inside wedge
          float inside = 1.0 - smoothstep(armPos * 0.75, armPos * 1.18, perp);
          float transWave = sin(back * 2.1 - uTime * 4.2) * inside * 0.11 * decay * wakeGain;

          h += armWave + transWave;

          // Aerated white propeller wash + Kelvin arm foam crests
          float sternWash = exp(-perp * perp * 2.4) * exp(-back * 0.26) * smoothstep(0.0, 0.4, back);
          wakeFoam += (armEnv * 0.55 * decay + sternWash * 0.95) * wakeGain;
        }
      }
    }

    // 3. Expanding concentric breach & rocket-impact splash rings
    vec4 sp[4];
    sp[0] = uSplash0;
    sp[1] = uSplash1;
    sp[2] = uSplash2;
    sp[3] = uSplash3;

    for (int i = 0; i < 4; i++) {
      float age = sp[i].z;
      float strength = sp[i].w;
      if (strength > 0.01 && age >= 0.0 && age < 6.0) {
        float r = length(xz - sp[i].xy);
        float front = age * 3.4; // Ring wave speed ~3.4 m/s
        float dr = r - front;
        float env = exp(-dr * dr * 0.42) * exp(-age * 0.58) * exp(-r * 0.09);
        float ringWave = cos(dr * 3.6 - age * 2.5) * env * 0.34 * strength;
        h += ringWave;

        // Bright foaming splash crater near impact + leading wave crest
        float crater = exp(-r * r * 0.9) * exp(-age * 2.2) * strength;
        splashFoam += clamp(env * 0.85 * strength + crater * 1.1, 0.0, 1.2);
      }
    }

    return h;
  }

  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    float wf = 0.0;
    float sf = 0.0;
    float h = evalSurfaceHeight(wp.xz, wf, sf);

    // Finite-difference surface normal captures ambient swells + Kelvin V-wake + splash rings
    float eps = 0.22;
    float dummyW = 0.0;
    float dummyS = 0.0;
    float hx = evalSurfaceHeight(wp.xz + vec2(eps, 0.0), dummyW, dummyS);
    float hz = evalSurfaceHeight(wp.xz + vec2(0.0, eps), dummyW, dummyS);
    vec3 N = normalize(vec3(-(hx - h) / eps, 1.0, -(hz - h) / eps));

    wp.y += h;
    vWorldPos = wp.xyz;
    vNormal = N;
    vCrest = h / max(uWaveAmp + 0.12, 0.05);
    vWakeFoam = clamp(wf, 0.0, 1.0);
    vSplashFoam = clamp(sf, 0.0, 1.0);

    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const WATER_FRAG = /* glsl */ `
  uniform float uTime;
  uniform float uXMin;
  uniform float uXMax;
  uniform float uYMin;
  uniform float uYMax;
  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying float vCrest;
  varying float vWakeFoam;
  varying float vSplashFoam;

  void main() {
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 N = gl_FrontFacing ? normalize(vNormal) : -normalize(vNormal);

    // Subtle procedural micro-ripple normal perturbation for glistening realism
    float m1 = sin(vWorldPos.x * 3.8 + vWorldPos.z * 2.7 + uTime * 2.8);
    float m2 = cos(vWorldPos.x * 2.9 - vWorldPos.z * 4.4 - uTime * 2.3);
    N = normalize(N + vec3(m1 * 0.032, 0.0, m2 * 0.032));

    // Physical Schlick Fresnel: clear looking straight down, reflective at grazing angles
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = 0.05 + 0.95 * pow(1.0 - ndotv, 3.3);

    // Crisp dual directional sun/sky specular glints
    vec3 L1 = normalize(vec3(0.42, 0.78, 0.45));
    vec3 H1 = normalize(L1 + V);
    float spec1 = pow(max(dot(N, H1), 0.0), 100.0);

    vec3 L2 = normalize(vec3(-0.35, 0.65, -0.55));
    vec3 H2 = normalize(L2 + V);
    float spec2 = pow(max(dot(N, H2), 0.0), 44.0);

    vec3 deepTint = vec3(0.03, 0.25, 0.42);
    vec3 shallowTint = vec3(0.08, 0.56, 0.76);
    vec3 skyReflect = vec3(0.46, 0.80, 0.97);

    vec3 col = mix(deepTint, shallowTint, clamp(0.5 + 0.45 * vCrest, 0.0, 1.0));
    col = mix(col, skyReflect, fresnel * 0.72);
    col += vec3(0.95, 0.98, 1.0) * (spec1 * 0.92 + spec2 * 0.22);

    // Dynamic white-water foam on fast Kelvin V-wake & surface breach splash rings
    float foamTex = 0.65 + 0.35 * sin(vWorldPos.x * 5.2 - uTime * 3.4) * cos(vWorldPos.z * 5.5 + uTime * 2.9);
    float dynamicFoam = clamp((vWakeFoam * 0.78 + vSplashFoam * 0.95) * foamTex, 0.0, 0.92);
    col = mix(col, vec3(0.90, 0.97, 1.0), dynamicFoam);

    // Delicate shoreline & boundary meniscus foam line
    float edgeX = min(vWorldPos.x - uXMin, uXMax - vWorldPos.x);
    float edgeZ = min(vWorldPos.z - uYMin, uYMax - vWorldPos.z);
    float edgeDist = min(edgeX, edgeZ);
    float meniscus = 1.0 - smoothstep(0.0, 0.55, edgeDist);
    float shoreFoam = (1.0 - smoothstep(0.0, 1.15, vWorldPos.x - uXMin)) * (0.45 + 0.55 * sin(vWorldPos.z * 2.1 + uTime * 2.4));
    col = mix(col, vec3(0.84, 0.95, 1.0), clamp(meniscus * 0.35 + max(shoreFoam, 0.0) * 0.25, 0.0, 0.65));

    // Keep base water clear while letting wake/splash foam pop crisply
    float alpha = clamp(0.11 + fresnel * 0.44 + spec1 * 0.42 + dynamicFoam * 0.55 + meniscus * 0.22, 0.10, 0.84);
    gl_FragColor = vec4(col, alpha);
  }
`;

const SEABED_GRID_VERT = /* glsl */ `
  varying vec3 vWorldPos;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SEABED_GRID_FRAG = /* glsl */ `
  uniform float uTime;
  varying vec3 vWorldPos;

  float gridFactor(vec2 coord, float spacing, float widthPx) {
    vec2 g = abs(fract(coord / spacing - 0.5) - 0.5) / (fwidth(coord / spacing) + 1e-5);
    float d = min(g.x, g.y);
    return 1.0 - smoothstep(widthPx * 0.5, widthPx * 0.5 + 1.0, d);
  }

  float causticPattern(vec2 p, float t) {
    vec2 q1 = p * 0.42 + vec2(t * 0.22, -t * 0.16);
    vec2 q2 = p * 0.55 + vec2(-t * 0.18, t * 0.24);
    float w1 = sin(q1.x * 2.1 + sin(q1.y * 1.9 + t * 0.7));
    float w2 = cos(q2.y * 2.3 + cos(q2.x * 2.0 - t * 0.6));
    float c = abs(w1 + w2) * 0.5;
    return pow(clamp(1.0 - c, 0.0, 1.0), 4.2);
  }

  void main() {
    vec2 xz = vWorldPos.xz;
    float camDist = length(cameraPosition - vWorldPos);

    vec3 baseCol = mix(vec3(0.068, 0.095, 0.145), vec3(0.048, 0.072, 0.115), clamp(xz.x / 70.0, 0.0, 1.0));

    float caust = causticPattern(xz, uTime);
    baseCol += vec3(0.035, 0.135, 0.185) * caust * 0.55;

    float minorFade = 1.0 - smoothstep(28.0, 85.0, camDist);
    float g1 = gridFactor(xz, 1.0, 0.9) * 0.16 * minorFade;
    float g5 = gridFactor(xz, 5.0, 1.25) * 0.34;
    float g10 = gridFactor(xz, 10.0, 1.6) * 0.58;

    float dCenter = abs(xz.y) / (fwidth(xz.y) + 1e-5);
    float centerLine = (1.0 - smoothstep(0.9, 2.0, dCenter)) * 0.68;
    float dShore = abs(xz.x) / (fwidth(xz.x) + 1e-5);
    float shoreLine = (1.0 - smoothstep(1.0, 2.2, dShore)) * 0.72;

    vec3 col = baseCol;
    col = mix(col, vec3(0.24, 0.35, 0.50), g1);
    col = mix(col, vec3(0.27, 0.44, 0.64), g5);
    col = mix(col, vec3(0.36, 0.60, 0.84), g10);
    col = mix(col, vec3(0.45, 0.52, 0.96), centerLine);
    col = mix(col, vec3(0.22, 0.82, 0.92), shoreLine);

    gl_FragColor = vec4(col, 0.96);
  }
`;

const DEPTH_WALL_VERT = /* glsl */ `
  varying vec3 vWorldPos;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const DEPTH_WALL_FRAG = /* glsl */ `
  uniform float uDepth;
  varying vec3 vWorldPos;

  float gridLine(float coord, float spacing, float widthPx) {
    float g = abs(fract(coord / spacing - 0.5) - 0.5) / (fwidth(coord / spacing) + 1e-5);
    return 1.0 - smoothstep(widthPx * 0.5, widthPx * 0.5 + 1.0, g);
  }

  void main() {
    float x = vWorldPos.x;
    float depth = -vWorldPos.y;
    float frac = clamp(depth / max(uDepth, 0.1), 0.0, 1.0);

    vec3 col = mix(vec3(0.05, 0.24, 0.38), vec3(0.03, 0.08, 0.16), frac);

    float z1 = gridLine(depth, 1.0, 1.0) * 0.24;
    float x5 = gridLine(x, 5.0, 1.0) * 0.16;
    float x10 = gridLine(x, 10.0, 1.4) * 0.32;

    float d2m = abs(depth - 2.0) / (fwidth(depth) + 1e-5);
    float cruise2m = (1.0 - smoothstep(0.7, 1.8, d2m)) * 0.42;

    col = mix(col, vec3(0.32, 0.58, 0.80), max(z1, x5));
    col = mix(col, vec3(0.42, 0.68, 0.92), x10);
    col = mix(col, vec3(0.16, 0.80, 0.64), cruise2m);

    float alpha = clamp(0.075 + z1 * 0.45 + x10 * 0.35 + cruise2m * 0.45, 0.05, 0.48);
    gl_FragColor = vec4(col, alpha);
  }
`;

const VOLUME_WALL_VERT = /* glsl */ `
  varying vec3 vWorldPos;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const VOLUME_WALL_FRAG = /* glsl */ `
  uniform float uDepth;
  varying vec3 vWorldPos;
  void main() {
    float frac = clamp(-vWorldPos.y / max(uDepth, 0.1), 0.0, 1.0);
    vec3 col = mix(vec3(0.08, 0.45, 0.65), vec3(0.03, 0.12, 0.24), frac);
    float alpha = mix(0.075, 0.03, frac);
    gl_FragColor = vec4(col, alpha);
  }
`;

/** Realistic animated water surface with live AUV Kelvin V-wake, breach splash rings, caustics & NED grid. */
export function WaterAndGrid({
  arena,
  enableWaves,
  waveModel = "airy",
  significantWaveHeightM = 0.25,
  activeFrame,
  splashes
}: {
  arena: ArenaBounds;
  enableWaves: boolean;
  waveModel?: WaveModel;
  significantWaveHeightM?: number;
  activeFrame: TelemetryFrame | null;
  splashes: SplashEvent[];
}) {
  const lenX = arena.x_max_m - arena.x_min_m;
  const widY = arena.y_max_m - arena.y_min_m;
  const depth = arena.seabed_depth_m;
  const midX = 0.5 * (arena.x_min_m + arena.x_max_m);
  const midY = 0.5 * (arena.y_min_m + arena.y_max_m);

  const waterMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const seabedMatRef = useRef<THREE.ShaderMaterial | null>(null);

  const visualWaveAmp = !enableWaves
    ? 0.045
    : waveModel === "jonswap"
      ? Math.max(0.12, Math.min(0.65, significantWaveHeightM * 0.72))
      : 0.14;

  const waterUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uWaveAmp: { value: visualWaveAmp },
      uXMin: { value: arena.x_min_m },
      uXMax: { value: arena.x_max_m },
      uYMin: { value: arena.y_min_m },
      uYMax: { value: arena.y_max_m },
      uAuvXZ: { value: new THREE.Vector2(0, 0) },
      uAuvDirXZ: { value: new THREE.Vector2(1, 0) },
      uAuvSpeed: { value: 0 },
      uAuvDepth: { value: 10 },
      uAuvActive: { value: 0 },
      uSplash0: { value: new THREE.Vector4(0, 0, -1, 0) },
      uSplash1: { value: new THREE.Vector4(0, 0, -1, 0) },
      uSplash2: { value: new THREE.Vector4(0, 0, -1, 0) },
      uSplash3: { value: new THREE.Vector4(0, 0, -1, 0) }
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  const seabedUniforms = useMemo(() => ({ uTime: { value: 0 } }), []);
  const depthWallUniforms = useMemo(() => ({ uDepth: { value: depth } }), [depth]);
  const volumeWallUniforms = useMemo(() => ({ uDepth: { value: depth } }), [depth]);

  useEffect(() => {
    if (waterMatRef.current) {
      waterMatRef.current.uniforms.uWaveAmp.value = visualWaveAmp;
      waterMatRef.current.uniforms.uXMin.value = arena.x_min_m;
      waterMatRef.current.uniforms.uXMax.value = arena.x_max_m;
      waterMatRef.current.uniforms.uYMin.value = arena.y_min_m;
      waterMatRef.current.uniforms.uYMax.value = arena.y_max_m;
    }
  }, [arena, visualWaveAmp]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    if (waterMatRef.current) {
      const u = waterMatRef.current.uniforms;
      u.uTime.value += dt;

      if (activeFrame) {
        const xNed = activeFrame.true_x_m ?? activeFrame.est_x_m ?? 0;
        const yNed = activeFrame.true_y_m ?? activeFrame.est_y_m ?? 0;
        const zNed = activeFrame.true_z_m ?? activeFrame.est_z_m ?? 0;
        const yawRad = ((activeFrame.true_yaw_deg ?? activeFrame.est_yaw_deg ?? 0) * Math.PI) / 180;
        const spd = Math.abs(activeFrame.true_u_mps ?? activeFrame.est_u_mps ?? 0);
        const [xt, , zt] = nedToThreeVec(xNed, yNed, zNed);

        (u.uAuvXZ.value as THREE.Vector2).set(xt, zt);
        (u.uAuvDirXZ.value as THREE.Vector2).set(Math.cos(yawRad), Math.sin(yawRad));
        u.uAuvSpeed.value = spd;
        u.uAuvDepth.value = zNed;
        u.uAuvActive.value = 1;

        // Populate up to 4 active expanding splash rings around current simulation time
        const nowT = activeFrame.time_s;
        const activeSplashes: SplashEvent[] = [];
        for (let i = splashes.length - 1; i >= 0 && activeSplashes.length < 4; i--) {
          const age = nowT - splashes[i].simTime;
          if (age >= 0 && age <= 6.0) {
            activeSplashes.push(splashes[i]);
          }
        }
        const slots = [u.uSplash0.value, u.uSplash1.value, u.uSplash2.value, u.uSplash3.value] as THREE.Vector4[];
        for (let s = 0; s < 4; s++) {
          const ev = activeSplashes[s];
          if (ev) {
            slots[s].set(ev.xThree, ev.zThree, nowT - ev.simTime, ev.strength);
          } else {
            slots[s].set(0, 0, -1, 0);
          }
        }
      } else {
        u.uAuvActive.value = 0;
        (u.uSplash0.value as THREE.Vector4).set(0, 0, -1, 0);
        (u.uSplash1.value as THREE.Vector4).set(0, 0, -1, 0);
        (u.uSplash2.value as THREE.Vector4).set(0, 0, -1, 0);
        (u.uSplash3.value as THREE.Vector4).set(0, 0, -1, 0);
      }
    }
    if (seabedMatRef.current) {
      seabedMatRef.current.uniforms.uTime.value += dt;
    }
  });

  const xTicks = useMemo(() => {
    const out: number[] = [];
    for (let x = Math.ceil(arena.x_min_m / 10) * 10; x <= arena.x_max_m + 0.01; x += 10) {
      out.push(x);
    }
    return out;
  }, [arena.x_min_m, arena.x_max_m]);

  const yTicks = useMemo(() => {
    const out: number[] = [];
    for (let y = Math.ceil(arena.y_min_m / 5) * 5; y <= arena.y_max_m + 0.01; y += 5) {
      out.push(y);
    }
    return out;
  }, [arena.y_min_m, arena.y_max_m]);

  const zTicks = useMemo(() => {
    const out: number[] = [];
    for (let z = 0; z <= depth + 0.01; z += depth <= 6 ? 1 : 2) {
      out.push(z);
    }
    return out;
  }, [depth]);

  return (
    <group>
      {/* Higher-resolution water mesh (128x64) so Kelvin V-wake & circular breach rings displace smoothly */}
      <mesh
        position={nedToThreeVec(midX, midY, 0)}
        rotation={[-Math.PI / 2, 0, 0]}
        renderOrder={2}
      >
        <planeGeometry args={[lenX, widY, 128, 64]} />
        <shaderMaterial
          ref={waterMatRef}
          vertexShader={WATER_VERT}
          fragmentShader={WATER_FRAG}
          uniforms={waterUniforms}
          transparent
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Seabed with subtle animated underwater caustics + razor-sharp anti-aliased 1m/5m/10m NED grid */}
      <mesh position={nedToThreeVec(midX, midY, depth)} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[lenX, widY, 1, 1]} />
        <shaderMaterial
          ref={seabedMatRef}
          vertexShader={SEABED_GRID_VERT}
          fragmentShader={SEABED_GRID_FRAG}
          uniforms={seabedUniforms}
          transparent
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Far-side vertical depth ruler grid (at y = y_min_m) */}
      <mesh position={nedToThreeVec(midX, arena.y_min_m, 0.5 * depth)}>
        <planeGeometry args={[lenX, depth, 1, 1]} />
        <shaderMaterial
          vertexShader={DEPTH_WALL_VERT}
          fragmentShader={DEPTH_WALL_FRAG}
          uniforms={depthWallUniforms}
          transparent
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Translucent side & open-sea water-column glass walls */}
      <mesh position={nedToThreeVec(midX, arena.y_max_m, 0.5 * depth)}>
        <planeGeometry args={[lenX, depth]} />
        <shaderMaterial
          vertexShader={VOLUME_WALL_VERT}
          fragmentShader={VOLUME_WALL_FRAG}
          uniforms={volumeWallUniforms}
          transparent
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </mesh>
      <mesh
        position={nedToThreeVec(arena.x_max_m, midY, 0.5 * depth)}
        rotation={[0, -Math.PI / 2, 0]}
      >
        <planeGeometry args={[widY, depth]} />
        <shaderMaterial
          vertexShader={VOLUME_WALL_VERT}
          fragmentShader={VOLUME_WALL_FRAG}
          uniforms={volumeWallUniforms}
          transparent
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Concrete/dock shore launch wall at x_s = 0 */}
      <mesh position={nedToThreeVec(-0.18, midY, 0.5 * depth - 0.15)}>
        <boxGeometry args={[0.36, depth + 0.5, widY + 0.6]} />
        <meshStandardMaterial color="#2a3142" roughness={0.75} metalness={0.1} transparent opacity={0.72} />
      </mesh>
      <mesh position={nedToThreeVec(0.02, midY, -0.02)}>
        <boxGeometry args={[0.06, 0.08, widY]} />
        <meshBasicMaterial color="#38bdf8" transparent opacity={0.65} />
      </mesh>

      {/* Calibrated shore-distance labels (x_s along +y_max edge) */}
      {xTicks.map((x) => (
        <Text
          key={`x-${x}`}
          position={nedToThreeVec(x, arena.y_max_m + 1.35, depth)}
          rotation={[-Math.PI / 2, 0, 0]}
          fontSize={0.95}
          color={x === 10 || x === 30 || x === 50 ? "#cbd5e1" : "#64748b"}
          anchorX="center"
          anchorY="middle"
        >
          {`${x}m`}
        </Text>
      ))}

      {/* Lateral starboard/port labels (y_s along open-sea end) */}
      {yTicks.map((y) => (
        <Text
          key={`y-${y}`}
          position={nedToThreeVec(arena.x_max_m + 1.4, y, depth)}
          rotation={[-Math.PI / 2, 0, 0]}
          fontSize={0.82}
          color={y === 0 ? "#818cf8" : "#64748b"}
          anchorX="left"
          anchorY="middle"
        >
          {y === 0 ? "0m (CL)" : `${y > 0 ? "+" : ""}${y}m`}
        </Text>
      ))}

      {/* Vertical depth scale ticks (+z_s downward along shore edge) */}
      {zTicks.map((z) => (
        <Text
          key={`z-${z}`}
          position={nedToThreeVec(-1.35, arena.y_min_m, z)}
          fontSize={0.82}
          color={z === 2 ? "#34d399" : z === 0 ? "#7dd3fc" : "#64748b"}
          anchorX="right"
          anchorY="middle"
        >
          {`${z}m`}
        </Text>
      ))}
    </group>
  );
}
