/**
 * Explicit, tested transformation layer between TEKNOFEST 2027 NED physics coordinates
 * (+x_s shore->sea, +y_s starboard, +z_s depth down) and Three.js rendering coordinates
 * (Option A, det = +1, proper right-handed rotation R_x(+90 deg)):
 *
 *   X_three =  x_s
 *   Y_three = -z_s  (up)
 *   Z_three =  y_s  (starboard)
 *
 * Matches Python `sara_sim.core.frames` bit-for-bit.
 */

import * as THREE from "three";

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

/** Option A rotation matrix P = R_x(+90 deg): det(P) = +1, orthogonal. */
export const NED_TO_THREE_MATRIX_3 = new THREE.Matrix3().set(
  1, 0, 0,
  0, 0, -1,
  0, 1, 0
);

/** Unit quaternion [x, y, z, w] for R_x(+90 deg) matching Python NED_TO_THREE_QUAT. */
const SQRT1_2 = Math.SQRT1_2;
export const NED_TO_THREE_QUAT = new THREE.Quaternion(SQRT1_2, 0, 0, SQRT1_2);
export const THREE_TO_NED_QUAT = NED_TO_THREE_QUAT.clone().conjugate();

/** Convert NED position/vector (x_s, y_s, z_s) [m] to Three.js [X, Y_up, Z] [m]. */
export function nedToThreeVec(x_s: number, y_s: number, z_s: number): [number, number, number] {
  return [x_s, -z_s, y_s];
}

/** Convert Three.js [X, Y_up, Z] [m] back to NED (x_s, y_s, z_s) [m]. */
export function threeToNedVec(xThree: number, yThree: number, zThree: number): [number, number, number] {
  return [xThree, zThree, -yThree];
}

/**
 * Convert 3-2-1 NED Euler angles (psi yaw -> theta pitch nose-up -> phi roll) [deg]
 * into a Three.js world unit quaternion for a mesh authored with +X nose, +Y up, +Z starboard.
 */
export function nedEulerDegToThreeQuaternion(
  rollDeg: number,
  pitchDeg: number,
  yawDeg: number
): THREE.Quaternion {
  const hr = 0.5 * rollDeg * DEG2RAD;
  const hp = 0.5 * pitchDeg * DEG2RAD;
  const hy = 0.5 * yawDeg * DEG2RAD;

  const cr = Math.cos(hr);
  const sr = Math.sin(hr);
  const cp = Math.cos(hp);
  const sp = Math.sin(hp);
  const cy = Math.cos(hy);
  const sy = Math.sin(hy);

  // Exact 3-2-1 body-to-NED quaternion (matching Python euler_rad_to_quat)
  const qw = cr * cp * cy + sr * sp * sy;
  const qx = sr * cp * cy - cr * sp * sy;
  const qy = cr * sp * cy + sr * cp * sy;
  const qz = cr * cp * sy - sr * sp * cy;

  const qNed = new THREE.Quaternion(qx, qy, qz, qw).normalize();
  // Similarity transform q_three = q_P * q_ned * q_P^*
  return NED_TO_THREE_QUAT.clone().multiply(qNed).multiply(THREE_TO_NED_QUAT).normalize();
}

/** Compute unit NED tangent vector from heading_deg (psi) and nose-up pitch_deg (theta). */
export function unitTangentNedFromDeg(
  headingDeg: number,
  pitchDeg: number
): [number, number, number] {
  const psi = headingDeg * DEG2RAD;
  const theta = pitchDeg * DEG2RAD;
  const cp = Math.cos(theta);
  return [cp * Math.cos(psi), cp * Math.sin(psi), -Math.sin(theta)];
}

/** Extract heading_deg, pitch_deg, and cubic Bezier scale (3 * handle_len) from a NED vector. */
export function tangentParamsFromNedDelta(
  dx: number,
  dy: number,
  dz: number
): { heading_deg: number; pitch_deg: number; scale_m: number } {
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) {
    return { heading_deg: 0, pitch_deg: 0, scale_m: 1.0 };
  }
  const tx = dx / len;
  const ty = dy / len;
  const tz = dz / len;
  const heading_deg = Math.atan2(ty, tx) * RAD2DEG;
  const pitch_deg = Math.asin(Math.max(-1, Math.min(1, -tz))) * RAD2DEG;
  return {
    heading_deg: Number(heading_deg.toFixed(2)),
    pitch_deg: Number(pitch_deg.toFixed(2)),
    scale_m: Number(Math.max(0.5, len * 3.0).toFixed(2))
  };
}

/**
 * Extract NED 3-2-1 heading_deg (psi) and nose-up pitch_deg (theta) from a Three.js world
 * quaternion representing a vehicle authored with +X nose, +Y up, +Z starboard.
 */
export function threeQuaternionToNedHeadingPitchDeg(
  qThree: THREE.Quaternion,
  fallbackHeadingDeg = 0
): { heading_deg: number; pitch_deg: number } {
  const fwdThree = new THREE.Vector3(1, 0, 0).applyQuaternion(qThree).normalize();
  const [fx, fy, fz] = threeToNedVec(fwdThree.x, fwdThree.y, fwdThree.z);
  const pitch_deg = Math.asin(Math.max(-1, Math.min(1, -fz))) * RAD2DEG;
  const horiz = Math.hypot(fx, fy);
  const heading_deg = horiz > 1e-6 ? Math.atan2(fy, fx) * RAD2DEG : fallbackHeadingDeg;
  return {
    heading_deg: Number(heading_deg.toFixed(1)),
    pitch_deg: Number(Math.max(-85, Math.min(85, pitch_deg)).toFixed(1))
  };
}
