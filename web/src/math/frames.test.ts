import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  NED_TO_THREE_MATRIX_3,
  nedEulerDegToThreeQuaternion,
  nedToThreeVec,
  tangentParamsFromNedDelta,
  threeQuaternionToNedHeadingPitchDeg,
  threeToNedVec,
  unitTangentNedFromDeg
} from "./frames";

describe("NED <-> Three.js Option A transform layer", () => {
  it("has determinant +1 and exact vector round-trips", () => {
    expect(NED_TO_THREE_MATRIX_3.determinant()).toBeCloseTo(1.0, 12);

    const ned: [number, number, number] = [32.5, -4.2, 2.75];
    const th = nedToThreeVec(...ned);
    expect(th).toEqual([32.5, -2.75, -4.2]);
    const back = threeToNedVec(...th);
    expect(back[0]).toBeCloseTo(ned[0], 12);
    expect(back[1]).toBeCloseTo(ned[1], 12);
    expect(back[2]).toBeCloseTo(ned[2], 12);
  });

  it("maps +30 deg nose-up pitch, +90 deg starboard yaw, and +90 deg starboard-down roll", () => {
    // +30 deg pitch lifts nose (+X) upward toward +Y in Three.js
    const qPitch = nedEulerDegToThreeQuaternion(0, 30, 0);
    const nosePitch = new THREE.Vector3(1, 0, 0).applyQuaternion(qPitch);
    expect(nosePitch.x).toBeCloseTo(Math.cos(Math.PI / 6), 10);
    expect(nosePitch.y).toBeCloseTo(Math.sin(Math.PI / 6), 10);
    expect(nosePitch.z).toBeCloseTo(0, 10);

    // +90 deg yaw turns nose (+X) starboard toward +Z in Three.js
    const qYaw = nedEulerDegToThreeQuaternion(0, 0, 90);
    const noseYaw = new THREE.Vector3(1, 0, 0).applyQuaternion(qYaw);
    expect(noseYaw.x).toBeCloseTo(0, 10);
    expect(noseYaw.y).toBeCloseTo(0, 10);
    expect(noseYaw.z).toBeCloseTo(1, 10);

    // +90 deg roll moves starboard wing (+Z) downward toward -Y in Three.js
    const qRoll = nedEulerDegToThreeQuaternion(90, 0, 0);
    const wingRoll = new THREE.Vector3(0, 0, 1).applyQuaternion(qRoll);
    expect(wingRoll.x).toBeCloseTo(0, 10);
    expect(wingRoll.y).toBeCloseTo(-1, 10);
    expect(wingRoll.z).toBeCloseTo(0, 10);
  });

  it("round-trips 3D NED tangent handles cleanly", () => {
    const t = unitTangentNedFromDeg(35, -18);
    const out = tangentParamsFromNedDelta(t[0] * 2.0, t[1] * 2.0, t[2] * 2.0);
    expect(out.heading_deg).toBeCloseTo(35, 1);
    expect(out.pitch_deg).toBeCloseTo(-18, 1);
    expect(out.scale_m).toBeCloseTo(6.0, 2);
  });

  it("round-trips Three.js rotation quaternions back to exact NED heading & nose-up pitch", () => {
    const cases: Array<[number, number]> = [
      [0, 0],
      [90, 30],
      [-45, -20],
      [180, 12],
      [-135, 45]
    ];
    for (const [hdg, pitch] of cases) {
      const q = nedEulerDegToThreeQuaternion(0, pitch, hdg);
      const res = threeQuaternionToNedHeadingPitchDeg(q);
      // Compare angle difference modulo 360 for +/-180 equivalence
      const dHdg = ((res.heading_deg - hdg + 540) % 360) - 180;
      expect(dHdg).toBeCloseTo(0, 1);
      expect(res.pitch_deg).toBeCloseTo(pitch, 1);
    }
  });
});
