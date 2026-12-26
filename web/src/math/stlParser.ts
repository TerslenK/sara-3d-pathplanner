/** Zero-dependency binary & ASCII .STL parser building centered, X-aligned Three.js BufferGeometry. */

import * as THREE from "three";

export function parseStlToBufferGeometry(buffer: ArrayBuffer): THREE.BufferGeometry {
  const bytes = new Uint8Array(buffer);
  let positions: Float32Array;

  const isBinary = (() => {
    if (bytes.byteLength < 84) return false;
    const view = new DataView(buffer);
    const triCount = view.getUint32(80, true);
    return triCount > 0 && 84 + 50 * triCount === bytes.byteLength;
  })();

  if (isBinary) {
    const view = new DataView(buffer);
    const triCount = view.getUint32(80, true);
    positions = new Float32Array(triCount * 9);
    let offset = 84;
    for (let i = 0; i < triCount; i++) {
      offset += 12; // skip facet normal
      for (let v = 0; v < 3; v++) {
        const base = i * 9 + v * 3;
        positions[base] = view.getFloat32(offset, true);
        positions[base + 1] = view.getFloat32(offset + 4, true);
        positions[base + 2] = view.getFloat32(offset + 8, true);
        offset += 12;
      }
      offset += 2; // attribute byte count
    }
  } else {
    const text = new TextDecoder().decode(bytes);
    const verts: number[] = [];
    const regex = /vertex\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/g;
    let m: RegExpExecArray | null;
    while ((m = regex.exec(text)) !== null) {
      verts.push(Number(m[1]), Number(m[2]), Number(m[3]));
    }
    if (verts.length < 9) {
      throw new Error("Invalid or empty STL file.");
    }
    positions = new Float32Array(verts);
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.computeBoundingBox();
  const bb = geom.boundingBox!;
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  bb.getSize(size);
  bb.getCenter(center);

  // Center at origin & auto-scale mm -> m when SolidWorks/Fusion exports in millimeters
  geom.translate(-center.x, -center.y, -center.z);
  const maxSpan = Math.max(size.x, size.y, size.z);
  if (maxSpan > 5.0) {
    geom.scale(0.001, 0.001, 0.001);
  }

  // Align longest CAD axis with SARA body +X (forward)
  if (size.y >= size.x && size.y >= size.z) {
    geom.rotateZ(-Math.PI / 2);
  } else if (size.z >= size.x && size.z >= size.y) {
    geom.rotateY(Math.PI / 2);
  }

  geom.computeVertexNormals();
  return geom;
}
