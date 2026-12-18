import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

/**
 * A procedural low-poly ant, built once and drawn for every ant with GPU
 * instancing (one draw call for the whole colony).
 *
 * The ant faces +x, stands on y = 0, and is about 1 unit (one grid cell) long.
 * Per-vertex attributes let the vertex shader animate it:
 *   aLeg   leg index 0-5 (0-2 left, 3-5 right), or -1 for the body
 *   aPivot hip joint the leg swings around
 *   aTint  1 on the abdomen (slightly glossier, redder chitin)
 * Per-instance attributes (set every frame):
 *   aGait  walking phase, advanced by the distance the ant really moved
 */

const BODY_LEG = -1;

function tag(g: THREE.BufferGeometry, leg: number, pivot: THREE.Vector3, tint: number): THREE.BufferGeometry {
  const geo = g.index ? g.toNonIndexed() : g;
  geo.deleteAttribute('uv');
  const n = geo.attributes.position.count;
  geo.setAttribute('aLeg', new THREE.Float32BufferAttribute(new Array(n).fill(leg), 1));
  const piv = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) piv.set([pivot.x, pivot.y, pivot.z], i * 3);
  geo.setAttribute('aPivot', new THREE.BufferAttribute(piv, 3));
  geo.setAttribute('aTint', new THREE.Float32BufferAttribute(new Array(n).fill(tint), 1));
  return geo;
}

function ellipsoid(rx: number, ry: number, rz: number, x: number, y: number, detail = 1): THREE.BufferGeometry {
  const g = new THREE.IcosahedronGeometry(1, detail);
  g.scale(rx, ry, rz);
  g.translate(x, y, 0);
  return g;
}

/** A thin cylinder from a to b. */
function segment(a: THREE.Vector3, b: THREE.Vector3, r: number): THREE.BufferGeometry {
  const dir = new THREE.Vector3().subVectors(b, a);
  const g = new THREE.CylinderGeometry(r * 0.8, r, dir.length(), 5, 1, false);
  g.translate(0, dir.length() / 2, 0);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize()));
  g.translate(a.x, a.y, a.z);
  return g;
}

export function createAntGeometry(): THREE.BufferGeometry {
  const zero = new THREE.Vector3();
  const parts: THREE.BufferGeometry[] = [];
  const H = 0.16; // body height above ground

  // Body: head, thorax, petiole (waist), gaster (abdomen).
  parts.push(tag(ellipsoid(0.11, 0.085, 0.095, 0.3, H + 0.02), BODY_LEG, zero, 0));
  parts.push(tag(ellipsoid(0.15, 0.07, 0.065, 0.1, H), BODY_LEG, zero, 0));
  parts.push(tag(ellipsoid(0.04, 0.04, 0.035, -0.06, H - 0.005, 0), BODY_LEG, zero, 0));
  parts.push(tag(ellipsoid(0.2, 0.13, 0.13, -0.25, H + 0.03), BODY_LEG, zero, 1));

  // Mandibles.
  for (const s of [-1, 1]) {
    parts.push(tag(segment(new THREE.Vector3(0.38, H - 0.01, 0.035 * s), new THREE.Vector3(0.45, H - 0.03, 0.012 * s), 0.012), BODY_LEG, zero, 0));
  }

  // Antennae: elbowed, two segments each.
  for (const s of [-1, 1]) {
    const base = new THREE.Vector3(0.36, H + 0.07, 0.04 * s);
    const elbow = new THREE.Vector3(0.43, H + 0.2, 0.1 * s);
    const tip = new THREE.Vector3(0.58, H + 0.14, 0.16 * s);
    parts.push(tag(segment(base, elbow, 0.01), BODY_LEG, zero, 0));
    parts.push(tag(segment(elbow, tip, 0.008), BODY_LEG, zero, 0));
  }

  // Six legs from the thorax, each a femur (up and out) and tibia (down to the ground).
  const hipsX = [0.17, 0.1, 0.03];
  const reach = [0.16, 0.02, -0.16]; // front legs reach forward, back legs back
  for (let side = 0; side < 2; side++) {
    const s = side === 0 ? 1 : -1;
    for (let k = 0; k < 3; k++) {
      const hip = new THREE.Vector3(hipsX[k], H - 0.02, 0.05 * s);
      const knee = new THREE.Vector3(hipsX[k] + reach[k] * 0.5, H + 0.08, 0.22 * s);
      const foot = new THREE.Vector3(hipsX[k] + reach[k], 0.0, 0.36 * s);
      const leg = side * 3 + k;
      parts.push(tag(segment(hip, knee, 0.016), leg, hip, 0));
      parts.push(tag(segment(knee, foot, 0.012), leg, hip, 0));
    }
  }

  // Each part keeps its own smooth normals (transformed along with it).
  return mergeGeometries(parts)!;
}

/**
 * Ant material: glossy dark chitin with a reddish abdomen, legs swung in the
 * vertex shader in a tripod gait (front+back on one side move with the middle
 * leg on the other side), as real ants walk.
 */
export function createAntMaterial(): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({ color: 0x2a1a12, roughness: 0.38, metalness: 0.1 });
  m.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aLeg;
        attribute vec3 aPivot;
        attribute float aTint;
        attribute float aGait;
        varying float vTint;`,
      )
      .replace(
        '#include <begin_vertex>',
        `vec3 transformed = vec3(position);
        if (aLeg >= 0.0) {
          float side = aLeg < 3.0 ? 0.0 : 1.0;
          float k = mod(aLeg, 3.0);
          float group = mod(k + side, 2.0);          // tripod: L0 L2 R1 vs R0 R2 L1
          float s = sin(aGait + group * 3.14159265);
          vec3 p = transformed - aPivot;
          float ang = s * 0.45;
          float c = cos(ang), sn = sin(ang);
          p = vec3(c * p.x - sn * p.z, p.y, sn * p.x + c * p.z);
          p.y += max(0.0, -s) * 0.07 * clamp(length(p.xz) / 0.3, 0.0, 1.0); // lift while swinging forward
          transformed = p + aPivot;
        }
        vTint = aTint;`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vTint;`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.32, 0.12, 0.07), vTint * 0.35);`,
      );
  };
  return m;
}
