import * as THREE from 'three';

/** Mesh vertices per world cell along each axis (smooth curves, not one bump per cell). */
const RES = 3;
/** Height of one pellet's worth of soil, before spreading into a heap (world units). */
const PELLET_H = 0.26;
/** Blur passes: soil slumps into a heap with sloping sides instead of a column per cell. */
const SLUMP = 4;
/** Soil thinner than this is not there at all. */
const MIN_H = 0.012;
/** Over this thickness the edge fades in, so soil feathers into the ground instead of a hard rim. */
const FEATHER = 0.09;
/** Lift of the faded edge above the ground (avoids flicker where they meet). */
const LIFT = 0.012;

const SOIL_DARK = new THREE.Color(0x6f4d33);
const SOIL_LIGHT = new THREE.Color(0x9c7552);

/** Smooth value noise in 0..1 (bilinear between lattice points `scale` cells apart). */
function vnoise(x: number, y: number, scale: number, k: number): number {
  const fx = x / scale, fy = y / scale;
  const ix = Math.floor(fx), iy = Math.floor(fy);
  let tx = fx - ix, ty = fy - iy;
  tx = tx * tx * (3 - 2 * tx);
  ty = ty * ty * (3 - 2 * ty);
  const n = (a: number, b: number) => noise(a * 92821 + b * 68917, k);
  const top = n(ix, iy) * (1 - tx) + n(ix + 1, iy) * tx;
  const bot = n(ix, iy + 1) * (1 - tx) + n(ix + 1, iy + 1) * tx;
  return top * (1 - ty) + bot * ty;
}

function noise(i: number, k: number): number {
  let h = Math.imul(i ^ Math.imul(k, 0x9e3779b1), 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return (h & 0xffff) / 0xffff;
}

/**
 * Soil the ants brought up, drawn as one continuous earth surface over the ground: the engine's
 * pellets per cell are spread (as loose soil slumps) into a heap, meshed at RES vertices per
 * cell and laid on the terrain. Where there is no soil the surface sinks under the ground. The
 * entrance stays open, so the hole sits in a crater at the top of the mound.
 */
export class SoilMound {
  readonly mesh: THREE.Mesh;
  private cols = 0;
  private rows = 0;
  private x0 = 0;
  private y0 = 0;
  private signature = -1;
  private lastBuild = 0;

  constructor() {
    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, transparent: true }));
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.visible = false;
  }

  /**
   * `soil` holds pellets per world cell (0 where there is none). Rebuilds only when the soil
   * changed, and at most every `minMs` milliseconds.
   */
  update(
    soil: Uint8Array,
    W: number,
    H: number,
    heightAt: (x: number, y: number) => number,
    hole: { x: number; y: number; r: number } | null,
    minMs = 150,
  ): void {
    let sig = 0, any = false;
    let bx0 = W, by0 = H, bx1 = -1, by1 = -1;
    for (let i = 0; i < soil.length; i++) {
      const v = soil[i];
      if (!v) continue;
      any = true;
      sig = (Math.imul(sig, 31) + i * 7 + v) | 0;
      const x = i % W, y = (i / W) | 0;
      if (x < bx0) bx0 = x;
      if (x > bx1) bx1 = x;
      if (y < by0) by0 = y;
      if (y > by1) by1 = y;
    }
    if (!any) {
      this.mesh.visible = false;
      this.signature = 0;
      return;
    }
    const now = performance.now();
    if (sig === this.signature || now - this.lastBuild < minMs) return;
    this.signature = sig;
    this.lastBuild = now;

    // Work area: the soil's bounding box plus room for the slopes.
    const m = SLUMP + 2;
    const x0 = Math.max(0, bx0 - m), y0 = Math.max(0, by0 - m);
    const x1 = Math.min(W - 1, bx1 + m), y1 = Math.min(H - 1, by1 + m);
    const cw = x1 - x0 + 1, ch = y1 - y0 + 1;

    // Height per cell, then slump (box blur), keeping the volume.
    let hgt = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) hgt[y * cw + x] = soil[(y + y0) * W + x + x0] * PELLET_H;
    let tmp = new Float32Array(cw * ch);
    for (let p = 0; p < SLUMP; p++) {
      for (let y = 0; y < ch; y++) {
        for (let x = 0; x < cw; x++) {
          let s = 0, c = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= ch) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= cw) continue;
              s += hgt[yy * cw + xx];
              c++;
            }
          }
          tmp[y * cw + x] = s / c;
        }
      }
      [hgt, tmp] = [tmp, hgt];
    }
    // A heap is steeper than a blur: lift the spread soil back toward its real height.
    for (let i = 0; i < hgt.length; i++) hgt[i] = Math.pow(hgt[i], 0.8) * 1.15;

    const sample = (gx: number, gy: number) => {
      // gx, gy in world cells; cell centres are at +0.5.
      const fx = Math.min(cw - 1.001, Math.max(0, gx - x0 - 0.5));
      const fy = Math.min(ch - 1.001, Math.max(0, gy - y0 - 0.5));
      const ix = Math.floor(fx), iy = Math.floor(fy), tx = fx - ix, ty = fy - iy;
      const i = iy * cw + ix;
      const a = hgt[i] * (1 - tx) + hgt[i + 1] * tx;
      const b = hgt[i + cw] * (1 - tx) + hgt[i + cw + 1] * tx;
      return a * (1 - ty) + b * ty;
    };

    const cols = cw * RES + 1, rows = ch * RES + 1;
    const nv = cols * rows;
    const geo = this.mesh.geometry;
    if (cols !== this.cols || rows !== this.rows || x0 !== this.x0 || y0 !== this.y0) {
      this.cols = cols;
      this.rows = rows;
      this.x0 = x0;
      this.y0 = y0;
      const idx = new Uint32Array((cols - 1) * (rows - 1) * 6);
      let k = 0;
      for (let y = 0; y < rows - 1; y++) {
        for (let x = 0; x < cols - 1; x++) {
          const i = y * cols + x;
          idx[k++] = i;
          idx[k++] = i + cols;
          idx[k++] = i + 1;
          idx[k++] = i + 1;
          idx[k++] = i + cols;
          idx[k++] = i + cols + 1;
        }
      }
      geo.setIndex(new THREE.BufferAttribute(idx, 1));
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nv * 3), 3));
      geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(nv * 4), 4));
    }
    const pos = geo.attributes.position.array as Float32Array;
    const col = geo.attributes.color.array as Float32Array;
    const c = new THREE.Color();
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const i = y * cols + x;
        const wx = x0 + x / RES, wy = y0 + y / RES;
        let h = sample(wx, wy);
        // Opacity follows the soil before the crater is cut: the crater wall is soil, not a gap.
        const solid = Math.max(0, h - MIN_H);
        let rim = 0;
        if (hole) {
          // Keep the entrance open: the mound falls away into a crater around it.
          const d = Math.hypot(wx - hole.x, wy - hole.y);
          const k = Math.min(1, Math.max(0, (d - hole.r) / 1.2));
          h *= k * k * (3 - 2 * k);
          rim = 1 - k;
        }
        const ground = heightAt(wx, wy);
        // Thin edges fade to nothing, so the mound meets the ground without a step.
        h = Math.max(0, h - MIN_H);
        // Crumbly surface: lumps a cell or so across plus fine grain, both scaled by the depth.
        const n = 0.65 * vnoise(wx, wy, 1.3, 3) + 0.35 * vnoise(wx, wy, 0.45, 5);
        pos[i * 3] = wx;
        pos[i * 3 + 1] = ground + LIFT + h + (n - 0.5) * Math.min(0.09, h * 0.3);
        pos[i * 3 + 2] = wy;
        // Fresh soil is darker where it is deep, lighter and drier on thin edges.
        c.copy(SOIL_DARK).lerp(SOIL_LIGHT, Math.max(0, Math.min(1, 0.35 + 0.5 * n - Math.min(0.4, h * 0.25) - rim * 0.5)));
        const a = Math.min(1, solid / FEATHER);
        col[i * 4] = c.r;
        col[i * 4 + 1] = c.g;
        col[i * 4 + 2] = c.b;
        col[i * 4 + 3] = a * a * (3 - 2 * a);
      }
    }
    geo.attributes.position.needsUpdate = true;
    geo.attributes.color.needsUpdate = true;
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    this.mesh.visible = true;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    (this.mesh.material as THREE.Material).dispose();
  }
}
