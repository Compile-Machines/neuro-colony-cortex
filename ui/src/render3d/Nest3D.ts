import * as THREE from 'three';
import { UG_ROCK, type UndergroundFrame } from '../engine/engine';
import { createAntGeometry, createAntMaterial } from './antModel';

/** World units per underground cell. */
const CS = 0.5;
/** Texture pixels per world unit on the cut face. */
const PX = 8;
/** Extra soil shown above the nest's ground level (where the terrain is higher). */
const ABOVE = 4;
const MAX_WORKERS = 400;
const GAIT_PER_UNIT = 24;

const SOIL = [
  [0, 0, 0],
  [112, 80, 54],
  [92, 64, 43],
  [74, 51, 35],
];
const ROCK = [104, 99, 92];
const TUNNEL = [30, 22, 16];
const SPOIL = [140, 104, 72];

function grain(i: number): number {
  let h = Math.imul(i ^ 0x5bd1e995, 0x27d4eb2d);
  h ^= h >>> 15;
  return ((h & 0xffff) / 0xffff) * 2 - 1;
}

/**
 * The nest in 3D: a cutaway through the world at the nest entrance. Everything in front of the
 * cut is hidden (clipping plane); the cut face shows the soil and the real tunnels, the nest
 * workers walk in them as 3D ants, and the spoil mound they built stands on the surface.
 * All of it is drawn from the engine's underground state.
 */
export class Nest3D {
  readonly group = new THREE.Group();
  /** Keeps what is behind the cut (z <= nest z). */
  readonly clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
  private face: THREE.Mesh | null = null;
  private canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d')!;
  private texture = new THREE.CanvasTexture(this.canvas);
  private img: ImageData | null = null;
  private mound: THREE.Mesh | null = null;
  private moundTotal = -1;
  private workers: THREE.InstancedMesh;
  private gait: THREE.InstancedBufferAttribute;
  private pellets: THREE.InstancedMesh;
  private last = { x: new Float32Array(MAX_WORKERS), y: new Float32Array(MAX_WORKERS) };
  private tmp = new THREE.Object3D();
  /** Nest entrance in world units, ground height there, and the face's x range. */
  private at = { x: 0, z: 0, ground: 0, left: 0, right: 0, depth: 0 };
  private heightAt: (x: number, y: number) => number = () => 0;
  private on = false;

  constructor() {
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 4;
    const geo = createAntGeometry();
    this.gait = new THREE.InstancedBufferAttribute(new Float32Array(MAX_WORKERS), 1);
    this.gait.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aGait', this.gait);
    this.workers = new THREE.InstancedMesh(geo, createAntMaterial(), MAX_WORKERS);
    this.workers.count = 0;
    this.workers.frustumCulled = false;
    this.pellets = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(0.09, 0), new THREE.MeshStandardMaterial({ color: 0xb08860, roughness: 1 }), MAX_WORKERS);
    this.pellets.count = 0;
    this.pellets.frustumCulled = false;
    this.group.add(this.workers, this.pellets);
    this.group.visible = false;
  }

  /** Where the nest is in the world (called when the world is rebuilt). */
  place(nestX: number, nestZ: number, worldWidth: number, heightAt: (x: number, y: number) => number): void {
    this.heightAt = heightAt;
    this.at.x = nestX;
    this.at.z = nestZ;
    this.at.ground = heightAt(nestX, nestZ);
    this.at.left = 0;
    this.at.right = worldWidth;
    this.clip.constant = nestZ;
    this.face?.geometry.dispose();
    if (this.face) this.group.remove(this.face);
    this.face = null;
    this.moundTotal = -1;
  }

  setVisible(on: boolean): void {
    this.on = on;
    this.group.visible = on;
  }

  /** Camera position and target that look straight at the cut face. */
  viewpoint(): { pos: THREE.Vector3; target: THREE.Vector3 } {
    const d = this.at.depth || 14;
    const target = new THREE.Vector3(this.at.x, this.at.ground - d * 0.35, this.at.z);
    return { target, pos: new THREE.Vector3(this.at.x + 4, this.at.ground + 4, this.at.z + 34) };
  }

  update(u: UndergroundFrame | null): void {
    if (!u) {
      this.group.visible = false;
      return;
    }
    this.group.visible = this.on;
    const left = Math.min(0, this.at.x - u.entranceX * CS);
    const right = Math.max(this.at.right, this.at.x + (u.width - u.entranceX) * CS);
    const depth = (u.height - u.ground) * CS;
    if (!this.face || left !== this.at.left || depth !== this.at.depth) this.buildFace(left, right, depth);
    this.updateMound(u);
    if (!this.on) return;
    this.paint(u);
    this.updateWorkers(u);
  }

  /** The cut face: follows the terrain along its top edge, goes down to the nest's depth. */
  private buildFace(left: number, right: number, depth: number): void {
    this.at.left = left;
    this.at.right = right;
    this.at.depth = depth;
    if (this.face) {
      this.group.remove(this.face);
      this.face.geometry.dispose();
    }
    const cols = Math.ceil(right - left) + 1;
    const pos: number[] = [], uv: number[] = [], idx: number[] = [];
    const H = depth + ABOVE;
    for (let i = 0; i < cols; i++) {
      const x = left + i;
      const top = Math.min(this.heightAt(Math.max(0.5, Math.min(this.at.right - 0.5, x)), this.at.z), this.at.ground + ABOVE);
      const u = i / (cols - 1);
      pos.push(x, top, this.at.z, x, this.at.ground - depth, this.at.z);
      uv.push(u, 1 - (this.at.ground + ABOVE - top) / H, u, 0);
      if (i) {
        const a = (i - 1) * 2;
        idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx);
    g.computeVertexNormals();
    this.canvas.width = Math.ceil((right - left) * PX);
    this.canvas.height = Math.ceil(H * PX);
    this.img = null;
    this.face = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: this.texture, roughness: 1, side: THREE.DoubleSide }));
    this.face.receiveShadow = true;
    this.group.add(this.face);
    this.paintBackground();
  }

  /** Plain layered soil across the whole face (the nest is painted over it). */
  private paintBackground(): void {
    const { width: w, height: h } = this.canvas;
    const img = this.ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) {
      const d = y / PX - ABOVE;
      const c = SOIL[d < 4 ? 1 : d < 13 ? 2 : 3];
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 4, g = grain(y * w + x) * 8;
        img.data[o] = c[0] + g;
        img.data[o + 1] = c[1] + g;
        img.data[o + 2] = c[2] + g;
        img.data[o + 3] = 255;
      }
    }
    this.ctx.putImageData(img, 0, 0);
    this.img = img;
  }

  /** Paint the nest's cells (CS * PX pixels each) onto the face. */
  private paint(u: UndergroundFrame): void {
    if (!this.img) return;
    const px = this.img.data, w = this.canvas.width, P = CS * PX;
    const x0 = (this.at.x - u.entranceX * CS - this.at.left) * PX, y0 = ABOVE * PX;
    for (let y = u.ground; y < u.height; y++) {
      for (let x = 0; x < u.width; x++) {
        const i = y * u.width + x, s = u.soil[i];
        let c: number[];
        if (s === 0) {
          const p = u.pheromone[i], a = Math.min(0.55, p / (p + 3));
          c = TUNNEL.map((v, k) => v + ([170, 120, 50][k] - v) * a);
          if (u.loose[i]) c = c.map((v, k) => v + (SPOIL[k] - v) * Math.min(0.8, u.loose[i] * 0.22));
        } else c = s === UG_ROCK ? ROCK : SOIL[Math.min(3, s)];
        const amp = s === 0 ? 3 : 8;
        const bx = Math.round(x0 + x * P), by = Math.round(y0 + (y - u.ground) * P);
        for (let sy = 0; sy < P; sy++) {
          const yy = by + sy;
          for (let sx = 0; sx < P; sx++) {
            const xx = bx + sx;
            if (xx < 0 || xx >= w) continue;
            const o = (yy * w + xx) * 4, g = grain(yy * w + xx) * amp;
            px[o] = c[0] + g;
            px[o + 1] = c[1] + g;
            px[o + 2] = c[2] + g;
          }
        }
      }
    }
    this.ctx.putImageData(this.img, 0, 0);
    this.texture.needsUpdate = true;
  }

  /** The spoil mound on the surface, turned around the entrance from its cross-section. */
  private updateMound(u: UndergroundFrame): void {
    let total = 0;
    for (const m of u.mound) total += m;
    if (Math.abs(total - this.moundTotal) < 3 && this.mound) return;
    this.moundTotal = total;
    if (this.mound) {
      this.group.parent?.remove(this.mound);
      this.mound.geometry.dispose();
      this.mound = null;
    }
    if (total < 1) return;
    const pts: THREE.Vector2[] = [new THREE.Vector2(0.95, 0)];
    const ex = u.entranceX;
    for (let r = 1; r < u.width / 2; r++) {
      const l = u.mound[ex - 1 - r] ?? 0, rr = u.mound[ex + r] ?? 0;
      const hgt = ((l + rr) / 2 / 3) * CS;
      pts.push(new THREE.Vector2(0.95 + r * CS, hgt));
      if (hgt <= 0 && r > 2) break;
    }
    const geo = new THREE.LatheGeometry(pts, 40);
    this.mound = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x8c6848, roughness: 1, side: THREE.DoubleSide }));
    this.mound.position.set(this.at.x, this.at.ground + 0.02, this.at.z);
    this.mound.castShadow = this.mound.receiveShadow = true;
    // The mound is part of the surface: it stays visible with or without the cutaway.
    this.mound.userData.surface = true;
    this.group.parent?.add(this.mound);
  }

  /** The surface mound mesh (so the world can clip it with the rest of the surface). */
  moundMesh(): THREE.Mesh | null {
    return this.mound;
  }

  private updateWorkers(u: UndergroundFrame): void {
    const t = this.tmp, n = Math.min(MAX_WORKERS, u.workers);
    const gait = this.gait.array as Float32Array;
    let carried = 0;
    for (let a = 0; a < n; a++) {
      const x = this.at.x + (u.antX[a] - u.entranceX) * CS;
      const y = this.at.ground - (u.antY[a] - u.ground) * CS;
      const moved = Math.hypot(x - this.last.x[a], y - this.last.y[a]);
      if (moved < 2) gait[a] = (gait[a] + moved * GAIT_PER_UNIT) % (Math.PI * 200);
      this.last.x[a] = x;
      this.last.y[a] = y;
      const h = u.antHeading[a];
      // Walking on the cut face: back toward the viewer, heading within the face.
      t.position.set(x, y, this.at.z + 0.12);
      t.rotation.set(Math.PI / 2, 0, -h, 'ZXY');
      t.scale.setScalar(0.55);
      t.updateMatrix();
      this.workers.setMatrixAt(a, t.matrix);
      if (u.antCarry[a]) {
        t.position.set(x + Math.cos(h) * 0.32, y - Math.sin(h) * 0.32, this.at.z + 0.18);
        t.scale.setScalar(1);
        t.updateMatrix();
        this.pellets.setMatrixAt(carried++, t.matrix);
      }
    }
    this.workers.count = n;
    this.pellets.count = carried;
    this.workers.instanceMatrix.needsUpdate = true;
    this.pellets.instanceMatrix.needsUpdate = true;
    this.gait.needsUpdate = true;
  }

  dispose(): void {
    this.face?.geometry.dispose();
    this.mound?.geometry.dispose();
    this.texture.dispose();
    this.workers.geometry.dispose();
    this.pellets.geometry.dispose();
  }
}
