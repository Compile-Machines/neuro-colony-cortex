import * as THREE from 'three';
import { UG_ROCK, type UndergroundFrame } from '../engine/engine';
import { createAntGeometry, createAntMaterial } from './antModel';

/** World units per underground cell. */
const CS = 0.5;
/** Thickness of the soil block (the engine's nest is a 2D slice; this gives it a body). */
const T = 2.2;
const MAX_WORKERS = 400;
const MAX_LOOSE = 1500;
const GAIT_PER_UNIT = 24;

type RGB = [number, number, number];
/** Screen (sRGB) colours, converted to the linear values vertex colours need. */
const lin = (c: RGB): RGB => c.map((v) => Math.pow(v, 2.2)) as RGB;
const SOIL: RGB[] = [lin([0.43, 0.31, 0.21]), lin([0.37, 0.26, 0.18]), lin([0.3, 0.21, 0.15])];
const ROCK: RGB = lin([0.5, 0.48, 0.45]);
/** Back wall of a tunnel: dark, so the tunnels read as hollow. */
const BACK: RGB = lin([0.1, 0.075, 0.055]);

function grain(i: number): number {
  let h = Math.imul(i ^ 0x5bd1e995, 0x27d4eb2d);
  h ^= h >>> 15;
  return ((h & 0xffff) / 0xffff) * 2 - 1;
}

/**
 * The nest in 3D, in place under the entrance: a block of soil with the real tunnels carved into
 * it (open to the front, with a back wall, like an ant farm), rocks, loose pellets, and the ants
 * that are down there. Shown with the ground made see-through so the camera can look and move
 * below the surface. Everything is drawn from the engine's underground state.
 */
export class Nest3D {
  readonly group = new THREE.Group();
  private block: THREE.Mesh | null = null;
  /** Unlit: the faces carry their own shading, so the front of the nest is readable from any light. */
  private blockMat = new THREE.MeshBasicMaterial({ vertexColors: true });
  private builtFor = -1;
  private workers: THREE.InstancedMesh;
  private gait: THREE.InstancedBufferAttribute;
  private pellets: THREE.InstancedMesh;
  private loose: THREE.InstancedMesh;
  private last = { x: new Float32Array(MAX_WORKERS), y: new Float32Array(MAX_WORKERS) };
  private tmp = new THREE.Object3D();
  /** Nest entrance in world units and ground height there. */
  private at = { x: 0, z: 0, ground: 0 };
  private on = false;
  private lastFrame: UndergroundFrame | null = null;

  constructor() {
    const geo = createAntGeometry();
    this.gait = new THREE.InstancedBufferAttribute(new Float32Array(MAX_WORKERS), 1);
    this.gait.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aGait', this.gait);
    this.workers = new THREE.InstancedMesh(geo, createAntMaterial(), MAX_WORKERS);
    const pelletMat = new THREE.MeshStandardMaterial({ color: 0xb08860, roughness: 1, flatShading: true });
    this.pellets = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(0.09, 0), pelletMat, MAX_WORKERS);
    this.loose = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(0.11, 0), pelletMat, MAX_LOOSE);
    for (const m of [this.workers, this.pellets, this.loose]) {
      m.count = 0;
      m.frustumCulled = false;
    }
    this.group.add(this.workers, this.pellets, this.loose);
    this.group.visible = false;
  }

  /** Where the nest is in the world (called when the world is rebuilt). */
  place(nestX: number, nestZ: number, _worldWidth: number, heightAt: (x: number, y: number) => number): void {
    this.at = { x: nestX, z: nestZ, ground: heightAt(nestX, nestZ) };
    this.builtFor = -1;
  }

  setVisible(on: boolean): void {
    this.on = on;
    this.group.visible = on && !!this.lastFrame;
  }

  /** A view from the front and a little above that fits the whole nest in `camera`'s view. */
  viewpoint(camera: THREE.PerspectiveCamera): { pos: THREE.Vector3; target: THREE.Vector3 } {
    const u = this.lastFrame;
    const w = u ? u.width * CS : 48, h = u ? (u.height - u.ground) * CS : 27;
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    // Fit the depth; fit the width too unless the panel is narrow (then the sides are cropped).
    const fitH = h / 2 / t;
    const d = Math.max(fitH, Math.min(w / 2 / (t * camera.aspect), fitH * 1.5)) * 1.08;
    const target = new THREE.Vector3(this.at.x, this.at.ground - h * 0.45, this.at.z);
    return { target, pos: new THREE.Vector3(this.at.x + d * 0.12, target.y + d * 0.22, this.at.z + d) };
  }

  private cx(u: UndergroundFrame, x: number): number {
    return this.at.x + (x - u.entranceX) * CS;
  }
  private cy(u: UndergroundFrame, y: number): number {
    return this.at.ground - (y - u.ground) * CS;
  }

  /** Where colony ant `id` is drawn, while it is underground (else null). */
  antPosition(id: number): THREE.Vector3 | null {
    const u = this.lastFrame;
    if (!u) return null;
    const i = u.antIds.indexOf(id);
    if (i < 0) return null;
    return new THREE.Vector3(this.cx(u, u.antX[i]), this.cy(u, u.antY[i]), this.at.z - T / 2 + 0.1);
  }

  update(u: UndergroundFrame | null): void {
    this.lastFrame = u;
    this.group.visible = this.on && !!u;
    if (!u || !this.on) return;
    // The block changes only when a cell is dug open.
    if (u.stats.openCells !== this.builtFor) this.buildBlock(u);
    this.updateLoose(u);
    this.updateWorkers(u);
  }

  /** Soil cells as solid voxels; faces only where soil meets a tunnel or the block's outside. */
  private buildBlock(u: UndergroundFrame): void {
    this.builtFor = u.stats.openCells;
    if (this.block) {
      this.group.remove(this.block);
      this.block.geometry.dispose();
    }
    const pos: number[] = [], col: number[] = [], nrm: number[] = [];
    const quad = (p: number[][], n: number[], c: RGB, g: number) => {
      for (const k of [0, 1, 2, 0, 2, 3]) {
        pos.push(...p[k]);
        nrm.push(...n);
        col.push(c[0] * (1 + g), c[1] * (1 + g), c[2] * (1 + g));
      }
    };
    const solid = (x: number, y: number) => x >= 0 && x < u.width && y >= u.ground && y < u.height && u.grid[y * u.width + x] !== 0;
    const zf = this.at.z + T / 2, zb = this.at.z - T / 2;
    for (let y = u.ground; y < u.height; y++) {
      const d = y - u.ground;
      const layer = SOIL[d < 8 ? 0 : d < 26 ? 1 : 2];
      for (let x = 0; x < u.width; x++) {
        const i = y * u.width + x;
        const x0 = this.cx(u, x), x1 = x0 + CS, y0 = this.cy(u, y), y1 = y0 - CS;
        const g = grain(i) * 0.08;
        if (!solid(x, y)) {
          // Tunnel: only its back wall.
          quad([[x0, y0, zb], [x0, y1, zb], [x1, y1, zb], [x1, y0, zb]], [0, 0, 1], BACK, g);
          continue;
        }
        const c = u.grid[i] === UG_ROCK ? ROCK : layer;
        quad([[x0, y0, zf], [x0, y1, zf], [x1, y1, zf], [x1, y0, zf]], [0, 0, 1], c, g);
        quad([[x0, y0, zb], [x1, y0, zb], [x1, y1, zb], [x0, y1, zb]], [0, 0, -1], c, g);
        if (!solid(x - 1, y)) quad([[x0, y0, zb], [x0, y1, zb], [x0, y1, zf], [x0, y0, zf]], [-1, 0, 0], c, g - 0.15);
        if (!solid(x + 1, y)) quad([[x1, y0, zf], [x1, y1, zf], [x1, y1, zb], [x1, y0, zb]], [1, 0, 0], c, g - 0.15);
        if (!solid(x, y - 1)) quad([[x0, y0, zb], [x0, y0, zf], [x1, y0, zf], [x1, y0, zb]], [0, 1, 0], c, g + 0.1);
        if (!solid(x, y + 1)) quad([[x0, y1, zf], [x0, y1, zb], [x1, y1, zb], [x1, y1, zf]], [0, -1, 0], c, g - 0.25);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    this.block = new THREE.Mesh(geo, this.blockMat);
    this.block.receiveShadow = true;
    this.group.add(this.block);
  }

  private updateLoose(u: UndergroundFrame): void {
    const t = this.tmp;
    let n = 0;
    for (let i = 0; i < u.loose.length && n < MAX_LOOSE; i++) {
      for (let k = 0; k < u.loose[i] && n < MAX_LOOSE; k++) {
        const x = i % u.width, y = Math.floor(i / u.width);
        t.position.set(this.cx(u, x + 0.3 + 0.4 * ((k * 0.37) % 1)), this.cy(u, y + 0.85), this.at.z - T / 2 + 0.2 + ((k * 0.61) % 1) * (T - 0.4));
        t.rotation.set(k, i % 7, 0);
        t.scale.setScalar(1);
        t.updateMatrix();
        this.loose.setMatrixAt(n++, t.matrix);
      }
    }
    this.loose.count = n;
    this.loose.instanceMatrix.needsUpdate = true;
  }

  private updateWorkers(u: UndergroundFrame): void {
    const t = this.tmp, n = Math.min(MAX_WORKERS, u.workers);
    const gait = this.gait.array as Float32Array;
    const z = this.at.z - T / 2 + 0.1;
    let carried = 0;
    for (let a = 0; a < n; a++) {
      const x = this.cx(u, u.antX[a]);
      const y = this.cy(u, u.antY[a]);
      const moved = Math.hypot(x - this.last.x[a], y - this.last.y[a]);
      if (moved < 2) gait[a] = (gait[a] + moved * GAIT_PER_UNIT) % (Math.PI * 200);
      this.last.x[a] = x;
      this.last.y[a] = y;
      const h = u.antHeading[a];
      // On the back wall of the tunnel, facing out, heading within the wall.
      t.position.set(x, y, z);
      t.rotation.set(Math.PI / 2, 0, -h, 'ZXY');
      t.scale.setScalar(0.55);
      t.updateMatrix();
      this.workers.setMatrixAt(a, t.matrix);
      if (u.antCarry[a]) {
        t.position.set(x + Math.cos(h) * 0.32, y - Math.sin(h) * 0.32, z + 0.08);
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
    this.block?.geometry.dispose();
    this.blockMat.dispose();
    this.workers.geometry.dispose();
    this.pellets.geometry.dispose();
    this.loose.geometry.dispose();
  }
}
