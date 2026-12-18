import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Carry, Material } from '../engine/constants';
import { JOB_COLORS, type Layers } from '../render/worldRenderer';
import type { LiveFrame, StaticFrame } from '../workers/protocol';
import { createAntGeometry, createAntMaterial } from './antModel';

/** Vertical exaggeration: engine height units -> scene units (1 cell = 1 unit). */
const HS = 3;
const ANT_SCALE = 1.1;
const MAX_ANTS = 1000;
/** Walking phase advanced per cell travelled (one full stride every ~0.5 cells). */
const GAIT_PER_CELL = 12;

const JOB_RGB = JOB_COLORS.map((c) => new THREE.Color(c));

/** Deterministic per-cell jitter so objects don't all face the same way. */
function hash01(i: number, salt: number): number {
  let h = Math.imul(i ^ (salt * 0x9e3779b9), 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/** Grid mesh with one vertex per cell centre. */
function gridGeometry(w: number, h: number): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) pos.set([x + 0.5, 0, y + 0.5], (y * w + x) * 3);
  const idx: number[] = [];
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      const i = y * w + x;
      idx.push(i, i + w, i + 1, i + 1, i + w, i + w + 1);
    }
  }
  g.setIndex(idx);
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  return g;
}

/**
 * Real-time 3D view of the colony (three.js / WebGL). Everything the colony
 * does comes from engine frames; this class only draws it. Ants are
 * interpolated between frames so motion is smooth at any simulation speed.
 */
export class World3D {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(42, 1, 0.1, 1000);
  private controls: OrbitControls;
  private raf = 0;
  private disposed = false;

  private width = 0;
  private height = 0;
  private heights = new Float32Array(0); // scene y of the ground at each cell centre
  private baseColors = new Float32Array(0);
  private terrain: THREE.Mesh | null = null;
  private water: THREE.Mesh | null = null;
  private staticGroup = new THREE.Group();

  private food: THREE.InstancedMesh | null = null;
  private twigs: THREE.InstancedMesh | null = null;
  private pebbles: THREE.InstancedMesh | null = null;

  private ants: THREE.InstancedMesh;
  private gaitAttr: THREE.InstancedBufferAttribute;
  /** Coloured ring under each ant showing its current job. */
  private jobRings: THREE.InstancedMesh;
  private carried: Record<number, THREE.InstancedMesh> = {};

  // Interpolation state.
  private prev = { x: new Float32Array(MAX_ANTS), y: new Float32Array(MAX_ANTS), h: new Float32Array(MAX_ANTS) };
  private cur = { x: new Float32Array(MAX_ANTS), y: new Float32Array(MAX_ANTS), h: new Float32Array(MAX_ANTS) };
  private shown = { x: new Float32Array(MAX_ANTS), y: new Float32Array(MAX_ANTS), h: new Float32Array(MAX_ANTS) };
  private frame: LiveFrame | null = null;
  private antCount = 0;
  private frameAt = 0;
  private frameGap = 100;
  private needsSnap = true;

  private tmp = new THREE.Object3D();

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;

    this.scene.background = new THREE.Color(0x0b1016);
    this.scene.fog = new THREE.Fog(0x0b1016, 160, 340);
    this.scene.add(new THREE.HemisphereLight(0xa8c0dc, 0x3b2a1c, 1.1));
    const sun = new THREE.DirectionalLight(0xfff0dc, 2.4);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0005;
    const sc = sun.shadow.camera;
    sc.left = sc.bottom = -90;
    sc.right = sc.top = 90;
    sc.near = 1;
    sc.far = 400;
    this.scene.add(sun, sun.target);
    this.scene.userData.sun = sun;
    this.scene.add(this.staticGroup);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = 1.45;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 320;

    const antGeo = createAntGeometry();
    this.gaitAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_ANTS), 1);
    this.gaitAttr.setUsage(THREE.DynamicDrawUsage);
    // Each ant starts at its own point in the stride.
    for (let a = 0; a < MAX_ANTS; a++) this.gaitAttr.array[a] = hash01(a, 99) * Math.PI * 2;
    antGeo.setAttribute('aGait', this.gaitAttr);
    this.ants = new THREE.InstancedMesh(antGeo, createAntMaterial(), MAX_ANTS);
    this.ants.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.ants.castShadow = true;
    this.ants.frustumCulled = false;
    this.ants.count = 0;
    this.scene.add(this.ants);

    const ring = new THREE.RingGeometry(0.42, 0.54, 28);
    ring.rotateX(-Math.PI / 2);
    this.jobRings = new THREE.InstancedMesh(ring, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.8, depthWrite: false }), MAX_ANTS);
    this.jobRings.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.jobRings.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_ANTS * 3), 3);
    this.jobRings.frustumCulled = false;
    this.jobRings.count = 0;
    this.scene.add(this.jobRings);

    // Items held in the mandibles.
    this.carried[Carry.Food] = this.instanced(new THREE.IcosahedronGeometry(0.12, 0), new THREE.MeshStandardMaterial({ color: 0xf5cd3c, roughness: 0.6 }), MAX_ANTS);
    const twig = new THREE.CylinderGeometry(0.035, 0.04, 0.6, 5);
    twig.rotateX(Math.PI / 2);
    this.carried[Carry.Twig] = this.instanced(twig, new THREE.MeshStandardMaterial({ color: 0x9a6a3a, roughness: 0.9 }), MAX_ANTS);
    this.carried[Carry.Pebble] = this.instanced(new THREE.DodecahedronGeometry(0.15, 0), new THREE.MeshStandardMaterial({ color: 0xb8bcc4, roughness: 0.8 }), MAX_ANTS);

    this.loop = this.loop.bind(this);
    this.raf = requestAnimationFrame(this.loop);
  }

  private instanced(geo: THREE.BufferGeometry, mat: THREE.Material, n: number): THREE.InstancedMesh {
    const m = new THREE.InstancedMesh(geo, mat, n);
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    m.castShadow = true;
    m.receiveShadow = true;
    m.frustumCulled = false;
    m.count = 0;
    this.scene.add(m);
    return m;
  }

  resize(w: number, h: number): void {
    if (w <= 0 || h <= 0) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setStatic(s: StaticFrame): void {
    this.clearStatic();
    const { width: W, height: H } = s;
    const first = this.width !== W || this.height !== H;
    this.width = W;
    this.height = H;
    const n = W * H;

    // Terrain.
    this.heights = new Float32Array(n);
    let lo = Infinity, hi = -Infinity;
    for (const e of s.elevation) { if (e < lo) lo = e; if (e > hi) hi = e; }
    for (let i = 0; i < n; i++) this.heights[i] = (s.elevation[i] - lo) * HS;
    const tg = gridGeometry(W, H);
    const tp = tg.attributes.position.array as Float32Array;
    for (let i = 0; i < n; i++) tp[i * 3 + 1] = this.heights[i];
    tg.computeVertexNormals();
    this.baseColors = new Float32Array(n * 3);
    const span = hi - lo || 1;
    const soilLo = new THREE.Color(0x3b2c1f), soilHi = new THREE.Color(0x8a6c4a), nestC = new THREE.Color(0x6b4a8c), c = new THREE.Color();
    for (let i = 0; i < n; i++) {
      c.copy(soilLo).lerp(soilHi, (s.elevation[i] - lo) / span);
      if (s.nest[i]) c.lerp(nestC, 0.65);
      this.baseColors.set([c.r, c.g, c.b], i * 3);
    }
    tg.setAttribute('color', new THREE.BufferAttribute(this.baseColors.slice(), 3));
    this.terrain = new THREE.Mesh(tg, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95 }));
    this.terrain.receiveShadow = true;
    this.staticGroup.add(this.terrain);

    // Water surface: same grid, dry vertices sink below the ground.
    const wg = gridGeometry(W, H);
    (wg.attributes.position as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);
    this.water = new THREE.Mesh(
      wg,
      new THREE.MeshStandardMaterial({ color: 0x2a7fd6, transparent: true, opacity: 0.78, roughness: 0.12, metalness: 0.15 }),
    );
    this.water.receiveShadow = true;
    this.staticGroup.add(this.water);

    // Walls: stone blocks.
    const wallCells: number[] = [];
    for (let i = 0; i < n; i++) if (s.wall[i]) wallCells.push(i);
    if (wallCells.length) {
      const walls = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1.8, 1), new THREE.MeshStandardMaterial({ color: 0x6d737d, roughness: 0.85 }), wallCells.length);
      wallCells.forEach((i, k) => {
        this.tmp.position.set((i % W) + 0.5, this.heights[i] + 0.7, Math.floor(i / W) + 0.5);
        this.tmp.rotation.set(0, 0, 0);
        this.tmp.scale.set(1, 0.9 + hash01(i, 1) * 0.3, 1);
        this.tmp.updateMatrix();
        walls.setMatrixAt(k, this.tmp.matrix);
      });
      walls.castShadow = walls.receiveShadow = true;
      this.staticGroup.add(walls);
    }

    // Nest entrance: a dark mound ring at the nest centre.
    let nx = 0, ny = 0, nc = 0;
    for (let i = 0; i < n; i++) if (s.nest[i]) { nx += i % W; ny += Math.floor(i / W); nc++; }
    if (nc) {
      nx = nx / nc + 0.5;
      ny = ny / nc + 0.5;
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1.4, 0.45, 8, 24), new THREE.MeshStandardMaterial({ color: 0x4a3526, roughness: 1 }));
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(nx, this.heightAt(nx, ny) + 0.1, ny);
      ring.castShadow = ring.receiveShadow = true;
      const hole = new THREE.Mesh(new THREE.CircleGeometry(1.05, 20), new THREE.MeshBasicMaterial({ color: 0x050302 }));
      hole.rotation.x = -Math.PI / 2;
      hole.position.set(nx, this.heightAt(nx, ny) + 0.05, ny);
      this.staticGroup.add(ring, hole);
    }

    // Loose items (rebuilt every frame from the engine's grid).
    this.food = this.instanced(new THREE.IcosahedronGeometry(0.2, 0), new THREE.MeshStandardMaterial({ color: 0xf2c94c, roughness: 0.55 }), n);
    const twigGeo = new THREE.CylinderGeometry(0.06, 0.075, 0.95, 6);
    twigGeo.rotateZ(Math.PI / 2);
    this.twigs = this.instanced(twigGeo, new THREE.MeshStandardMaterial({ color: 0x8f5f33, roughness: 0.9 }), n * 3);
    const pebGeo = new THREE.DodecahedronGeometry(0.3, 0);
    pebGeo.scale(1, 0.7, 1);
    this.pebbles = this.instanced(pebGeo, new THREE.MeshStandardMaterial({ color: 0xa9adb5, roughness: 0.75, flatShading: true }), n * 3);

    const sun = this.scene.userData.sun as THREE.DirectionalLight;
    sun.position.set(W * 0.5 - 60, 120, H * 0.5 - 40);
    sun.target.position.set(W / 2, 0, H / 2);

    if (first) {
      this.controls.target.set(W / 2, 2, H / 2);
      this.camera.position.set(W / 2, 78, H / 2 + 92);
      this.controls.update();
    }
    this.needsSnap = true;
  }

  private clearStatic(): void {
    for (const m of [this.food, this.twigs, this.pebbles]) {
      if (m) { this.scene.remove(m); m.geometry.dispose(); (m.material as THREE.Material).dispose(); }
    }
    this.staticGroup.traverse((o) => {
      if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); }
    });
    this.staticGroup.clear();
    this.terrain = this.water = null;
  }

  /** Ground height at a continuous grid position (bilinear between cell centres). */
  heightAt(x: number, y: number): number {
    const W = this.width, H = this.height;
    const fx = Math.min(W - 1.001, Math.max(0, x - 0.5));
    const fy = Math.min(H - 1.001, Math.max(0, y - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    const i = y0 * W + x0, h = this.heights;
    return (h[i] * (1 - tx) + h[i + 1] * tx) * (1 - ty) + (h[i + W] * (1 - tx) + h[i + W + 1] * tx) * ty;
  }

  draw(f: LiveFrame, layers: Layers): void {
    if (!this.terrain || !this.water || !this.food || !this.twigs || !this.pebbles) return;
    const W = this.width, n = W * this.height;

    // Terrain tint: pheromone trails and food scent.
    const col = this.terrain.geometry.attributes.color as THREE.BufferAttribute;
    const ca = col.array as Float32Array;
    ca.set(this.baseColors);
    if (layers.pheromone || layers.scent) {
      for (let i = 0; i < n; i++) {
        let a = 0;
        const o = i * 3;
        if (layers.scent && f.scent[i] > 0.01) {
          a = Math.min(0.5, f.scent[i] * 0.4);
          ca[o] += (0.9 - ca[o]) * a; ca[o + 1] += (0.55 - ca[o + 1]) * a; ca[o + 2] += (0.24 - ca[o + 2]) * a;
        }
        if (layers.pheromone && f.pheromone[i] > 0.01) {
          a = Math.min(0.85, f.pheromone[i] / 6);
          ca[o] += (0.27 - ca[o]) * a; ca[o + 1] += (0.9 - ca[o + 1]) * a; ca[o + 2] += (0.5 - ca[o + 2]) * a;
        }
      }
    }
    col.needsUpdate = true;

    // Water surface.
    this.water.visible = layers.water;
    if (layers.water) {
      const wp = this.water.geometry.attributes.position as THREE.BufferAttribute;
      const pa = wp.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const d = f.water[i];
        pa[i * 3 + 1] = d > 0.004 ? this.heights[i] + d * HS + 0.03 : this.heights[i] - 0.25;
      }
      wp.needsUpdate = true;
      this.water.geometry.computeVertexNormals();
    }

    // Food and building material.
    let nf = 0, nt = 0, np = 0;
    const t = this.tmp;
    for (let i = 0; i < n; i++) {
      const fc = f.food[i], mc = f.materialCount[i];
      if (!fc && !mc) continue;
      const x = (i % W) + 0.5, z = Math.floor(i / W) + 0.5, g = this.heights[i];
      if (fc) {
        const s = 0.7 + Math.min(fc, 8) * 0.12;
        t.position.set(x + (hash01(i, 2) - 0.5) * 0.4, g + 0.12 * s, z + (hash01(i, 3) - 0.5) * 0.4);
        t.rotation.set(hash01(i, 4) * 3, hash01(i, 5) * 3, 0);
        t.scale.setScalar(s);
        t.updateMatrix();
        this.food.setMatrixAt(nf++, t.matrix);
      }
      for (let k = 0; k < mc; k++) {
        t.scale.setScalar(1);
        if (f.materialType[i] === Material.Twig) {
          t.position.set(x, g + 0.08 + k * 0.13, z);
          t.rotation.set(0, hash01(i, 6 + k) * Math.PI, 0);
          t.updateMatrix();
          this.twigs.setMatrixAt(nt++, t.matrix);
        } else {
          t.position.set(x + (hash01(i, 9 + k) - 0.5) * 0.15, g + 0.17 + k * 0.32, z + (hash01(i, 12 + k) - 0.5) * 0.15);
          t.rotation.set(0, hash01(i, 15 + k) * Math.PI, 0);
          t.updateMatrix();
          this.pebbles.setMatrixAt(np++, t.matrix);
        }
      }
    }
    for (const [m, c] of [[this.food, nf], [this.twigs, nt], [this.pebbles, np]] as const) {
      m.count = c;
      m.instanceMatrix.needsUpdate = true;
    }

    // Ant targets for interpolation.
    const now = performance.now();
    const count = Math.min(MAX_ANTS, f.antX.length);
    if (count !== this.antCount) this.needsSnap = true;
    this.antCount = count;
    this.prev.x.set(this.shown.x);
    this.prev.y.set(this.shown.y);
    this.prev.h.set(this.shown.h);
    this.cur.x.set(f.antX.subarray(0, count));
    this.cur.y.set(f.antY.subarray(0, count));
    this.cur.h.set(f.antHeading.subarray(0, count));
    if (this.needsSnap) {
      this.prev.x.set(this.cur.x);
      this.prev.y.set(this.cur.y);
      this.prev.h.set(this.cur.h);
      this.shown.x.set(this.cur.x);
      this.shown.y.set(this.cur.y);
      this.shown.h.set(this.cur.h);
      this.needsSnap = false;
    }
    if (this.frame) this.frameGap = Math.min(200, Math.max(16, now - this.frameAt));
    this.frameAt = now;
    this.frame = f;

    for (let a = 0; a < count; a++) this.jobRings.setColorAt(a, JOB_RGB[f.antJob[a]] ?? JOB_RGB[0]);
    if (this.jobRings.instanceColor) this.jobRings.instanceColor.needsUpdate = true;
    this.jobRings.visible = layers.jobRings;
  }

  private loop(): void {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    this.controls.update();
    this.updateAnts();
    this.renderer.render(this.scene, this.camera);
  }

  private updateAnts(): void {
    const f = this.frame;
    if (!f || !this.width) return;
    const alpha = Math.min(1, (performance.now() - this.frameAt) / this.frameGap);
    const t = this.tmp;
    const gait = this.gaitAttr.array as Float32Array;
    const counts: Record<number, number> = { [Carry.Food]: 0, [Carry.Twig]: 0, [Carry.Pebble]: 0 };
    let visible = 0;
    for (let a = 0; a < this.antCount; a++) {
      if (!f.antAlive[a]) continue;
      const x = this.prev.x[a] + (this.cur.x[a] - this.prev.x[a]) * alpha;
      const y = this.prev.y[a] + (this.cur.y[a] - this.prev.y[a]) * alpha;
      let dh = this.cur.h[a] - this.prev.h[a];
      if (dh > Math.PI) dh -= 2 * Math.PI;
      if (dh < -Math.PI) dh += 2 * Math.PI;
      const h = this.prev.h[a] + dh * alpha;

      // Legs move only as far as the ant really moved (or turned).
      const moved = Math.hypot(x - this.shown.x[a], y - this.shown.y[a]);
      let turned = Math.abs(h - this.shown.h[a]);
      if (turned > Math.PI) turned = 2 * Math.PI - turned;
      if (moved < 3) gait[a] = (gait[a] + moved * GAIT_PER_CELL + turned * 2) % (Math.PI * 200);
      this.shown.x[a] = x;
      this.shown.y[a] = y;
      this.shown.h[a] = h;

      const g = this.heightAt(x, y);
      t.position.set(x, g, y);
      t.rotation.set(0, -h, 0);
      t.scale.setScalar(ANT_SCALE);
      t.updateMatrix();
      // Keep instance index == ant index so per-ant attributes line up.
      this.ants.setMatrixAt(a, t.matrix);
      t.position.y = g + 0.03;
      t.rotation.set(0, 0, 0);
      t.updateMatrix();
      this.jobRings.setMatrixAt(a, t.matrix);
      visible = a + 1;

      const carry = f.antCarry[a];
      if (carry !== Carry.None) {
        const m = this.carried[carry];
        const c = Math.cos(h), s = Math.sin(h);
        t.position.set(x + c * 0.55 * ANT_SCALE, g + 0.15 * ANT_SCALE, y + s * 0.55 * ANT_SCALE);
        t.scale.setScalar(1);
        t.updateMatrix();
        m.setMatrixAt(counts[carry]++, t.matrix);
      }
    }
    // Dead ants (later stages) are hidden by a zero-scale matrix.
    for (let a = 0; a < visible; a++) {
      if (!f.antAlive[a]) {
        t.scale.setScalar(0);
        t.updateMatrix();
        this.ants.setMatrixAt(a, t.matrix);
        this.jobRings.setMatrixAt(a, t.matrix);
      }
    }
    this.ants.count = this.jobRings.count = visible;
    this.ants.instanceMatrix.needsUpdate = true;
    this.jobRings.instanceMatrix.needsUpdate = true;
    this.gaitAttr.needsUpdate = true;
    for (const k of [Carry.Food, Carry.Twig, Carry.Pebble]) {
      this.carried[k].count = counts[k];
      this.carried[k].instanceMatrix.needsUpdate = true;
    }
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.controls.dispose();
    this.clearStatic();
    this.scene.traverse((o) => {
      if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); }
    });
    this.renderer.dispose();
  }
}
