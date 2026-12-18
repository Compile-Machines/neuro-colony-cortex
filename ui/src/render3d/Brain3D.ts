import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { JOB_COLORS } from '../render/worldRenderer';
import type { LiveFrame } from '../workers/protocol';

/**
 * The colony as one brain, in 3D.
 *
 * Every ant is a small cluster of its own 31 neurons (13 sense, 12 hidden
 * memory, 6 action) around a central "colony neuron". Clusters sit inside a
 * two-lobed brain shape. Encounter links between ants are drawn between
 * colony neurons.
 *
 * Honesty rules (from the spec):
 * - A neuron's brightness is its real value in the latest frame. Inactive
 *   neurons stay dim. Nothing here invents activity.
 * - A pulse is spawned only when the engine reports a real spike carried on
 *   a link in that tick, and then travels along the link.
 * - The only easing is a short glow after a real spike, so a one-tick event
 *   is visible to the eye.
 */

const N_IN = 13, N_HID = 12, N_OUT = 6;
const PER_ANT = N_IN + N_HID + N_OUT + 1; // + colony neuron
const MAX_LINKS = 12_000;
const MAX_PULSES = 6_000;
const PULSE_MS = 380;
const FLASH_MS = 260;

const COL_IN = new THREE.Color(0x4fa3ff);
const COL_HID = new THREE.Color(0xc58bff);
const COL_OUT = new THREE.Color(0xffd27a);
const JOB = JOB_COLORS.map((c) => new THREE.Color(c));
const DIM = 0.04;
/** Overall glow level: points add up where they overlap, so keep each one modest. */
const GAIN = 0.95;

function hash01(i: number, salt: number): number {
  let h = Math.imul(i ^ Math.imul(salt, 0x9e3779b9), 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/** Inside a stylised brain: two lobes and a central band. */
function inBrain(x: number, y: number, z: number): boolean {
  const lobe = (cx: number) => ((x - cx) / 4.6) ** 2 + (y / 4.4) ** 2 + (z / 4.0) ** 2 <= 1;
  const centre = (x / 6.2) ** 2 + ((y + 0.8) / 2.3) ** 2 + (z / 3.0) ** 2 <= 1;
  return lobe(-4.6) || lobe(4.6) || centre;
}

/** Points on a sphere shell (Fibonacci spiral), for neuron layers inside a cluster. */
function shell(n: number, r: number, out: THREE.Vector3[], seed: number): void {
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - ((i + 0.5) / n) * 2;
    const rr = Math.sqrt(1 - y * y);
    const t = i * golden + seed;
    out.push(new THREE.Vector3(Math.cos(t) * rr * r, y * r, Math.sin(t) * rr * r));
  }
}

const vertexShader = /* glsl */ `
  attribute float aSize;
  attribute vec3 aColor;
  varying vec3 vColor;
  uniform float uScale;
  void main() {
    vColor = aColor;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = aSize * uScale / -mv.z;
    gl_Position = projectionMatrix * mv;
  }`;
const fragmentShader = /* glsl */ `
  varying vec3 vColor;
  void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r = length(d);
    if (r > 0.5) discard;
    float a = smoothstep(0.5, 0.0, r);
    gl_FragColor = vec4(vColor * a, a);
  }`;

function pointsMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    uniforms: { uScale: { value: 300 } },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

export interface BrainEvents {
  onSelectAnt?(ant: number | null): void;
}

export class Brain3D {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(45, 1, 0.05, 500);
  private controls: OrbitControls;
  private raf = 0;
  private disposed = false;

  private antCount = 0;
  private nodes: THREE.Vector3[] = []; // colony-neuron centre per ant
  private points: THREE.Points | null = null;
  private colorAttr: THREE.BufferAttribute | null = null;
  private links: THREE.InstancedMesh;
  private pulses: THREE.Points;
  private pulsePos: THREE.BufferAttribute;
  private pulseList: { a: number; b: number; t0: number }[] = [];
  private flashAt = new Float64Array(0);
  private frame: LiveFrame | null = null;
  private selected: number | null = null;
  private highlight: THREE.Mesh;
  private tmp = new THREE.Object3D();
  private up = new THREE.Vector3(0, 1, 0);
  private camGoal: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null;
  private raycaster = new THREE.Raycaster();
  private downAt: { x: number; y: number } | null = null;
  private homeDist = 30;
  private placed = false;

  constructor(private canvas: HTMLCanvasElement, private events: BrainEvents = {}) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene.background = new THREE.Color(0x000000);
    this.camera.position.set(0, 4, 26);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.35;
    this.controls.minDistance = 1;
    this.controls.maxDistance = 120;
    this.controls.addEventListener('start', () => {
      this.controls.autoRotate = false;
      this.camGoal = null;
    });

    // Links: thin cylinders, thickness = how often used, brightness = signal now.
    const lg = new THREE.CylinderGeometry(1, 1, 1, 4, 1, true);
    lg.translate(0, 0.5, 0);
    this.links = new THREE.InstancedMesh(
      lg,
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }),
      MAX_LINKS,
    );
    this.links.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_LINKS * 3), 3);
    this.links.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.links.frustumCulled = false;
    this.links.count = 0;
    this.scene.add(this.links);

    // Pulses travelling along links.
    const pg = new THREE.BufferGeometry();
    this.pulsePos = new THREE.BufferAttribute(new Float32Array(MAX_PULSES * 3), 3);
    this.pulsePos.setUsage(THREE.DynamicDrawUsage);
    pg.setAttribute('position', this.pulsePos);
    pg.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(MAX_PULSES).fill(0.7), 1));
    pg.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(MAX_PULSES * 3).fill(1), 3));
    pg.setDrawRange(0, 0);
    this.pulses = new THREE.Points(pg, pointsMaterial());
    this.pulses.frustumCulled = false;
    this.scene.add(this.pulses);

    this.highlight = new THREE.Mesh(
      new THREE.SphereGeometry(0.62, 20, 14),
      new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.6 }),
    );
    this.highlight.visible = false;
    this.scene.add(this.highlight);

    canvas.addEventListener('pointerdown', this.onDown);
    canvas.addEventListener('pointerup', this.onUp);
    this.loop = this.loop.bind(this);
    this.raf = requestAnimationFrame(this.loop);
  }

  setEvents(e: BrainEvents): void {
    this.events = e;
  }

  resize(w: number, h: number): void {
    if (w <= 0 || h <= 0) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    // Distance that fits the whole brain (about 22 x 11 units) in the panel.
    const half = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    this.homeDist = Math.max(12 / (half * this.camera.aspect), 7 / half);
    if (!this.placed) {
      this.camera.position.set(0, this.homeDist * 0.15, this.homeDist);
      this.placed = true;
    }
    for (const p of [this.points, this.pulses]) {
      if (p) (p.material as THREE.ShaderMaterial).uniforms.uScale.value = h * 0.9;
    }
  }

  /** Lay out one cluster per ant inside the brain shape (stable for a given ant count). */
  private build(count: number): void {
    if (this.points) {
      this.scene.remove(this.points);
      this.points.geometry.dispose();
      (this.points.material as THREE.Material).dispose();
    }
    this.antCount = count;
    this.flashAt = new Float64Array(count);

    // Colony-neuron centres: a jittered lattice filling the brain shape evenly.
    // Shrink the lattice until it has room for every ant, then take a spread-out subset.
    let spacing = Math.cbrt(640 / Math.max(1, count));
    let cells: THREE.Vector3[] = [];
    for (let tries = 0; tries < 40; tries++) {
      cells = [];
      for (let x = -10; x <= 10; x += spacing)
        for (let y = -5; y <= 5; y += spacing)
          for (let z = -4.5; z <= 4.5; z += spacing)
            if (inBrain(x, y, z)) cells.push(new THREE.Vector3(x, y, z));
      if (cells.length >= count) break;
      spacing *= 0.93;
    }
    const order = cells.map((_, i) => i).sort((i, j) => hash01(i, 5) - hash01(j, 5));
    this.nodes = order.slice(0, count).map((i, k) => {
      const j = spacing * 0.3;
      return cells[i].clone().add(new THREE.Vector3((hash01(k, 1) - 0.5) * j, (hash01(k, 2) - 0.5) * j, (hash01(k, 3) - 0.5) * j));
    });
    while (this.nodes.length < count) this.nodes.push(new THREE.Vector3());

    // Each cluster: inputs on an outer shell, hidden in the middle, outputs near the core.
    const r = Math.min(0.55, spacing * 0.42);
    const local: THREE.Vector3[] = [];
    shell(N_IN, r, local, 0.3);
    shell(N_HID, r * 0.62, local, 1.1);
    shell(N_OUT, r * 0.3, local, 2.0);
    local.push(new THREE.Vector3());

    const n = count * PER_ANT;
    const pos = new Float32Array(n * 3);
    const size = new Float32Array(n);
    for (let a = 0; a < count; a++) {
      const c = this.nodes[a];
      const rot = new THREE.Quaternion().setFromEuler(new THREE.Euler(hash01(a, 7) * 6, hash01(a, 8) * 6, 0));
      for (let j = 0; j < PER_ANT; j++) {
        const v = local[j].clone().applyQuaternion(rot).add(c);
        const i = a * PER_ANT + j;
        pos.set([v.x, v.y, v.z], i * 3);
        size[i] = j === PER_ANT - 1 ? 0.55 : 0.22;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    this.colorAttr = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('aColor', this.colorAttr);
    const mat = pointsMaterial();
    mat.uniforms.uScale.value = this.canvas.clientHeight * 0.9 || 300;
    this.points = new THREE.Points(g, mat);
    this.points.frustumCulled = false;
    this.scene.add(this.points);
  }

  draw(f: LiveFrame): void {
    const count = f.antX.length;
    if (count !== this.antCount) this.build(count);
    this.frame = f;
    const now = performance.now();

    // Links + pulses from real spikes this tick.
    const nl = Math.min(MAX_LINKS, f.linkPairs.length / 2);
    const t = this.tmp, c = new THREE.Color();
    let shown = 0;
    for (let l = 0; l < nl; l++) {
      const a = f.linkPairs[l * 2], b = f.linkPairs[l * 2 + 1];
      const strength = f.linkData[l * 4], uses = f.linkData[l * 4 + 1];
      const sab = f.linkData[l * 4 + 2], sba = f.linkData[l * 4 + 3];
      const pa = this.nodes[a], pb = this.nodes[b];
      if (!pa || !pb) continue;
      const dir = new THREE.Vector3().subVectors(pb, pa);
      const len = dir.length();
      if (len < 1e-4) continue;
      const thick = 0.006 + 0.035 * Math.min(1, Math.log1p(uses) / 5);
      t.position.copy(pa);
      t.quaternion.setFromUnitVectors(this.up, dir.divideScalar(len));
      t.scale.set(thick, len, thick);
      t.updateMatrix();
      this.links.setMatrixAt(shown, t.matrix);
      const sig = Math.min(1, sab + sba);
      // Idle connections are faint; a connection carrying a spike right now lights up.
      const base = 0.035 * strength;
      c.setRGB(base + sig * 0.45, base + sig * 0.7, base * 1.5 + sig);
      this.links.setColorAt(shown, c);
      shown++;
      if (sab > 0) this.spawn(a, b, now);
      if (sba > 0) this.spawn(b, a, now);
    }
    this.links.count = shown;
    this.links.instanceMatrix.needsUpdate = true;
    if (this.links.instanceColor) this.links.instanceColor.needsUpdate = true;

    for (let a = 0; a < count; a++) if (f.fired[a]) this.flashAt[a] = now;
    this.paintNeurons(now);
  }

  private spawn(a: number, b: number, now: number): void {
    if (this.pulseList.length >= MAX_PULSES) return;
    this.pulseList.push({ a, b, t0: now });
  }

  /** Colour every neuron from its real value. */
  private paintNeurons(now: number): void {
    const f = this.frame, col = this.colorAttr;
    if (!f || !col) return;
    const ca = col.array as Float32Array;
    const set = (i: number, base: THREE.Color, v: number) => {
      const b = (DIM + (1 - DIM) * Math.min(1, v)) * GAIN;
      ca[i * 3] = base.r * b;
      ca[i * 3 + 1] = base.g * b;
      ca[i * 3 + 2] = base.b * b;
    };
    for (let a = 0; a < this.antCount; a++) {
      const o = a * PER_ANT;
      if (!f.antAlive[a]) {
        ca.fill(0, o * 3, (o + PER_ANT) * 3);
        continue;
      }
      for (let k = 0; k < N_IN; k++) set(o + k, COL_IN, Math.abs(f.antInputs[a * N_IN + k]));
      for (let k = 0; k < N_HID; k++) set(o + N_IN + k, COL_HID, Math.abs(f.antHidden[a * N_HID + k]));
      for (let k = 0; k < N_OUT; k++) {
        const v = f.antOutputs[a * N_OUT + k];
        // turn is -1..1; actions only "act" above 0.5, so show how far past neutral they are.
        set(o + N_IN + N_HID + k, COL_OUT, k === 0 ? Math.abs(v) : Math.max(0, (v - 0.5) * 2));
      }
      // Colony neuron: charge, plus a short glow after a real spike. Job colour.
      const flash = Math.max(0, 1 - (now - this.flashAt[a]) / FLASH_MS);
      const charge = Math.min(1, f.potential[a] / 0.5) * 0.6;
      const jc = JOB[f.antJob[a]] ?? JOB[0];
      set(o + PER_ANT - 1, jc, Math.max(charge, flash * 1.6));
    }
    col.needsUpdate = true;
  }

  private loop(): void {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    if (this.frame) this.paintNeurons(now);

    // Move pulses; drop finished ones.
    const pa = this.pulsePos.array as Float32Array;
    let n = 0;
    const keep: typeof this.pulseList = [];
    for (const p of this.pulseList) {
      const u = (now - p.t0) / PULSE_MS;
      if (u >= 1) continue;
      keep.push(p);
      const A = this.nodes[p.a], B = this.nodes[p.b];
      if (!A || !B) continue;
      pa[n * 3] = A.x + (B.x - A.x) * u;
      pa[n * 3 + 1] = A.y + (B.y - A.y) * u;
      pa[n * 3 + 2] = A.z + (B.z - A.z) * u;
      n++;
    }
    this.pulseList = keep;
    this.pulses.geometry.setDrawRange(0, n);
    this.pulsePos.needsUpdate = true;

    // Selected ant: highlight and glide the camera to it.
    const s = this.selected;
    if (s !== null && this.nodes[s]) {
      this.highlight.visible = true;
      this.highlight.position.copy(this.nodes[s]);
    } else this.highlight.visible = false;
    if (this.camGoal) {
      this.camera.position.lerp(this.camGoal.pos, 0.08);
      this.controls.target.lerp(this.camGoal.target, 0.12);
      if (this.camera.position.distanceTo(this.camGoal.pos) < 0.05) this.camGoal = null;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Select an ant: highlight its cluster and zoom in (null zooms back out). */
  setSelected(ant: number | null): void {
    this.selected = ant;
    if (ant !== null && this.nodes[ant]) {
      const c = this.nodes[ant];
      const dir = this.camera.position.clone().sub(this.controls.target).normalize();
      this.camGoal = { pos: c.clone().add(dir.multiplyScalar(3.2)), target: c.clone() };
      this.controls.autoRotate = false;
    }
  }

  /** Back to the whole brain. */
  resetView(): void {
    this.camGoal = { pos: new THREE.Vector3(0, this.homeDist * 0.15, this.homeDist), target: new THREE.Vector3() };
  }

  private onDown = (e: PointerEvent): void => {
    this.downAt = { x: e.clientX, y: e.clientY };
  };

  private onUp = (e: PointerEvent): void => {
    if (!this.downAt || e.button !== 0) return;
    const moved = Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y);
    this.downAt = null;
    if (moved > 5 || !this.nodes.length) return;
    const r = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    // Nearest colony neuron to the click ray.
    const ray = this.raycaster.ray;
    let best: number | null = null, bd = 0.5 * 0.5;
    for (let a = 0; a < this.antCount; a++) {
      if (this.frame && !this.frame.antAlive[a]) continue;
      const d = ray.distanceSqToPoint(this.nodes[a]);
      if (d < bd) { bd = d; best = a; }
    }
    this.events.onSelectAnt?.(best);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.canvas.removeEventListener('pointerdown', this.onDown);
    this.canvas.removeEventListener('pointerup', this.onUp);
    this.controls.dispose();
    this.scene.traverse((o) => {
      if (o instanceof THREE.Mesh || o instanceof THREE.Points) {
        o.geometry.dispose();
        (o.material as THREE.Material).dispose();
      }
    });
    this.renderer.dispose();
  }
}
