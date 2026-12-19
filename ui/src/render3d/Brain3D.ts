import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BRAIN_LAYOUT, isGrown } from '../engine/engine';
import { JOB_COLORS } from '../render/worldRenderer';
import type { LiveFrame } from '../workers/protocol';

/**
 * The colony as one brain, in 3D.
 *
 * Every ant is a small cluster of its own neurons: 30 senses (green), 20 memory
 * (pink), 8 to 24 association (violet; ants grow them), 7 actions (gold) and its
 * colony neuron (job colour).
 *
 * Layout is topographic, like the body maps found in real brains: the colony
 * map is warped onto a two-lobed brain shape, so each ant's cluster sits where
 * the ant is and drifts with it. Ants that touch are neighbours here too, so
 * their encounter links are short, and crowds (such as the nest) show up as
 * dense regions.
 *
 * Honesty rules (from the spec):
 * - A neuron's brightness is its real value in the latest frame. Inactive
 *   neurons stay dim. Nothing here invents activity.
 * - A pulse is spawned only when the engine reports a real spike carried on a
 *   link in that tick, then travels along it.
 * - The only easing is a short glow after a real spike, so a one-tick event
 *   is visible, and an exposure that scales with colony size so overlapping
 *   points don't saturate.
 */

const { nI: N_IN, nM: N_MEM, nA: N_ASSOC, nH: N_HID, nO: N_OUT } = BRAIN_LAYOUT;
const PER_ANT = N_IN + N_HID + N_OUT + 1;
const MAX_LINKS = 12_000;
const MAX_PULSES = 6_000;
const PULSE_MS = 380;
const FLASH_MS = 260;
const CLUSTER_R = 0.32;
/** Points kept of the selected ant's path, and how far it moves between two of them. */
const TRAIL = 400;
const TRAIL_STEP = 0.04;

const COL_IN = new THREE.Color(0x9ec28a);
const COL_HID = new THREE.Color(0xc99ab5);
const COL_ASSOC = new THREE.Color(0xa79be0);
const COL_OUT = new THREE.Color(0xe3b25b);
const JOB = JOB_COLORS.map((c) => new THREE.Color(c));
const DIM = 0.04;

// Brain silhouette: two lobes and a central band (scene units).
const LOBES = [
  { cx: -4.8, rx: 4.8, ry: 4.4, rz: 4.0, cy: 0 },
  { cx: 4.8, rx: 4.8, ry: 4.4, rz: 4.0, cy: 0 },
  { cx: 0, rx: 6.4, ry: 2.4, rz: 3.0, cy: -0.8 },
];
const HALF_W = 9.6;

/** Vertical extent [lo, hi] and depth of the silhouette at x. */
function profile(x: number): { lo: number; hi: number; depth: number } {
  let lo = 0, hi = 0, depth = 0.4;
  for (const l of LOBES) {
    const u = (x - l.cx) / l.rx;
    if (Math.abs(u) >= 1) continue;
    const k = Math.sqrt(1 - u * u);
    lo = Math.min(lo, l.cy - l.ry * k);
    hi = Math.max(hi, l.cy + l.ry * k);
    depth = Math.max(depth, l.rz * k);
  }
  return { lo, hi, depth };
}

function hash01(i: number, salt: number): number {
  let h = Math.imul(i ^ Math.imul(salt, 0x9e3779b9), 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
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
    gl_PointSize = max(1.0, aSize * uScale / -mv.z);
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
    uniforms: { uScale: { value: 600 } },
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
  private offsets = new Float32Array(0); // per-neuron offset inside its ant's cluster
  private node = new Float32Array(0); // current cluster centre per ant (x, y, z)
  private target = new Float32Array(0); // where the ant's position says it should be
  private snap = true;
  private points: THREE.Points | null = null;
  private posAttr: THREE.BufferAttribute | null = null;
  private colorAttr: THREE.BufferAttribute | null = null;
  private gain = 1;

  private links: THREE.InstancedMesh;
  private linkA = new Uint32Array(0);
  private linkB = new Uint32Array(0);
  private linkThick = new Float32Array(0);
  private linkCount = 0;
  private pulses: THREE.Points;
  private pulsePos: THREE.BufferAttribute;
  private pulseList: { a: number; b: number; t0: number }[] = [];
  private flashAt = new Float64Array(0);

  private frame: LiveFrame | null = null;
  private selected: number | null = null;
  private highlight: THREE.Mesh;
  private trail: THREE.Line;
  private trailPts: THREE.Vector3[] = [];
  private tmp = new THREE.Object3D();
  private up = new THREE.Vector3(0, 1, 0);
  private camGoal: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null;
  private raycaster = new THREE.Raycaster();
  private downAt: { x: number; y: number } | null = null;
  private homeDist = 30;
  private placed = false;
  private height = 600;

  constructor(private canvas: HTMLCanvasElement, private events: BrainEvents = {}) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene.background = new THREE.Color(0x0e0d0c);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.3;
    this.controls.minDistance = 1;
    this.controls.maxDistance = 120;
    this.controls.addEventListener('start', () => {
      this.controls.autoRotate = false;
      this.camGoal = null;
    });

    // Links: thin cylinders. Thickness = how often used; brightness = signal now.
    const lg = new THREE.CylinderGeometry(1, 1, 1, 4, 1, true);
    lg.translate(0, 0.5, 0);
    this.links = new THREE.InstancedMesh(
      lg,
      new THREE.MeshBasicMaterial({ transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }),
      MAX_LINKS,
    );
    this.links.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_LINKS * 3), 3);
    this.links.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.links.frustumCulled = false;
    this.links.count = 0;
    this.scene.add(this.links);

    const pg = new THREE.BufferGeometry();
    this.pulsePos = new THREE.BufferAttribute(new Float32Array(MAX_PULSES * 3), 3);
    this.pulsePos.setUsage(THREE.DynamicDrawUsage);
    pg.setAttribute('position', this.pulsePos);
    pg.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(MAX_PULSES).fill(0.28), 1));
    const pc = new Float32Array(MAX_PULSES * 3);
    for (let i = 0; i < MAX_PULSES; i++) pc.set([1.0, 0.86, 0.6], i * 3);
    pg.setAttribute('aColor', new THREE.BufferAttribute(pc, 3));
    pg.setDrawRange(0, 0);
    this.pulses = new THREE.Points(pg, pointsMaterial());
    this.pulses.frustumCulled = false;
    this.scene.add(this.pulses);

    // Faint glass shell showing the brain's outline. A static container, not neurons.
    const glass = new THREE.ShaderMaterial({
      vertexShader: /* glsl */ `
        varying float vRim;
        void main() {
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vec3 n = normalize(normalMatrix * normal);
          vRim = pow(1.0 - abs(dot(n, normalize(-mv.xyz))), 3.0);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: /* glsl */ `
        varying float vRim;
        void main() { gl_FragColor = vec4(vec3(0.62, 0.55, 0.45) * vRim * 0.2, 1.0); }`,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    for (const l of LOBES) {
      const m = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), glass);
      m.scale.set(l.rx * 1.04, l.ry * 1.04, l.rz * 1.04);
      m.position.set(l.cx, l.cy, 0);
      this.scene.add(m);
    }

    this.highlight = new THREE.Mesh(
      new THREE.RingGeometry(CLUSTER_R * 1.75, CLUSTER_R * 1.95, 48),
      new THREE.MeshBasicMaterial({ color: 0x6fb6ff, transparent: true, side: THREE.DoubleSide, depthTest: false }),
    );
    this.highlight.visible = false;
    this.scene.add(this.highlight);

    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
    tg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
    this.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.trail.frustumCulled = false;
    this.scene.add(this.trail);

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
    this.height = h;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    const half = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const fit = Math.max(11.5 / (half * this.camera.aspect), 6.5 / half);
    if (!this.placed) {
      this.camera.position.set(0, fit * 0.12, fit);
      this.placed = true;
    } else if (fit !== this.homeDist) {
      // Resized (e.g. a divider dragged): keep the brain in view at the same relative zoom and angle.
      const target = this.controls.target;
      this.camera.position.sub(target).multiplyScalar(fit / this.homeDist).add(target);
      if (this.camGoal) this.camGoal.pos.sub(this.camGoal.target).multiplyScalar(fit / this.homeDist).add(this.camGoal.target);
    }
    this.homeDist = fit;
    for (const p of [this.points, this.pulses]) if (p) (p.material as THREE.ShaderMaterial).uniforms.uScale.value = h;
  }

  private build(count: number): void {
    if (this.points) {
      this.scene.remove(this.points);
      this.points.geometry.dispose();
      (this.points.material as THREE.Material).dispose();
    }
    this.antCount = count;
    this.flashAt = new Float64Array(count);
    this.node = new Float32Array(count * 3);
    this.target = new Float32Array(count * 3);
    this.snap = true;
    // Exposure: more overlapping points need less light each.
    this.gain = 0.95 * Math.min(1, Math.max(0.35, Math.sqrt(220 / Math.max(1, count))));

    // Cluster layout: inputs on an outer shell, hidden in the middle, outputs near the core.
    const local: THREE.Vector3[] = [];
    shell(N_IN, CLUSTER_R, local, 0.3);
    shell(N_MEM, CLUSTER_R * 0.7, local, 1.1);
    shell(N_ASSOC, CLUSTER_R * 0.5, local, 1.6);
    shell(N_OUT, CLUSTER_R * 0.3, local, 2.0);
    local.push(new THREE.Vector3());
    this.offsets = new Float32Array(count * PER_ANT * 3);
    const size = new Float32Array(count * PER_ANT);
    for (let a = 0; a < count; a++) {
      const rot = new THREE.Quaternion().setFromEuler(new THREE.Euler(hash01(a, 7) * 6, hash01(a, 8) * 6, 0));
      for (let j = 0; j < PER_ANT; j++) {
        const v = local[j].clone().applyQuaternion(rot);
        const i = a * PER_ANT + j;
        this.offsets.set([v.x, v.y, v.z], i * 3);
        size[i] = j === PER_ANT - 1 ? 0.22 : 0.085;
      }
    }
    const g = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(new Float32Array(count * PER_ANT * 3), 3);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', this.posAttr);
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    this.colorAttr = new THREE.BufferAttribute(new Float32Array(count * PER_ANT * 3), 3);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('aColor', this.colorAttr);
    const mat = pointsMaterial();
    mat.uniforms.uScale.value = this.height;
    this.points = new THREE.Points(g, mat);
    this.points.frustumCulled = false;
    this.scene.add(this.points);
  }

  draw(f: LiveFrame): void {
    const count = f.antX.length;
    if (count !== this.antCount) this.build(count);
    this.frame = f;
    const now = performance.now();

    // Topographic targets: colony map -> brain silhouette.
    for (let a = 0; a < count; a++) {
      const x = ((f.antX[a] / f.width) * 2 - 1) * HALF_W;
      const p = profile(x);
      const v = f.antY[a] / f.height; // 0 = top of the map
      const y = p.hi - v * (p.hi - p.lo);
      const z = (hash01(a, 9) * 2 - 1) * p.depth * 0.85;
      this.target.set([x, y, z], a * 3);
    }
    if (this.snap) {
      this.node.set(this.target);
      this.snap = false;
    }

    // Links and pulses from real spikes this tick.
    const nl = Math.min(MAX_LINKS, f.linkPairs.length / 2);
    if (this.linkA.length < nl) {
      this.linkA = new Uint32Array(MAX_LINKS);
      this.linkB = new Uint32Array(MAX_LINKS);
      this.linkThick = new Float32Array(MAX_LINKS);
    }
    const c = new THREE.Color();
    for (let l = 0; l < nl; l++) {
      const a = f.linkPairs[l * 2], b = f.linkPairs[l * 2 + 1];
      const strength = f.linkData[l * 4], uses = f.linkData[l * 4 + 1];
      const sab = f.linkData[l * 4 + 2], sba = f.linkData[l * 4 + 3];
      this.linkA[l] = a;
      this.linkB[l] = b;
      this.linkThick[l] = 0.006 + 0.03 * Math.min(1, Math.log1p(uses) / 5);
      const sig = Math.min(1, sab + sba);
      // Idle connections are faint; a connection carrying a spike right now lights up.
      const base = 0.04 * strength;
      c.setRGB(base * 1.8 + sig * 0.95, base * 1.5 + sig * 0.8, base * 1.1 + sig * 0.55);
      this.links.setColorAt(l, c);
      if (sab > 0) this.spawn(a, b, now);
      if (sba > 0) this.spawn(b, a, now);
    }
    this.linkCount = nl;
    if (this.links.instanceColor) this.links.instanceColor.needsUpdate = true;

    for (let a = 0; a < count; a++) if (f.fired[a]) this.flashAt[a] = now;
  }

  private spawn(a: number, b: number, now: number): void {
    if (this.pulseList.length < MAX_PULSES) this.pulseList.push({ a, b, t0: now });
  }

  /** Colour every neuron from its real value. */
  private paintNeurons(now: number): void {
    const f = this.frame, col = this.colorAttr;
    if (!f || !col) return;
    const ca = col.array as Float32Array;
    const g = this.gain;
    const set = (i: number, base: THREE.Color, v: number) => {
      const b = (DIM + (1 - DIM) * Math.min(1, v)) * g;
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
      for (let k = 0; k < N_MEM; k++) set(o + N_IN + k, COL_HID, Math.abs(f.antHidden[a * N_HID + k]));
      for (let k = N_MEM; k < N_HID; k++) {
        const v = f.antHidden[a * N_HID + k], i = o + N_IN + k;
        if (isGrown(v)) set(i, COL_ASSOC, Math.abs(v));
        else ca.fill(0, i * 3, i * 3 + 3);
      }
      for (let k = 0; k < N_OUT; k++) {
        const v = f.antOutputs[a * N_OUT + k];
        // turn is -1..1; other actions only act above 0.5, so show how far past neutral they are.
        set(o + N_IN + N_HID + k, COL_OUT, k === 0 ? Math.abs(v) : Math.max(0, (v - 0.5) * 2));
      }
      const flash = Math.max(0, 1 - (now - this.flashAt[a]) / FLASH_MS);
      const charge = Math.min(1, f.potential[a] / 0.5) * 0.5;
      set(o + PER_ANT - 1, JOB[f.antJob[a]] ?? JOB[0], Math.max(charge, flash * 1.8));
    }
    col.needsUpdate = true;
  }

  private nodeVec(a: number, out: THREE.Vector3): THREE.Vector3 {
    return out.set(this.node[a * 3], this.node[a * 3 + 1], this.node[a * 3 + 2]);
  }

  private loop(): void {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    const f = this.frame;

    if (f && this.posAttr) {
      // Clusters glide toward where their ants are.
      for (let i = 0; i < this.node.length; i++) this.node[i] += (this.target[i] - this.node[i]) * 0.2;
      const pa = this.posAttr.array as Float32Array;
      for (let a = 0; a < this.antCount; a++) {
        const nx = this.node[a * 3], ny = this.node[a * 3 + 1], nz = this.node[a * 3 + 2];
        for (let j = 0; j < PER_ANT; j++) {
          const i = (a * PER_ANT + j) * 3;
          pa[i] = nx + this.offsets[i];
          pa[i + 1] = ny + this.offsets[i + 1];
          pa[i + 2] = nz + this.offsets[i + 2];
        }
      }
      this.posAttr.needsUpdate = true;
      this.paintNeurons(now);

      // Link geometry follows the clusters.
      const A = new THREE.Vector3(), B = new THREE.Vector3(), d = new THREE.Vector3(), t = this.tmp;
      let shown = 0;
      for (let l = 0; l < this.linkCount; l++) {
        this.nodeVec(this.linkA[l], A);
        this.nodeVec(this.linkB[l], B);
        d.subVectors(B, A);
        const len = d.length();
        t.position.copy(A);
        if (len > 1e-5) t.quaternion.setFromUnitVectors(this.up, d.divideScalar(len));
        const th = this.linkThick[l];
        t.scale.set(th, Math.max(len, 1e-4), th);
        t.updateMatrix();
        this.links.setMatrixAt(shown++, t.matrix);
      }
      this.links.count = shown;
      this.links.instanceMatrix.needsUpdate = true;
    }

    // Pulses travel along links.
    const pp = this.pulsePos.array as Float32Array;
    let n = 0;
    const keep: typeof this.pulseList = [];
    const A = new THREE.Vector3(), B = new THREE.Vector3();
    for (const p of this.pulseList) {
      const u = (now - p.t0) / PULSE_MS;
      if (u >= 1 || p.a >= this.antCount || p.b >= this.antCount) continue;
      keep.push(p);
      this.nodeVec(p.a, A);
      this.nodeVec(p.b, B);
      pp[n * 3] = A.x + (B.x - A.x) * u;
      pp[n * 3 + 1] = A.y + (B.y - A.y) * u;
      pp[n * 3 + 2] = A.z + (B.z - A.z) * u;
      n++;
    }
    this.pulseList = keep;
    this.pulses.geometry.setDrawRange(0, n);
    this.pulsePos.needsUpdate = true;

    // Selected ant: a ring on its cluster and the path it took, with the whole brain still in view.
    const s = this.selected;
    if (s !== null && s < this.antCount && (!f || f.antAlive[s])) {
      this.highlight.visible = true;
      this.nodeVec(s, this.highlight.position);
      this.highlight.quaternion.copy(this.camera.quaternion);
      this.highlight.scale.setScalar(1 + 0.12 * Math.sin(now / 260));
      this.extendTrail(this.highlight.position);
    } else {
      this.highlight.visible = false;
      this.trailPts = [];
    }
    this.trail.visible = this.highlight.visible && this.trailPts.length > 1;
    if (this.camGoal) {
      this.camera.position.lerp(this.camGoal.pos, 0.08);
      this.controls.target.lerp(this.camGoal.target, 0.12);
      if (this.camera.position.distanceTo(this.camGoal.pos) < 0.05 && s === null) this.camGoal = null;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Where the selected ant is on screen (CSS pixels), or null. */
  selectedAt(): { x: number; y: number } | null {
    if (!this.highlight.visible) return null;
    const v = this.highlight.position.clone().project(this.camera);
    return { x: ((v.x + 1) / 2) * this.canvas.clientWidth, y: ((1 - v.y) / 2) * this.canvas.clientHeight };
  }

  private extendTrail(at: THREE.Vector3): void {
    const pts = this.trailPts, last = pts[pts.length - 1];
    if (last && last.distanceTo(at) < TRAIL_STEP) return;
    pts.push(at.clone());
    if (pts.length > TRAIL) pts.shift();
    const g = this.trail.geometry, p = g.attributes.position.array as Float32Array, c = g.attributes.color.array as Float32Array;
    pts.forEach((v, i) => {
      const k = (i + 1) / pts.length;
      p.set([v.x, v.y, v.z], i * 3);
      c.set([0.3 * k, 0.62 * k, k], i * 3);
    });
    g.attributes.position.needsUpdate = g.attributes.color.needsUpdate = true;
    g.setDrawRange(0, pts.length);
  }

  /** Select an ant: mark its cluster and draw its path. The camera stays on the whole brain. */
  setSelected(ant: number | null): void {
    if (ant !== this.selected) this.trailPts = [];
    this.selected = ant;
  }

  /** Back to the whole brain. */
  resetView(): void {
    this.camGoal = { pos: new THREE.Vector3(0, this.homeDist * 0.12, this.homeDist), target: new THREE.Vector3() };
  }

  private onDown = (e: PointerEvent): void => {
    this.downAt = { x: e.clientX, y: e.clientY };
  };

  private onUp = (e: PointerEvent): void => {
    if (!this.downAt || e.button !== 0) return;
    const moved = Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y);
    this.downAt = null;
    if (moved > 5 || !this.antCount) return;
    const r = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const ray = this.raycaster.ray, v = new THREE.Vector3();
    let best: number | null = null, bd = 0.35 * 0.35;
    for (let a = 0; a < this.antCount; a++) {
      if (this.frame && !this.frame.antAlive[a]) continue;
      const d = ray.distanceSqToPoint(this.nodeVec(a, v));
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
      if (o instanceof THREE.Mesh || o instanceof THREE.Points || o instanceof THREE.Line) {
        o.geometry.dispose();
        (o.material as THREE.Material).dispose();
      }
    });
    this.renderer.dispose();
  }
}
