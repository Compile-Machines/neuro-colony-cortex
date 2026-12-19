import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BRAIN_LAYOUT as L, type AntBrain } from '../engine/engine';
import type { LiveFrame } from '../workers/protocol';

const COL_IN = new THREE.Color(0x9ec28a);
const COL_HID = new THREE.Color(0xc99ab5);
const COL_ASSOC = new THREE.Color(0xa79be0);
const COL_GROWN = new THREE.Color(0xf4efe6);
const COL_OUT = new THREE.Color(0xe3b25b);
const WIRE = new THREE.Color(0x3f7fc4);
const POS = new THREE.Color(0xffe3ae);
const NEG = new THREE.Color(0xf0705c);
const N_NODES = L.nI + L.nH + L.nO;
const N_EDGES = L.nM * L.nI + L.nM * L.nM + L.nO * L.nM + L.nA * L.nM + L.nO * L.nA;
/** First association neuron and first action among the nodes. */
const ASSOC = L.nI + L.nM, ACTION = L.nI + L.nH;
/** Straight pieces per curved connection. */
const STEPS = 12;
/** Most signals shown travelling at once (the strongest), and how long one crossing takes. */
const MAX_DOTS = 70;
const DOT_MS = 900;
/** Half width and half height of the drawn brain (scene units). */
const FIT_X = 7.6, FIT_Y = 4.7;
/** Senses that belong to one side of the body. */
const SIDE: Record<number, number> = { 0: -1, 2: 1, 20: -1, 21: 1, 22: -1, 23: 1, 24: -1, 25: 1, 26: -1, 27: 1 };

/** Connection e runs from neuron FROM[e] to TO[e], in the order the weights are stored. */
const FROM = new Uint8Array(N_EDGES), TO = new Uint8Array(N_EDGES), WEIGHT = new Uint16Array(N_EDGES);
{
  let e = 0;
  const add = (a: number, b: number, w: number) => { FROM[e] = a; TO[e] = b; WEIGHT[e++] = w; };
  for (let j = 0; j < L.nM; j++) for (let k = 0; k < L.nI; k++) add(k, L.nI + j, L.wIn + j * L.nI + k);
  for (let j = 0; j < L.nM; j++) for (let k = 0; k < L.nM; k++) add(L.nI + k, L.nI + j, L.wRec + j * L.nM + k);
  for (let o = 0; o < L.nO; o++) for (let k = 0; k < L.nM; k++) add(L.nI + k, ACTION + o, L.wOut + o * L.nM + k);
  for (let n = 0; n < L.nA; n++) for (let k = 0; k < L.nM; k++) add(L.nI + k, ASSOC + n, L.wA + n * L.nM + k);
  for (let o = 0; o < L.nO; o++) for (let n = 0; n < L.nA; n++) add(ASSOC + n, ACTION + o, L.wAO + o * L.nA + n);
}

/** Which nodes this brain has: all but the association neurons it has not grown. */
const nodesOf = (w: Float32Array) => Array.from({ length: N_NODES }, (_, i) => i < ASSOC || i >= ACTION || w[L.gate + i - ASSOC] > 0);

function hash01(i: number, salt: number): number {
  const s = Math.sin(i * 127.1 + salt * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

/**
 * Where each neuron sits, worked out from this ant's own wiring: strongly connected neurons pull
 * together and all push apart, as connectome maps are drawn. Left memory neurons stay in the left
 * half, right ones in the right, senses start in front (top) and actions behind (bottom), with the
 * association neurons between memory and actions.
 */
function connectomeLayout(w: Float32Array, has: boolean[]): THREE.Vector3[] {
  const home: THREE.Vector3[] = [];
  for (let k = 0; k < L.nI; k++) {
    const t = ((k * 0.618) % 1) * 2 - 1;
    home.push(new THREE.Vector3(SIDE[k] ? SIDE[k] * (k < 22 ? 6 : 5) : t * 5.5, 3.6 - 2.2 * t * t + hash01(k, 1) * 1.6, (hash01(k, 2) - 0.5) * 6));
  }
  const half = L.nM / 2, pairs = L.nA / 2;
  for (let j = 0; j < L.nM; j++) {
    const side = j < half ? -1 : 1, a = ((j % half) / half) * Math.PI * 2;
    home.push(new THREE.Vector3(side * (3.8 + Math.cos(a) * 1.8), Math.sin(a) * 2 - 0.1, Math.sin(a * 2 + 1) * 2.2));
  }
  for (let n = 0; n < L.nA; n++) {
    const side = n < pairs ? -1 : 1, p = n % pairs;
    home.push(new THREE.Vector3(side * (0.7 + (p % 4) * 1.5), -2.5 - Math.floor(p / 4) * 0.45, (hash01(p, 4) - 0.5) * 3));
  }
  for (let o = 0; o < L.nO; o++) home.push(new THREE.Vector3((o / (L.nO - 1) - 0.5) * 7, -4.4 + Math.abs(o - 3) * 0.35, (hash01(o, 3) - 0.5) * 3));

  let max = 1e-6;
  for (let e = 0; e < N_EDGES; e++) max = Math.max(max, Math.abs(w[WEIGHT[e]]));
  const p = home.map((v) => v.clone()), f = home.map(() => new THREE.Vector3()), d = new THREE.Vector3();
  for (let it = 0; it < 220; it++) {
    for (let i = 0; i < N_NODES; i++) f[i].subVectors(home[i], p[i]).multiplyScalar(0.12);
    for (let i = 0; i < N_NODES; i++)
      for (let j = i + 1; j < N_NODES; j++) {
        if (!has[i] || !has[j]) continue;
        d.subVectors(p[i], p[j]);
        d.multiplyScalar(1.1 / Math.max(0.05, d.lengthSq()) / Math.max(0.2, d.length()));
        f[i].add(d);
        f[j].sub(d);
      }
    for (let e = 0; e < N_EDGES; e++) {
      const s = Math.abs(w[WEIGHT[e]]) / max;
      if (FROM[e] === TO[e] || s < 0.15) continue;
      d.subVectors(p[TO[e]], p[FROM[e]]).multiplyScalar(0.05 * s);
      f[FROM[e]].add(d);
      f[TO[e]].sub(d);
    }
    for (let i = 0; i < N_NODES; i++) p[i].add(f[i].multiplyScalar(0.35).clampLength(0, 0.5));
  }
  // Centre it and fit it to the frame the camera shows.
  const box = new THREE.Box3().setFromPoints(p.filter((_, i) => has[i])), mid = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
  const k = new THREE.Vector3(2 * FIT_X / size.x, 2 * FIT_Y / size.y, Math.min(1, 2 * FIT_Y / size.z));
  for (const v of p) v.sub(mid).multiply(k);
  return p;
}

/**
 * One ant's own brain drawn as a connectome: every neuron and every connection it really has.
 * Neurons it grew while learning are drawn near white, and appear when it grows them.
 * Blue is the wiring (brighter = stronger weight). On top, a connection lights up with the signal
 * it carries this tick (weight times the activity feeding it): warm excites, red inhibits. Moving
 * dots are the strongest of those signals. Nothing is invented.
 */
export class AntBrain3D {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
  private controls: OrbitControls;
  private nodes: THREE.InstancedMesh;
  private edges: THREE.LineSegments;
  private edgePos = new Float32Array(N_EDGES * STEPS * 6);
  private edgeColor = new Float32Array(N_EDGES * STEPS * 6);
  private dots: THREE.InstancedMesh;
  private strongest: number[] = [];
  private pos = Array.from({ length: N_NODES }, () => new THREE.Vector3());
  private bend = Array.from({ length: N_EDGES }, () => new THREE.Vector3());
  private signal = new Float32Array(N_EDGES);
  private size = new Float32Array(N_NODES).fill(0.2);
  private ant: number | null = null;
  private has: boolean[] = new Array(N_NODES).fill(true);
  private weights: Float32Array | null = null;
  private hovered: number | null = null;
  private raf = 0;
  private disposed = false;
  private tmp = new THREE.Object3D();
  private c = new THREE.Color();
  private v = new THREE.Vector3();
  private userMoved = false;

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene.background = new THREE.Color(0x0e0d0c);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 80;
    this.controls.addEventListener('start', () => (this.userMoved = true));

    this.nodes = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial(), N_NODES);
    for (let i = 0; i < N_NODES; i++) this.nodes.setColorAt(i, this.c.set(0x333333));
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.edgePos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(this.edgeColor, 3));
    this.edges = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.07, 8, 6), new THREE.MeshBasicMaterial({ transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }), MAX_DOTS);
    this.dots.setColorAt(0, this.c);
    this.dots.count = 0;
    for (const o of [this.nodes, this.edges, this.dots]) o.frustumCulled = false;
    this.nodes.visible = false;
    this.scene.add(this.edges, this.dots, this.nodes);
    canvas.addEventListener('pointermove', this.onMove);
    canvas.addEventListener('pointerleave', this.onLeave);
    this.loop();
  }

  /** Whether this ant's brain has node i (association neurons are grown). */
  exists(i: number): boolean {
    return this.has[i];
  }

  /** The neuron under the pointer, if any. */
  get hover(): number | null {
    return this.hovered;
  }

  /** Screen position (CSS pixels) of node i, for labels. */
  project(i: number): { x: number; y: number } {
    this.v.copy(this.pos[i]).project(this.camera);
    return { x: ((this.v.x + 1) / 2) * this.canvas.clientWidth, y: ((1 - this.v.y) / 2) * this.canvas.clientHeight };
  }

  private onMove = (e: PointerEvent): void => {
    const r = this.canvas.getBoundingClientRect();
    let best: number | null = null, bd = 14;
    for (let i = 0; i < N_NODES; i++) {
      if (!this.has[i]) continue;
      const p = this.project(i), d = Math.hypot(p.x - (e.clientX - r.left), p.y - (e.clientY - r.top));
      if (d < bd) { bd = d; best = i; }
    }
    if (best === this.hovered) return;
    this.hovered = best;
    this.paintEdges();
  };

  private onLeave = (): void => {
    this.hovered = null;
    this.paintEdges();
  };

  /** Point at fraction t along connection e (a gentle curve). */
  private along(e: number, t: number, out: THREE.Vector3): THREE.Vector3 {
    const a = this.pos[FROM[e]], m = this.bend[e], b = this.pos[TO[e]], u = 1 - t;
    return out.set(
      u * u * a.x + 2 * u * t * m.x + t * t * b.x,
      u * u * a.y + 2 * u * t * m.y + t * t * b.y,
      u * u * a.z + 2 * u * t * m.z + t * t * b.z,
    );
  }

  private place(w: Float32Array): void {
    this.pos = connectomeLayout(w, this.has);
    const p = new THREE.Vector3();
    for (let e = 0; e < N_EDGES; e++) {
      // Curves lean toward the middle of the brain, so fibres gather into tracts.
      this.bend[e].addVectors(this.pos[FROM[e]], this.pos[TO[e]]).multiplyScalar(0.5 * (0.72 + 0.2 * hash01(e, 5)));
      for (let s = 0; s < STEPS; s++) {
        this.along(e, s / STEPS, p).toArray(this.edgePos, (e * STEPS + s) * 6);
        this.along(e, (s + 1) / STEPS, p).toArray(this.edgePos, (e * STEPS + s) * 6 + 3);
      }
    }
    this.edges.geometry.attributes.position.needsUpdate = true;
    this.nodes.visible = true;
  }

  draw(f: LiveFrame, b: AntBrain): void {
    const a = b.ant, w = (this.weights = b.weights);
    const has = nodesOf(w);
    if (a !== this.ant || has.some((v, i) => v !== this.has[i])) {
      // The map is made once per ant, and again when it grows neurons; otherwise learning changes
      // colours, not places.
      this.ant = a;
      this.has = has;
      if (this.hovered !== null && !has[this.hovered]) this.hovered = null;
      this.place(w);
    }
    // Growing fills the first free place, so the pairs grown in this life are the last ones.
    const pairs = L.nA / 2, firstGrown = has.slice(ASSOC, ASSOC + pairs).filter(Boolean).length - b.grown / 2;
    const x = f.antInputs.subarray(a * L.nI, (a + 1) * L.nI);
    const h = f.antHidden.subarray(a * L.nH, (a + 1) * L.nH);
    const out = f.antOutputs.subarray(a * L.nO, (a + 1) * L.nO);
    const act = (i: number) => (i < L.nI ? x[i] : i < ACTION ? h[i - L.nI] : out[i - ACTION]);
    for (let i = 0; i < N_NODES; i++) {
      const base = i < L.nI ? COL_IN : i < ASSOC ? COL_HID : i >= ACTION ? COL_OUT : (i - ASSOC) % pairs >= firstGrown ? COL_GROWN : COL_ASSOC;
      const v = Math.min(1, Math.abs(act(i)));
      this.nodes.setColorAt(i, this.c.copy(base).multiplyScalar(0.3 + 0.9 * v));
      this.size[i] = has[i] ? 0.13 + 0.15 * v : 0;
    }
    this.nodes.instanceColor!.needsUpdate = true;
    for (let e = 0; e < N_EDGES; e++) this.signal[e] = w[WEIGHT[e]] * act(FROM[e]);
    this.paintEdges();
  }

  private paintEdges(): void {
    const w = this.weights;
    if (!w) return;
    let maxW = 1e-6, maxS = 1e-6;
    for (let e = 0; e < N_EDGES; e++) {
      maxW = Math.max(maxW, Math.abs(w[WEIGHT[e]]));
      maxS = Math.max(maxS, Math.abs(this.signal[e]));
    }
    const order: number[] = [];
    for (let e = 0; e < N_EDGES; e++) {
      const s = this.signal[e] / maxS, k = Math.abs(s) ** 1.8 * 0.5;
      const wire = this.has[FROM[e]] && this.has[TO[e]] ? 0.012 + 0.13 * (Math.abs(w[WEIGHT[e]]) / maxW) : 0;
      // Pointing at a neuron shows its own connections and quiets the rest.
      const mine = this.hovered === null ? 1 : FROM[e] === this.hovered || TO[e] === this.hovered ? 2.6 : 0.1;
      const lit = s >= 0 ? POS : NEG;
      const r = (WIRE.r * wire + lit.r * k) * mine, g = (WIRE.g * wire + lit.g * k) * mine, b = (WIRE.b * wire + lit.b * k) * mine;
      for (let i = e * STEPS * 6, end = i + STEPS * 6; i < end; i += 3) {
        this.edgeColor[i] = r;
        this.edgeColor[i + 1] = g;
        this.edgeColor[i + 2] = b;
      }
      if (Math.abs(s) > 0.12 && mine >= 1 && FROM[e] !== TO[e]) order.push(e);
    }
    this.edges.geometry.attributes.color.needsUpdate = true;
    order.sort((p, q) => Math.abs(this.signal[q]) - Math.abs(this.signal[p]));
    this.strongest = order.slice(0, MAX_DOTS);
    this.strongest.forEach((e, i) => this.dots.setColorAt(i, this.c.copy(this.signal[e] >= 0 ? POS : NEG).multiplyScalar(0.35 + 0.65 * (Math.abs(this.signal[e]) / maxS))));
    this.dots.count = this.strongest.length;
    this.dots.instanceColor!.needsUpdate = true;
  }

  resize(w: number, h: number): void {
    if (w <= 0 || h <= 0) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (!this.userMoved) {
      const t = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
      const d = Math.max(9.5 / (t * this.camera.aspect), 7.2 / t);
      this.camera.position.set(0, d * 0.06, d);
      this.controls.target.set(0, 0, 0);
    }
  }

  private loop = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const t = this.tmp, now = performance.now() / DOT_MS;
    for (let i = 0; i < N_NODES; i++) {
      t.position.copy(this.pos[i]);
      t.scale.setScalar(this.size[i] * (i === this.hovered ? 1.5 : 1));
      t.updateMatrix();
      this.nodes.setMatrixAt(i, t.matrix);
    }
    this.nodes.instanceMatrix.needsUpdate = true;
    t.scale.setScalar(1);
    this.strongest.forEach((e, i) => {
      this.along(e, (now + hash01(e, 9)) % 1, t.position);
      t.updateMatrix();
      this.dots.setMatrixAt(i, t.matrix);
    });
    this.dots.instanceMatrix.needsUpdate = true;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.canvas.removeEventListener('pointermove', this.onMove);
    this.canvas.removeEventListener('pointerleave', this.onLeave);
    this.controls.dispose();
    for (const o of [this.nodes, this.edges, this.dots]) {
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
    this.renderer.dispose();
  }
}
