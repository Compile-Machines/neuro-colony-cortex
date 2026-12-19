import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BRAIN_LAYOUT as L, type AntBrain } from '../engine/engine';
import type { LiveFrame } from '../workers/protocol';

const COL_IN = new THREE.Color(0x9ec28a);
const COL_HID = new THREE.Color(0xc99ab5);
const COL_OUT = new THREE.Color(0xe3b25b);
const POS = new THREE.Color(0xf0d9a8);
const NEG = new THREE.Color(0xe07a6a);
const N_NODES = L.nI + L.nH + L.nO;
const N_EDGES = L.nH * L.nI + L.nH * L.nH + L.nO * L.nH;

/** Node positions: senses on the left, memory in a ring (left half behind, right half in front), actions on the right. */
function layout(): THREE.Vector3[] {
  const p: THREE.Vector3[] = [];
  for (let k = 0; k < L.nI; k++) p.push(new THREE.Vector3(-7, 6 - (12 * k) / (L.nI - 1), 0));
  const half = L.nH / 2;
  for (let j = 0; j < L.nH; j++) {
    const side = j < half ? -1 : 1;
    const t = (j % half) / (half - 1);
    p.push(new THREE.Vector3(side * 1.6, 4.5 - 9 * t, side * 0.8));
  }
  for (let o = 0; o < L.nO; o++) p.push(new THREE.Vector3(7, 4 - (8 * o) / (L.nO - 1), 0));
  return p;
}

/**
 * One ant's own neural network in 3D. Node brightness is the neuron's live value; each
 * connection's brightness is the signal it carries this tick (its weight times the activity of
 * the neuron feeding it), and its colour is the weight's sign. Nothing is invented.
 */
export class AntBrain3D {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
  private controls: OrbitControls;
  private nodes: THREE.InstancedMesh;
  private edges: THREE.LineSegments;
  private edgeColor: Float32Array;
  private pos = layout();
  private raf = 0;
  private disposed = false;
  private tmp = new THREE.Object3D();
  private c = new THREE.Color();
  private userMoved = false;

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene.background = new THREE.Color(0x0e0d0c);
    this.camera.position.set(-3, 3, 24);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 8;
    this.controls.maxDistance = 80;
    this.controls.addEventListener('start', () => (this.userMoved = true));

    this.nodes = new THREE.InstancedMesh(new THREE.SphereGeometry(0.42, 20, 14), new THREE.MeshBasicMaterial(), N_NODES);
    for (let i = 0; i < N_NODES; i++) {
      this.tmp.position.copy(this.pos[i]);
      this.tmp.updateMatrix();
      this.nodes.setMatrixAt(i, this.tmp.matrix);
      this.nodes.setColorAt(i, new THREE.Color(0x333333));
    }
    const ep = new Float32Array(N_EDGES * 6);
    let e = 0;
    const seg = (a: number, b: number) => {
      ep.set([this.pos[a].x, this.pos[a].y, this.pos[a].z, this.pos[b].x, this.pos[b].y, this.pos[b].z], e * 6);
      e++;
    };
    // Same order as the weights: W_IN (sense k -> memory j), W_REC (memory k -> j), W_OUT (memory k -> action o).
    for (let j = 0; j < L.nH; j++) for (let k = 0; k < L.nI; k++) seg(k, L.nI + j);
    for (let j = 0; j < L.nH; j++) for (let k = 0; k < L.nH; k++) seg(L.nI + k, L.nI + j);
    for (let o = 0; o < L.nO; o++) for (let k = 0; k < L.nH; k++) seg(L.nI + k, L.nI + L.nH + o);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(ep, 3));
    this.edgeColor = new Float32Array(N_EDGES * 6);
    g.setAttribute('color', new THREE.BufferAttribute(this.edgeColor, 3));
    this.edges = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.scene.add(this.edges, this.nodes);
    this.loop();
  }

  /** Screen position (CSS pixels) of node i, for labels. */
  project(i: number): { x: number; y: number } {
    const v = this.pos[i].clone().project(this.camera);
    const el = this.renderer.domElement;
    return { x: ((v.x + 1) / 2) * el.clientWidth, y: ((1 - v.y) / 2) * el.clientHeight };
  }

  draw(f: LiveFrame, b: AntBrain): void {
    const a = b.ant, w = b.weights;
    const x = f.antInputs.subarray(a * L.nI, (a + 1) * L.nI);
    const h = f.antHidden.subarray(a * L.nH, (a + 1) * L.nH);
    const out = f.antOutputs.subarray(a * L.nO, (a + 1) * L.nO);
    const act = (i: number) => (i < L.nI ? x[i] : i < L.nI + L.nH ? h[i - L.nI] : out[i - L.nI - L.nH]);
    for (let i = 0; i < N_NODES; i++) {
      const base = i < L.nI ? COL_IN : i < L.nI + L.nH ? COL_HID : COL_OUT;
      const v = Math.min(1, Math.abs(act(i)));
      this.c.copy(base).multiplyScalar(0.18 + 0.82 * v);
      this.nodes.setColorAt(i, this.c);
    }
    this.nodes.instanceColor!.needsUpdate = true;

    // Signal on each connection = weight x source activity (sources: senses, then memory, memory).
    const sig = new Float32Array(N_EDGES);
    let e = 0, max = 1e-6;
    for (let j = 0; j < L.nH; j++) for (let k = 0; k < L.nI; k++, e++) sig[e] = w[L.wIn + j * L.nI + k] * x[k];
    for (let j = 0; j < L.nH; j++) for (let k = 0; k < L.nH; k++, e++) sig[e] = w[L.wRec + j * L.nH + k] * h[k];
    for (let o = 0; o < L.nO; o++) for (let k = 0; k < L.nH; k++, e++) sig[e] = w[L.wOut + o * L.nH + k] * h[k];
    for (let i = 0; i < N_EDGES; i++) max = Math.max(max, Math.abs(sig[i]));
    for (let i = 0; i < N_EDGES; i++) {
      const s = sig[i] / max;
      const k = 0.04 + 0.96 * Math.abs(s) ** 1.3;
      this.c.copy(s >= 0 ? POS : NEG).multiplyScalar(k);
      this.edgeColor.set([this.c.r, this.c.g, this.c.b, this.c.r, this.c.g, this.c.b], i * 6);
    }
    (this.edges.geometry.attributes.color as THREE.BufferAttribute).needsUpdate = true;
  }

  resize(w: number, h: number): void {
    if (w <= 0 || h <= 0) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (!this.userMoved) {
      // Fit the whole network (about 19 wide with labels, 14 tall) in the panel.
      const t = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
      const d = Math.max(12.5 / (t * this.camera.aspect), 8 / t);
      this.camera.position.set(-d * 0.12, d * 0.1, d);
      this.controls.target.set(0, 0, 0);
    }
  }

  private loop = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.controls.dispose();
    this.renderer.dispose();
  }
}
