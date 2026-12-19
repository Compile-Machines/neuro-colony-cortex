import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Carry, Material } from '../engine/constants';
import { onSurface } from '../render/worldRenderer';
import { JOB_COLORS, type Layers } from '../render/worldRenderer';
import { AntEvent } from '../engine/engine';
import type { LiveFrame, StaticFrame } from '../workers/protocol';
import { Nest3D } from './Nest3D';
import { createAntGeometry, createAntMaterial } from './antModel';
import { SoilMound } from './soilMound';
import { groundMaterial, PLAIN_Y, SKIRT, smoothHeight, softenHeights, Terrain, Water } from './terrain3d';

/** Colour of the plain around the map. */
const PLAIN_COLOR = 0xbfae8c;
/** Vertical exaggeration: engine height units -> scene units (1 cell = 1 unit). */
const HS = 3;
const ANT_SCALE = 1.1;
const MAX_ANTS = 1000;
/** Walking phase advanced per cell travelled (one full stride every ~0.5 cells). */
const GAIT_PER_CELL = 12;

const JOB_RGB = JOB_COLORS.map((c) => new THREE.Color(c));
/** Ring flash on real reward events: green = rewarded (picked up or delivered food), red = penalised (dropped food outside the nest). */
const REWARD_RGB = new THREE.Color(0x4ade80);
const PENALTY_RGB = new THREE.Color(0xf87171);
const FLASH_MS = 600;
const EV_GOOD = AntEvent.FoodPicked | AntEvent.FoodDelivered | AntEvent.FedNestmate;
const EV_BAD = AntEvent.FoodDropped;

/** Rows of stones in a wall. */
const WALL_ROWS = 4;

/** A rounded, slightly lumpy stone about 2 units across: a sphere pushed toward a soft-edged block. */
function stoneGeometry(): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(1, 18, 12);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    const soft = (x ** 4 + y ** 4 + z ** 4) ** 0.25;
    const k = (1 / soft) * (1 + 0.045 * Math.sin(3.1 * x + 1.3) * Math.cos(2.7 * z) + 0.035 * Math.sin(4.3 * y + 2.1 * x));
    p.setXYZ(i, x * k, y * k, z * k);
  }
  g.computeVertexNormals();
  return g;
}

/** Deterministic per-cell jitter so objects don't all face the same way. */
function hash01(i: number, salt: number): number {
  let h = Math.imul(i ^ (salt * 0x9e3779b9), 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

export type FollowMode = 'off' | 'chase' | 'above';

export type Interaction =
  | { mode: 'inspect' }
  | { mode: 'paint'; radius: number };

export interface WorldEvents {
  /** Inspect mode: user clicked; ant index under the cursor or null. */
  onSelectAnt?(ant: number | null): void;
  /** Paint mode: apply the current tool at grid position (x, y). */
  onPaint?(x: number, y: number): void;
}

/** Vertical sky gradient, like a soft daylight backdrop. */
function skyTexture(): THREE.Texture {
  const c = document.createElement('canvas');
  c.width = 4;
  c.height = 256;
  const g = c.getContext('2d')!;
  const grad = g.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, '#7fb3e6');
  grad.addColorStop(0.55, '#cfe2f2');
  grad.addColorStop(1, '#f1efe6');
  g.fillStyle = grad;
  g.fillRect(0, 0, 4, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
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
  private terrainObj: Terrain | null = null;
  private waterObj: Water | null = null;
  private terrain: THREE.Mesh | null = null;
  private water: THREE.Mesh | null = null;
  private staticGroup = new THREE.Group();

  private food: THREE.InstancedMesh | null = null;
  private twigs: THREE.InstancedMesh | null = null;
  private pebbles: THREE.InstancedMesh | null = null;
  /** Soil brought up: one smooth earth surface over the ground (see soilMound.ts). */
  private mound = new SoilMound();
  private soilGrid = new Uint8Array(0);
  /** Nest entrance (grid cells), kept open in the mound. */
  private hole: { x: number; y: number; r: number } | null = null;

  private ants: THREE.InstancedMesh;
  private gaitAttr: THREE.InstancedBufferAttribute;
  /** Coloured ring under each ant showing its current job. */
  private jobRings: THREE.InstancedMesh;
  private flashUntil = new Float64Array(1000);
  private flashGood = new Uint8Array(1000);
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

  // Interaction.
  private canvas: HTMLCanvasElement;
  private raycaster = new THREE.Raycaster();
  private interaction: Interaction = { mode: 'inspect' };
  private events: WorldEvents = {};
  private brush: THREE.Mesh;
  private painting = false;
  private lastPaint = 0;
  private downAt: { x: number; y: number } | null = null;
  private selected: number | null = null;
  private follow = false;
  private followMode: FollowMode = 'off';
  /** The cutaway was opened to follow an ant underground (and closes when it comes up). */
  private autoCutaway = false;
  /** Fires when the cutaway opens or closes by itself, so the toolbar can show it. */
  onCutawayChange: ((on: boolean) => void) | null = null;
  /** Spectator camera (fly freely, through soil): called when it turns on or off by itself. */
  onSpectatorChange: ((on: boolean) => void) | null = null;
  private spectating = false;
  private keys = new Set<string>();
  private yaw = 0;
  private pitch = 0;
  /** Fly speed in world units per second (scroll to change). */
  private flySpeed = 6;
  private lastLoop = 0;
  private marker: THREE.Mesh;
  /** The nest underground, shown as a cutaway through the world at the entrance. */
  private nest3d = new Nest3D();
  private cutaway = false;
  private xrayOn = false;
  private sky: THREE.Texture | null = null;
  private underBg = new THREE.Color(0x1b1713);
  private groundPlane: THREE.Mesh | null = null;
  private savedView: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null;
  private scenery = new THREE.Group();

  constructor(canvas: HTMLCanvasElement, events: WorldEvents = {}) {
    this.canvas = canvas;
    this.events = events;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.85;

    this.sky = skyTexture();
    this.scene.background = this.sky;
    this.scene.fog = new THREE.Fog(0xdfe8ee, 180, 520);
    this.scene.add(new THREE.HemisphereLight(0xd6e8ff, 0x8a7354, 1.5));
    const sun = new THREE.DirectionalLight(0xfff3e0, 2.6);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0005;
    // Slopes would otherwise shadow themselves in stripes (shadow acne).
    sun.shadow.normalBias = 0.06;
    const sc = sun.shadow.camera;
    sc.left = sc.bottom = -90;
    sc.right = sc.top = 90;
    sc.near = 1;
    sc.far = 400;
    this.scene.add(sun, sun.target);
    this.scene.userData.sun = sun;
    this.scene.add(this.staticGroup, this.scenery, this.nest3d.group);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = 1.45;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 170;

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
    this.carried[Carry.Soil] = this.instanced(new THREE.DodecahedronGeometry(0.11, 0), new THREE.MeshStandardMaterial({ color: 0x8a5f3c, roughness: 1, flatShading: true }), MAX_ANTS);

    // Brush outline (paint tools) and selected-ant marker.
    const br = new THREE.RingGeometry(0.92, 1, 48);
    br.rotateX(-Math.PI / 2);
    this.brush = new THREE.Mesh(br, new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85, depthTest: false }));
    this.brush.renderOrder = 10;
    this.brush.visible = false;
    const mk = new THREE.ConeGeometry(0.28, 0.6, 12);
    mk.rotateX(Math.PI);
    this.marker = new THREE.Mesh(mk, new THREE.MeshBasicMaterial({ color: 0xffd98a }));
    this.marker.visible = false;
    this.scene.add(this.brush, this.marker);

    canvas.addEventListener('pointerdown', this.onDown);
    canvas.addEventListener('pointermove', this.onMove);
    canvas.addEventListener('wheel', this.onWheel, { passive: false });
    window.addEventListener('keydown', this.onKey);
    window.addEventListener('keyup', this.onKey);
    window.addEventListener('blur', this.onBlur);
    canvas.addEventListener('pointerup', this.onUp);
    canvas.addEventListener('pointerleave', this.onLeave);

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

    // Terrain: a smooth, detailed surface (terrain3d.ts), sloping down to the plain outside.
    this.heights = new Float32Array(n);
    let lo = Infinity, hi = -Infinity;
    for (const e of s.elevation) { if (e < lo) lo = e; if (e > hi) hi = e; }
    for (let i = 0; i < n; i++) this.heights[i] = (s.elevation[i] - lo) * HS;
    // The drawn ground (and everything standing on it, water included) uses softened heights, so
    // carved steps read as sloped banks. Water depth is laid on top of this same surface.
    this.heights = softenHeights(this.heights, W, H);
    const span = (hi - lo || 1) * HS;
    const soilLo = new THREE.Color(0x8f7553), soilHi = new THREE.Color(0xcdb994), plainC = new THREE.Color(PLAIN_COLOR);
    this.terrainObj = new Terrain(this.heights, W, H, s.nest, (x, y, out) => {
      out.copy(soilLo).lerp(soilHi, Math.min(1, Math.max(0, smoothHeight(this.heights, W, H, x, y) / span)));
      const outside = Math.max(0, -x, x - W, -y, y - H);
      if (outside > 0) out.lerp(plainC, Math.min(1, outside / SKIRT));
    });
    this.terrain = this.terrainObj.mesh;
    this.xrayOn = false;
    this.staticGroup.add(this.terrain);

    // Water: its own surface over the map, meeting the banks in a smooth shoreline.
    this.waterObj = new Water(this.heights, W, H, HS, new THREE.Color(0xcfe2f2));
    this.water = this.waterObj.mesh;
    this.staticGroup.add(this.water);

    // Walls: dry stone, rounded rocks of mixed size and shade stacked in rows over each cell.
    const wallCells: number[] = [];
    for (let i = 0; i < n; i++) if (s.wall[i]) wallCells.push(i);
    if (wallCells.length) {
      const walls = new THREE.InstancedMesh(stoneGeometry(), new THREE.MeshStandardMaterial({ roughness: 0.92 }), wallCells.length * WALL_ROWS * 2);
      const shade = new THREE.Color();
      let k = 0;
      for (const i of wallCells) {
        const x = (i % W) + 0.5, y = Math.floor(i / W) + 0.5;
        for (let r = 0; r < WALL_ROWS; r++) {
          for (let half = 0; half < 2; half++) {
            const key = i * WALL_ROWS * 2 + r * 2 + half;
            const jitter = (salt: number) => hash01(key, salt) - 0.5;
            // Rows alternate direction, so joints do not line up.
            const along = (half - 0.5) * 0.52 + jitter(51) * 0.12, across = jitter(52) * 0.16;
            const [dx, dy] = r % 2 ? [across, along] : [along, across];
            this.tmp.position.set(x + dx, this.heights[i] + 0.2 + r * 0.46 + jitter(53) * 0.08, y + dy);
            this.tmp.rotation.set(jitter(54) * 0.35, (r % 2 ? Math.PI / 2 : 0) + jitter(55) * 0.6, jitter(56) * 0.35);
            this.tmp.scale.set(0.4 + hash01(key, 57) * 0.1, 0.28 + hash01(key, 58) * 0.08, 0.56 + hash01(key, 59) * 0.1);
            this.tmp.updateMatrix();
            walls.setMatrixAt(k, this.tmp.matrix);
            walls.setColorAt(k++, shade.setHSL(0.08 + hash01(key, 60) * 0.04, 0.05 + hash01(key, 61) * 0.07, 0.17 + hash01(key, 62) * 0.16));
          }
        }
      }
      walls.castShadow = walls.receiveShadow = true;
      this.staticGroup.add(walls);
    }

    // Nest entrance: a dark mound ring at the nest centre.
    this.hole = null;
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
      this.hole = { x: nx, y: ny, r: 1.1 };
      this.nest3d.place(nx, ny, W, (x, y) => this.heightAt(x, y));
    }

    // Loose items (rebuilt every frame from the engine's grid).
    this.food = this.instanced(new THREE.IcosahedronGeometry(0.2, 0), new THREE.MeshStandardMaterial({ color: 0xf2c94c, roughness: 0.55 }), n);
    const twigGeo = new THREE.CylinderGeometry(0.06, 0.075, 0.95, 6);
    twigGeo.rotateZ(Math.PI / 2);
    this.twigs = this.instanced(twigGeo, new THREE.MeshStandardMaterial({ color: 0x8f5f33, roughness: 0.9 }), n * 3);
    const pebGeo = new THREE.DodecahedronGeometry(0.3, 0);
    pebGeo.scale(1, 0.7, 1);
    this.pebbles = this.instanced(pebGeo, new THREE.MeshStandardMaterial({ color: 0xa9adb5, roughness: 0.75, flatShading: true }), n * 3);
    this.soilGrid = new Uint8Array(n);
    if (!this.mound.mesh.parent) this.scene.add(this.mound.mesh);

    this.buildScenery(W, H);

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

  /**
   * Scenery around the edge of the map: ground, rolling hills and trees.
   * Pure decoration outside the simulated area; nothing here touches the simulation.
   */
  private buildScenery(W: number, H: number): void {
    this.scenery.traverse((o) => {
      if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); }
    });
    this.scenery.clear();
    // The plain around the map: same detailed ground shading, meeting the terrain's skirt.
    const pg = new THREE.PlaneGeometry(900, 900);
    const pc = new THREE.Color(PLAIN_COLOR);
    const cols = new Float32Array(pg.attributes.position.count * 3);
    for (let i = 0; i < cols.length; i += 3) cols.set([pc.r, pc.g, pc.b], i);
    pg.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    const plainUniforms = { uOverlay: { value: null }, uMapSize: { value: new THREE.Vector2(W, H) }, uOverlayOn: { value: 0 } };
    const ground = new THREE.Mesh(pg, groundMaterial(plainUniforms));
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(W / 2, PLAIN_Y - 0.02, H / 2);
    ground.receiveShadow = true;
    this.scenery.add(ground);
    this.groundPlane = ground;
    this.xrayOn = false;

    const hillMat = [0x5f9447, 0x4c7f3a, 0x77a85a].map((c) => new THREE.MeshStandardMaterial({ color: c, roughness: 1 }));
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x6e4b2e, roughness: 1 });
    const leafMat = [0xf1ead2, 0xe4dbc0, 0x8fbf6a].map((c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.9 }));
    const cx = W / 2, cz = H / 2;
    // Rolling hills on the horizon, well beyond the map and the camera's reach.
    const ring = Math.max(W, H) * 1.9;
    for (let k = 0; k < 22; k++) {
      const a = (k / 22) * Math.PI * 2 + hash01(k, 31) * 0.25;
      const r = ring * (1 + hash01(k, 32) * 0.35);
      const hill = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), hillMat[k % 3]);
      const s = 40 + hash01(k, 33) * 40;
      hill.scale.set(s * 1.7, s * (0.28 + hash01(k, 34) * 0.2), s);
      hill.position.set(cx + Math.cos(a) * r, -3, cz + Math.sin(a) * r);
      hill.rotation.y = a;
      hill.receiveShadow = true;
      this.scenery.add(hill);
    }
    // Trees just outside the map edge.
    for (let k = 0; k < 26; k++) {
      const a = (k / 26) * Math.PI * 2 + hash01(k, 41) * 0.2;
      const r = 1.0 + hash01(k, 42) * 0.22;
      const x = cx + Math.cos(a) * (W / 2 + 8) * r, z = cz + Math.sin(a) * (H / 2 + 8) * r;
      const tree = new THREE.Group();
      const hgt = 7 + hash01(k, 43) * 6;
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.7, hgt, 8), trunkMat);
      trunk.position.y = hgt / 2;
      trunk.castShadow = true;
      tree.add(trunk);
      const leaf = leafMat[k % 3];
      for (let b = 0; b < 4; b++) {
        const blob = new THREE.Mesh(new THREE.IcosahedronGeometry(2.6 + hash01(k * 7 + b, 44) * 1.6, 2), leaf);
        blob.position.set((hash01(k * 7 + b, 45) - 0.5) * 3.5, hgt + (hash01(k * 7 + b, 46) - 0.2) * 2.5, (hash01(k * 7 + b, 47) - 0.5) * 3.5);
        blob.castShadow = true;
        tree.add(blob);
      }
      tree.position.set(x, -0.4, z);
      this.scenery.add(tree);
    }
  }

  private clearStatic(): void {
    for (const m of [this.food, this.twigs, this.pebbles]) {
      if (m) { this.scene.remove(m); m.geometry.dispose(); (m.material as THREE.Material).dispose(); }
    }
    this.staticGroup.traverse((o) => {
      if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); }
    });
    this.staticGroup.clear();
    this.terrainObj?.uniforms.uOverlay.value?.dispose();
    this.terrain = this.water = null;
    this.terrainObj = this.waterObj = null;
  }

  /** Ground height at a continuous grid position: the same smooth surface the terrain is drawn with. */
  heightAt(x: number, y: number): number {
    return smoothHeight(this.heights, this.width, this.height, x, y);
  }

  draw(f: LiveFrame, layers: Layers): void {
    if (!this.terrain || !this.water || !this.food || !this.twigs || !this.pebbles) return;
    this.nest3d.update(f.underground);
    const W = this.width, n = W * this.height;

    // Trails, scent and water depth go to the ground shader as a texture.
    this.terrainObj?.updateOverlay(layers.pheromone ? f.pheromone : null, layers.scent ? f.scent : null, f.water);

    // Water surface.
    this.water.visible = layers.water;
    if (layers.water) this.waterObj?.update(f.water);

    // Food and building material.
    let nf = 0, nt = 0, np = 0;
    const t = this.tmp;
    const soil = this.soilGrid;
    soil.fill(0);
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
      if (mc && f.materialType[i] === Material.Soil) {
        soil[i] = mc;
        continue;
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
    this.mound.update(soil, W, this.height, (x, y) => this.heightAt(x, y), this.hole);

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
    // A newborn in a dead ant's place starts where it hatched; it does not slide there.
    const before = this.frame?.antAlive;
    for (let a = 0; before && a < Math.min(count, before.length); a++) {
      if (!before[a] && f.antAlive[a]) {
        this.prev.x[a] = this.shown.x[a] = this.cur.x[a];
        this.prev.y[a] = this.shown.y[a] = this.cur.y[a];
        this.prev.h[a] = this.shown.h[a] = this.cur.h[a];
      }
    }
    if (this.frame) this.frameGap = Math.min(200, Math.max(16, now - this.frameAt));
    this.frameAt = now;
    this.frame = f;

    for (let a = 0; a < count; a++) {
      const ev = f.antEvents[a];
      if (ev & EV_GOOD) {
        this.flashUntil[a] = now + FLASH_MS;
        this.flashGood[a] = 1;
      } else if (ev & EV_BAD) {
        this.flashUntil[a] = now + FLASH_MS;
        this.flashGood[a] = 0;
      }
      const flash = this.flashUntil[a] > now;
      this.jobRings.setColorAt(a, flash ? (this.flashGood[a] ? REWARD_RGB : PENALTY_RGB) : (JOB_RGB[f.antJob[a]] ?? JOB_RGB[0]));
    }
    if (this.jobRings.instanceColor) this.jobRings.instanceColor.needsUpdate = true;
    this.jobRings.visible = layers.jobRings;
  }

  /** Show the nest underground: cut the world open along the entrance and look at the cut. */
  setCutaway(on: boolean): void {
    if (on === this.cutaway) return;
    this.cutaway = on;
    this.autoCutaway = false;
    this.onCutawayChange?.(on);
    this.nest3d.setVisible(on);
    this.nest3d.update(this.frame?.underground ?? null);
    // The spectator camera stays where it is flown to.
    if (this.spectating) {
      this.controls.maxPolarAngle = on ? Math.PI - 0.05 : 1.45;
      return;
    }
    if (on) {
      this.savedView = { pos: this.camera.position.clone(), target: this.controls.target.clone() };
      const v = this.nest3d.viewpoint(this.camera);
      this.camera.position.copy(v.pos);
      this.controls.target.copy(v.target);
      // Free to look up at the nest from below the ground.
      this.controls.maxPolarAngle = Math.PI - 0.05;
    } else {
      this.controls.maxPolarAngle = 1.45;
      if (this.savedView) {
        this.camera.position.copy(this.savedView.pos);
        this.controls.target.copy(this.savedView.target);
      }
    }
    this.controls.update();
  }

  /** "Show nest": the ground turns see-through (X-ray) so the nest under it can be seen, and the
   *  camera may go below the surface. Only ground surfaces change; everything else stays solid. */
  private applyXray(): void {
    const on = this.cutaway && !!this.frame?.underground;
    if (on === this.xrayOn) return;
    this.xrayOn = on;
    // Seen through the ground, a bright sky would read as holes; underground is dark.
    this.scene.background = on ? this.underBg : this.sky;
    if (this.scene.fog instanceof THREE.Fog) this.scene.fog.color.set(on ? 0x1b1713 : 0xdfe8ee);
    // Trees and hills would stand between the camera and the nest.
    for (const o of this.scenery.children) if (o !== this.groundPlane) o.visible = !on;
    for (const m of [this.terrain?.material, this.groundPlane?.material]) {
      if (!(m instanceof THREE.MeshStandardMaterial)) continue;
      m.transparent = on;
      m.opacity = on ? 0.22 : 1;
      m.depthWrite = !on;
      m.side = on ? THREE.DoubleSide : THREE.FrontSide;
      m.needsUpdate = true;
    }
  }

  private onWheel = (e: WheelEvent): void => {
    if (!this.spectating) return;
    e.preventDefault();
    this.flySpeed = Math.max(0.5, Math.min(60, this.flySpeed * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
  };

  private onKey = (e: KeyboardEvent): void => {
    if (!this.spectating) return;
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    const fly = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'Space', 'ShiftLeft', 'ShiftRight', 'ControlLeft', 'ControlRight', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'];
    if (!fly.includes(e.code)) return;
    e.preventDefault();
    if (e.type === 'keydown') this.keys.add(e.code);
    else this.keys.delete(e.code);
  };

  private onBlur = (): void => this.keys.clear();

  /**
   * Spectator camera: fly anywhere, straight through soil, like a game's spectator / no-clip
   * mode. The nest is shown (ground see-through); every tunnel surface faces into its tunnel, so
   * from inside the soil the walls nearest the camera fall away and the tunnels around it show.
   */
  setSpectator(on: boolean): void {
    if (on === this.spectating) return;
    if (on) {
      this.setCutaway(true);
      const d = new THREE.Vector3();
      this.camera.getWorldDirection(d);
      this.yaw = Math.atan2(d.x, d.z);
      this.pitch = Math.asin(Math.max(-1, Math.min(1, d.y)));
      this.spectating = true;
      this.controls.enabled = false;
      (document.activeElement as HTMLElement | null)?.blur?.();
    } else {
      this.spectating = false;
      this.keys.clear();
      this.nest3d.setLamp(null);
      if (this.terrain) this.terrain.visible = true;
      if (this.groundPlane) this.groundPlane.visible = true;
      if (document.pointerLockElement === this.canvas) document.exitPointerLock();
      // Orbit around the point the camera was looking at.
      const d = new THREE.Vector3();
      this.camera.getWorldDirection(d);
      this.controls.target.copy(this.camera.position).addScaledVector(d, 6);
      this.controls.enabled = true;
      this.controls.update();
    }
    this.onSpectatorChange?.(on);
  }

  private fly(dt: number): void {
    const k = this.keys;
    const dir = new THREE.Vector3(Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch), Math.cos(this.yaw) * Math.cos(this.pitch));
    const right = new THREE.Vector3(-Math.cos(this.yaw), 0, Math.sin(this.yaw));
    const move = new THREE.Vector3();
    if (k.has('KeyW') || k.has('ArrowUp')) move.add(dir);
    if (k.has('KeyS') || k.has('ArrowDown')) move.sub(dir);
    if (k.has('KeyD') || k.has('ArrowRight')) move.add(right);
    if (k.has('KeyA') || k.has('ArrowLeft')) move.sub(right);
    if (k.has('Space') || k.has('KeyE')) move.y += 1;
    if (k.has('ShiftLeft') || k.has('ShiftRight') || k.has('KeyQ')) move.y -= 1;
    if (move.lengthSq() > 0) {
      const fast = k.has('ControlLeft') || k.has('ControlRight') ? 3 : 1;
      this.camera.position.addScaledVector(move.normalize(), this.flySpeed * fast * dt);
    }
    this.camera.lookAt(this.camera.position.clone().add(dir));
  }

  private loop(): void {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    const dt = Math.min(0.1, (now - (this.lastLoop || now)) / 1000);
    this.lastLoop = now;
    this.applyXray();
    this.waterObj?.tick(dt);
    this.updateAnts();
    if (this.spectating) {
      this.marker.visible = false;
      this.fly(dt);
      this.nest3d.setLamp(this.camera.position);
      // Underground, the see-through surface would only be a haze over the tunnels.
      const c = this.camera.position;
      const inWorld = c.x >= 0 && c.z >= 0 && c.x < this.width && c.z < this.height;
      const below = c.y < (inWorld ? this.heightAt(c.x, c.z) : 0) - 0.05;
      if (this.terrain) this.terrain.visible = !below;
      if (this.groundPlane) this.groundPlane.visible = !below;
    } else {
      this.updateFollow();
      this.controls.update();
    }
    this.renderer.render(this.scene, this.camera);
  }

  private updateAnts(): void {
    const f = this.frame;
    if (!f || !this.width) return;
    const alpha = Math.min(1, (performance.now() - this.frameAt) / this.frameGap);
    const t = this.tmp;
    const gait = this.gaitAttr.array as Float32Array;
    const counts: Record<number, number> = { [Carry.Food]: 0, [Carry.Twig]: 0, [Carry.Pebble]: 0, [Carry.Soil]: 0 };
    let visible = 0;
    for (let a = 0; a < this.antCount; a++) {
      if (!onSurface(f, a)) continue;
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
    // Removed ants, and ants down in the nest, are hidden by a zero-scale matrix.
    for (let a = 0; a < visible; a++) {
      if (!onSurface(f, a)) {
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
    for (const k of [Carry.Food, Carry.Twig, Carry.Pebble, Carry.Soil]) {
      this.carried[k].count = counts[k];
      this.carried[k].instanceMatrix.needsUpdate = true;
    }
  }

  // ---------- interaction ----------

  setInteraction(i: Interaction): void {
    this.interaction = i;
    const paint = i.mode === 'paint';
    // While painting, left-drag paints; orbit moves to the right button.
    this.controls.mouseButtons = paint
      ? { LEFT: -1 as unknown as THREE.MOUSE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE }
      : { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    if (paint) this.brush.scale.setScalar(i.radius);
    else this.brush.visible = false;
  }

  setEvents(e: WorldEvents): void {
    this.events = e;
  }

  setSelected(ant: number | null): void {
    this.selected = ant;
  }

  /** Camera follows the selected ant: from behind (chase), from above, or not at all. */
  setFollow(mode: FollowMode): void {
    this.follow = mode !== 'off';
    this.followMode = mode;
  }

  /** Grid position under a screen point, or null if off the terrain. */
  private pickGround(clientX: number, clientY: number): { x: number; y: number } | null {
    if (!this.terrain) return null;
    const r = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = this.raycaster.intersectObject(this.terrain, false)[0];
    return hit ? { x: hit.point.x, y: hit.point.z } : null;
  }

  /** Closest living ant to a grid position, within maxDist cells. */
  private nearestAnt(x: number, y: number, maxDist: number): number | null {
    const f = this.frame;
    if (!f) return null;
    let best: number | null = null, bd = maxDist * maxDist;
    for (let a = 0; a < this.antCount; a++) {
      if (!onSurface(f, a)) continue;
      const dx = this.shown.x[a] - x, dy = this.shown.y[a] - y, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = a; }
    }
    return best;
  }

  private onDown = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    if (this.spectating) {
      // Click to look with the mouse (as in a game); Escape gives the pointer back.
      if (document.pointerLockElement !== this.canvas) this.canvas.requestPointerLock?.()?.catch?.(() => {});
      return;
    }
    this.downAt = { x: e.clientX, y: e.clientY };
    if (this.interaction.mode === 'paint') {
      this.painting = true;
      this.canvas.setPointerCapture(e.pointerId);
      this.paintAt(e, true);
    }
  };

  private onMove = (e: PointerEvent): void => {
    if (this.spectating) {
      // Mouse look: with the pointer locked, or while dragging.
      if (document.pointerLockElement === this.canvas || e.buttons & 1) {
        this.yaw -= e.movementX * 0.0025;
        this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch - e.movementY * 0.0025));
      }
      return;
    }
    if (this.interaction.mode !== 'paint') return;
    const p = this.pickGround(e.clientX, e.clientY);
    this.brush.visible = !!p;
    if (p) this.brush.position.set(p.x, this.heightAt(p.x, p.y) + 0.15, p.y);
    if (this.painting) this.paintAt(e, false);
  };

  private onUp = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    if (this.painting) {
      this.painting = false;
      this.canvas.releasePointerCapture(e.pointerId);
    } else if (this.interaction.mode === 'inspect' && this.downAt) {
      const moved = Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y);
      if (moved < 5) {
        const p = this.pickGround(e.clientX, e.clientY);
        this.events.onSelectAnt?.(p ? this.nearestAnt(p.x, p.y, 2.5) : null);
      }
    }
    this.downAt = null;
  };

  private onLeave = (): void => {
    this.brush.visible = false;
  };

  private paintAt(e: PointerEvent, force: boolean): void {
    const now = performance.now();
    if (!force && now - this.lastPaint < 90) return;
    const p = this.pickGround(e.clientX, e.clientY);
    if (!p) return;
    this.lastPaint = now;
    this.events.onPaint?.(p.x, p.y);
  }

  /** Marker over the selected ant; camera trails it when following. */
  private updateFollow(): void {
    const a = this.selected;
    const f = this.frame;
    if (a === null || !f || a >= this.antCount || !f.antAlive[a]) {
      this.marker.visible = false;
      return;
    }
    // Following an ant that has gone down the entrance: open the cutaway and follow it in the
    // cut; close it again when the ant comes back up (if it was opened for this).
    const below = this.follow && f.underground?.below[a] ? this.nest3d.antPosition(a) : null;
    if (below) {
      if (!this.cutaway) {
        this.setCutaway(true);
        this.autoCutaway = true;
      }
      this.marker.visible = false;
      this.camera.position.lerp(new THREE.Vector3(below.x, below.y + 1.5, below.z + 9), 0.08);
      this.controls.target.lerp(below, 0.15);
      return;
    }
    if (this.autoCutaway) {
      this.autoCutaway = false;
      this.setCutaway(false);
    }
    if (f.underground?.below[a]) {
      this.marker.visible = false;
      return;
    }
    const x = this.shown.x[a], y = this.shown.y[a], h = this.shown.h[a];
    const g = this.heightAt(x, y);
    // In the chase view the ant is already centre-frame; the cone would block it.
    this.marker.visible = !this.follow;
    this.marker.position.set(x, g + 1.3 + Math.sin(performance.now() / 300) * 0.12, y);
    if (this.followMode === 'chase') {
      // Low chase camera behind the ant, like a close-up nature shot.
      const behind = new THREE.Vector3(x - Math.cos(h) * 3.2, g + 1.6, y - Math.sin(h) * 3.2);
      this.camera.position.lerp(behind, 0.06);
      this.controls.target.lerp(new THREE.Vector3(x, g + 0.3, y), 0.15);
    } else if (this.followMode === 'above') {
      // High camera that keeps the ant in the middle with its surroundings in view.
      this.camera.position.lerp(new THREE.Vector3(x, g + 22, y + 9), 0.08);
      this.controls.target.lerp(new THREE.Vector3(x, g, y), 0.15);
    }
  }

  dispose(): void {
    this.nest3d.dispose();
    this.mound.dispose();
    window.removeEventListener('keydown', this.onKey);
    window.removeEventListener('keyup', this.onKey);
    window.removeEventListener('blur', this.onBlur);
    this.canvas.removeEventListener('wheel', this.onWheel);
    if (document.pointerLockElement === this.canvas) document.exitPointerLock();
    this.canvas.removeEventListener('pointerdown', this.onDown);
    this.canvas.removeEventListener('pointermove', this.onMove);
    this.canvas.removeEventListener('pointerup', this.onUp);
    this.canvas.removeEventListener('pointerleave', this.onLeave);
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
