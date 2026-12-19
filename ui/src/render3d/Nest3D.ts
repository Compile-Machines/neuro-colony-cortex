import * as THREE from 'three';
import { UG_ROCK, type UndergroundFrame } from '../engine/engine';
import { BROOD_COLORS, LOAD_COLORS } from '../render/nestRenderer';
import { createAntGeometry, createAntMaterial } from './antModel';

/** World units per underground cell. */
const CS = 0.5;
const MAX_WORKERS = 1000;
const MAX_LOOSE = 3000;
const GAIT_PER_UNIT = 24;
/** Smoothing passes over the tunnel surface (rounds the cell steps into smooth walls). */
const SMOOTH_PASSES = 4;

type RGB = [number, number, number];
/** Screen (sRGB) colours, converted to the linear values vertex colours need. */
const lin = (c: RGB): RGB => c.map((v) => Math.pow(v, 2.2)) as RGB;
/** Soil by depth (cells), matching the engine's harder layers below 14 and 56. */
const LAYERS: [number, RGB][] = [
  [0, lin([0.56, 0.41, 0.28])],
  [14, lin([0.48, 0.34, 0.23])],
  [56, lin([0.39, 0.28, 0.19])],
  [128, lin([0.3, 0.22, 0.16])],
];
const ROCK: RGB = lin([0.58, 0.56, 0.52]);

function soilAt(depth: number): RGB {
  for (let i = 1; i < LAYERS.length; i++) {
    const [d1, c1] = LAYERS[i];
    if (depth <= d1) {
      const [d0, c0] = LAYERS[i - 1];
      const t = Math.max(0, (depth - d0) / (d1 - d0));
      return [c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t];
    }
  }
  return LAYERS[LAYERS.length - 1][1];
}

function grain(i: number): number {
  let h = Math.imul(i ^ 0x5bd1e995, 0x27d4eb2d);
  h ^= h >>> 15;
  return ((h & 0xffff) / 0xffff) * 2 - 1;
}

/** A crumb of soil: a small lump, uneven like a real pellet, not a regular solid. */
function crumbGeometry(): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(0.075, 9, 7);
  const p = g.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i) / 0.075, y = p.getY(i) / 0.075, z = p.getZ(i) / 0.075;
    const k = 1 + 0.16 * Math.sin(x * 3.1 + z * 2.3) + 0.12 * Math.sin(y * 4.7 + x * 2.9 + 1) + 0.1 * Math.sin(z * 5.3 - y * 3.7);
    p.setXYZ(i, p.getX(i) * k, p.getY(i) * k * 0.8, p.getZ(i) * k);
  }
  g.computeVertexNormals();
  return g;
}

/**
 * The nest in 3D, in place under the entrance, drawn from the engine's 3D soil grid.
 *
 * The tunnels are a smooth surface (surface nets over the open / soil cells, then smoothed), so
 * they are round rather than made of cubes. Every surface faces into the space it bounds: from
 * outside, the walls nearest the camera fall away and the far walls and floors stay, so the
 * whole tunnel system can be seen through the soil like no-clip, and the camera can fly in.
 * The block's own sides do the same, giving the soil its extent and layers.
 */
export class Nest3D {
  readonly group = new THREE.Group();
  private tunnels: THREE.Mesh | null = null;
  private box: THREE.Mesh | null = null;
  /** Lit by the scene; colours carry soil, layers and occlusion. */
  private mat = new THREE.MeshLambertMaterial({ vertexColors: true });
  /** A lamp that travels with the spectator camera, so tunnels can be seen from inside. */
  private lamp = new THREE.PointLight(0xffe4c0, 6, 45, 1);
  private builtVersion = -1;
  private builtBlock: unknown = null;
  private workers: THREE.InstancedMesh;
  private gait: THREE.InstancedBufferAttribute;
  private pellets: THREE.InstancedMesh;
  private loose: THREE.InstancedMesh;
  private food: THREE.InstancedMesh;
  /** The queen (one instance of the ant model, larger) and her brood. */
  private queen: THREE.InstancedMesh;
  private brood: THREE.InstancedMesh;
  private last = { x: new Float32Array(MAX_WORKERS), y: new Float32Array(MAX_WORKERS), z: new Float32Array(MAX_WORKERS) };
  private tmp = new THREE.Object3D();
  private m4 = new THREE.Matrix4();
  /** Nest entrance in world units and ground height there. */
  private at = { x: 0, z: 0, ground: 0 };
  private on = false;
  private lastFrame: UndergroundFrame | null = null;
  /** Heights (cells down) of the drawn floor in each column, so loose soil lies on it. */
  private floors = new Map<number, number[]>();

  constructor() {
    const geo = createAntGeometry();
    this.gait = new THREE.InstancedBufferAttribute(new Float32Array(MAX_WORKERS), 1);
    this.gait.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aGait', this.gait);
    this.workers = new THREE.InstancedMesh(geo, createAntMaterial(), MAX_WORKERS);
    // White here: each crumb is coloured on its own (soil by depth, or food).
    const crumbMat = new THREE.MeshStandardMaterial({ roughness: 1 });
    this.pellets = new THREE.InstancedMesh(crumbGeometry(), crumbMat, MAX_WORKERS);
    this.pellets.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_WORKERS * 3), 3);
    this.loose = new THREE.InstancedMesh(crumbGeometry(), crumbMat, MAX_LOOSE);
    this.loose.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_LOOSE * 3), 3);
    this.food = new THREE.InstancedMesh(crumbGeometry(), new THREE.MeshStandardMaterial({ roughness: 0.7, color: LOAD_COLORS[2] }), MAX_LOOSE);
    const qGeo = createAntGeometry();
    qGeo.setAttribute('aGait', new THREE.InstancedBufferAttribute(new Float32Array(1), 1));
    this.queen = new THREE.InstancedMesh(qGeo, createAntMaterial(), 1);
    this.brood = new THREE.InstancedMesh(new THREE.SphereGeometry(0.1, 10, 8), new THREE.MeshStandardMaterial({ roughness: 0.55 }), MAX_WORKERS);
    this.brood.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_WORKERS * 3), 3);
    for (const m of [this.workers, this.pellets, this.loose, this.food, this.queen, this.brood]) {
      m.count = 0;
      m.frustumCulled = false;
    }
    this.group.add(this.workers, this.pellets, this.loose, this.food, this.queen, this.brood, this.lamp);
    this.lamp.visible = false;
    this.group.visible = false;
  }

  /** The spectator's lamp: on at the camera's position, or off (null). */
  setLamp(at: THREE.Vector3 | null): void {
    this.lamp.visible = !!at;
    if (at) this.lamp.position.copy(at);
  }

  /** Where the nest is in the world (called when the world is rebuilt). */
  place(nestX: number, nestZ: number, _worldWidth: number, heightAt: (x: number, y: number) => number): void {
    this.at = { x: nestX, z: nestZ, ground: heightAt(nestX, nestZ) };
    this.builtVersion = -1;
    this.builtBlock = null;
    if (this.box) {
      this.group.remove(this.box);
      this.box.geometry.dispose();
      this.box = null;
    }
  }

  setVisible(on: boolean): void {
    this.on = on;
    this.group.visible = on && !!this.lastFrame;
  }

  /** A view from the front, above and to one side, that fits the dug part of the nest. */
  viewpoint(camera: THREE.PerspectiveCamera): { pos: THREE.Vector3; target: THREE.Vector3 } {
    const u = this.lastFrame;
    const w = u ? u.width * CS : 40;
    // Fit the dug depth (with room around it), not the whole block.
    const h = u ? Math.min(u.depth, Math.max(24, u.stats.maxDepth + 12)) * CS : 32;
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const fitH = h / 2 / t;
    const d = Math.max(fitH, Math.min(w / 2 / (t * camera.aspect), fitH * 1.4)) * 1.15;
    const target = new THREE.Vector3(this.at.x, this.at.ground - h * 0.45, this.at.z);
    // From the side and a little above, like looking into an ant farm.
    return { target, pos: new THREE.Vector3(this.at.x + d * 0.35, target.y + d * 0.2, this.at.z + d * 0.92) };
  }

  /** World position of a point in nest cells (x, depth, z). */
  private world(u: UndergroundFrame, x: number, y: number, z: number, out = new THREE.Vector3()): THREE.Vector3 {
    return out.set(this.at.x + (x - u.entranceX) * CS, this.at.ground - y * CS, this.at.z + (z - u.entranceZ) * CS);
  }

  /** Where colony ant `id` is drawn, while it is underground (else null). */
  antPosition(id: number): THREE.Vector3 | null {
    const u = this.lastFrame;
    if (!u) return null;
    const i = u.antIds.indexOf(id);
    if (i < 0) return null;
    return this.world(u, u.antPos[i * 3], u.antPos[i * 3 + 1], u.antPos[i * 3 + 2]);
  }

  update(u: UndergroundFrame | null): void {
    this.lastFrame = u;
    this.group.visible = this.on && !!u;
    if (!u || !this.on) return;
    if (!this.box) this.buildBox(u);
    if (u.block && (u.block !== this.builtBlock || u.block.version !== this.builtVersion)) {
      this.builtBlock = u.block;
      this.builtVersion = u.block.version;
      this.buildTunnels(u);
      this.updateLoose(u);
    }
    this.updateFood(u);
    this.updateWorkers(u);
    this.updateQueen(u);
  }

  /** The block's sides and bottom, seen from inside (the near sides fall away), banded by layer. */
  private buildBox(u: UndergroundFrame): void {
    const w = u.width * CS, h = u.depth * CS, l = u.length * CS;
    const g = new THREE.BoxGeometry(w, h, l, 1, 32, 1);
    const pos = g.getAttribute('position');
    const col = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const depth = (h / 2 - pos.getY(i)) / CS;
      const c = soilAt(depth);
      // Dark, so the lit tunnels stand out against the soil around them; banded by layer.
      const k = 0.2 * (1 - (depth / u.depth) * 0.35);
      col.set([c[0] * k, c[1] * k, c[2] * k], i * 3);
    }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    this.box = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide }));
    // Centre of the block: entrance column at x/z, top at ground level.
    const c = this.world(u, u.width / 2, u.depth / 2, u.length / 2);
    this.box.position.copy(c);
    this.box.renderOrder = -1;
    // The block's edges, faint, so its extent reads even where it is dark.
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0x6b5440, transparent: true, opacity: 0.5 }));
    this.box.add(edges);
    this.group.add(this.box);
  }

  /**
   * Smooth tunnel surface by surface nets: one vertex per dual cube where open and soil cells
   * meet (at the average of the edge crossings), one quad per open/soil edge, then Laplacian
   * smoothing. Faces point into the open side.
   */
  private buildTunnels(u: UndergroundFrame): void {
    const { width: W, depth: D, length: L } = u;
    const soil = u.block!.soil;
    // Bounds of the open cells.
    let x0 = W, x1 = -1, y1 = -1, z0 = L, z1 = -1;
    for (let y = 0; y < D; y++) {
      for (let z = 0; z < L; z++) {
        const row = (y * L + z) * W;
        for (let x = 0; x < W; x++) {
          if (soil[row + x] === 0) {
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (z < z0) z0 = z;
            if (z > z1) z1 = z;
            y1 = y;
          }
        }
      }
    }
    if (this.tunnels) {
      this.group.remove(this.tunnels);
      this.tunnels.geometry.dispose();
      this.tunnels = null;
    }
    if (y1 < 0) return;
    // Two cells of margin, so walls on the edges of the dug region get their quads too.
    x0 -= 2, z0 -= 2, x1 += 2, z1 += 2, y1 += 2;
    const y0 = -1;
    // Sample at a cell: 1 open, 0 soil. Outside the block is soil; above the ground the shaft
    // stays open where the top cell is open (so the entrance is not capped).
    const open = (x: number, y: number, z: number): number => {
      if (x < 0 || z < 0 || x >= W || z >= L || y >= D) return 0;
      if (y < 0) return soil[z * W + x] === 0 ? 1 : 0;
      return soil[(y * L + z) * W + x] === 0 ? 1 : 0;
    };
    const solidKind = (x: number, y: number, z: number): number => {
      if (x < 0 || z < 0 || x >= W || z >= L || y < 0 || y >= D) return 1;
      return soil[(y * L + z) * W + x];
    };
    // Dual cubes have their min corner at sample (x, y, z) for x in x0..x1-1 etc.
    const nx = x1 - x0, ny = y1 - y0, nz = z1 - z0;
    const cube = new Int32Array(nx * ny * nz).fill(-1);
    const ci = (x: number, y: number, z: number) => ((y - y0) * nz + (z - z0)) * nx + (x - x0);
    const vx: number[] = [], rock: number[] = [];
    for (let y = y0; y < y1; y++) {
      for (let z = z0; z < z1; z++) {
        for (let x = x0; x < x1; x++) {
          let mask = 0;
          for (let k = 0; k < 8; k++) mask |= open(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1)) << k;
          if (mask === 0 || mask === 255) continue;
          // Average of the crossings on the 12 edges (binary samples: the midpoints).
          let sx = 0, sy = 0, sz = 0, n = 0, isRock = 0;
          for (let k = 0; k < 8; k++) {
            if (((mask >> k) & 1) === 0 && solidKind(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1)) === UG_ROCK) isRock = 1;
            for (const b of [1, 2, 4]) {
              const j = k | b;
              if (j === k) continue;
              if (((mask >> k) & 1) !== ((mask >> j) & 1)) {
                sx += ((k & 1) + (j & 1)) / 2;
                sy += (((k >> 1) & 1) + ((j >> 1) & 1)) / 2;
                sz += (((k >> 2) & 1) + ((j >> 2) & 1)) / 2;
                n++;
              }
            }
          }
          cube[ci(x, y, z)] = vx.length / 3;
          // Samples sit at cell centres (+0.5).
          vx.push(x + 0.5 + sx / n, y + 0.5 + sy / n, z + 0.5 + sz / n);
          rock.push(isRock);
        }
      }
    }
    // Quads: one per edge between an open and a soil sample, through the four cubes around it.
    const idx: number[] = [];
    const nbr: number[][] = vx.length ? Array.from({ length: vx.length / 3 }, () => []) : [];
    const link = (a: number, b: number) => {
      if (!nbr[a].includes(b)) nbr[a].push(b);
      if (!nbr[b].includes(a)) nbr[b].push(a);
    };
    const axes: [number, number, number][] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (let y = y0 + 1; y < y1; y++) {
      for (let z = z0 + 1; z < z1; z++) {
        for (let x = x0 + 1; x < x1; x++) {
          const here = open(x, y, z);
          for (let a = 0; a < 3; a++) {
            const [dx, dy, dz] = axes[a];
            if (x + dx >= x1 || y + dy >= y1 || z + dz >= z1) continue;
            const there = open(x + dx, y + dy, z + dz);
            if (here === there) continue;
            // The two other axes.
            const [u1, u2] = axes.filter((_, i) => i !== a);
            const c = [
              cube[ci(x, y, z)],
              cube[ci(x - u1[0], y - u1[1], z - u1[2])],
              cube[ci(x - u1[0] - u2[0], y - u1[1] - u2[1], z - u1[2] - u2[2])],
              cube[ci(x - u2[0], y - u2[1], z - u2[2])],
            ];
            if (c.some((v) => v < 0)) continue;
            // The corners run the same way round every edge of one axis (against the axis for y),
            // so the winding follows from the axis alone. Measuring each quad's own normal fails
            // on twisted quads, which then face the wrong way and leave holes in the walls.
            const along = a === 1 ? -1 : 1;
            const toOpen = here ? -1 : 1;
            // This runs in cell space, where y is depth (down); drawing flips y to up, a mirror
            // that reverses every winding. So the face is wound toward the SOIL here, and ends up
            // toward the open side once drawn.
            const flip = along * toOpen > 0;
            if (flip) idx.push(c[0], c[2], c[1], c[0], c[3], c[2]);
            else idx.push(c[0], c[1], c[2], c[0], c[2], c[3]);
            for (let i = 0; i < 4; i++) link(c[i], c[(i + 1) % 4]);
          }
        }
      }
    }
    // Laplacian smoothing: rounds the cell steps into smooth walls.
    let cur = Float32Array.from(vx);
    for (let pass = 0; pass < SMOOTH_PASSES; pass++) {
      const next = new Float32Array(cur.length);
      for (let v = 0; v < nbr.length; v++) {
        const ns = nbr[v];
        let sx = 0, sy = 0, sz = 0;
        for (const j of ns) {
          sx += cur[j * 3];
          sy += cur[j * 3 + 1];
          sz += cur[j * 3 + 2];
        }
        const m = ns.length || 1;
        next[v * 3] = cur[v * 3] * 0.4 + (sx / m) * 0.6;
        next[v * 3 + 1] = cur[v * 3 + 1] * 0.4 + (sy / m) * 0.6;
        next[v * 3 + 2] = cur[v * 3 + 2] * 0.4 + (sz / m) * 0.6;
        if (!ns.length) next.set(cur.subarray(v * 3, v * 3 + 3), v * 3);
      }
      cur = next;
    }
    // Cells to world units.
    const ox = this.at.x - u.entranceX * CS, oz = this.at.z - u.entranceZ * CS, gy = this.at.ground;
    const pos = new Float32Array(cur.length);
    for (let v = 0; v < cur.length / 3; v++) {
      pos[v * 3] = ox + cur[v * 3] * CS;
      pos[v * 3 + 1] = gy - cur[v * 3 + 1] * CS;
      pos[v * 3 + 2] = oz + cur[v * 3 + 2] * CS;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    // Baked light: one directional light from above and in front, plus ambient occlusion (how
    // enclosed by soil each point is), so the round walls, floors and the hollowness read.
    const nrm = g.getAttribute('normal');
    const col = new Float32Array(pos.length);
    const Lx = 0.35, Ly = 0.8, Lz = 0.49;
    const R = 2;
    for (let v = 0; v < pos.length / 3; v++) {
      const depth = cur[v * 3 + 1];
      const c = rock[v] ? ROCK : soilAt(depth);
      const diffuse = Math.max(0, nrm.getX(v) * Lx + nrm.getY(v) * Ly + nrm.getZ(v) * Lz);
      // Occlusion: soil cells around the point, looking along the surface normal (into the tunnel).
      const cx = Math.floor(cur[v * 3] + nrm.getX(v)), cy = Math.floor(cur[v * 3 + 1] - nrm.getY(v)), cz = Math.floor(cur[v * 3 + 2] + nrm.getZ(v));
      let solid = 0, total = 0;
      for (let dy = -R; dy <= R; dy++) {
        for (let dz = -R; dz <= R; dz++) {
          for (let dx = -R; dx <= R; dx++) {
            total++;
            if (!open(cx + dx, cy + dy, cz + dz)) solid++;
          }
        }
      }
      const ao = solid / total;
      // Light comes from the scene (and the spectator's lamp); a little of the light direction is
      // kept so the outside view still reads under the see-through ground.
      const k = (0.75 + 0.35 * diffuse) * (1.3 - ao * 0.95) * (1 + grain(v) * 0.05) * (1 - (depth / D) * 0.2);
      col[v * 3] = c[0] * k;
      col[v * 3 + 1] = c[1] * k;
      col[v * 3 + 2] = c[2] * k;
    }
    this.floors.clear();
    for (let v = 0; v < pos.length / 3; v++) {
      if (nrm.getY(v) < 0.35) continue;
      const key = Math.floor(cur[v * 3 + 2]) * W + Math.floor(cur[v * 3]);
      const at = this.floors.get(key);
      if (at) at.push(cur[v * 3 + 1]);
      else this.floors.set(key, [cur[v * 3 + 1]]);
    }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    this.tunnels = new THREE.Mesh(g, this.mat);
    this.group.add(this.tunnels);
  }

  /** Loose soil: crumbs heaped on the tunnel floor, each with its own size, turn and shade. */
  private updateLoose(u: UndergroundFrame): void {
    const { soil, loose } = u.block!, t = this.tmp, c = new THREE.Color();
    const { width: W, length: L, depth: D } = u;
    let n = 0;
    for (let i = 0; i < loose.length && n < MAX_LOOSE; i++) {
      if (!loose[i]) continue;
      const x = i % W, z = Math.floor(i / W) % L;
      let y = Math.floor(i / (W * L));
      // Soil dropped from a wall ends up on the floor below.
      while (y + 1 < D && soil[((y + 1) * L + z) * W + x] === 0) y++;
      for (let k = 0; k < loose[i] && n < MAX_LOOSE; k++) {
        const r = (j: number) => (grain(i * 31 + k * 7 + j) + 1) / 2;
        const px = x + 0.1 + r(1) * 0.8, pz = z + 0.1 + r(2) * 0.8;
        // The drawn floor is smoothed, so use its height here rather than the cell's edge.
        let floor = y + 1, best = 1.3;
        for (const h of this.floors.get(Math.floor(pz) * W + Math.floor(px)) ?? []) {
          if (Math.abs(h - (y + 1)) < best) [best, floor] = [Math.abs(h - (y + 1)), h];
        }
        // The first few lie on the floor, half sunk; more pile on top.
        this.world(u, px, floor - 0.06 - Math.floor(k / 3) * 0.16, pz, t.position);
        t.rotation.set(r(3) * 6, r(4) * 6, r(5) * 6);
        t.scale.setScalar(0.65 + r(6) * 0.6);
        t.updateMatrix();
        this.loose.setMatrixAt(n, t.matrix);
        const s = soilAt(y), shade = 1.1 + r(7) * 0.45;
        this.loose.setColorAt(n++, c.setRGB(s[0] * shade, s[1] * shade, s[2] * shade));
      }
    }
    this.loose.count = n;
    this.loose.instanceMatrix.needsUpdate = true;
    if (this.loose.instanceColor) this.loose.instanceColor.needsUpdate = true;
  }

  /** Food that ants put down in the tunnels, lying on the floor. */
  private updateFood(u: UndergroundFrame): void {
    const t = this.tmp, W = u.width;
    const n = Math.min(MAX_LOOSE, u.food.length / 3);
    for (let i = 0; i < n; i++) {
      const [x, y, z] = [u.food[i * 3], u.food[i * 3 + 1], u.food[i * 3 + 2]];
      const r = (j: number) => (grain(x * 13 + z * 7 + y * 3 + i * 17 + j) + 1) / 2;
      const px = x + 0.15 + r(1) * 0.7, pz = z + 0.15 + r(2) * 0.7;
      let floor = y + 1, best = 1.3;
      for (const h of this.floors.get(Math.floor(pz) * W + Math.floor(px)) ?? []) {
        if (Math.abs(h - (y + 1)) < best) [best, floor] = [Math.abs(h - (y + 1)), h];
      }
      this.world(u, px, floor - 0.1, pz, t.position);
      t.rotation.set(r(3) * 6, r(4) * 6, r(5) * 6);
      t.scale.setScalar(0.9 + r(6) * 0.4);
      t.updateMatrix();
      this.food.setMatrixAt(i, t.matrix);
    }
    this.food.count = n;
    this.food.instanceMatrix.needsUpdate = true;
  }

  private updateWorkers(u: UndergroundFrame): void {
    const n = Math.min(MAX_WORKERS, u.workers);
    const gait = this.gait.array as Float32Array;
    const p = new THREE.Vector3(), F = new THREE.Vector3(), U = new THREE.Vector3(), R = new THREE.Vector3();
    const S = new THREE.Vector3(0.55, 0.55, 0.55);
    const load = LOAD_COLORS.map((v) => new THREE.Color(v || '#000000'));
    let carried = 0;
    for (let a = 0; a < n; a++) {
      this.world(u, u.antPos[a * 3], u.antPos[a * 3 + 1], u.antPos[a * 3 + 2], p);
      // Engine vectors have depth pointing down; world y points up.
      F.set(u.antHead[a * 3], -u.antHead[a * 3 + 1], u.antHead[a * 3 + 2]).normalize();
      U.set(u.antUp[a * 3], -u.antUp[a * 3 + 1], u.antUp[a * 3 + 2]);
      U.addScaledVector(F, -U.dot(F));
      if (U.lengthSq() < 1e-6) U.set(0, 1, 0).addScaledVector(F, -F.y);
      U.normalize();
      R.crossVectors(F, U);
      // Feet toward the surface it stands on.
      p.addScaledVector(U, -0.1);
      const moved = Math.hypot(p.x - this.last.x[a], p.y - this.last.y[a], p.z - this.last.z[a]);
      if (moved < 2) gait[a] = (gait[a] + moved * GAIT_PER_UNIT) % (Math.PI * 200);
      this.last.x[a] = p.x;
      this.last.y[a] = p.y;
      this.last.z[a] = p.z;
      // Model: forward +X, up +Y, side +Z.
      this.m4.makeBasis(F, U, R).scale(S).setPosition(p);
      this.workers.setMatrixAt(a, this.m4);
      if (u.antCarry[a]) {
        this.m4.makeTranslation(p.x + F.x * 0.32 + U.x * 0.08, p.y + F.y * 0.32 + U.y * 0.08, p.z + F.z * 0.32 + U.z * 0.08);
        this.pellets.setMatrixAt(carried, this.m4);
        this.pellets.setColorAt(carried++, load[u.antCarry[a]]);
      }
    }
    this.workers.count = n;
    this.pellets.count = carried;
    this.workers.instanceMatrix.needsUpdate = true;
    this.pellets.instanceMatrix.needsUpdate = true;
    if (this.pellets.instanceColor) this.pellets.instanceColor.needsUpdate = true;
    this.gait.needsUpdate = true;
  }

  /** The queen on the chamber floor, about twice a worker's size, and the brood around her. */
  private updateQueen(u: UndergroundFrame): void {
    const q = u.queen;
    if (!q) {
      this.queen.count = this.brood.count = 0;
      return;
    }
    const p = this.world(u, q.pos[0], q.pos[1] + 0.3, q.pos[2]);
    const F = new THREE.Vector3(Math.cos(q.heading), 0, Math.sin(q.heading));
    const U = new THREE.Vector3(0, 1, 0);
    const R = new THREE.Vector3().crossVectors(F, U);
    // Longer than she is wide: the big abdomen of a laying queen.
    this.m4.makeBasis(F, U, R).scale(new THREE.Vector3(1.35, 1.05, 1.1)).setPosition(p);
    this.queen.setMatrixAt(0, this.m4);
    this.queen.count = 1;
    this.queen.instanceMatrix.needsUpdate = true;

    const b = q.brood, t = this.tmp, c = new THREE.Color();
    let n = 0;
    for (let i = 0; i + 3 < b.length && n < MAX_WORKERS; i += 4) {
      const st = b[i + 3];
      this.world(u, b[i], b[i + 1] + 0.25, b[i + 2], t.position);
      const k = st === 0 ? 0.55 : st === 1 ? 0.95 : 1.1;
      t.scale.set(k * (st === 2 ? 1.6 : 1.3), k, k);
      t.rotation.set(0, i * 0.7, 0);
      t.updateMatrix();
      this.brood.setMatrixAt(n, t.matrix);
      this.brood.setColorAt(n, c.set(BROOD_COLORS[st] ?? BROOD_COLORS[0]));
      n++;
    }
    this.brood.count = n;
    this.brood.instanceMatrix.needsUpdate = true;
    if (this.brood.instanceColor) this.brood.instanceColor.needsUpdate = true;
  }

  dispose(): void {
    this.queen.geometry.dispose();
    this.brood.geometry.dispose();
    this.tunnels?.geometry.dispose();
    this.box?.geometry.dispose();
    this.mat.dispose();
    this.workers.geometry.dispose();
    this.pellets.geometry.dispose();
    this.loose.geometry.dispose();
  }
}
