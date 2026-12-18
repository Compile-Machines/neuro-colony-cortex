import { MAX_FOOD_PER_CELL, Material } from './constants';
import { Rng } from './rng';
import { createWorld, type World } from './world';

/**
 * Describes a world in plain data. Lessons (later stages) change these fields;
 * nothing here knows about a particular task such as dam building.
 * Positions are fractions of the map (0..1).
 */
export interface WorldConfig {
  width: number;
  height: number;
  terrain: { roughness: number; slope: number };
  nest: { x: number; y: number; radius: number };
  food: { clusters: number; perCluster: number; spread: number; minNestDistance: number };
  twigs: number;
  pebbles: number;
  walls: number;
  stream: { enabled: boolean; x: number; width: number; depth: number; flow: number; meander: number };
  pond: { enabled: boolean; x: number; y: number; radius: number };
}

export const FORAGING_WORLD: WorldConfig = {
  width: 128,
  height: 96,
  terrain: { roughness: 0.25, slope: 0 },
  nest: { x: 0.3, y: 0.5, radius: 3 },
  food: { clusters: 5, perCluster: 40, spread: 3, minNestDistance: 18 },
  twigs: 60,
  pebbles: 60,
  walls: 6,
  stream: { enabled: false, x: 0.65, width: 5, depth: 0.6, flow: 0.04, meander: 4 },
  pond: { enabled: true, x: 0.75, y: 0.25, radius: 7 },
};

export const STREAM_WORLD: WorldConfig = {
  width: 128,
  height: 96,
  terrain: { roughness: 0.2, slope: 4 },
  nest: { x: 0.22, y: 0.5, radius: 3 },
  food: { clusters: 3, perCluster: 30, spread: 3, minNestDistance: 16 },
  twigs: 220,
  pebbles: 220,
  walls: 0,
  stream: { enabled: true, x: 0.62, width: 5, depth: 0.6, flow: 0.012, meander: 4 },
  pond: { enabled: false, x: 0.5, y: 0.5, radius: 6 },
};

export const WORLD_PRESETS: Record<string, { label: string; config: WorldConfig }> = {
  foraging: { label: 'Open field (food, pond)', config: FORAGING_WORLD },
  stream: { label: 'Stream valley (water, material)', config: STREAM_WORLD },
};

/** Smooth random terrain: bilinear interpolation of a coarse random grid, two octaves. */
function valueNoise(rng: Rng, W: number, H: number, cell: number): Float32Array {
  const gw = Math.ceil(W / cell) + 2;
  const gh = Math.ceil(H / cell) + 2;
  const g = new Float32Array(gw * gh);
  for (let i = 0; i < g.length; i++) g[i] = rng.next();
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const fx = x / cell, fy = y / cell;
      const x0 = Math.floor(fx), y0 = Math.floor(fy);
      const tx = fx - x0, ty = fy - y0;
      const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
      const a = g[y0 * gw + x0], b = g[y0 * gw + x0 + 1];
      const c = g[(y0 + 1) * gw + x0], d = g[(y0 + 1) * gw + x0 + 1];
      out[y * W + x] = a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
    }
  }
  return out;
}

export function generateWorld(cfg: WorldConfig, seed: number): World {
  const rng = new Rng(seed);
  const W = cfg.width, H = cfg.height;
  const w = createWorld(W, H);

  // Terrain: noise plus an optional north-to-south slope (high at the top).
  const n1 = valueNoise(rng, W, H, 16);
  const n2 = valueNoise(rng, W, H, 6);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      w.elevation[i] =
        (n1[i] * 0.75 + n2[i] * 0.25) * cfg.terrain.roughness + cfg.terrain.slope * (1 - y / (H - 1));
    }
  }

  // Stream: a carved, gently meandering channel with a source at the top and a drain at the bottom.
  const channel = new Uint8Array(W * H);
  if (cfg.stream.enabled) {
    const phase = rng.range(0, Math.PI * 2);
    const half = cfg.stream.width / 2;
    const sources: number[] = [];
    for (let y = 0; y < H; y++) {
      const cx = cfg.stream.x * W + Math.sin(y * 0.07 + phase) * cfg.stream.meander;
      for (let x = 0; x < W; x++) {
        const dist = Math.abs(x + 0.5 - cx);
        const i = y * W + x;
        if (dist <= half) {
          channel[i] = 1;
          w.elevation[i] -= cfg.stream.depth;
          if (y === 0) sources.push(i);
          if (y === H - 1) w.waterDrain[i] = 1;
        } else if (dist <= half + 3) {
          // banks rise a little so water stays in the channel until blocked
          w.elevation[i] += 0.3 * (1 - (dist - half) / 3);
        }
      }
    }
    w.waterSources = Int32Array.from(sources);
    w.waterSourceRate = cfg.stream.flow;
  }

  // Pond: a hollow pre-filled with still water.
  const pond = new Uint8Array(W * H);
  if (cfg.pond.enabled) {
    const px = cfg.pond.x * W, py = cfg.pond.y * H, r = cfg.pond.radius;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const d = Math.hypot(x + 0.5 - px, y + 0.5 - py);
        if (d < r) {
          const i = y * W + x;
          const depth = 0.5 * (1 - d / r);
          w.elevation[i] -= depth;
          w.water[i] = depth * 0.9;
          pond[i] = 1;
        }
      }
    }
  }

  // Nest.
  const nx = Math.floor(cfg.nest.x * W), ny = Math.floor(cfg.nest.y * H), nr = cfg.nest.radius;
  w.nests.push({ id: 1, x: nx + 0.5, y: ny + 0.5, radius: nr });
  const nearNest = (x: number, y: number, extra: number) => Math.hypot(x - nx, y - ny) < nr + extra;
  for (let y = ny - nr; y <= ny + nr; y++) {
    for (let x = nx - nr; x <= nx + nr; x++) {
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      if (Math.hypot(x - nx, y - ny) <= nr) w.nest[y * W + x] = 1;
    }
  }

  const blocked = (i: number) => channel[i] || pond[i] || w.wall[i] || w.nest[i];

  // Walls: short straight segments, kept away from nest and water.
  for (let k = 0; k < cfg.walls; k++) {
    const horizontal = rng.chance(0.5);
    const len = 6 + rng.int(10);
    const sx = rng.int(W), sy = rng.int(H);
    for (let t = 0; t < len; t++) {
      const x = horizontal ? sx + t : sx, y = horizontal ? sy : sy + t;
      if (x >= W || y >= H) break;
      const i = y * W + x;
      if (channel[i] || pond[i] || nearNest(x, y, 6)) continue;
      w.wall[i] = 1;
    }
  }

  // Food clusters, away from the nest.
  for (let c = 0; c < cfg.food.clusters; c++) {
    let cx = 0, cy = 0;
    for (let tries = 0; tries < 50; tries++) {
      cx = rng.range(4, W - 4);
      cy = rng.range(4, H - 4);
      if (Math.hypot(cx - nx, cy - ny) >= cfg.food.minNestDistance && !blocked(Math.floor(cy) * W + Math.floor(cx))) break;
    }
    for (let f = 0; f < cfg.food.perCluster; f++) {
      const x = Math.floor(cx + rng.normal() * cfg.food.spread);
      const y = Math.floor(cy + rng.normal() * cfg.food.spread);
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      const i = y * W + x;
      if (blocked(i) || w.food[i] >= MAX_FOOD_PER_CELL) continue;
      w.food[i]++;
    }
  }

  // Loose building material scattered on dry, open ground.
  const scatter = (type: number, count: number) => {
    let placed = 0;
    for (let tries = 0; placed < count && tries < count * 20; tries++) {
      const i = rng.int(W * H);
      if (blocked(i) || w.food[i] || w.materialCount[i]) continue;
      w.materialType[i] = type;
      w.materialCount[i] = 1;
      placed++;
    }
  };
  scatter(Material.Twig, cfg.twigs);
  scatter(Material.Pebble, cfg.pebbles);

  return w;
}
