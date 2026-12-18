import {
  ANT_MAX_SPEED,
  ANT_MAX_TURN,
  Carry,
  Job,
  MAX_FOOD_PER_CELL,
  MAX_STACK,
  Material,
  PHEROMONE_DEPOSIT,
  PHEROMONE_MAX,
  WADE_DEPTH,
} from './constants';
import type { Rng } from './rng';
import type { World } from './world';

/** What each ant senses. Values are normalised to roughly -1..1. */
export const INPUT_NAMES = [
  'pheromone left',
  'pheromone center',
  'pheromone right',
  'food smell',
  'nest direction (side)',
  'nest direction (ahead)',
  'nest distance',
  'carrying',
  'nearby ants',
  'water nearby',
  'material nearby',
  'wall height ahead',
  'colony signal',
] as const;
export const N_INPUTS = INPUT_NAMES.length;

/** What each ant decides. turn is -1..1, the rest 0..1 (actions fire above 0.5). */
export const OUTPUT_NAMES = ['turn', 'speed', 'release pheromone', 'pick up', 'drop', 'push'] as const;
export const N_OUTPUTS = OUTPUT_NAMES.length;
export const Out = { Turn: 0, Speed: 1, Pheromone: 2, PickUp: 3, Drop: 4, Push: 5 } as const;

/** All ants stored as parallel typed arrays ("structure of arrays"). */
export interface Ants {
  count: number;
  x: Float32Array;
  y: Float32Array;
  heading: Float32Array;
  carrying: Uint8Array;
  job: Uint8Array;
  alive: Uint8Array;
  inputs: Float32Array; // count * N_INPUTS
  outputs: Float32Array; // count * N_OUTPUTS
}

export interface ColonyMetrics {
  foodDelivered: number;
  foodPickedUp: number;
  materialPickedUp: number;
  materialDropped: number;
  materialPushed: number;
  blockedMoves: number;
  waterSourced: number;
  waterDrained: number;
  waterEvaporated: number;
}

export function emptyMetrics(): ColonyMetrics {
  return {
    foodDelivered: 0,
    foodPickedUp: 0,
    materialPickedUp: 0,
    materialDropped: 0,
    materialPushed: 0,
    blockedMoves: 0,
    waterSourced: 0,
    waterDrained: 0,
    waterEvaporated: 0,
  };
}

export function createAnts(count: number): Ants {
  return {
    count,
    x: new Float32Array(count),
    y: new Float32Array(count),
    heading: new Float32Array(count),
    carrying: new Uint8Array(count),
    job: new Uint8Array(count),
    alive: new Uint8Array(count),
    inputs: new Float32Array(count * N_INPUTS),
    outputs: new Float32Array(count * N_OUTPUTS),
  };
}

/** Place ants on random nest cells with random headings. */
export function spawnAnts(w: World, count: number, rng: Rng): Ants {
  const ants = createAnts(count);
  const nestCells: number[] = [];
  for (let i = 0; i < w.size; i++) if (w.nest[i] === 1) nestCells.push(i);
  for (let a = 0; a < count; a++) {
    const c = nestCells[rng.int(nestCells.length)];
    ants.x[a] = (c % w.width) + rng.next();
    ants.y[a] = Math.floor(c / w.width) + rng.next();
    ants.heading[a] = rng.range(-Math.PI, Math.PI);
    ants.alive[a] = 1;
  }
  return ants;
}

/** Count of living ants in each cell, used for the "nearby ants" sense. */
export function buildOccupancy(w: World, ants: Ants, occ: Uint16Array): void {
  occ.fill(0);
  for (let a = 0; a < ants.count; a++) {
    if (!ants.alive[a]) continue;
    occ[Math.floor(ants.y[a]) * w.width + Math.floor(ants.x[a])]++;
  }
}

function cellAt(w: World, x: number, y: number): number {
  const cx = Math.floor(x), cy = Math.floor(y);
  if (cx < 0 || cy < 0 || cx >= w.width || cy >= w.height) return -1;
  return cy * w.width + cx;
}

function wrapAngle(a: number): number {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}

const PHER_SENSE_DIST = 2;
const PHER_SENSE_ANGLE = 0.7;

/**
 * Fill each ant's input vector from what is physically around it.
 * colonySignal(a) supplies the colony-wide signal (0 until the colony brain exists).
 */
export function senseAll(w: World, ants: Ants, occ: Uint16Array, colonySignal: (a: number) => number): void {
  const W = w.width;
  const nest = w.nests[0];
  for (let a = 0; a < ants.count; a++) {
    const o = a * N_INPUTS;
    if (!ants.alive[a]) {
      ants.inputs.fill(0, o, o + N_INPUTS);
      continue;
    }
    const x = ants.x[a], y = ants.y[a], h = ants.heading[a];
    const inp = ants.inputs;

    for (let s = 0; s < 3; s++) {
      const ang = h + (s - 1) * PHER_SENSE_ANGLE;
      const c = cellAt(w, x + Math.cos(ang) * PHER_SENSE_DIST, y + Math.sin(ang) * PHER_SENSE_DIST);
      const p = c < 0 || w.wall[c] ? 0 : w.pheromone[c];
      inp[o + s] = p / (p + 3);
    }

    const ahead = cellAt(w, x + Math.cos(h) * 1.5, y + Math.sin(h) * 1.5);
    const sc = ahead < 0 ? 0 : w.scent[ahead];
    inp[o + 3] = sc / (sc + 1);

    const dx = nest.x - x, dy = nest.y - y;
    const rel = wrapAngle(Math.atan2(dy, dx) - h);
    const dist = Math.hypot(dx, dy);
    inp[o + 4] = Math.sin(rel);
    inp[o + 5] = Math.cos(rel);
    inp[o + 6] = Math.min(1, dist / 64);

    const carry = ants.carrying[a];
    inp[o + 7] = carry === Carry.None ? 0 : carry === Carry.Food ? 1 : -1;

    // 3x3 neighbourhood: ants, water, material.
    const cx = Math.floor(x), cy = Math.floor(y);
    let nAnts = 0, wet = 0, mat = 0;
    for (let yy = cy - 1; yy <= cy + 1; yy++) {
      if (yy < 0 || yy >= w.height) continue;
      for (let xx = cx - 1; xx <= cx + 1; xx++) {
        if (xx < 0 || xx >= W) continue;
        const i = yy * W + xx;
        nAnts += occ[i];
        if (w.water[i] > 0.02) wet++;
        if (w.materialCount[i]) mat++;
      }
    }
    inp[o + 8] = Math.min(1, (nAnts - 1) / 8);
    inp[o + 9] = wet / 9;
    inp[o + 10] = mat / 9;

    // Obstacle ahead: walls and the map edge are full height, stacked material is partial.
    const a1 = cellAt(w, x + Math.cos(h), y + Math.sin(h));
    inp[o + 11] = a1 < 0 || w.wall[a1] ? 1 : w.materialCount[a1] / MAX_STACK;

    inp[o + 12] = colonySignal(a);
  }
}

/**
 * Apply each ant's outputs to the world: turn, move, lay pheromone, and pick
 * up, drop or push material. Ants are processed in index order so results are
 * deterministic.
 */
export function actAll(w: World, ants: Ants, metrics: ColonyMetrics): void {
  for (let a = 0; a < ants.count; a++) {
    if (!ants.alive[a]) continue;
    const o = a * N_OUTPUTS;
    const out = ants.outputs;
    let h = wrapAngle(ants.heading[a] + Math.max(-1, Math.min(1, out[o + Out.Turn])) * ANT_MAX_TURN);
    ants.heading[a] = h;
    const speed = Math.max(0, Math.min(1, out[o + Out.Speed]));
    const x = ants.x[a], y = ants.y[a];
    const here = cellAt(w, x, y);
    const cosH = Math.cos(h), sinH = Math.sin(h);
    const ahead = cellAt(w, x + cosH, y + sinH);
    let built = false;

    const ph = out[o + Out.Pheromone];
    if (ph > 0.5) w.pheromone[here] = Math.min(PHEROMONE_MAX, w.pheromone[here] + PHEROMONE_DEPOSIT * ph);

    const carry = ants.carrying[a];
    if (carry !== Carry.None) {
      if (out[o + Out.Drop] > 0.5) {
        if (carry === Carry.Food) {
          if (w.nest[here]) {
            metrics.foodDelivered++;
            ants.carrying[a] = Carry.None;
          } else if (w.food[here] < MAX_FOOD_PER_CELL) {
            w.food[here]++;
            ants.carrying[a] = Carry.None;
          }
        } else {
          const type = carry === Carry.Twig ? Material.Twig : Material.Pebble;
          // Drop in front if possible, else where the ant stands.
          for (const c of [ahead, here]) {
            if (c < 0 || w.wall[c] || w.nest[c]) continue;
            const t = w.materialType[c], n = w.materialCount[c];
            if (n === 0 || (t === type && n < MAX_STACK)) {
              w.materialType[c] = type;
              w.materialCount[c] = n + 1;
              ants.carrying[a] = Carry.None;
              metrics.materialDropped++;
              built = true;
              break;
            }
          }
        }
      }
    } else if (out[o + Out.PickUp] > 0.5 && out[o + Out.PickUp] >= out[o + Out.Push]) {
      for (const c of [here, ahead]) {
        if (c < 0) continue;
        if (w.food[c]) {
          w.food[c]--;
          ants.carrying[a] = Carry.Food;
          metrics.foodPickedUp++;
          break;
        }
        if (w.materialCount[c]) {
          ants.carrying[a] = w.materialType[c] === Material.Twig ? Carry.Twig : Carry.Pebble;
          w.materialCount[c]--;
          if (w.materialCount[c] === 0) w.materialType[c] = Material.None;
          metrics.materialPickedUp++;
          built = true;
          break;
        }
      }
    } else if (out[o + Out.Push] > 0.5 && ahead >= 0 && w.materialCount[ahead]) {
      // Shove one unit from the cell ahead one more cell forward.
      const dest = cellAt(w, x + cosH * 2, y + sinH * 2);
      if (dest >= 0 && dest !== ahead && !w.wall[dest] && !w.nest[dest]) {
        const t = w.materialType[ahead];
        const n = w.materialCount[dest];
        if (n === 0 || (w.materialType[dest] === t && n < MAX_STACK)) {
          w.materialType[dest] = t;
          w.materialCount[dest] = n + 1;
          w.materialCount[ahead]--;
          if (w.materialCount[ahead] === 0) w.materialType[ahead] = Material.None;
          metrics.materialPushed++;
          built = true;
        }
      }
    }

    // Move. Walls, the map edge and deep water block movement.
    if (speed > 0) {
      const nx = x + cosH * speed * ANT_MAX_SPEED;
      const ny = y + sinH * speed * ANT_MAX_SPEED;
      const c = cellAt(w, nx, ny);
      if (c < 0 || w.wall[c] || (c !== here && w.water[c] > WADE_DEPTH)) {
        metrics.blockedMoves++;
      } else {
        ants.x[a] = nx;
        ants.y[a] = ny;
      }
    }

    const nowCarry = ants.carrying[a];
    ants.job[a] =
      nowCarry === Carry.Food ? Job.Carrying
      : nowCarry !== Carry.None || built ? Job.Building
      : speed < 0.15 ? Job.Resting
      : Job.Searching;
  }
}
