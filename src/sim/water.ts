import { permeability, type World } from './world';

export interface WaterParams {
  /** Fraction of the surface-height difference that moves to a neighbour per tick. Keep <= 0.24 for stability. */
  flowRate: number;
  /** Fraction of water removed from drain cells per tick. */
  drainRate: number;
  /** Depth lost by every wet cell per tick (soaking into the ground). */
  evaporation: number;
}

export const DEFAULT_WATER: WaterParams = { flowRate: 0.2, drainRate: 0.6, evaporation: 0.00002 };

export interface WaterTickStats {
  sourced: number;
  drained: number;
  evaporated: number;
}

const EPS = 1e-6;

/**
 * One tick of a height-field water model.
 *
 * Each cell compares its surface level (ground + water) with its 4 neighbours
 * and sends water downhill in proportion to the difference. The flow through a
 * pair of cells is multiplied by the lower permeability of the two, so walls
 * stop water, stacked material mostly stops it, and open gaps let it through.
 * Flows are computed first, then applied together, so the result does not
 * depend on the order cells are visited and total water is conserved.
 */
export function stepWater(w: World, p: WaterParams = DEFAULT_WATER): WaterTickStats {
  const { width: W, height: H, elevation: elev, water } = w;
  const flux = w.scratch.flux;
  const next = w.scratch.water;
  const stats: WaterTickStats = { sourced: 0, drained: 0, evaporated: 0 };

  for (let k = 0; k < w.waterSources.length; k++) {
    const s = w.waterSources[k];
    if (!w.wall[s]) {
      water[s] += w.waterSourceRate;
      stats.sourced += w.waterSourceRate;
    }
  }

  // Pass 1: compute outflow from every cell in 4 directions (left, right, up, down).
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const f = i * 4;
      flux[f] = flux[f + 1] = flux[f + 2] = flux[f + 3] = 0;
      const wi = water[i];
      if (wi <= EPS) continue;
      const pi = permeability(w, i);
      if (pi <= 0) continue;
      const si = elev[i] + wi;
      let total = 0;
      for (let d = 0; d < 4; d++) {
        let j: number;
        if (d === 0) { if (x === 0) continue; j = i - 1; }
        else if (d === 1) { if (x === W - 1) continue; j = i + 1; }
        else if (d === 2) { if (y === 0) continue; j = i - W; }
        else { if (y === H - 1) continue; j = i + W; }
        const pj = permeability(w, j);
        const k = pi < pj ? pi : pj;
        if (k <= 0) continue;
        const diff = si - (elev[j] + water[j]);
        if (diff <= 0) continue;
        const out = diff * p.flowRate * k;
        flux[f + d] = out;
        total += out;
      }
      if (total > wi) {
        const scale = wi / total;
        flux[f] *= scale;
        flux[f + 1] *= scale;
        flux[f + 2] *= scale;
        flux[f + 3] *= scale;
      }
    }
  }

  // Pass 2: apply all flows at once.
  next.set(water);
  for (let i = 0; i < w.size; i++) {
    const f = i * 4;
    const a = flux[f], b = flux[f + 1], c = flux[f + 2], d = flux[f + 3];
    if (a + b + c + d === 0) continue;
    next[i] -= a + b + c + d;
    if (a) next[i - 1] += a;
    if (b) next[i + 1] += b;
    if (c) next[i - W] += c;
    if (d) next[i + W] += d;
  }

  // Drains and evaporation.
  for (let i = 0; i < w.size; i++) {
    let v = next[i];
    if (v <= 0) { next[i] = 0; continue; }
    if (w.waterDrain[i]) {
      const out = v * p.drainRate;
      v -= out;
      stats.drained += out;
    }
    if (p.evaporation > 0) {
      const e = v < p.evaporation ? v : p.evaporation;
      v -= e;
      stats.evaporated += e;
    }
    next[i] = v;
  }

  water.set(next);
  return stats;
}
