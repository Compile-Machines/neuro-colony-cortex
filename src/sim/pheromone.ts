import type { World } from './world';

export interface FieldParams {
  /** Fraction of a cell's value that spreads to its neighbours each tick (0..1). */
  diffusion: number;
  /** Fraction lost each tick. */
  evaporation: number;
}

export const DEFAULT_PHEROMONE: FieldParams = { diffusion: 0.08, evaporation: 0.012 };
export const DEFAULT_SCENT: FieldParams = { diffusion: 0.5, evaporation: 0.06 };
/** Scent released per food unit per tick. */
export const SCENT_EMIT = 0.08;

/**
 * Spread and evaporate a field (pheromone or scent) in place.
 * Each cell hands diffusion/4 of its value to each open neighbour; walls and
 * the map edge hand nothing, so with evaporation = 0 the total is conserved.
 */
export function diffuseField(w: World, field: Float32Array, p: FieldParams): void {
  const { width: W, height: H, wall } = w;
  const next = w.scratch.field;
  const share = p.diffusion / 4;
  const keep = 1 - p.evaporation;
  next.fill(0);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const v = field[i];
      if (v === 0 || wall[i]) continue;
      const s = v * share;
      let given = 0;
      if (x > 0 && !wall[i - 1]) { next[i - 1] += s; given += s; }
      if (x < W - 1 && !wall[i + 1]) { next[i + 1] += s; given += s; }
      if (y > 0 && !wall[i - W]) { next[i - W] += s; given += s; }
      if (y < H - 1 && !wall[i + W]) { next[i + W] += s; given += s; }
      next[i] += v - given;
    }
  }
  for (let i = 0; i < field.length; i++) {
    const v = next[i] * keep;
    field[i] = v < 1e-4 ? 0 : v;
  }
}

export function stepPheromone(w: World, p: FieldParams = DEFAULT_PHEROMONE): void {
  diffuseField(w, w.pheromone, p);
}

/** Food cells release scent, which then spreads and fades. */
export function stepScent(w: World, p: FieldParams = DEFAULT_SCENT): void {
  const { food, scent } = w;
  for (let i = 0; i < food.length; i++) if (food[i]) scent[i] += food[i] * SCENT_EMIT;
  diffuseField(w, scent, p);
}
