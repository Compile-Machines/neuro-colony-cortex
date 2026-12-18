import { N_OUTPUTS, Out, type Ants } from './ants';
import type { Rng } from './rng';

/**
 * A controller turns every ant's inputs into outputs. In Stage 2 this becomes
 * the ant neural network; the simulation does not care which one it runs.
 */
export interface Controller {
  readonly name: string;
  compute(ants: Ants, rng: Rng): void;
}

/**
 * Baseline: ants ignore their senses and act at random (smoothed wandering).
 * There is no brain here and no task knowledge; it exists to exercise the
 * world and to serve as the "untrained" comparison.
 */
export class RandomController implements Controller {
  readonly name = 'random (no brain)';

  compute(ants: Ants, rng: Rng): void {
    const out = ants.outputs;
    for (let a = 0; a < ants.count; a++) {
      if (!ants.alive[a]) continue;
      const o = a * N_OUTPUTS;
      out[o + Out.Turn] = Math.max(-1, Math.min(1, out[o + Out.Turn] * 0.7 + (rng.next() - 0.5) * 0.9));
      out[o + Out.Speed] = 0.4 + rng.next() * 0.6;
      out[o + Out.Pheromone] = rng.chance(0.05) ? 1 : 0;
      out[o + Out.PickUp] = rng.chance(0.05) ? 1 : 0;
      out[o + Out.Drop] = rng.chance(0.03) ? 1 : 0;
      out[o + Out.Push] = rng.chance(0.02) ? 0.9 : 0;
    }
  }
}
