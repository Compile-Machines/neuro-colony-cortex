import { actAll, buildOccupancy, emptyMetrics, senseAll, spawnAnts, type Ants, type ColonyMetrics } from './ants';
import { RandomController, type Controller } from './controller';
import { DEFAULT_PHEROMONE, DEFAULT_SCENT, stepPheromone, stepScent, type FieldParams } from './pheromone';
import { deriveSeed, Rng } from './rng';
import { DEFAULT_WATER, stepWater, type WaterParams } from './water';
import { generateWorld, type WorldConfig } from './worldgen';
import type { World } from './world';

export interface SimSetup {
  world: WorldConfig;
  antCount: number;
  seed: number;
  pheromonesEnabled?: boolean;
}

export const MIN_ANTS = 50;
export const MAX_ANTS = 1000;
export const DEFAULT_ANTS = 200;

/**
 * One colony in one world. Order of a tick:
 *   1. ants sense  2. controller decides  3. ants act  4. environment updates
 * Everything random draws from this simulation's own seeded Rng.
 */
export class Simulation {
  readonly world: World;
  readonly ants: Ants;
  readonly rng: Rng;
  readonly occupancy: Uint16Array;
  readonly metrics: ColonyMetrics = emptyMetrics();
  controller: Controller;
  tick = 0;
  pheromonesEnabled: boolean;
  water: WaterParams = DEFAULT_WATER;
  pheromone: FieldParams = DEFAULT_PHEROMONE;
  scent: FieldParams = DEFAULT_SCENT;
  /** Water drained in the most recent tick (for live readouts). */
  lastDrain = 0;
  lastSourced = 0;

  constructor(setup: SimSetup, controller: Controller = new RandomController()) {
    const antCount = Math.max(MIN_ANTS, Math.min(MAX_ANTS, Math.round(setup.antCount)));
    this.world = generateWorld(setup.world, deriveSeed(setup.seed, 1));
    this.rng = new Rng(deriveSeed(setup.seed, 2));
    this.ants = spawnAnts(this.world, antCount, this.rng);
    this.occupancy = new Uint16Array(this.world.size);
    this.controller = controller;
    this.pheromonesEnabled = setup.pheromonesEnabled ?? true;
  }

  step(): void {
    const w = this.world;
    buildOccupancy(w, this.ants, this.occupancy);
    senseAll(w, this.ants, this.occupancy, () => 0);
    this.controller.compute(this.ants, this.rng);
    actAll(w, this.ants, this.metrics);
    // Pheromones off: anything laid is wiped at once, so ants always sense zero.
    if (!this.pheromonesEnabled) w.pheromone.fill(0);

    stepScent(w, this.scent);
    stepPheromone(w, this.pheromone);
    const ws = stepWater(w, this.water);
    this.metrics.waterSourced += ws.sourced;
    this.metrics.waterDrained += ws.drained;
    this.metrics.waterEvaporated += ws.evaporated;
    this.lastDrain = ws.drained;
    this.lastSourced = ws.sourced;
    this.tick++;
  }

  run(ticks: number): void {
    for (let t = 0; t < ticks; t++) this.step();
  }

  jobCounts(): [number, number, number, number] {
    const c: [number, number, number, number] = [0, 0, 0, 0];
    for (let a = 0; a < this.ants.count; a++) if (this.ants.alive[a]) c[this.ants.job[a]]++;
    return c;
  }

  /** FNV-1a hash over the full mutable state. Equal hashes mean identical runs. */
  stateHash(): string {
    const w = this.world, a = this.ants;
    const parts: ArrayBufferView[] = [
      w.water, w.pheromone, w.scent, w.food, w.materialType, w.materialCount,
      a.x, a.y, a.heading, a.carrying, a.job, a.alive, a.outputs,
    ];
    let h = 0x811c9dc5;
    for (const p of parts) {
      const bytes = new Uint8Array(p.buffer, p.byteOffset, p.byteLength);
      for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], 0x01000193);
    }
    return `${this.tick}:${(h >>> 0).toString(16).padStart(8, '0')}`;
  }
}
