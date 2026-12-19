/**
 * Thin TypeScript wrapper around the Rust/WebAssembly engine (engine/src/ffi.rs).
 * Grid and ant arrays are read straight out of WebAssembly memory with typed
 * array views: no copying, no serialisation.
 */

import { Carry } from './constants';

export interface WorldConfig {
  width: number;
  height: number;
  terrain: { roughness: number; slope: number };
  nest: { x: number; y: number; radius: number };
  food: { clusters: number; perCluster: number; spread: number; minNestDistance: number; regrowPerMinute?: number };
  twigs: number;
  pebbles: number;
  walls: number;
  stream: { enabled: boolean; x: number; width: number; depth: number; flow: number; meander: number };
  pond: { enabled: boolean; x: number; y: number; radius: number };
}

export interface SimSetup {
  world: WorldConfig;
  antCount: number;
  seed: number;
  pheromonesEnabled?: boolean;
  /** 'neural' (default): ants run neural networks. 'random': no brain (baseline).
   *  'instinct': the hand-written demonstrator that pretraining imitates (not a network). */
  controller?: ControllerKind;
  /** Trained weights; omit for an untrained brain with random weights from the seed. */
  genome?: number[];
  /** Name shown for a loaded brain, e.g. "pretrained (supervised)". */
  brainLabel?: string;
}

export type ControllerKind = 'neural' | 'random' | 'instinct';

/** Reward per event, per ant per tick (engine/src/learning.rs Rewards). */
export interface Rewards {
  foodPicked: number;
  foodDelivered: number;
  materialPicked: number;
  materialDropped: number;
  materialPushed: number;
  blocked: number;
  inWater: number;
  foodDropped: number;
}

export interface RlParams {
  rate: number;
  traceDecay: number;
  baselineRate: number;
  maxStep: number;
  anchor: number;
}

export interface PretrainConfig {
  seed: number;
  worlds?: WorldConfig[];
  antCount?: number;
  ticks?: number;
  rounds?: number;
  epochsPerRound?: number;
  window?: number;
  burnIn?: number;
  learningRate?: number;
  batch?: number;
}

export interface Fit {
  loss: number;
  turnError: number;
  actionAgreement: number;
}

export interface EpochReport {
  round: number;
  epoch: number;
  demoFraction: number;
  samples: number;
  train: Fit;
  heldOut: Fit;
}

export interface PretrainReport {
  done: number;
  total: number;
  finished: boolean;
  trainSamples: number;
  heldOutSamples: number;
  history: EpochReport[];
}

export interface EvolveConfig {
  seed: number;
  world: WorldConfig;
  /** Omit for the foraging rewards. */
  rewards?: Rewards;
  population: number;
  elite: number;
  tournament: number;
  worldsPerEval: number;
  ticks: number;
  antCount: number;
  mutation: number;
  crossover: number;
  learnInLife: boolean;
  lamarckian: boolean;
  rl?: Partial<RlParams>;
}

export interface EvalResult {
  fitness: number;
  foodDelivered: number;
  foodPickedUp: number;
  materialPickedUp: number;
  blockedMoves: number;
  learned?: number[];
}

export interface GenReport {
  generation: number;
  best: number;
  mean: number;
  worst: number;
  mutation: number;
  bestEver: number;
}

export interface EngineInfo {
  presets: { id: string; label: string; config: WorldConfig }[];
  statFields: string[];
  inputNames: string[];
  outputNames: string[];
  hiddenCount: number;
  genomeLength: number;
  ticksPerSecond: number;
  minAnts: number;
  maxAnts: number;
  eventNames: string[];
}

/** Bit flags in the AntEvents field (engine/src/ants.rs event). */
export const AntEvent = {
  FoodPicked: 1, FoodDelivered: 2, MaterialPicked: 4, MaterialDropped: 8, MaterialPushed: 16,
  Blocked: 32, InWater: 64, FoodDropped: 128,
} as const;

/** Mirrors `ffi::field` in Rust. */
export const Field = {
  Water: 0, Pheromone: 1, Scent: 2, Food: 3, MaterialType: 4, MaterialCount: 5,
  Elevation: 6, Wall: 7, Nest: 8, WaterDrain: 9,
  AntX: 10, AntY: 11, AntHeading: 12, AntCarrying: 13, AntJob: 14, AntAlive: 15,
  AntInputs: 16, AntHidden: 17, AntOutputs: 18, ColonyPotential: 19, ColonyFired: 20, AntEvents: 21,
} as const;

/** Mirrors `edit::tool` in Rust. */
export const Tool = { Food: 0, Twig: 1, Pebble: 2, Wall: 3, Water: 4, Erase: 5, RemoveAnts: 6 } as const;

const FLOAT_FIELDS = new Set<number>([
  Field.Water, Field.Pheromone, Field.Scent, Field.Elevation, Field.AntX, Field.AntY, Field.AntHeading,
  Field.AntInputs, Field.AntHidden, Field.AntOutputs, Field.ColonyPotential,
]);
/** Values per ant for per-ant fields (grid fields are width*height). */
const PER_ANT: Record<number, number> = {
  [Field.AntX]: 1, [Field.AntY]: 1, [Field.AntHeading]: 1, [Field.AntCarrying]: 1, [Field.AntJob]: 1,
  [Field.AntAlive]: 1, [Field.AntInputs]: 13, [Field.AntHidden]: 12, [Field.AntOutputs]: 6,
  [Field.ColonyPotential]: 1, [Field.ColonyFired]: 1, [Field.AntEvents]: 1,
};

/** Where each part of an ant's weights sits (engine/src/brain.rs expanded layout; 13 senses, 12 memory, 6 actions). */
export const BRAIN_LAYOUT = (() => {
  const nI = 13, nH = 12, nO = 6;
  const wIn = 0, wRec = wIn + nH * nI, bH = wRec + nH * nH, tau = bH + nH, wOut = tau + nH, bOut = wOut + nO * nH;
  return { nI, nH, nO, wIn, wRec, bH, tau, wOut, bOut, length: bOut + nO };
})();

export interface AntBrain {
  ant: number;
  /** Expanded weights, BRAIN_LAYOUT. W_IN[j*nI+k] is sense k -> memory j; W_REC[j*nH+k] memory k -> j; W_OUT[o*nH+k] memory k -> action o. */
  weights: Float32Array;
  /** Root-mean-square distance of its genes from the founding brain. */
  drift: number;
  /** Reward earned since learning started. */
  reward: number;
}

/** Underground nest arrays (engine/src/ffi_learn.rs ug_field). */
export const UgField = { Soil: 0, Loose: 1, Pheromone: 2, Mound: 3, AntX: 4, AntY: 5, AntHeading: 6, AntCarrying: 7, AntActivity: 8, AntOutputs: 9, AntPresent: 10 } as const;
/** Soil value of rock (cannot be dug). */
export const UG_ROCK = 255;
/** Underground log event kinds (engine/src/underground.rs log). */
export const UgEvent = { Dug: 0, CarriedUp: 1, LeftLoose: 2, TookLoose: 3, WentDown: 4, CameUp: 5 } as const;

export interface UndergroundReport {
  width: number;
  height: number;
  /** Rows above this are open air outside (the surface profile is drawn there). */
  ground: number;
  entranceX: number;
  /** Most ants underground at once. */
  capacity: number;
  /** Colony size (all ants, above and below ground). */
  colony: number;
  stats: {
    pelletsDug: number;
    pelletsCarriedUp: number;
    pelletsLeftLoose: number;
    wentDown: number;
    cameUp: number;
    undergroundNow: number;
    openCells: number;
    maxDepth: number;
  };
  /** Where every pellet dug so far is now; the three add up to stats.pelletsDug. */
  soil: { loose: number; held: number; surface: number };
  /** Ants underground per activity, indexed like activityNames. */
  activity: number[];
  activityNames: string[];
  /** Events since the previous report: tick, ant (colony id), kind (UgEvent), cell x/y. */
  events: { tick: number; ant: number; kind: number; x: number; y: number }[];
  hash: number;
}

/** The ants below ground are listed compactly: entry i is colony ant antIds[i]. */
export interface UndergroundFrame extends UndergroundReport {
  /** Ants underground right now (length of the ant arrays below). */
  workers: number;
  antIds: Uint32Array;
  /** Per colony ant (full length): 1 while it is underground. */
  below: Uint8Array;
  grid: Uint8Array;
  loose: Uint8Array;
  pheromone: Float32Array;
  mound: Float32Array;
  antX: Float32Array;
  antY: Float32Array;
  antHeading: Float32Array;
  antCarry: Uint8Array;
  antActivity: Uint8Array;
}

interface Exports {
  memory: WebAssembly.Memory;
  alloc(len: number): number;
  dealloc(ptr: number, len: number): void;
  out_ptr(): number;
  out_len(): number;
  engine_info(): void;
  sim_new(ptr: number, len: number): number;
  sim_free(h: number): void;
  sim_step(h: number, ticks: number): void;
  sim_hash(h: number): number;
  sim_set_pheromones(h: number, on: number): void;
  sim_width(h: number): number;
  sim_height(h: number): number;
  sim_ant_count(h: number): number;
  sim_stats(h: number): number;
  sim_field_ptr(h: number, id: number): number;
  sim_links_export(h: number): number;
  sim_links_pairs(h: number): number;
  sim_links_data(h: number): number;
  sim_set_signals(h: number, pheromones: number, antSignals: number, colonySignal: number): void;
  sim_edit(h: number, tool: number, x: number, y: number, radius: number): number;
  sim_remove_fraction(h: number, fraction: number): number;
  sim_static_version(h: number): number;
  sim_controller_name(h: number): void;
  sim_set_learning(h: number, on: number, rate: number, ptr: number, len: number): number;
  sim_learning_stats(h: number): number;
  sim_genome(h: number): number;
  pretrain_new(ptr: number, len: number): number;
  pretrain_step(h: number): number;
  pretrain_report(h: number): void;
  pretrain_genome(h: number): number;
  pretrain_free(h: number): void;
  evaluate_life(cfgPtr: number, cfgLen: number, gPtr: number, gLen: number, seed: number): number;
  validation_world_seed(seed: number, k: number): number;
  untrained_genome(seed: number): number;
  evo_new(cfgPtr: number, cfgLen: number, base: number, baseLen: number): number;
  evo_restore(ptr: number, len: number): number;
  evo_tasks(h: number): void;
  evo_individual(h: number, i: number): number;
  evo_advance(h: number, ptr: number, len: number): number;
  evo_best(h: number): number;
  evo_snapshot(h: number): void;
  evo_free(h: number): void;
  sim_underground(h: number, seed: number, workers: number): void;
  sim_ant_weights(h: number, ant: number): number;
  sim_ant_brain_stats(h: number, ant: number): number;
  sim_ug_ptr(h: number, id: number): number;
  sim_ug_report(h: number): number;
}

/** Bytes placed in engine memory for one call, then freed. */
function withBytes<T>(x: Exports, bytes: Uint8Array, f: (ptr: number, len: number) => T): T {
  const len = Math.max(1, bytes.length);
  const p = x.alloc(len);
  new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
  try {
    return f(p, bytes.length);
  } finally {
    x.dealloc(p, len);
  }
}

function withJson<T>(x: Exports, value: unknown, f: (ptr: number, len: number) => T): T {
  return withBytes(x, new TextEncoder().encode(JSON.stringify(value)), f);
}

function withF32<T>(x: Exports, values: ArrayLike<number> | null, f: (ptr: number, len: number) => T): T {
  if (!values || values.length === 0) return f(0, 0);
  const arr = Float32Array.from(values as ArrayLike<number>);
  return withBytes(x, new Uint8Array(arr.buffer), (p) => f(p, arr.length));
}

/** Live learning numbers (engine/src/learning.rs RlStats). */
export interface LearningStats {
  on: boolean;
  totalReward: number;
  tickReward: number;
  updates: number;
  lastStep: number;
  travelled: number;
}

export class Engine {
  readonly info: EngineInfo;

  private constructor(private x: Exports) {
    x.engine_info();
    this.info = JSON.parse(this.readOut());
  }

  /** Load from compiled bytes or a fetch Response (the engine needs no imports). */
  static async load(source: BufferSource | Response | Promise<Response>): Promise<Engine> {
    const src = await source;
    const { instance } =
      src instanceof Response
        ? await WebAssembly.instantiateStreaming(src, {})
        : await WebAssembly.instantiate(src as BufferSource, {});
    return new Engine(instance.exports as unknown as Exports);
  }

  /** Copy of `len` f32 values at `ptr` in engine memory. */
  private f32Copy(ptr: number, len = this.info.genomeLength): Float32Array {
    return new Float32Array(this.x.memory.buffer, ptr, len).slice();
  }

  /** Supervised pretraining run (starts from the untrained brain for `cfg.seed`). */
  createPretrainer(cfg: PretrainConfig): Pretrainer {
    const h = withJson(this.x, cfg, (p, l) => this.x.pretrain_new(p, l));
    if (!h) throw new Error(this.readOut());
    return new Pretrainer(this.x, h, () => this.readOut(), (ptr) => this.f32Copy(ptr));
  }

  /** One colony life for evolution. Pure: same arguments, same result. */
  evaluateLife(cfg: EvolveConfig, genome: ArrayLike<number>, seed: number): EvalResult {
    const ok = withJson(this.x, cfg, (cp, cl) => withF32(this.x, genome, (gp, gl) => this.x.evaluate_life(cp, cl, gp, gl, seed >>> 0)));
    if (!ok) throw new Error(this.readOut());
    return JSON.parse(this.readOut());
  }

  validationSeed(seed: number, k: number): number {
    return this.x.validation_world_seed(seed >>> 0, k) >>> 0;
  }

  /** The untrained brain the sandbox shows for this seed. */
  untrainedGenome(seed: number): Float32Array {
    return this.f32Copy(this.x.untrained_genome(seed >>> 0));
  }

  createEvolution(cfg: EvolveConfig, base: ArrayLike<number> | null): Evolution {
    const h = withJson(this.x, cfg, (cp, cl) => withF32(this.x, base, (bp, bl) => this.x.evo_new(cp, cl, bp, bl)));
    if (!h) throw new Error(this.readOut());
    return new Evolution(this.x, h, () => this.readOut(), (ptr) => this.f32Copy(ptr));
  }

  restoreEvolution(snapshotJson: string): Evolution {
    const h = withBytes(this.x, new TextEncoder().encode(snapshotJson), (p, l) => this.x.evo_restore(p, l));
    if (!h) throw new Error(this.readOut());
    return new Evolution(this.x, h, () => this.readOut(), (ptr) => this.f32Copy(ptr));
  }

  private readOut(): string {
    return new TextDecoder().decode(new Uint8Array(this.x.memory.buffer, this.x.out_ptr(), this.x.out_len()));
  }

  createSim(setup: SimSetup): Sim {
    const bytes = new TextEncoder().encode(JSON.stringify(setup));
    const p = this.x.alloc(bytes.length);
    new Uint8Array(this.x.memory.buffer, p, bytes.length).set(bytes);
    const h = this.x.sim_new(p, bytes.length);
    this.x.dealloc(p, bytes.length);
    if (!h) throw new Error(this.readOut());
    return new Sim(this.x, h, this.info.statFields, () => this.readOut(), this.info.genomeLength);
  }
}

export class Pretrainer {
  constructor(private x: Exports, private h: number, private readOut: () => string, private copy: (ptr: number) => Float32Array) {}

  /** One unit of work; true when finished. */
  step(): boolean {
    return this.x.pretrain_step(this.h) === 1;
  }

  report(): PretrainReport {
    this.x.pretrain_report(this.h);
    return JSON.parse(this.readOut());
  }

  genome(): Float32Array {
    return this.copy(this.x.pretrain_genome(this.h));
  }

  free(): void {
    this.x.pretrain_free(this.h);
  }
}

export class Evolution {
  constructor(private x: Exports, private h: number, private readOut: () => string, private copy: (ptr: number) => Float32Array) {}

  /** This generation's evaluations: [individual, world seed]. */
  tasks(): [number, number][] {
    this.x.evo_tasks(this.h);
    return JSON.parse(this.readOut());
  }

  individual(i: number): Float32Array {
    return this.copy(this.x.evo_individual(this.h, i));
  }

  advance(results: EvalResult[]): GenReport {
    const ok = withJson(this.x, results, (p, l) => this.x.evo_advance(this.h, p, l));
    if (!ok) throw new Error(this.readOut());
    return JSON.parse(this.readOut());
  }

  best(): Float32Array {
    return this.copy(this.x.evo_best(this.h));
  }

  snapshot(): string {
    this.x.evo_snapshot(this.h);
    return this.readOut();
  }

  free(): void {
    this.x.evo_free(this.h);
  }
}

export class Sim {
  readonly width: number;
  readonly height: number;
  readonly antCount: number;
  private freed = false;

  constructor(
    private x: Exports,
    private h: number,
    private statFields: string[],
    private readOut: () => string,
    private genomeLength: number,
  ) {
    this.width = x.sim_width(h);
    this.height = x.sim_height(h);
    this.antCount = x.sim_ant_count(h);
  }

  step(ticks = 1): void {
    this.x.sim_step(this.h, ticks);
  }

  hash(): string {
    return (this.x.sim_hash(this.h) >>> 0).toString(16).padStart(8, '0');
  }

  setPheromones(on: boolean): void {
    this.x.sim_set_pheromones(this.h, on ? 1 : 0);
  }

  setSignals(pheromones: boolean, antSignals: boolean, colonySignal: boolean): void {
    this.x.sim_set_signals(this.h, +pheromones, +antSignals, +colonySignal);
  }

  /** Sandbox edit at grid position (x, y). Returns cells or ants changed. */
  edit(tool: number, x: number, y: number, radius: number): number {
    return this.x.sim_edit(this.h, tool, x, y, radius);
  }

  removeFraction(fraction: number): number {
    return this.x.sim_remove_fraction(this.h, fraction);
  }

  staticVersion(): number {
    return this.x.sim_static_version(this.h);
  }

  /** Learning during life on/off. Returns false if the ants have no neural brain to learn with. */
  setLearning(on: boolean, rate: number, rewards?: Rewards): boolean {
    return withJson(this.x, rewards ?? {}, (p, l) => this.x.sim_set_learning(this.h, on ? 1 : 0, rate, p, l)) === 1;
  }

  /** Ant `ant`'s own brain: a copy of its weights (layout in BRAIN_LAYOUT), how far they are from
   *  the founding brain, and its reward since learning started. Null without neural brains. */
  antBrain(ant: number): AntBrain | null {
    const p = this.x.sim_ant_weights(this.h, ant);
    if (!p) return null;
    const weights = new Float32Array(this.x.memory.buffer, p, BRAIN_LAYOUT.length).slice();
    const st = new Float64Array(this.x.memory.buffer, this.x.sim_ant_brain_stats(this.h, ant), 2);
    return { ant, weights, drift: st[0], reward: st[1] };
  }

  /** Switch the underground nest on with this many workers (a fresh nest), or off with 0. */
  setUnderground(seed: number, workers: number): void {
    this.x.sim_underground(this.h, seed, workers);
  }

  /** Copy of the underground state, with the events since the last call; null when off. */
  underground(): UndergroundFrame | null {
    if (!this.x.sim_ug_report(this.h)) return null;
    const r = JSON.parse(this.readOut()) as UndergroundReport;
    const buf = this.x.memory.buffer;
    const cells = r.width * r.height;
    const f32 = (id: number, n: number) => new Float32Array(buf, this.x.sim_ug_ptr(this.h, id), n);
    const u8 = (id: number, n: number) => new Uint8Array(buf, this.x.sim_ug_ptr(this.h, id), n);
    const n = r.colony;
    const below = u8(UgField.AntPresent, n).slice();
    const alive = new Uint8Array(buf, this.x.sim_field_ptr(this.h, Field.AntAlive), n);
    const ids: number[] = [];
    for (let a = 0; a < n; a++) if (below[a] && alive[a]) ids.push(a);
    const pick = <T extends Float32Array | Uint8Array>(src: T, out: T, f: (v: number) => number = (v) => v) => {
      ids.forEach((a, i) => (out[i] = f(src[a])));
      return out;
    };
    const k = ids.length;
    return {
      ...r,
      grid: u8(UgField.Soil, cells).slice(),
      loose: u8(UgField.Loose, cells).slice(),
      pheromone: f32(UgField.Pheromone, cells).slice(),
      mound: f32(UgField.Mound, r.width).slice(),
      workers: k,
      antIds: Uint32Array.from(ids),
      below,
      antX: pick(f32(UgField.AntX, n), new Float32Array(k)),
      antY: pick(f32(UgField.AntY, n), new Float32Array(k)),
      antHeading: pick(f32(UgField.AntHeading, n), new Float32Array(k)),
      // 1 while holding a soil pellet.
      antCarry: pick(u8(UgField.AntCarrying, n), new Uint8Array(k), (v) => (v === Carry.Soil ? 1 : 0)),
      antActivity: pick(u8(UgField.AntActivity, n), new Uint8Array(k)),
    };
  }

  learningStats(): LearningStats {
    const a = new Float64Array(this.x.memory.buffer, this.x.sim_learning_stats(this.h), 6);
    return { on: a[0] === 1, totalReward: a[1], tickReward: a[2], updates: a[3], lastStep: a[4], travelled: a[5] };
  }

  /** Copy of the colony brain's current genes, or null without a neural brain. */
  genome(): Float32Array | null {
    const p = this.x.sim_genome(this.h);
    return p ? new Float32Array(this.x.memory.buffer, p, this.genomeLength).slice() : null;
  }

  controllerName(): string {
    this.x.sim_controller_name(this.h);
    return this.readOut();
  }

  /** Colony connections: pairs (a, b) and data (strength, uses, signal a->b, signal b->a) per link. */
  links(): { pairs: Uint32Array; data: Float32Array } {
    const n = this.x.sim_links_export(this.h);
    const buf = this.x.memory.buffer;
    return {
      pairs: new Uint32Array(buf, this.x.sim_links_pairs(this.h), n * 2),
      data: new Float32Array(buf, this.x.sim_links_data(this.h), n * 4),
    };
  }

  /** Live view into engine memory. Valid until the next engine call that may grow memory; copy with .slice() to keep. */
  view(id: number): Float32Array | Uint8Array {
    const per = PER_ANT[id];
    const len = per ? this.antCount * per : this.width * this.height;
    const ptr = this.x.sim_field_ptr(this.h, id);
    return FLOAT_FIELDS.has(id) ? new Float32Array(this.x.memory.buffer, ptr, len) : new Uint8Array(this.x.memory.buffer, ptr, len);
  }

  f32(id: number): Float32Array {
    return this.view(id) as Float32Array;
  }

  u8(id: number): Uint8Array {
    return this.view(id) as Uint8Array;
  }

  stats(): Record<string, number> {
    const arr = new Float64Array(this.x.memory.buffer, this.x.sim_stats(this.h), this.statFields.length);
    const out: Record<string, number> = {};
    this.statFields.forEach((k, i) => (out[k] = arr[i]));
    return out;
  }

  free(): void {
    if (!this.freed) this.x.sim_free(this.h);
    this.freed = true;
  }
}
