/**
 * Thin TypeScript wrapper around the Rust/WebAssembly engine (engine/src/ffi.rs).
 * Grid and ant arrays are read straight out of WebAssembly memory with typed
 * array views: no copying, no serialisation.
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

export interface SimSetup {
  world: WorldConfig;
  antCount: number;
  seed: number;
  pheromonesEnabled?: boolean;
  /** 'neural' (default): ants run neural networks. 'random': no brain (baseline). */
  controller?: 'neural' | 'random';
  /** Trained weights; omit for an untrained brain with random weights from the seed. */
  genome?: number[];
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
}

/** Mirrors `ffi::field` in Rust. */
export const Field = {
  Water: 0, Pheromone: 1, Scent: 2, Food: 3, MaterialType: 4, MaterialCount: 5,
  Elevation: 6, Wall: 7, Nest: 8, WaterDrain: 9,
  AntX: 10, AntY: 11, AntHeading: 12, AntCarrying: 13, AntJob: 14, AntAlive: 15,
  AntInputs: 16, AntHidden: 17, AntOutputs: 18, ColonyPotential: 19, ColonyFired: 20,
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
  [Field.ColonyPotential]: 1, [Field.ColonyFired]: 1,
};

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
    return new Sim(this.x, h, this.info.statFields, () => this.readOut());
  }
}

export class Sim {
  readonly width: number;
  readonly height: number;
  readonly antCount: number;
  private freed = false;

  constructor(private x: Exports, private h: number, private statFields: string[], private readOut: () => string) {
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
