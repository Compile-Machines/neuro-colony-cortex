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
}

export interface EngineInfo {
  presets: { id: string; label: string; config: WorldConfig }[];
  statFields: string[];
  inputNames: string[];
  outputNames: string[];
  ticksPerSecond: number;
  minAnts: number;
  maxAnts: number;
}

/** Mirrors `ffi::field` in Rust. */
export const Field = {
  Water: 0, Pheromone: 1, Scent: 2, Food: 3, MaterialType: 4, MaterialCount: 5,
  Elevation: 6, Wall: 7, Nest: 8, WaterDrain: 9,
  AntX: 10, AntY: 11, AntHeading: 12, AntCarrying: 13, AntJob: 14, AntAlive: 15,
} as const;

const FLOAT_FIELDS = new Set<number>([Field.Water, Field.Pheromone, Field.Scent, Field.Elevation, Field.AntX, Field.AntY, Field.AntHeading]);
const ANT_FIELDS = new Set<number>([Field.AntX, Field.AntY, Field.AntHeading, Field.AntCarrying, Field.AntJob, Field.AntAlive]);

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
    return new Sim(this.x, h, this.info.statFields);
  }
}

export class Sim {
  readonly width: number;
  readonly height: number;
  readonly antCount: number;
  private freed = false;

  constructor(private x: Exports, private h: number, private statFields: string[]) {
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

  /** Live view into engine memory. Valid until the next engine call that may grow memory; copy with .slice() to keep. */
  view(id: number): Float32Array | Uint8Array {
    const len = ANT_FIELDS.has(id) ? this.antCount : this.width * this.height;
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
