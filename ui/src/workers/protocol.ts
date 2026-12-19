import type { AntBrain, AntMind, ControllerKind, EngineInfo, LearningStats, UndergroundFrame, WorldConfig } from '../engine/engine';

/** Speed in simulated ticks per real second; 'max' runs as fast as the CPU allows. */
export type SimSpeed = number | 'max';

export interface RunRequest {
  presetId: string;
  /** Overrides the preset's world (used by lessons later). */
  world?: WorldConfig;
  seed: number;
  antCount: number;
  pheromonesEnabled: boolean;
  controller?: ControllerKind;
  /** A trained brain to run instead of the untrained one for this seed. */
  genome?: number[];
  brainLabel?: string;
}

export type ToSimWorker =
  | { type: 'init'; run: RunRequest }
  | { type: 'play' }
  | { type: 'pause' }
  | { type: 'step'; ticks: number }
  | { type: 'speed'; speed: SimSpeed }
  | { type: 'signals'; pheromones: boolean; antSignals: boolean; colonySignal: boolean }
  | { type: 'edit'; tool: number; x: number; y: number; radius: number }
  | { type: 'removeFraction'; fraction: number }
  /** Learning during life (reinforcement learning). Stays set across new worlds. */
  | { type: 'learning'; on: boolean; rate: number }
  /** Each ant's own memory, goals and decisions. Stays set across new worlds. */
  | { type: 'minds'; on: boolean }
  | { type: 'getGenome'; requestId: number }
  /** Underground nest workers (0 = off). Stays set across new worlds; a new world digs a new nest. */
  | { type: 'underground'; workers: number }
  /** Send this ant's own brain with every frame (null = none). */
  | { type: 'watchAnt'; ant: number | null };

/** Parts of the world that never change during a run; sent once. */
export interface StaticFrame {
  type: 'static';
  width: number;
  height: number;
  elevation: Float32Array;
  wall: Uint8Array;
  nest: Uint8Array;
}

export interface LiveFrame {
  type: 'frame';
  /** The nest underground (null when switched off). */
  underground: UndergroundFrame | null;
  /** The watched ant's own brain (see watchAnt), or null. */
  antBrain: AntBrain | null;
  /** The watched ant's memory and decision, or null. */
  antMind: AntMind | null;
  running: boolean;
  /** World size in cells. */
  width: number;
  height: number;
  water: Float32Array;
  pheromone: Float32Array;
  scent: Float32Array;
  food: Uint8Array;
  materialType: Uint8Array;
  materialCount: Uint8Array;
  antX: Float32Array;
  antY: Float32Array;
  antHeading: Float32Array;
  antJob: Uint8Array;
  antCarry: Uint8Array;
  antAlive: Uint8Array;
  /** Every ant's neurons, flat: count*13 inputs, count*12 hidden, count*6 outputs. */
  antInputs: Float32Array;
  antHidden: Float32Array;
  antOutputs: Float32Array;
  /** Colony neuron per ant: charge, and 1 if it fired this tick. */
  potential: Float32Array;
  fired: Uint8Array;
  /** Colony connections: (a, b) pairs and (strength, uses, signal a->b, signal b->a). */
  linkPairs: Uint32Array;
  linkData: Float32Array;
  /** What happened to each ant this tick (bit flags, see AntEvent). */
  antEvents: Uint8Array;
  learning: LearningStats;
  /** Engine stats by name (engine/src/sim.rs STAT_FIELDS). */
  stats: Record<string, number>;
  /** Smoothed water in/out per simulated second. */
  waterInPerSec: number;
  waterOutPerSec: number;
  /** Measured, not target: simulated ticks completed per real second. */
  measuredTicksPerSec: number;
  controller: string;
  stateHash: string;
}

export type FromSimWorker =
  | { type: 'ready'; info: EngineInfo }
  | StaticFrame
  | LiveFrame
  | { type: 'genome'; requestId: number; genome: Float32Array | null; label: string }
  | { type: 'error'; message: string };
