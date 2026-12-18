import type { EngineInfo, WorldConfig } from '../engine/engine';

/** Speed in simulated ticks per real second; 'max' runs as fast as the CPU allows. */
export type SimSpeed = number | 'max';

export interface RunRequest {
  presetId: string;
  /** Overrides the preset's world (used by lessons later). */
  world?: WorldConfig;
  seed: number;
  antCount: number;
  pheromonesEnabled: boolean;
}

export type ToSimWorker =
  | { type: 'init'; run: RunRequest }
  | { type: 'play' }
  | { type: 'pause' }
  | { type: 'step'; ticks: number }
  | { type: 'speed'; speed: SimSpeed }
  | { type: 'pheromones'; enabled: boolean };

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
  running: boolean;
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
  | { type: 'error'; message: string };
