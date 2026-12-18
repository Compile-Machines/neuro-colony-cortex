import type { ColonyMetrics } from '../sim/ants';
import type { SimSetup } from '../sim/simulation';

/** Speed in simulated ticks per real second; 'max' runs as fast as the CPU allows. */
export type SimSpeed = number | 'max';

export type ToSimWorker =
  | { type: 'init'; setup: SimSetup }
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
  waterDrain: Uint8Array;
  waterSources: Int32Array;
}

export interface LiveFrame {
  type: 'frame';
  tick: number;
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
  metrics: ColonyMetrics;
  jobs: [number, number, number, number];
  /** Smoothed water in/out per simulated second. */
  waterInPerSec: number;
  waterOutPerSec: number;
  waterStored: number;
  foodOnGround: number;
  /** Measured, not target: simulated ticks completed per real second. */
  measuredTicksPerSec: number;
  controller: string;
  stateHash: string;
}

export type FromSimWorker = StaticFrame | LiveFrame | { type: 'error'; message: string };
