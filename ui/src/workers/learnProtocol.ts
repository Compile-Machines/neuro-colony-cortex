import type { EvalResult, EvolveConfig, PretrainConfig, PretrainReport } from '../engine/engine';

export type ToLearnWorker =
  | { type: 'pretrain'; id: number; cfg: PretrainConfig }
  | { type: 'cancel'; id: number }
  | { type: 'eval'; id: number; cfg: EvolveConfig; genome: Float32Array; seed: number };

export type FromLearnWorker =
  | { type: 'ready' }
  | { type: 'pretrainProgress'; id: number; report: PretrainReport }
  | { type: 'pretrainDone'; id: number; report: PretrainReport; genome: Float32Array }
  | { type: 'evalDone'; id: number; result: EvalResult }
  | { type: 'error'; id?: number; message: string };
