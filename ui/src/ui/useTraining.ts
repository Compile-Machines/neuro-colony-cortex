import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Engine,
  type EvalResult,
  type Evolution,
  type EvolveConfig,
  type GenReport,
  type PretrainReport,
  type WorldConfig,
} from '../engine/engine';
import wasmUrl from '../engine/cortex_engine.wasm?url';
import type { FromLearnWorker, ToLearnWorker } from '../workers/learnProtocol';
import * as store from './store';
import colonyBrain from '../engine/colonyBrain.json';

/** A trained colony brain kept for the sandbox, evolution and comparisons. */
export interface BrainRecord {
  genome: number[];
  label: string;
  detail: string;
}

type Waiter = { resolve(v: unknown): void; reject(e: Error): void; progress?(r: PretrainReport): void };

/** Learning workers side by side. Each job goes to the next free worker. */
class Pool {
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private queue: { msg: ToLearnWorker; transfer: Transferable[] }[] = [];
  private waiting = new Map<number, Waiter>();
  private busyWith = new Map<Worker, number>();
  private nextId = 1;

  constructor(readonly size: number) {
    for (let i = 0; i < size; i++) {
      const w = new Worker(new URL('../workers/learn.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (e: MessageEvent<FromLearnWorker>) => this.receive(w, e.data);
      w.onerror = (e) => this.fail(w, new Error(e.message || 'learning worker failed'));
      this.workers.push(w);
      this.idle.push(w);
    }
  }

  private receive(w: Worker, m: FromLearnWorker): void {
    if (m.type === 'ready') return;
    const id = m.id;
    const waiter = id !== undefined ? this.waiting.get(id) : undefined;
    if (m.type === 'pretrainProgress') {
      waiter?.progress?.(m.report);
      return;
    }
    if (id !== undefined) this.waiting.delete(id);
    if (m.type === 'error') waiter?.reject(new Error(m.message));
    else if (m.type === 'evalDone') waiter?.resolve(m.result);
    else waiter?.resolve(m);
    this.release(w);
  }

  private fail(w: Worker, err: Error): void {
    const id = this.busyWith.get(w);
    if (id !== undefined) {
      this.waiting.get(id)?.reject(err);
      this.waiting.delete(id);
    }
    this.release(w);
  }

  private release(w: Worker): void {
    this.busyWith.delete(w);
    this.idle.push(w);
    this.pump();
  }

  private pump(): void {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.shift()!;
      const job = this.queue.shift()!;
      if ('id' in job.msg) this.busyWith.set(w, job.msg.id);
      w.postMessage(job.msg, job.transfer);
    }
  }

  private submit<T>(make: (id: number) => ToLearnWorker, transfer: Transferable[], progress?: Waiter['progress']): { id: number; promise: Promise<T> } {
    const id = this.nextId++;
    const promise = new Promise<T>((resolve, reject) => {
      this.waiting.set(id, { resolve: resolve as (v: unknown) => void, reject, progress });
    });
    this.queue.push({ msg: make(id), transfer });
    this.pump();
    return { id, promise };
  }

  evaluate(cfg: EvolveConfig, genome: ArrayLike<number>, seed: number): Promise<EvalResult> {
    const g = Float32Array.from(genome);
    return this.submit<EvalResult>((id) => ({ type: 'eval', id, cfg, genome: g, seed }), [g.buffer]).promise;
  }

  pretrain(cfg: { seed: number }, progress: (r: PretrainReport) => void) {
    const job = this.submit<{ report: PretrainReport; genome: Float32Array }>((id) => ({ type: 'pretrain', id, cfg }), [], progress);
    return {
      promise: job.promise,
      cancel: () => {
        for (const w of this.workers) w.postMessage({ type: 'cancel', id: job.id } satisfies ToLearnWorker);
        this.waiting.get(job.id)?.reject(new Error('cancelled'));
        this.waiting.delete(job.id);
        const w = [...this.busyWith].find(([, id]) => id === job.id)?.[0];
        if (w) this.release(w);
      },
    };
  }

  /** Drop queued jobs (running ones finish; their results are ignored). */
  clear(): void {
    for (const job of this.queue) if ('id' in job.msg) this.waiting.get(job.msg.id)?.reject(new Error('cancelled'));
    this.queue = [];
  }

  terminate(): void {
    for (const w of this.workers) w.terminate();
  }
}

/** The brain ants start with: evolved by engine/examples/evolve_nest.rs from one that had only
 *  learned to forage. The file holds its genes and how it was made. */
export const COLONY_BRAIN: BrainRecord = colonyBrain;

/** Room in the nest while evolving and comparing, as in the sandbox. */
const NEST_ROOM = 40;

export interface EvolutionSettings {
  world: WorldConfig;
  seed: number;
  population: number;
  worldsPerEval: number;
  ticks: number;
  antCount: number;
  learnInLife: boolean;
  /** Which brain the population starts from. */
  base: { label: string; genome: number[] | null };
  maxGenerations: number;
}

export type EvoStatus = 'idle' | 'running' | 'pausing' | 'paused' | 'done';

export interface EvolutionState {
  status: EvoStatus;
  history: GenReport[];
  maxGenerations: number;
  /** Measured over the last few generations. */
  gensPerMin: number;
  etaMinutes: number | null;
  baseLabel: string;
  savedGeneration: number | null;
  config: EvolveConfig | null;
}

export interface CompareRow {
  name: string;
  scores: number[];
  delivered: number[];
  /** Workers raised in each world. */
  born: number[];
}

export interface CompareState {
  status: 'idle' | 'running' | 'done';
  rows: CompareRow[];
  worlds: number;
  note: string;
}

const AUTOSAVE_EVERY = 10;
const PRETRAIN_KEY = 'brain:pretrained';
const EVOLVED_KEY = 'brain:evolved';
const EVOLUTION_KEY = 'evolution';

interface SavedEvolution {
  snapshot: string;
  maxGenerations: number;
  baseLabel: string;
}

export function useTraining() {
  const poolRef = useRef<Pool | null>(null);
  const engineRef = useRef<Engine | null>(null);
  const evoRef = useRef<Evolution | null>(null);
  const runRef = useRef(0); // bumps on reset/start: stale loops stop
  const pausingRef = useRef(false);
  const timesRef = useRef<number[]>([]);
  const pretrainCancel = useRef<(() => void) | null>(null);

  const [workers, setWorkers] = useState(0);
  const [pretrain, setPretrain] = useState<{ status: 'idle' | 'running' | 'done' | 'error'; report: PretrainReport | null; error?: string }>({
    status: 'idle',
    report: null,
  });
  const [pretrained, setPretrained] = useState<BrainRecord | null>(null);
  const [evolved, setEvolved] = useState<BrainRecord | null>(null);
  const [evolution, setEvolution] = useState<EvolutionState>({
    status: 'idle',
    history: [],
    maxGenerations: 100,
    gensPerMin: 0,
    etaMinutes: null,
    baseLabel: '',
    savedGeneration: null,
    config: null,
  });
  const [savedEvolution, setSavedEvolution] = useState<SavedEvolution | null>(null);
  const [compare, setCompare] = useState<CompareState>({ status: 'idle', rows: [], worlds: 0, note: '' });

  const pool = useCallback(() => {
    if (!poolRef.current) {
      const n = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 2));
      poolRef.current = new Pool(n);
      setWorkers(n);
    }
    return poolRef.current;
  }, []);

  const engine = useCallback(async () => {
    if (!engineRef.current) engineRef.current = await Engine.load(fetch(wasmUrl));
    return engineRef.current;
  }, []);

  // Restore saved brains and any autosaved evolution.
  useEffect(() => {
    store.load<{ brain: BrainRecord; report: PretrainReport }>(PRETRAIN_KEY).then((v) => {
      if (v) {
        setPretrained(v.brain);
        setPretrain({ status: 'done', report: v.report });
      }
    });
    store.load<BrainRecord>(EVOLVED_KEY).then((v) => v && setEvolved(v));
    store.load<SavedEvolution>(EVOLUTION_KEY).then((v) => v && setSavedEvolution(v));
    return () => {
      runRef.current++;
      poolRef.current?.terminate();
    };
  }, []);

  // ---------- supervised pretraining ----------

  const startPretrain = useCallback(
    (seed: number) => {
      pretrainCancel.current?.();
      setPretrain({ status: 'running', report: null });
      const job = pool().pretrain({ seed }, (report) => setPretrain({ status: 'running', report }));
      pretrainCancel.current = job.cancel;
      job.promise
        .then(({ report, genome }) => {
          const last = report.history[report.history.length - 1];
          const brain: BrainRecord = {
            genome: Array.from(genome),
            label: 'pretrained (supervised, imitates ant instincts)',
            detail: last
              ? `agrees with the demonstrator on ${(last.heldOut.actionAgreement * 100).toFixed(1)}% of held-out steps`
              : '',
          };
          setPretrained(brain);
          setPretrain({ status: 'done', report });
          store.save(PRETRAIN_KEY, { brain, report });
        })
        .catch((e: Error) => {
          if (e.message !== 'cancelled') setPretrain((p) => ({ ...p, status: 'error', error: e.message }));
          else setPretrain({ status: 'idle', report: null });
        })
        .finally(() => (pretrainCancel.current = null));
    },
    [pool],
  );

  const cancelPretrain = useCallback(() => pretrainCancel.current?.(), []);

  // ---------- evolution ----------

  const recordGeneration = useCallback((report: GenReport, ms: number, maxGenerations: number) => {
    const times = timesRef.current;
    times.push(ms);
    if (times.length > 5) times.shift();
    const avg = times.reduce((a, b) => a + b, 0) / times.length;
    const gpm = 60000 / avg;
    setEvolution((s) => {
      const done = report.generation + 1;
      return {
        ...s,
        history: [...s.history, report],
        gensPerMin: gpm,
        etaMinutes: Math.max(0, maxGenerations - done) / gpm,
      };
    });
  }, []);

  const autosave = useCallback(async (evo: Evolution, maxGenerations: number, baseLabel: string, generation: number) => {
    const best: BrainRecord = {
      genome: Array.from(evo.best()),
      label: `evolved (generation ${generation})`,
      detail: `best colony brain after ${generation} generations`,
    };
    setEvolved(best);
    const saved: SavedEvolution = { snapshot: evo.snapshot(), maxGenerations, baseLabel };
    await Promise.all([store.save(EVOLVED_KEY, best), store.save(EVOLUTION_KEY, saved)]);
    setSavedEvolution(saved);
    setEvolution((s) => ({ ...s, savedGeneration: generation }));
  }, []);

  const loop = useCallback(
    async (evo: Evolution, cfg: EvolveConfig, maxGenerations: number, baseLabel: string) => {
      const run = runRef.current;
      const p = pool();
      setEvolution((s) => ({ ...s, status: 'running' }));
      while (runRef.current === run) {
        const t0 = performance.now();
        const tasks = evo.tasks();
        let results: EvalResult[];
        try {
          results = await Promise.all(tasks.map(([i, seed]) => p.evaluate(cfg, evo.individual(i), seed)));
        } catch {
          return; // reset while running
        }
        if (runRef.current !== run) return;
        const report = evo.advance(results);
        recordGeneration(report, performance.now() - t0, maxGenerations);
        const generation = report.generation + 1;
        if (generation % AUTOSAVE_EVERY === 0 || generation >= maxGenerations) await autosave(evo, maxGenerations, baseLabel, generation);
        if (generation >= maxGenerations) {
          setEvolution((s) => ({ ...s, status: 'done', etaMinutes: 0 }));
          return;
        }
        if (pausingRef.current) {
          pausingRef.current = false;
          await autosave(evo, maxGenerations, baseLabel, generation);
          setEvolution((s) => ({ ...s, status: 'paused' }));
          return;
        }
      }
    },
    [pool, recordGeneration, autosave],
  );

  const startEvolution = useCallback(
    async (s: EvolutionSettings) => {
      runRef.current++;
      poolRef.current?.clear();
      evoRef.current?.free();
      timesRef.current = [];
      pausingRef.current = false;
      const e = await engine();
      const cfg: EvolveConfig = {
        seed: s.seed,
        world: s.world,
        population: s.population,
        elite: 2,
        tournament: 3,
        worldsPerEval: s.worldsPerEval,
        ticks: s.ticks,
        antCount: s.antCount,
        mutation: 0.05,
        crossover: 0.5,
        learnInLife: s.learnInLife,
        lamarckian: false,
        nestRoom: NEST_ROOM,
      };
      const evo = e.createEvolution(cfg, s.base.genome);
      evoRef.current = evo;
      setEvolution({
        status: 'running',
        history: [],
        maxGenerations: s.maxGenerations,
        gensPerMin: 0,
        etaMinutes: null,
        baseLabel: s.base.label,
        savedGeneration: null,
        config: cfg,
      });
      loop(evo, cfg, s.maxGenerations, s.base.label);
    },
    [engine, loop],
  );

  const pauseEvolution = useCallback(() => {
    pausingRef.current = true;
    setEvolution((s) => (s.status === 'running' ? { ...s, status: 'pausing' } : s));
  }, []);

  const resumeEvolution = useCallback(
    async (maxGenerations?: number) => {
      let evo = evoRef.current;
      let max = maxGenerations ?? evolution.maxGenerations;
      let baseLabel = evolution.baseLabel;
      let history = evolution.history;
      if (!evo && savedEvolution) {
        const e = await engine();
        evo = e.restoreEvolution(savedEvolution.snapshot);
        evoRef.current = evo;
        const snap = JSON.parse(savedEvolution.snapshot) as { history: GenReport[]; cfg: EvolveConfig };
        history = snap.history;
        max = maxGenerations ?? savedEvolution.maxGenerations;
        baseLabel = savedEvolution.baseLabel;
        setEvolution((s) => ({ ...s, history, baseLabel, maxGenerations: max, config: snap.cfg, savedGeneration: history.length }));
      }
      if (!evo) return;
      if (history.length >= max) max = history.length + 50;
      runRef.current++;
      pausingRef.current = false;
      timesRef.current = [];
      const cfg = JSON.parse(evo.snapshot()).cfg as EvolveConfig;
      setEvolution((s) => ({ ...s, maxGenerations: max }));
      loop(evo, cfg, max, baseLabel);
    },
    [engine, loop, evolution, savedEvolution],
  );

  const resetEvolution = useCallback(async () => {
    runRef.current++;
    poolRef.current?.clear();
    evoRef.current?.free();
    evoRef.current = null;
    pausingRef.current = false;
    timesRef.current = [];
    setEvolution({ status: 'idle', history: [], maxGenerations: 100, gensPerMin: 0, etaMinutes: null, baseLabel: '', savedGeneration: null, config: null });
    setSavedEvolution(null);
    await store.remove(EVOLUTION_KEY);
  }, []);

  const setMaxGenerations = useCallback(
    (n: number) =>
      setEvolution((s) => {
        const gpm = s.gensPerMin;
        return { ...s, maxGenerations: n, etaMinutes: gpm > 0 ? Math.max(0, n - s.history.length) / gpm : s.etaMinutes };
      }),
    [],
  );

  // ---------- proof: compare brains on worlds never used in training ----------

  const runCompare = useCallback(
    async (opts: { seed: number; world: WorldConfig; worlds: number; ticks: number; antCount: number; sandbox: BrainRecord | null }) => {
      const e = await engine();
      const p = pool();
      const cfg: EvolveConfig = {
        seed: opts.seed,
        world: opts.world,
        population: 2,
        elite: 1,
        tournament: 2,
        worldsPerEval: 1,
        ticks: opts.ticks,
        antCount: opts.antCount,
        mutation: 0,
        crossover: 0,
        learnInLife: false,
        lamarckian: false,
        nestRoom: NEST_ROOM,
      };
      const brains: { name: string; genome: ArrayLike<number> }[] = [{ name: 'untrained (random weights)', genome: e.untrainedGenome(opts.seed) }];
      brains.push({ name: COLONY_BRAIN.label, genome: COLONY_BRAIN.genome });
      if (pretrained) brains.push({ name: 'supervised (pretrained)', genome: pretrained.genome });
      if (evolved) brains.push({ name: evolved.label, genome: evolved.genome });
      // The sandbox brain, unless it is one of the above unchanged (e.g. loaded but not learning).
      const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.prototype.every.call(a, (v: number, i: number) => v === b[i]);
      if (opts.sandbox && !brains.some((b) => same(b.genome, opts.sandbox!.genome))) brains.push({ name: opts.sandbox.label, genome: opts.sandbox.genome });
      const seeds = Array.from({ length: opts.worlds }, (_, k) => e.validationSeed(opts.seed, k));
      setCompare({ status: 'running', rows: [], worlds: opts.worlds, note: '' });
      const rows = await Promise.all(
        brains.map(async (b) => {
          const rs = await Promise.all(seeds.map((s) => p.evaluate(cfg, b.genome, s)));
          return { name: b.name, scores: rs.map((r) => r.fitness), delivered: rs.map((r) => r.foodDelivered), born: rs.map((r) => r.workersBorn) };
        }),
      );
      setCompare({
        status: 'done',
        rows,
        worlds: opts.worlds,
        note: `${opts.worlds} worlds never used in training, ${opts.antCount} ants, ${opts.ticks / 10} simulated seconds each, weights fixed (no learning during the test).`,
      });
    },
    [engine, pool, pretrained, evolved],
  );

  return {
    workers,
    pretrain,
    startPretrain,
    cancelPretrain,
    pretrained,
    evolved,
    evolution,
    savedEvolution,
    startEvolution,
    pauseEvolution,
    resumeEvolution,
    resetEvolution,
    setMaxGenerations,
    compare,
    runCompare,
  };
}
