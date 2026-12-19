import { useCallback, useEffect, useRef, useState } from 'react';
import type { Layers, WorldDrawer } from '../render/worldRenderer';
import type { EngineInfo, NestBlock, NestSide, UndergroundFrame } from '../engine/engine';
import type { FromSimWorker, LiveFrame, RunRequest, SimSpeed, StaticFrame, ToSimWorker } from '../workers/protocol';

/**
 * Owns the simulation worker. Frames go straight to the canvas renderer (no
 * React re-render per frame); React only receives a throttled copy for text readouts.
 */
export function useSimulation(initial: RunRequest, initialSpeed: SimSpeed, autoplay: boolean) {
  const workerRef = useRef<Worker | null>(null);
  const rendererRef = useRef<WorldDrawer | null>(null);
  const staticRef = useRef<StaticFrame | null>(null);
  const brainRef = useRef<{ draw(f: LiveFrame): void } | null>(null);
  const gridsRef = useRef<{ block: NestBlock; side: NestSide } | null>(null);
  const nestRef = useRef<{ draw(f: UndergroundFrame): void } | null>(null);
  const antBrainRef = useRef<{ draw(f: LiveFrame): void } | null>(null);
  /** Every underground event (newest last, capped), collected from every frame, not just the ones React sees. */
  const nestLogRef = useRef<UndergroundFrame['events']>([]);
  const [nestLog, setNestLog] = useState<UndergroundFrame['events']>([]);
  const frameRef = useRef<LiveFrame | null>(null);
  const layersRef = useRef<Layers>({ jobRings: true, pheromone: true, scent: false, water: true });
  const lastStats = useRef(0);
  const [stats, setStats] = useState<LiveFrame | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<EngineInfo | null>(null);

  const send = useCallback((m: ToSimWorker) => workerRef.current?.postMessage(m), []);
  const genomeWaiters = useRef(new Map<number, (g: Float32Array | null) => void>());
  const nextRequest = useRef(1);
  /** The live colony brain's current genes (includes anything learned during life). */
  const getGenome = useCallback(
    () =>
      new Promise<Float32Array | null>((resolve) => {
        const id = nextRequest.current++;
        genomeWaiters.current.set(id, resolve);
        send({ type: 'getGenome', requestId: id });
      }),
    [send],
  );

  useEffect(() => {
    const worker = new Worker(new URL('../workers/sim.worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = worker;
    worker.onmessage = (e: MessageEvent<FromSimWorker>) => {
      const m = e.data;
      if (m.type === 'ready') setInfo(m.info);
      else if (m.type === 'static') {
        staticRef.current = m;
        rendererRef.current?.setStatic(m);
      }
      else if (m.type === 'error') setError(m.message);
      else if (m.type === 'genome') {
        genomeWaiters.current.get(m.requestId)?.(m.genome);
        genomeWaiters.current.delete(m.requestId);
      }
      else {
        // The nest's grids come only when they change: keep the last ones on every frame.
        const ug = m.underground;
        if (ug) {
          const keep = gridsRef.current;
          if (ug.block && ug.side) gridsRef.current = { block: ug.block, side: ug.side };
          else if (keep) Object.assign(ug, { block: keep.block, side: keep.side });
          if (ug.side) Object.assign(ug, { grid: ug.side.grid, loose: ug.side.loose, pheromone: ug.side.pheromone });
        } else gridsRef.current = null;
        frameRef.current = m;
        rendererRef.current?.draw(m, layersRef.current);
        brainRef.current?.draw(m);
        if (m.antBrain) antBrainRef.current?.draw(m);
        if (m.underground) {
          nestRef.current?.draw(m.underground);
          const log = nestLogRef.current;
          // A new world starts a new log.
          if (log.length && m.underground.events.length && m.underground.events[0].tick < log[log.length - 1].tick) log.length = 0;
          log.push(...m.underground.events);
          if (log.length > 300) log.splice(0, log.length - 300);
        }
        const now = performance.now();
        if (now - lastStats.current > 200 || !m.running) {
          lastStats.current = now;
          setStats(m);
          setNestLog(nestLogRef.current.slice(-60));
        }
      }
    };
    worker.onerror = (e) => setError(e.message || 'simulation worker failed');
    const start: ToSimWorker[] = [{ type: 'speed', speed: initialSpeed }, { type: 'init', run: initial }];
    if (autoplay) start.push({ type: 'play' });
    for (const m of start) worker.postMessage(m);
    return () => worker.terminate();
    // initial setup only; later changes go through init()
  }, []);

  /** Switch the active view (2D map or 3D); the new one is filled with the latest state at once. */
  const attach = useCallback((r: WorldDrawer | null) => {
    rendererRef.current = r;
    if (r && staticRef.current) {
      r.setStatic(staticRef.current);
      if (frameRef.current) r.draw(frameRef.current, layersRef.current);
    }
  }, []);

  const attachBrain = useCallback((b: { draw(f: LiveFrame): void } | null) => {
    brainRef.current = b;
    if (b && frameRef.current) b.draw(frameRef.current);
  }, []);

  const attachAntBrain = useCallback((v: { draw(f: LiveFrame): void } | null) => {
    antBrainRef.current = v;
    if (v && frameRef.current?.antBrain) v.draw(frameRef.current);
  }, []);

  const attachNest = useCallback((n: { draw(f: UndergroundFrame): void } | null) => {
    nestRef.current = n;
    if (n && frameRef.current?.underground) n.draw(frameRef.current.underground);
  }, []);

  const redraw = useCallback(() => {
    if (frameRef.current) rendererRef.current?.draw(frameRef.current, layersRef.current);
  }, []);

  return {
    stats,
    error,
    info,
    attach,
    attachBrain,
    attachNest,
    attachAntBrain,
    nestLog,
    layersRef,
    redraw,
    init: (run: RunRequest) => send({ type: 'init', run }),
    play: () => send({ type: 'play' }),
    pause: () => send({ type: 'pause' }),
    step: (ticks: number) => send({ type: 'step', ticks }),
    setSpeed: (speed: SimSpeed) => send({ type: 'speed', speed }),
    setSignals: (pheromones: boolean, antSignals: boolean, colonySignal: boolean) =>
      send({ type: 'signals', pheromones, antSignals, colonySignal }),
    edit: (tool: number, x: number, y: number, radius: number) => send({ type: 'edit', tool, x, y, radius }),
    removeFraction: (fraction: number) => send({ type: 'removeFraction', fraction }),
    setLearning: (on: boolean, rate: number) => send({ type: 'learning', on, rate }),
    setMinds: (on: boolean) => send({ type: 'minds', on }),
    watchAnt: (ant: number | null) => send({ type: 'watchAnt', ant }),
    setUnderground: (workers: number) => {
      nestLogRef.current = [];
      setNestLog([]);
      send({ type: 'underground', workers });
    },
    getGenome,
  };
}
