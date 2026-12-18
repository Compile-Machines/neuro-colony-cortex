/**
 * Learning worker: runs supervised pretraining, or single colony lives for evolution.
 * Several of these run side by side (a pool). Each has its own engine instance, and an
 * evaluation is a pure function of its inputs, so results never depend on which worker
 * ran them or in what order.
 */
import { Engine, type Pretrainer } from '../engine/engine';
import wasmUrl from '../engine/cortex_engine.wasm?url';
import type { FromLearnWorker, ToLearnWorker } from './learnProtocol';

const ctx = self as unknown as {
  postMessage(msg: FromLearnWorker, transfer?: Transferable[]): void;
  onmessage: ((e: MessageEvent<ToLearnWorker>) => void) | null;
};
const post = (m: FromLearnWorker, t?: Transferable[]) => ctx.postMessage(m, t);

let engine: Engine | null = null;
const queue: ToLearnWorker[] = [];
const cancelled = new Set<number>();

function pretrain(id: number, p: Pretrainer): void {
  // One unit of work per turn of the event loop, so 'cancel' messages get through.
  const tick = () => {
    if (cancelled.has(id)) {
      p.free();
      return;
    }
    try {
      const done = p.step();
      const report = p.report();
      if (done) {
        const genome = p.genome();
        p.free();
        post({ type: 'pretrainDone', id, report, genome }, [genome.buffer]);
      } else {
        post({ type: 'pretrainProgress', id, report });
        setTimeout(tick, 0);
      }
    } catch (err) {
      post({ type: 'error', id, message: String(err) });
    }
  };
  tick();
}

function handle(m: ToLearnWorker): void {
  if (!engine) {
    queue.push(m);
    return;
  }
  try {
    if (m.type === 'pretrain') pretrain(m.id, engine.createPretrainer(m.cfg));
    else if (m.type === 'cancel') cancelled.add(m.id);
    else post({ type: 'evalDone', id: m.id, result: engine.evaluateLife(m.cfg, m.genome, m.seed) });
  } catch (err) {
    post({ type: 'error', id: 'id' in m ? m.id : undefined, message: err instanceof Error ? err.message : String(err) });
  }
}

ctx.onmessage = (e) => handle(e.data);

Engine.load(fetch(wasmUrl))
  .then((e) => {
    engine = e;
    post({ type: 'ready' });
    for (const m of queue.splice(0)) handle(m);
  })
  .catch((err) => post({ type: 'error', message: `engine failed to load: ${err}` }));
