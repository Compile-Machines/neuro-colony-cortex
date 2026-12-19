import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { BRAIN_LAYOUT, Engine, Field, type SimSetup } from './engine';

const wasm = readFileSync(fileURLToPath(new URL('./cortex_engine.wasm', import.meta.url)));
import colonyBrain from './colonyBrain.json';

const golden = readFileSync(fileURLToPath(new URL('../../../engine/tests/golden_hash.txt', import.meta.url)), 'utf8').trim();

async function setup(seed: number, ants = 200): Promise<{ engine: Engine; s: SimSetup }> {
  const engine = await Engine.load(wasm);
  const world = engine.info.presets.find((p) => p.id === 'stream')!.config;
  return { engine, s: { world, antCount: ants, seed } };
}

describe('WebAssembly engine', () => {
  it('matches the native Rust golden fingerprint bit for bit', async () => {
    const { engine, s } = await setup(12345);
    const sim = engine.createSim(s);
    sim.step(500);
    expect(sim.hash()).toBe(golden);
  });

  it('separate engine instances (as in separate workers) give identical runs', async () => {
    const a = await setup(99);
    const b = await setup(99);
    const sa = a.engine.createSim(a.s);
    const sb = b.engine.createSim(b.s);
    for (let i = 0; i < 20; i++) {
      sa.step(17);
      sb.step(17);
    }
    expect(sa.hash()).toBe(sb.hash());
    expect(sa.stats()).toEqual(sb.stats());
  });

  it('stepping in chunks equals stepping all at once', async () => {
    const { engine, s } = await setup(5);
    const a = engine.createSim(s);
    const b = engine.createSim(s);
    a.step(300);
    for (let i = 0; i < 300; i++) b.step(1);
    expect(a.hash()).toBe(b.hash());
  });

  it('exposes world arrays without copying', async () => {
    const { engine, s } = await setup(1, 50);
    const sim = engine.createSim(s);
    expect(sim.f32(Field.Water).length).toBe(sim.width * sim.height);
    expect(sim.f32(Field.AntX).length).toBe(50);
    expect(sim.stats().antsAlive).toBe(50);
    sim.free();
  });

  it('rejects an invalid setup with a readable error', async () => {
    const { engine } = await setup(1);
    expect(() => engine.createSim({ antCount: 100, seed: 1 } as unknown as SimSetup)).toThrow(/missing field `world`/);
  });
});

describe('learning in WebAssembly', () => {
  it('pretrains, learns during life, and evolves deterministically', async () => {
    const engine = await Engine.load(wasm);
    // Supervised: a short pretraining run lowers its loss.
    const p = engine.createPretrainer({ seed: 1, antCount: 50, ticks: 200, rounds: 2, epochsPerRound: 2 });
    while (!p.step());
    const rep = p.report();
    expect(rep.history.length).toBe(4);
    expect(rep.history[3].train.loss).toBeLessThan(rep.history[0].train.loss);
    expect(p.genome().length).toBe(engine.info.genomeLength);
    p.free();

    // Reinforcement: weights change while living.
    const world = engine.info.presets.find((x) => x.id === 'foraging')!.config;
    const sim = engine.createSim({ world, antCount: 60, seed: 1 });
    const before = sim.genome()!;
    expect(sim.setLearning(true, 0.002)).toBe(true);
    sim.step(1000);
    // Updates happen only when some ant met a reward or penalty event.
    expect(sim.learningStats().updates).toBeGreaterThan(0);
    const { nI, nM, nA, nH, nO, gate, length } = BRAIN_LAYOUT;
    expect([engine.info.inputNames.length, engine.info.memoryCount, engine.info.assocCount, engine.info.outputNames.length]).toEqual([nI, nM, nA, nO]);
    expect(sim.f32(Field.AntHidden).length).toBe(nH * sim.antCount);
    const brain = sim.antBrain(0)!;
    expect(brain.weights.length).toBe(length);
    expect(brain.weights.subarray(gate).reduce((a, b) => a + b)).toBe(8 + brain.grown);
    expect(Array.from(sim.genome()!)).not.toEqual(Array.from(before));
    sim.free();

    // Evolution: same result as native order regardless of evaluation order.
    const cfg = { seed: 2, world, population: 4, elite: 1, tournament: 2, worldsPerEval: 1, ticks: 100, antCount: 50, mutation: 0.05, crossover: 0.5, learnInLife: false, lamarckian: false };
    const run = (reverse: boolean) => {
      const evo = engine.createEvolution(cfg, null);
      for (let g = 0; g < 2; g++) {
        const tasks = evo.tasks();
        const order = tasks.map((_, k) => k);
        if (reverse) order.reverse();
        const results = new Array(tasks.length);
        for (const k of order) results[k] = engine.evaluateLife(cfg, evo.individual(tasks[k][0]), tasks[k][1]);
        evo.advance(results);
      }
      const best = Array.from(evo.best());
      evo.free();
      return best;
    };
    expect(run(true)).toEqual(run(false));
  }, 60_000);

  it('the queen adds workers, and the wrapper sees the colony grow', async () => {
    const { engine, s } = await setup(5, 100);
    const sim = engine.createSim({ ...s, world: engine.info.presets.find((p) => p.id === 'foraging')!.config });
    sim.setUnderground(5, 100); // room for all: young hatch only when there is a free place below
    sim.step(300 + 450 + 300 + 500);
    const u = sim.underground(false)!;
    expect(u.queen).not.toBeNull();
    expect(u.queen!.stats.workersBorn).toBeGreaterThan(0);
    expect(sim.antCount).toBe(100 + u.queen!.stats.workersBorn);
    expect(sim.f32(Field.AntX).length).toBe(sim.antCount);
    expect(u.queen!.brood.length % 4).toBe(0);
  });

  it('ants with the evolved colony brain feed the larvae, and untrained ones hardly do', async () => {
    const { engine, s } = await setup(5, 100);
    const meals = (genome?: number[]) => {
      const sim = engine.createSim({ ...s, genome, world: engine.info.presets.find((p) => p.id === 'foraging')!.config });
      sim.setUnderground(5, 40);
      sim.setCare(true);
      sim.step(3000);
      const u = sim.underground(false)!;
      expect(u.queen!.needsCare).toBe(true);
      expect(u.activity.length).toBe(u.activityNames.length);
      expect(engine.info.inputNames.length * sim.antCount).toBe(sim.f32(Field.AntInputs).length);
      return u.queen!.stats.larvaMeals;
    };
    expect(meals(colonyBrain.genome)).toBeGreaterThan(meals() + 10);
  }, 60_000);
});
