import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { Engine, Field, type SimSetup } from './engine';

const wasm = readFileSync(fileURLToPath(new URL('./cortex_engine.wasm', import.meta.url)));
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
