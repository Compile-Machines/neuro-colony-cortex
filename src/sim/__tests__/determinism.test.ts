import { describe, expect, it } from 'vitest';
import { Simulation } from '../simulation';
import { FORAGING_WORLD, STREAM_WORLD } from '../worldgen';

describe('determinism', () => {
  for (const [name, world] of [['foraging', FORAGING_WORLD], ['stream', STREAM_WORLD]] as const) {
    it(`same seed gives an identical run (${name} world)`, () => {
      const a = new Simulation({ world, antCount: 200, seed: 42 });
      const b = new Simulation({ world, antCount: 200, seed: 42 });
      // interleave to prove the runs share no hidden global state
      for (let t = 0; t < 300; t++) {
        a.step();
        b.step();
      }
      expect(a.stateHash()).toBe(b.stateHash());
      expect(a.metrics).toEqual(b.metrics);
    });
  }

  it('different seeds give different runs', () => {
    const a = new Simulation({ world: FORAGING_WORLD, antCount: 200, seed: 1 });
    const b = new Simulation({ world: FORAGING_WORLD, antCount: 200, seed: 2 });
    a.run(50);
    b.run(50);
    expect(a.stateHash()).not.toBe(b.stateHash());
  });

  it('clamps ant count to 50..1000', () => {
    expect(new Simulation({ world: FORAGING_WORLD, antCount: 5, seed: 1 }).ants.count).toBe(50);
    expect(new Simulation({ world: FORAGING_WORLD, antCount: 5000, seed: 1 }).ants.count).toBe(1000);
  });

  it('stream world: water enters at the top and leaves at the bottom', () => {
    const s = new Simulation({ world: STREAM_WORLD, antCount: 50, seed: 3 });
    s.run(1500);
    expect(s.metrics.waterSourced).toBeGreaterThan(0);
    expect(s.metrics.waterDrained).toBeGreaterThan(0);
  });
});
