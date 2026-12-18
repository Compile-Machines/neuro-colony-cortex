import { describe, expect, it } from 'vitest';
import { diffuseField } from '../pheromone';
import { createWorld, sumArray } from '../world';

describe('pheromone field', () => {
  it('spreads without losing mass when evaporation is off', () => {
    const w = createWorld(21, 21);
    w.pheromone[10 * 21 + 10] = 100;
    for (let t = 0; t < 50; t++) diffuseField(w, w.pheromone, { diffusion: 0.2, evaporation: 0 });
    // tiny values below the cut-off are dropped, so allow a small loss
    expect(sumArray(w.pheromone)).toBeGreaterThan(99);
    expect(w.pheromone[10 * 21 + 12]).toBeGreaterThan(0);
    expect(w.pheromone[10 * 21 + 10]).toBeLessThan(100);
  });

  it('evaporates over time', () => {
    const w = createWorld(10, 10);
    w.pheromone.fill(5);
    for (let t = 0; t < 100; t++) diffuseField(w, w.pheromone, { diffusion: 0.1, evaporation: 0.02 });
    expect(sumArray(w.pheromone)).toBeCloseTo(500 * 0.98 ** 100, 0);
  });

  it('does not pass through walls', () => {
    const w = createWorld(10, 5);
    for (let y = 0; y < 5; y++) w.wall[y * 10 + 5] = 1;
    w.pheromone[2 * 10 + 2] = 50;
    for (let t = 0; t < 200; t++) diffuseField(w, w.pheromone, { diffusion: 0.3, evaporation: 0 });
    for (let y = 0; y < 5; y++) for (let x = 5; x < 10; x++) expect(w.pheromone[y * 10 + x]).toBe(0);
  });
});
