import { describe, expect, it } from 'vitest';
import { Material } from '../constants';
import { Rng } from '../rng';
import { stepWater, type WaterParams } from '../water';
import { createWorld, sumArray, type World } from '../world';

const CLOSED: WaterParams = { flowRate: 0.2, drainRate: 0, evaporation: 0 };

function run(w: World, ticks: number, p = CLOSED) {
  for (let t = 0; t < ticks; t++) stepWater(w, p);
}

/** Water on the left half of a flat box, a barrier column at x = bx, measure what reaches the right. */
function barrierBox(fill: (w: World, x: number, y: number, i: number) => void): World {
  const W = 20, H = 10, bx = 10;
  const w = createWorld(W, H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (x < bx) w.water[i] = 1;
      if (x === bx) fill(w, x, y, i);
    }
  }
  return w;
}

function rightSide(w: World): number {
  let s = 0;
  for (let y = 0; y < w.height; y++) for (let x = 11; x < w.width; x++) s += w.water[y * w.width + x];
  return s;
}

describe('water', () => {
  it('conserves total water when there are no sources, drains or evaporation', () => {
    const rng = new Rng(7);
    const w = createWorld(40, 30);
    for (let i = 0; i < w.size; i++) {
      w.elevation[i] = rng.next() * 2;
      w.water[i] = rng.next() < 0.3 ? rng.next() : 0;
      if (rng.next() < 0.05) w.wall[i] = 1;
      if (rng.next() < 0.1) { w.materialType[i] = Material.Twig; w.materialCount[i] = 1 + rng.int(3); }
    }
    for (let i = 0; i < w.size; i++) if (w.wall[i]) w.water[i] = 0;
    const before = sumArray(w.water);
    run(w, 500);
    expect(sumArray(w.water)).toBeCloseTo(before, 2);
    for (let i = 0; i < w.size; i++) expect(w.water[i]).toBeGreaterThanOrEqual(0);
  });

  it('flows downhill', () => {
    const w = createWorld(10, 40);
    for (let y = 0; y < 40; y++) for (let x = 0; x < 10; x++) w.elevation[y * 10 + x] = (40 - y) * 0.1;
    for (let x = 0; x < 10; x++) w.water[x] = 1; // top row (highest)
    run(w, 400);
    let top = 0, bottom = 0;
    for (let y = 0; y < 40; y++) for (let x = 0; x < 10; x++) (y < 20 ? (top += w.water[y * 10 + x]) : (bottom += w.water[y * 10 + x]));
    expect(bottom).toBeGreaterThan(top * 5);
  });

  it('stays still when the surface is already level', () => {
    const w = createWorld(12, 12);
    w.water.fill(0.5);
    run(w, 50);
    for (let i = 0; i < w.size; i++) expect(w.water[i]).toBeCloseTo(0.5, 6);
  });

  it('is completely blocked by a wall', () => {
    const w = barrierBox((w, _x, _y, i) => { w.wall[i] = 1; });
    run(w, 1000);
    expect(rightSide(w)).toBe(0);
  });

  it('leaks through material: open gap > twigs > pebbles > wall', () => {
    const open = barrierBox(() => {});
    const twig = barrierBox((w, _x, _y, i) => { w.materialType[i] = Material.Twig; w.materialCount[i] = 1; });
    const pebble = barrierBox((w, _x, _y, i) => { w.materialType[i] = Material.Pebble; w.materialCount[i] = 1; });
    const stacked = barrierBox((w, _x, _y, i) => { w.materialType[i] = Material.Pebble; w.materialCount[i] = 3; });
    for (const w of [open, twig, pebble, stacked]) run(w, 60);
    const [o, t, p, s] = [open, twig, pebble, stacked].map(rightSide);
    expect(o).toBeGreaterThan(t);
    expect(t).toBeGreaterThan(p);
    expect(p).toBeGreaterThan(s);
    expect(s).toBeGreaterThan(0); // even stacked pebbles leak a little
  });

  it('leaks much faster through a gap in a barrier', () => {
    const full = barrierBox((w, _x, _y, i) => { w.materialType[i] = Material.Pebble; w.materialCount[i] = 3; });
    const gapped = barrierBox((w, _x, y, i) => { if (y !== 5) { w.materialType[i] = Material.Pebble; w.materialCount[i] = 3; } });
    run(full, 100);
    run(gapped, 100);
    expect(rightSide(gapped)).toBeGreaterThan(rightSide(full) * 20);
  });

  it('adds water at sources and removes it at drains', () => {
    const w = createWorld(5, 20);
    for (let y = 0; y < 20; y++) for (let x = 0; x < 5; x++) w.elevation[y * 5 + x] = (20 - y) * 0.05;
    w.waterSources = Int32Array.from([2]);
    w.waterSourceRate = 0.1;
    for (let x = 0; x < 5; x++) w.waterDrain[19 * 5 + x] = 1;
    let sourced = 0, drained = 0;
    for (let t = 0; t < 2000; t++) {
      const s = stepWater(w, { flowRate: 0.2, drainRate: 0.5, evaporation: 0 });
      sourced += s.sourced;
      drained += s.drained;
    }
    expect(sourced).toBeCloseTo(200, 3);
    // Mass balance: what came in = what is still there + what left.
    expect(sumArray(w.water) + drained).toBeCloseTo(sourced, 1);
    expect(drained).toBeGreaterThan(sourced * 0.7);
  });
});
