import { describe, expect, it } from 'vitest';
import { actAll, createAnts, emptyMetrics, N_OUTPUTS, Out } from '../ants';
import { Carry, Material } from '../constants';
import { createWorld } from '../world';

/** A 10x3 strip with a nest at the left; one ant facing right (+x). */
function strip() {
  const w = createWorld(10, 3);
  w.nest[1 * 10 + 0] = 1;
  w.nests.push({ id: 1, x: 0.5, y: 1.5, radius: 1 });
  const ants = createAnts(1);
  ants.alive[0] = 1;
  ants.x[0] = 3.5;
  ants.y[0] = 1.5;
  ants.heading[0] = 0;
  return { w, ants };
}

function set(ants: ReturnType<typeof createAnts>, values: Partial<Record<keyof typeof Out, number>>) {
  ants.outputs.fill(0, 0, N_OUTPUTS);
  for (const [k, v] of Object.entries(values)) ants.outputs[Out[k as keyof typeof Out]] = v!;
}

describe('ant actions', () => {
  it('picks up food and only counts it as delivered when dropped in the nest', () => {
    const { w, ants } = strip();
    const m = emptyMetrics();
    w.food[1 * 10 + 3] = 1;
    set(ants, { PickUp: 1 });
    actAll(w, ants, m);
    expect(ants.carrying[0]).toBe(Carry.Food);
    expect(w.food[1 * 10 + 3]).toBe(0);

    set(ants, { Drop: 1 });
    actAll(w, ants, m);
    expect(m.foodDelivered).toBe(0); // dropped outside the nest: back on the ground
    expect(w.food[1 * 10 + 3]).toBe(1);

    set(ants, { PickUp: 1 });
    actAll(w, ants, m);
    ants.x[0] = 0.5;
    set(ants, { Drop: 1 });
    actAll(w, ants, m);
    expect(m.foodDelivered).toBe(1);
    expect(ants.carrying[0]).toBe(Carry.None);
  });

  it('drops material ahead and stacks it up to the limit', () => {
    const { w, ants } = strip();
    const m = emptyMetrics();
    for (let k = 0; k < 4; k++) {
      ants.carrying[0] = Carry.Pebble;
      set(ants, { Drop: 1 });
      actAll(w, ants, m);
    }
    expect(w.materialType[1 * 10 + 4]).toBe(Material.Pebble);
    expect(w.materialCount[1 * 10 + 4]).toBe(3);
    expect(w.materialCount[1 * 10 + 3]).toBe(1); // 4th unit fell where the ant stands
  });

  it('pushes material one cell forward', () => {
    const { w, ants } = strip();
    const m = emptyMetrics();
    w.materialType[1 * 10 + 4] = Material.Twig;
    w.materialCount[1 * 10 + 4] = 1;
    set(ants, { Push: 1 });
    actAll(w, ants, m);
    expect(w.materialCount[1 * 10 + 4]).toBe(0);
    expect(w.materialCount[1 * 10 + 5]).toBe(1);
    expect(m.materialPushed).toBe(1);
  });

  it('cannot walk into walls or deep water', () => {
    const { w, ants } = strip();
    const m = emptyMetrics();
    w.wall[1 * 10 + 4] = 1;
    set(ants, { Speed: 1 });
    for (let t = 0; t < 5; t++) actAll(w, ants, m);
    expect(Math.floor(ants.x[0])).toBe(3);
    w.wall[1 * 10 + 4] = 0;
    w.water[1 * 10 + 4] = 1;
    for (let t = 0; t < 5; t++) actAll(w, ants, m);
    expect(Math.floor(ants.x[0])).toBe(3);
    expect(m.blockedMoves).toBeGreaterThan(0);
  });
});
