import { describe, expect, it } from 'vitest';
import type { EngineInfo, LearningStats } from '../engine/engine';
import { brainChanges, brainLayoutMatches, buildDigest, pathways, type Snapshot } from './digest';

const info = {
  genomeLength: 207,
  hiddenCount: 12,
  inputNames: ['pheromone left', 'pheromone center', 'pheromone right', 'food smell', 'nest direction (side)', 'nest direction (ahead)', 'nest distance', 'carrying', 'nearby ants', 'water nearby', 'material nearby', 'wall height ahead', 'colony signal'],
  outputNames: ['turn', 'speed', 'release pheromone', 'pick up', 'drop', 'push'],
} as unknown as EngineInfo;

const genome = (seed: number) => {
  const g = new Float32Array(207);
  let x = seed;
  for (let i = 0; i < g.length; i++) {
    x = (x * 1103515245 + 12345) >>> 0;
    g[i] = (x / 2 ** 32 - 0.5) * 0.6;
  }
  return g;
};
const learning = (on: boolean, total = 0, updates = 0, travelled = 0): LearningStats => ({ on, totalReward: total, tickReward: 0, updates, lastStep: 0, travelled });
const stats = (o: Record<string, number>) => ({ antsAlive: 100, jobSearching: 80, jobCarrying: 20, jobBuilding: 0, jobResting: 0, ...o });

describe('colony report digest', () => {
  it('matches the engine brain layout', () => expect(brainLayoutMatches(info)).toBe(true));

  it('mirror symmetry: only side senses can steer', () => {
    const p = pathways(genome(3));
    // turn row: centre senses cancel between the halves; left/right pheromone are opposite
    for (const k of [1, 3, 5, 6, 7, 8, 9, 10, 11, 12]) expect(Math.abs(p[k])).toBeLessThan(1e-5);
    expect(p[0]).toBeCloseTo(-p[2], 5);
    // other actions: left and right pheromone act alike; the nest side cancels
    for (let o = 1; o < 6; o++) {
      expect(p[o * 13]).toBeCloseTo(p[o * 13 + 2], 5);
      expect(Math.abs(p[o * 13 + 4])).toBeLessThan(1e-5);
    }
  });

  it('reports rates per simulated minute and learning trends', () => {
    const a: Snapshot = { tick: 0, stats: stats({ foodPickedUp: 0, foodDelivered: 0 }), learning: learning(true), genome: genome(1) };
    const g2 = genome(1);
    g2[162 + 3 * 6] += 0.3; // memory -> pick up
    const b: Snapshot = { tick: 600, stats: stats({ foodPickedUp: 40, foodDelivered: 10, tick: 600 }), learning: learning(true, 200, 500, 1.5), genome: g2 };
    const d = buildDigest(a, b, null, info, { worldLabel: 'Foraging', brainKind: 'neural', brainLabel: 'net', signals: { pheromones: true, antSignals: true, colonySignal: true }, learnRate: 0.002, training: [] });
    const all = d.facts.join('\n');
    expect(all).toContain('Food picked up: 40.0 per simulated minute');
    expect(all).toContain('Deliveries per pick-up in this window: 25%');
    expect(all).toContain('Reward earned: 200 per 100 ants');
    expect(all).toContain('memory -> actions 100%');
    expect(all).toContain('inclined to "pick up"');
    expect(d.rates.rewardPer100).toBeCloseTo(200, 6);
  });

  it('says so when the weights did not move', () => {
    expect(brainChanges(genome(2), genome(2), info)).toEqual(['Brain weights did not change in this window.']);
  });
});
