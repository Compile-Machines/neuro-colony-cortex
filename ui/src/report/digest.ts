/**
 * Turns two snapshots of the live run into plain measured facts. The local AI only words
 * these facts; every number in a report comes from here, never from the model.
 */
import { JOB_NAMES, TICKS_PER_SECOND } from '../engine/constants';
import { BRAIN_LAYOUT, type EngineInfo, type LearningStats } from '../engine/engine';

export interface Snapshot {
  tick: number;
  stats: Record<string, number>;
  learning: LearningStats;
  /** The shared colony brain's genes at this moment (null without a neural brain). */
  genome: Float32Array | null;
}

export interface ReportContext {
  worldLabel: string;
  brainKind: 'neural' | 'random' | 'instinct';
  brainLabel: string;
  signals: { pheromones: boolean; antSignals: boolean; colonySignal: boolean };
  learnRate: number;
  /** Lines about the underground nest and its queen, already worded (empty when it is off). */
  nest?: string[];
  /** Lines about background training (pretraining, evolution), already worded. */
  training: string[];
}

/** Window rates kept so the next report can say what changed. */
export interface Rates {
  picked: number;
  delivered: number;
  dropped: number;
  blockedPerAnt: number;
  materialPicked: number;
  rewardPer100: number | null;
}

export interface Digest {
  fromTick: number;
  toTick: number;
  facts: string[];
  rates: Rates;
}

// ---- Brain layout (mirrors engine/src/brain/network/layout.rs; checked against EngineInfo before use) ----
const { nI: N_IN, nM: N_H, nA: N_A, nO: N_OUT } = BRAIN_LAYOUT;
const PAIRS = N_A / 2;
const HALF = N_H / 2;
const G_W_IN = 0;
const G_W_REC = G_W_IN + HALF * N_IN;
const G_B_H = G_W_REC + HALF * N_H;
const G_TAU = G_B_H + HALF;
const G_W_OUT = G_TAU + HALF;
const G_B_OUT = G_W_OUT + N_OUT * HALF;
const G_A_IN = G_B_OUT + N_OUT - 1;
const G_A_B = G_A_IN + PAIRS * N_H;
const G_A_OUT = G_A_B + PAIRS;
const G_A_GATE = G_A_OUT + PAIRS * N_OUT;
const GENOME_LEN = G_A_GATE + PAIRS + 4;
/** Mirror of each input for the right half: [index it swaps with, sign] (layout.rs MIRROR_IN). */
const SIDE_SENSES = [4, 13]; // directions to one side: their sign flips
/** Left and right twins among the senses, and what each pair feels. */
const TWINS: [number, number, string][] = [[0, 2, 'pheromone'], [20, 21, 'obstacle'], [22, 23, 'food smell'], [24, 25, 'ants'], [26, 27, 'material']];
const SWAPPED: Record<number, number> = Object.fromEntries(TWINS.flatMap(([l, r]) => [[l, r], [r, l]]));
const MIRROR_IN = Array.from({ length: N_IN }, (_, i): [number, number] => [SWAPPED[i] ?? i, SIDE_SENSES.includes(i) ? -1 : 1]);
const TURN = 0;
const PHER_RIGHT = 2, NEST_SIDE = 4, HUNGER_SIDE = 13, OBSTACLE_RIGHT = 21, FOOD_RIGHT = 23;

export function brainLayoutMatches(info: EngineInfo): boolean {
  return info.genomeLength === GENOME_LEN && info.inputNames.length === N_IN && info.outputNames.length === N_OUT && info.memoryCount === N_H && info.assocCount === N_A;
}

/** Full two-sided input and output weights from a left-half genome (layout.rs `ties`). `wout` is all a
 *  memory neuron does to an action, directly and through the association neurons. */
export function expand(g: ArrayLike<number>): { win: Float32Array; wout: Float32Array; bout: Float32Array } {
  const win = new Float32Array(N_H * N_IN);
  const wout = new Float32Array(N_OUT * N_H);
  const bout = new Float32Array(N_OUT);
  for (let j = 0; j < HALF; j++) {
    const r = j + HALF;
    for (let k = 0; k < N_IN; k++) {
      const v = g[G_W_IN + j * N_IN + k];
      win[j * N_IN + k] = v;
      const [mk, sign] = MIRROR_IN[k];
      win[r * N_IN + mk] = v * sign;
    }
    for (let o = 0; o < N_OUT; o++) {
      const v = g[G_W_OUT + o * HALF + j];
      wout[o * N_H + j] = v;
      wout[o * N_H + r] = o === TURN ? -v : v;
    }
  }
  for (let p = 0; p < PAIRS; p++) {
    if (!(g[G_A_GATE + p] > 0)) continue;
    for (let o = 0; o < N_OUT; o++) {
      const say = g[G_A_OUT + p * N_OUT + o];
      for (let k = 0; k < N_H; k++) {
        const through = say * g[G_A_IN + p * N_H + k];
        wout[o * N_H + k] += through;
        wout[o * N_H + ((k + HALF) % N_H)] += o === TURN ? -through : through;
      }
    }
  }
  for (let o = 1; o < N_OUT; o++) bout[o] = g[G_B_OUT + o - 1];
  return { win, wout, bout };
}

/**
 * Direct sense-to-action pathway strengths: output weights times input weights through the
 * memory neurons. A linear estimate (ignores the tanh bend and the memory loop), so it shows
 * tendencies, not exact behaviour.
 */
export function pathways(g: ArrayLike<number>): Float32Array {
  const { win, wout } = expand(g);
  const p = new Float32Array(N_OUT * N_IN);
  for (let o = 0; o < N_OUT; o++)
    for (let k = 0; k < N_IN; k++) {
      let s = 0;
      for (let h = 0; h < N_H; h++) s += wout[o * N_H + h] * win[h * N_IN + k];
      p[o * N_IN + k] = s;
    }
  return p;
}

interface PathChange {
  text: string;
  before: number;
  after: number;
}

/** The pathways that mean something, worded for people. */
function namedPathways(p: Float32Array, info: EngineInfo): { key: string; value: number; name: string; meaning: string }[] {
  const out: { key: string; value: number; name: string; meaning: string }[] = [
    // Turning is left minus right, so only side-to-side senses can steer.
    { key: 't-ph', value: p[TURN * N_IN + PHER_RIGHT], name: 'turning toward the stronger pheromone side', meaning: '' },
    { key: 't-food', value: p[TURN * N_IN + FOOD_RIGHT], name: 'turning toward the stronger food smell', meaning: '' },
    { key: 't-nest', value: p[TURN * N_IN + NEST_SIDE], name: 'turning toward the nest', meaning: '' },
    { key: 't-hunger', value: p[TURN * N_IN + HUNGER_SIDE], name: 'turning toward ' + (info.inputNames[HUNGER_SIDE] ?? 'hunger in the nest'), meaning: '' },
    { key: 't-wall', value: -p[TURN * N_IN + OBSTACLE_RIGHT], name: 'turning away from an obstacle', meaning: '' },
  ];
  for (let o = 1; o < N_OUT; o++) {
    for (let k = 0; k < N_IN; k++) {
      if (TWINS.some(([, r]) => r === k) || SIDE_SENSES.includes(k)) continue; // mirror twins; sides cancel out
      const twin = TWINS.find(([l]) => l === k);
      const sense = twin ? `${twin[2]} on either side` : info.inputNames[k];
      out.push({ key: `${o}-${k}`, value: p[o * N_IN + k], name: sense, meaning: info.outputNames[o] });
    }
  }
  return out;
}

const perMin = (d: number, ticks: number) => (d / Math.max(1, ticks)) * TICKS_PER_SECOND * 60;
const f1 = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1));
const f2 = (v: number) => (v >= 0 ? '+' : '') + v.toFixed(2);
const pct = (v: number) => `${Math.round(v * 100)}%`;
export const simTime = (tick: number) => {
  const s = Math.floor(tick / TICKS_PER_SECOND);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};

/** "up from 3.0" / "down from 3.0" / "about the same", compared with the previous window. */
function trend(now: number, before: number | null | undefined): string {
  if (before === null || before === undefined) return '';
  const base = Math.max(Math.abs(before), 0.5);
  const rel = (now - before) / base;
  if (Math.abs(rel) < 0.1) return ' (about the same as the window before)';
  return ` (${now > before ? 'up' : 'down'} from ${f1(before)} in the window before)`;
}

export function buildDigest(prev: Snapshot, cur: Snapshot, prevRates: Rates | null, info: EngineInfo, ctx: ReportContext): Digest {
  const span = cur.tick - prev.tick;
  const d = (k: string) => (cur.stats[k] ?? 0) - (prev.stats[k] ?? 0);
  const alive = cur.stats.antsAlive ?? 0;
  const facts: string[] = [];

  facts.push(`Window: simulated time ${simTime(prev.tick)} to ${simTime(cur.tick)} (${(span / TICKS_PER_SECOND).toFixed(0)} simulated seconds).`);
  facts.push(`World: ${ctx.worldLabel}. Ants alive: ${alive}.`);
  facts.push(`Brain: ${ctx.brainLabel}.`);
  if (ctx.brainKind === 'instinct') facts.push('These ants follow fixed hand-written rules (the demonstrator); nothing is learning.');
  if (ctx.brainKind === 'random') facts.push('These ants have no brain: random actions, the baseline.');
  const off = [!ctx.signals.pheromones && 'pheromones', !ctx.signals.antSignals && 'ant-to-ant signals', !ctx.signals.colonySignal && 'the colony signal'].filter(Boolean);
  if (off.length) facts.push(`Switched off by the user: ${off.join(', ')}.`);

  // ---- Behaviour ----
  const rates: Rates = {
    picked: perMin(d('foodPickedUp'), span),
    delivered: perMin(d('foodDelivered'), span),
    dropped: perMin(d('foodDropped'), span),
    blockedPerAnt: perMin(d('blockedMoves'), span) / Math.max(1, alive),
    materialPicked: perMin(d('materialPickedUp'), span),
    rewardPer100: null,
  };
  facts.push(`Food picked up: ${f1(rates.picked)} per simulated minute${trend(rates.picked, prevRates?.picked)}.`);
  facts.push(`Food delivered to the nest: ${f1(rates.delivered)} per simulated minute${trend(rates.delivered, prevRates?.delivered)}.`);
  if (d('foodPickedUp') > 0) facts.push(`Deliveries per pick-up in this window: ${pct(Math.min(1, d('foodDelivered') / d('foodPickedUp')))}.`);
  if (rates.dropped > 0 || (prevRates?.dropped ?? 0) > 0)
    facts.push(`Food dropped outside the nest: ${f1(rates.dropped)} per simulated minute${trend(rates.dropped, prevRates?.dropped)}.`);
  facts.push(`Bumps into walls, ants or obstacles: ${f1(rates.blockedPerAnt)} per ant per simulated minute${trend(rates.blockedPerAnt, prevRates?.blockedPerAnt)}.`);
  const mat = [d('materialPickedUp'), d('materialDropped'), d('materialPushed')];
  if (mat.some((v) => v > 0))
    facts.push(`Building material: ${f1(perMin(mat[0], span))} picked up, ${f1(perMin(mat[1], span))} put down, ${f1(perMin(mat[2], span))} pushed per simulated minute.`);
  const jobKeys = ['jobSearching', 'jobCarrying', 'jobBuilding', 'jobResting'];
  facts.push(`Share of ants in each job right now: ${JOB_NAMES.map((n, j) => `${n} ${pct((cur.stats[jobKeys[j]] ?? 0) / Math.max(1, alive))}`).join(', ')}.`);
  facts.push(`Food left on the ground: ${cur.stats.foodOnGround ?? 0} (was ${prev.stats.foodOnGround ?? 0}).`);
  if ((cur.stats.waterStored ?? 0) > 1) facts.push(`Standing water: ${f1(cur.stats.waterStored)} (was ${f1(prev.stats.waterStored ?? 0)}).`);
  if (ctx.brainKind === 'neural')
    facts.push(`Colony brain: ${cur.stats.links ?? 0} temporary links between ants, ${cur.stats.firing ?? 0} colony neurons firing now, colony signal ${(cur.stats.colonySignal ?? 0).toFixed(3)}.`);

  facts.push(...(ctx.nest ?? []));

  // ---- Learning during life ----
  if (cur.learning.on && prev.learning.on) {
    const reward = cur.learning.totalReward - prev.learning.totalReward;
    rates.rewardPer100 = perMin(reward, span) / Math.max(1, alive / 100);
    facts.push(`Learning during life is ON (rate ${ctx.learnRate}). Each ant updates its own brain from its own rewards.`);
    facts.push(`Reward earned: ${f1(rates.rewardPer100)} per 100 ants per simulated minute${trend(rates.rewardPer100, prevRates?.rewardPer100)}.`);
    facts.push(`Weight updates in this window: ${cur.learning.updates - prev.learning.updates}; total weight movement ${(cur.learning.travelled - prev.learning.travelled).toFixed(3)}.`);
    facts.push(`New neurons grown by ants in this window: ${cur.learning.grown - prev.learning.grown} (${cur.learning.grown} since learning started).`);
  } else if (cur.learning.on) {
    facts.push('Learning during life was just switched ON; its effect shows from the next report.');
  } else if (ctx.brainKind === 'neural') {
    facts.push('Learning during life is OFF: the brain is fixed, so behaviour changes come from the world, not from learning.');
  }

  // ---- What the brain is changing ----
  if (prev.genome && cur.genome && brainLayoutMatches(info) && prev.genome.length === cur.genome.length) {
    facts.push(...brainChanges(prev.genome, cur.genome, info));
  }

  facts.push(...ctx.training);
  return { fromTick: prev.tick, toTick: cur.tick, facts, rates };
}

/** Which parts of the shared brain moved, and which sense-to-action pathways changed most. */
export function brainChanges(a: Float32Array, b: Float32Array, info: EngineInfo): string[] {
  const groups: [string, number, number][] = [
    ['senses -> memory', G_W_IN, G_W_REC],
    ['memory -> memory (short-term memory loop)', G_W_REC, G_B_H],
    ['memory neuron biases and time constants', G_B_H, G_W_OUT],
    ['memory -> actions', G_W_OUT, G_A_IN],
    ['association neurons', G_A_IN, G_A_GATE],
  ];
  const sizes = groups.map(([, s, e]) => {
    let t = 0;
    for (let i = s; i < e; i++) t += (b[i] - a[i]) ** 2;
    return Math.sqrt(t);
  });
  const total = sizes.reduce((s, v) => s + v, 0);
  if (total < 1e-4) return ['Brain weights did not change in this window.'];

  const facts: string[] = [];
  facts.push(
    `Where the weights moved: ${groups.map(([n], i) => `${n} ${pct(sizes[i] / total)}`).join(', ')}.`,
  );

  const pa = namedPathways(pathways(a), info);
  const pb = namedPathways(pathways(b), info);
  const changes: PathChange[] = pa
    .map((x, i) => ({ x, y: pb[i] }))
    .filter(({ x, y }) => Math.abs(y.value - x.value) >= 0.02)
    .sort((p, q) => Math.abs(q.y.value - q.x.value) - Math.abs(p.y.value - p.x.value))
    .slice(0, 5)
    .map(({ x, y }) => {
      const up = y.value > x.value;
      const nums = `(pathway ${f2(y.value - x.value)}, now ${f2(y.value)})`;
      // Worded with the direction spelled out, so the narrator cannot flip it.
      const text = y.key.startsWith('t-')
        ? `${y.name[0].toUpperCase()}${y.name.slice(1)} got ${up ? 'STRONGER' : 'WEAKER'} ${nums}.`
        : `When "${y.name}" is high, ants became ${up ? 'MORE' : 'LESS'} inclined to "${y.meaning}" ${nums}.`;
      return { text, before: x.value, after: y.value };
    });
  if (changes.length) {
    facts.push('Sense-to-action pathways that changed most (rough linear estimate from the weights):');
    for (const c of changes) facts.push(`  - ${c.text}`);
  } else {
    facts.push('No sense-to-action pathway changed noticeably (all changes under 0.02): the weights only drifted slightly.');
  }

  const { bout: ba } = expand(a);
  const { bout: bb } = expand(b);
  const urges: string[] = [];
  for (let o = 1; o < N_OUT; o++) {
    const dv = bb[o] - ba[o];
    if (Math.abs(dv) >= 0.02) urges.push(`"${info.outputNames[o]}" ${f2(dv)}`);
  }
  if (urges.length) facts.push(`Baseline urge to act regardless of senses (output biases) changed: ${urges.join(', ')}.`);
  return facts;
}
