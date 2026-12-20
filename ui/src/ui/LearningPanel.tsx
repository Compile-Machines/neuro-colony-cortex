import { useEffect, useRef, useState } from 'react';
import type { WorldConfig } from '../engine/engine';
import type { LiveFrame } from '../workers/protocol';
import { btn, btnPrimary, Panel, Row, Segmented, Toggle } from './controls';
import { LineChart } from './LineChart';
import { COLONY_BRAIN, type BrainRecord, type useTraining } from './useTraining';

type Training = ReturnType<typeof useTraining>;

const RATES = [
  { value: '0.0003', label: 'Slow' },
  { value: '0.001', label: 'Normal' },
  { value: '0.003', label: 'Fast' },
];

/** Reward numbers of the foraging lesson (engine/src/learning/lifetime/rewards.rs Rewards::foraging). */
const REWARD_TABLE: [string, string][] = [
  ['pick up food', '+1'],
  ['deliver food to the nest', '+5'],
  ['drop food outside the nest', '-1'],
  ['put food down where a hungry queen or larva eats it', '+5'],
  ['pick up building material', '-0.1'],
  ['stand in water (per tick)', '-0.01'],
  ['bump into something (per tick)', '-0.005'],
];

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
const sd = (a: number[]) => {
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) * (v - m), 0) / Math.max(1, a.length));
};

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <div className="border-t border-line pt-4 first:border-t-0 first:pt-0">
      <h3 className="mb-1.5 flex items-baseline gap-2 text-[13px] font-semibold">
        <span className="text-muted tabular-nums">{n}.</span>
        {title}
      </h3>
      {children}
    </div>
  );
}

function Progress({ value, label }: { value: number; label: string }) {
  return (
    <div className="my-1.5" role="progressbar" aria-label={label} aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div className="h-1 overflow-hidden rounded-full bg-sunken">
        <div className="h-full bg-accent transition-[width]" style={{ width: `${Math.min(100, value * 100)}%` }} />
      </div>
    </div>
  );
}

export function LearningPanel({
  t,
  frame,
  brainKind,
  seed,
  world,
  learnOn,
  learnRate,
  setLearn,
  loadBrain,
  watchDemonstrator,
  sandboxBrain,
}: {
  t: Training;
  frame: LiveFrame | null;
  brainKind: 'neural' | 'random' | 'instinct';
  seed: number;
  world: WorldConfig | null;
  learnOn: boolean;
  learnRate: number;
  setLearn: (on: boolean, rate: number) => void;
  loadBrain: (b: BrainRecord | null) => void;
  watchDemonstrator: () => void;
  sandboxBrain: () => Promise<BrainRecord | null>;
}) {
  // ---- reward per simulated minute while learning, from real reward totals ----
  const [rewardHistory, setRewardHistory] = useState<number[]>([]);
  const mark = useRef<{ tick: number; total: number } | null>(null);
  const l = frame?.learning;
  const tick = frame?.stats.tick ?? 0;
  useEffect(() => {
    if (!l?.on) {
      mark.current = null;
      return;
    }
    if (!mark.current || tick < mark.current.tick) {
      mark.current = { tick, total: l.totalReward };
      return;
    }
    const span = tick - mark.current.tick;
    if (span >= 300) {
      // Reward over the last 30 simulated seconds, per simulated minute.
      const perMin = ((l.totalReward - mark.current.total) / span) * 600;
      setRewardHistory((h) => [...h.slice(-119), perMin]);
      mark.current = { tick, total: l.totalReward };
    }
  }, [tick, l?.on, l?.totalReward]);

  const [evoBase, setEvoBase] = useState<'colony' | 'pretrained' | 'sandbox' | 'random'>('colony');
  const [pop, setPop] = useState('32');
  const [worlds, setWorlds] = useState('2');
  const [life, setLife] = useState('1500');
  const [evoLearn, setEvoLearn] = useState(false);
  const [maxGen, setMaxGen] = useState(100);

  const pre = t.pretrain;
  const last = pre.report?.history[pre.report.history.length - 1];
  const evo = t.evolution;
  const neural = brainKind === 'neural';

  const startEvo = async () => {
    if (!world) return;
    let base: { label: string; genome: number[] | null } = { label: 'random brains', genome: null };
    if (evoBase === 'colony') base = { label: COLONY_BRAIN.label, genome: COLONY_BRAIN.genome };
    if (evoBase === 'pretrained' && t.pretrained) base = { label: 'pretrained brain', genome: t.pretrained.genome };
    if (evoBase === 'sandbox') {
      const b = await sandboxBrain();
      if (b) base = { label: `sandbox brain (${b.label})`, genome: b.genome };
    }
    setRewardHistory([]);
    t.startEvolution({
      world,
      seed,
      population: Number(pop),
      worldsPerEval: Number(worlds),
      ticks: Number(life),
      antCount: 100,
      learnInLife: evoLearn,
      base,
      maxGenerations: maxGen,
    });
  };

  const compare = async () => {
    if (!world) return;
    const sb = neural ? await sandboxBrain() : null;
    t.runCompare({ seed, world, worlds: 4, ticks: 1500, antCount: 100, sandbox: sb && { ...sb, label: `sandbox now: ${sb.label}` } });
  };

  const history = evo.history;
  const done = history.length;

  return (
    <Panel title="Machine learning">
      <p className="mb-4 text-xs text-muted">
        Three kinds of learning, written from scratch. The ants are never told what to do: they only change their own network weights.
      </p>
      <div className="space-y-4">
        <Step n={1} title="Supervised: learn ant instincts">
          <p className="text-xs text-muted">
            A hand-written demonstrator (wander, follow trails, carry food home, lay a trail) produces teaching data. The network learns to
            imitate it by backpropagation through time, with DAgger so it also learns to recover from its own mistakes.
          </p>
          <div className="mt-3 flex flex-wrap gap-1.5">
            {pre.status === 'running' ? (
              <button className={btn} onClick={t.cancelPretrain}>Cancel</button>
            ) : (
              <button className={t.pretrained ? btn : btnPrimary} onClick={() => t.startPretrain(seed)}>{t.pretrained ? 'Pretrain again' : 'Pretrain'}</button>
            )}
            {t.pretrained && <button className={btnPrimary} onClick={() => loadBrain(t.pretrained)}>Use in sandbox</button>}
            <button className={btn} onClick={watchDemonstrator} title="Run the hand-written rules themselves (not a network)">
              Watch demonstrator
            </button>
          </div>
          {pre.status === 'running' && <Progress value={pre.report ? pre.report.done / pre.report.total : 0} label="Pretraining progress" />}
          {pre.status === 'error' && <p className="mt-1 text-xs text-danger">Pretraining failed: {pre.error}</p>}
          {pre.report && pre.report.history.length > 0 && (
            <div className="mt-2">
              <LineChart
                xLabel="epoch"
                yLabel="loss"
                describe={`Imitation loss per epoch: training ${last?.train.loss.toFixed(3)}, held-out ${last?.heldOut.loss.toFixed(3)}`}
                series={[
                  { name: 'training loss', color: 'var(--color-accent)', values: pre.report.history.map((h) => h.train.loss) },
                  { name: 'held-out loss', color: 'var(--color-data-second)', values: pre.report.history.map((h) => h.heldOut.loss), dashed: true },
                ]}
              />
              {last && (
                <>
                  <Row label="Agrees with demonstrator (held out)" value={pct(last.heldOut.actionAgreement)} />
                  <Row label="Turn error (held out)" value={last.heldOut.turnError.toFixed(3)} />
                  <Row label="Teaching samples" value={pre.report.trainSamples.toLocaleString()} />
                  <Row label="Demonstrator drove (this round)" value={pct(last.demoFraction)} />
                </>
              )}
            </div>
          )}
        </Step>

        <Step n={2} title="Reinforcement: learn from experience">
          <p className="text-xs text-muted">
            While living, every ant's neurons are slightly noisy. When an ant runs into a reward or a penalty, its own brain shifts its
            weights toward whatever noise came just before (reward-modulated node perturbation). An ant whose rewards keep surprising it
            also grows new neurons.
          </p>
          <div className="mt-2">
            <Toggle
              label="Learn while living (sandbox)"
              checked={learnOn && neural}
              onChange={(v) => setLearn(v, learnRate)}
              hint={neural ? 'Rings flash green on a reward, red on a penalty' : 'Needs "Neural network" ant brains'}
            />
            <div className="mt-2 flex items-center gap-3">
              <span className="w-20 shrink-0 text-[13px] text-muted">Rate</span>
              <div className="flex-1">
                <Segmented label="Learning rate" value={String(learnRate)} options={RATES} onChange={(v) => setLearn(learnOn, Number(v))} />
              </div>
            </div>
          </div>
          {l?.on && (
            <div className="mt-2">
              <LineChart
                xLabel="every 30 sim s"
                yLabel="reward/min"
                describe={`Colony reward per simulated minute while learning, latest ${rewardHistory.at(-1)?.toFixed(1) ?? 'none'}`}
                series={[{ name: 'colony reward per sim minute', color: 'var(--color-accent)', values: rewardHistory }]}
              />
              <Row label="Total reward" value={l.totalReward.toFixed(1)} />
              <Row label="Weight updates" value={l.updates.toLocaleString()} />
              <Row label="Total weight change" value={l.travelled.toFixed(3)} />
              <Row label="Neurons grown" value={l.grown.toLocaleString()} />
            </div>
          )}
          <details className="mt-2 text-xs">
            <summary className="cursor-pointer text-muted">Rewards (foraging lesson)</summary>
            <table className="mt-1 w-full">
              <tbody>
                {REWARD_TABLE.map(([k, v]) => (
                  <tr key={k}>
                    <td className="py-0.5 text-muted">{k}</td>
                    <td className="pl-3 text-right tabular-nums">{v}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-1 text-muted">Dropping food outside the nest costs what picking it up earned, so the ants cannot farm the pick-up reward.</p>
          </details>
        </Step>

        <Step n={3} title="Evolution: over generations">
          <p className="text-xs text-muted">
            A population of colony brains, each tested in the same seeded training worlds and scored by the lesson's
            rewards and by how many young they raise. Best ones survive; the rest come from crossover and mutation. Runs on {t.workers || 'several'} background workers.
          </p>
          {evo.status === 'idle' && !t.savedEvolution && (
            <div className="mt-3 space-y-3">
              <div className="space-y-1.5">
                <span className="block text-[13px] text-muted">Start from</span>
                <div>
                <Segmented
                  label="Start from"
                  value={evoBase}
                  onChange={setEvoBase}
                  options={[
                    { value: 'colony', label: 'Colony', title: COLONY_BRAIN.detail },
                    { value: 'pretrained', label: 'Pretrained', title: t.pretrained ? '' : 'Pretrain first, or it starts from random' },
                    { value: 'sandbox', label: 'Sandbox brain', title: 'The brain running in the sandbox now, including anything it learned' },
                    { value: 'random', label: 'Random' },
                  ]}
                />
                </div>
              </div>
              <div className="space-y-1.5">
                <span className="block text-[13px] text-muted">Colonies</span>
                <div>
                <Segmented label="Population" value={pop} onChange={setPop} options={['16', '32', '64'].map((v) => ({ value: v, label: v }))} />
                </div>
              </div>
              <div className="space-y-1.5">
                <span className="block text-[13px] text-muted">Worlds each</span>
                <div>
                <Segmented label="Worlds per test" value={worlds} onChange={setWorlds} options={['1', '2', '3'].map((v) => ({ value: v, label: v }))} />
                </div>
              </div>
              <div className="space-y-1.5">
                <span className="block text-[13px] text-muted">Life</span>
                <div>
                <Segmented
                  label="Life length"
                  value={life}
                  onChange={setLife}
                  options={[
                    { value: '600', label: '60 s' },
                    { value: '1500', label: '150 s' },
                    { value: '3000', label: '300 s' },
                  ]}
                />
                </div>
              </div>
              <Toggle label="Also learn during each life" checked={evoLearn} onChange={setEvoLearn} hint="Evolution then selects brains that learn well" />
              <label className="flex items-center gap-3 text-[13px]">
                <span className="w-20 shrink-0 text-muted">Stop after</span>
                <input
                  type="number"
                  min={1}
                  max={5000}
                  value={maxGen}
                  onChange={(e) => {
                    const v = Math.max(1, Math.floor(Number(e.target.value) || 1));
                    setMaxGen(v);
                    t.setMaxGenerations(v);
                  }}
                  className="w-20 rounded-md border border-line bg-sunken px-2.5 py-1 tabular-nums hover:border-line-strong"
                />
                <span className="text-muted">generations</span>
              </label>
            </div>
          )}
          <div className="mt-3 flex flex-wrap gap-1.5">
            {evo.status === 'idle' && !t.savedEvolution && <button className={btnPrimary} onClick={startEvo} disabled={!world}>Start evolution</button>}
            {evo.status === 'idle' && t.savedEvolution && (
              <>
                <button className={btnPrimary} onClick={() => t.resumeEvolution()}>Resume saved run</button>
                <button className={btn} onClick={t.resetEvolution}>Discard it</button>
              </>
            )}
            {evo.status === 'running' && <button className={btn} onClick={t.pauseEvolution}>Pause</button>}
            {evo.status === 'pausing' && <button className={btn} disabled>Pausing after this generation</button>}
            {(evo.status === 'paused' || evo.status === 'done') && (
              <button className={btn} onClick={() => t.resumeEvolution(evo.status === 'done' ? done + 50 : undefined)}>
                {evo.status === 'done' ? 'Continue 50 more' : 'Resume'}
              </button>
            )}
            {evo.status !== 'idle' && <button className={btn} onClick={t.resetEvolution}>Reset</button>}
            {t.evolved && <button className={btn} onClick={() => loadBrain(t.evolved)}>Use best in sandbox</button>}
          </div>
          {evo.status !== 'idle' && (
            <div className="mt-2">
              <Progress value={done / Math.max(1, evo.maxGenerations)} label="Evolution progress" />
              <Row label="Generation" value={`${done} / ${evo.maxGenerations}`} />
              <Row label="Speed (measured)" value={evo.gensPerMin > 0 ? `${evo.gensPerMin.toFixed(1)} gen/min` : 'measuring'} />
              <Row label="Time left" value={evo.etaMinutes === null ? 'measuring' : evo.etaMinutes < 1 ? '< 1 min' : `${evo.etaMinutes.toFixed(0)} min`} />
              <Row label="Started from" value={evo.baseLabel} />
              {evo.savedGeneration !== null && <Row label="Autosaved at" value={`generation ${evo.savedGeneration}`} />}
              {history.length > 0 && (
                <>
                  <Row label="Best score (this generation)" value={history[done - 1].best.toFixed(1)} />
                  <Row label="Mutation size (adaptive)" value={history[done - 1].mutation.toFixed(3)} />
                  <div className="mt-1">
                    <LineChart
                      xLabel="generation"
                      yLabel="score"
                      describe={`Score per generation: best ${history[done - 1].best.toFixed(1)}, average ${history[done - 1].mean.toFixed(1)}`}
                      series={[
                        { name: 'best colony', color: 'var(--color-accent)', values: history.map((h) => h.best) },
                        { name: 'average colony', color: 'var(--color-data-second)', values: history.map((h) => h.mean), dashed: true },
                      ]}
                    />
                  </div>
                </>
              )}
            </div>
          )}
        </Step>

        <Step n={4} title="Proof: test on new worlds">
          <p className="text-xs text-muted">
            Every brain runs in worlds it never trained in, with learning switched off, so the score shows what it really knows.
          </p>
          <button className={`${btnPrimary} mt-3`} onClick={compare} disabled={t.compare.status === 'running' || !world}>
            {t.compare.status === 'running' ? 'Testing...' : 'Compare brains'}
          </button>
          {t.compare.status === 'done' && (
            <div className="mt-2">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-muted">
                    <th className="py-0.5 text-left font-normal">Brain</th>
                    <th className="px-1 text-right font-normal">Score</th>
                    <th className="pl-3 text-right font-normal">Food</th>
                  </tr>
                </thead>
                <tbody>
                  {t.compare.rows.map((r) => (
                    <tr key={r.name} className="border-t border-line">
                      <td className="py-1 pr-1">{r.name}</td>
                      <td className="text-right whitespace-nowrap">
                        {mean(r.scores).toFixed(0)} ± {sd(r.scores).toFixed(0)}
                      </td>
                      <td className="pl-3 text-right tabular-nums">{mean(r.delivered).toFixed(0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-1 text-xs text-muted">
                Score is the average ± spread (standard deviation) over the worlds; food is the average delivered. {t.compare.note}
              </p>
            </div>
          )}
        </Step>
      </div>
    </Panel>
  );
}
