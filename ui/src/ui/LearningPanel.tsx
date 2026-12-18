import { useEffect, useRef, useState } from 'react';
import type { WorldConfig } from '../engine/engine';
import type { LiveFrame } from '../workers/protocol';
import { btn, Panel, Row, Segmented, Toggle } from './controls';
import { LineChart } from './LineChart';
import type { BrainRecord, useTraining } from './useTraining';

type Training = ReturnType<typeof useTraining>;

const RATES = [
  { value: '0.001', label: 'Slow' },
  { value: '0.002', label: 'Normal' },
  { value: '0.005', label: 'Fast' },
];

/** Reward numbers of the foraging lesson (engine/src/learning.rs Rewards::foraging). */
const REWARD_TABLE: [string, string][] = [
  ['pick up food', '+1'],
  ['deliver food to the nest', '+5'],
  ['drop food outside the nest', '-1'],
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
    <div className="border-t border-lab-line pt-3 first:border-t-0 first:pt-0">
      <h3 className="mb-1.5 flex items-center gap-2 text-sm font-semibold">
        <span className="flex size-5 items-center justify-center rounded-full bg-lab-raised font-mono text-xs text-lab-accent">{n}</span>
        {title}
      </h3>
      {children}
    </div>
  );
}

function Progress({ value, label }: { value: number; label: string }) {
  return (
    <div className="my-1.5" role="progressbar" aria-label={label} aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div className="h-1.5 overflow-hidden rounded bg-lab-bg">
        <div className="h-full bg-lab-accent transition-[width]" style={{ width: `${Math.min(100, value * 100)}%` }} />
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

  const [evoBase, setEvoBase] = useState<'pretrained' | 'sandbox' | 'random'>('pretrained');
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
      <p className="mb-3 text-xs text-lab-muted">
        Three kinds of learning, written from scratch. The ants are never told what to do: they only change their own network weights.
      </p>
      <div className="space-y-3">
        <Step n={1} title="Supervised: learn ant instincts">
          <p className="text-xs text-lab-muted">
            A hand-written demonstrator (wander, follow trails, carry food home, lay a trail) produces teaching data. The network learns to
            imitate it by backpropagation through time, with DAgger so it also learns to recover from its own mistakes.
          </p>
          <div className="mt-2 flex flex-wrap gap-1">
            {pre.status === 'running' ? (
              <button className={btn} onClick={t.cancelPretrain}>Cancel</button>
            ) : (
              <button className={btn} onClick={() => t.startPretrain(seed)}>{t.pretrained ? 'Pretrain again' : 'Pretrain'}</button>
            )}
            {t.pretrained && <button className={btn} onClick={() => loadBrain(t.pretrained)}>Use in sandbox</button>}
            <button className={btn} onClick={watchDemonstrator} title="Run the hand-written rules themselves (not a network)">
              Watch demonstrator
            </button>
          </div>
          {pre.status === 'running' && <Progress value={pre.report ? pre.report.done / pre.report.total : 0} label="Pretraining progress" />}
          {pre.status === 'error' && <p className="mt-1 text-xs text-red-400">Pretraining failed: {pre.error}</p>}
          {pre.report && pre.report.history.length > 0 && (
            <div className="mt-2">
              <LineChart
                xLabel="epoch"
                yLabel="loss"
                describe={`Imitation loss per epoch: training ${last?.train.loss.toFixed(3)}, held-out ${last?.heldOut.loss.toFixed(3)}`}
                series={[
                  { name: 'training loss', color: '#5eead4', values: pre.report.history.map((h) => h.train.loss) },
                  { name: 'held-out loss', color: '#fbbf24', values: pre.report.history.map((h) => h.heldOut.loss), dashed: true },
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
          <p className="text-xs text-lab-muted">
            While living, every ant's neurons are slightly noisy. When an ant runs into a reward or a penalty, the colony brain shifts its
            weights toward whatever noise came just before (reward-modulated node perturbation). All ants teach one shared brain.
          </p>
          <div className="mt-2">
            <Toggle
              label="Learn while living (sandbox)"
              checked={learnOn && neural}
              onChange={(v) => setLearn(v, learnRate)}
              hint={neural ? 'Rings flash green on a reward, red on a penalty' : 'Needs "Neural network" ant brains'}
            />
            <div className="mt-1 flex items-center gap-2">
              <span className="text-xs text-lab-muted">Rate</span>
              <Segmented label="Learning rate" value={String(learnRate)} options={RATES} onChange={(v) => setLearn(learnOn, Number(v))} />
            </div>
          </div>
          {l?.on && (
            <div className="mt-2">
              <LineChart
                xLabel="every 30 sim s"
                yLabel="reward/min"
                describe={`Colony reward per simulated minute while learning, latest ${rewardHistory.at(-1)?.toFixed(1) ?? 'none'}`}
                series={[{ name: 'colony reward per sim minute', color: '#4ade80', values: rewardHistory }]}
              />
              <Row label="Total reward" value={l.totalReward.toFixed(1)} />
              <Row label="Weight updates" value={l.updates.toLocaleString()} />
              <Row label="Total weight change" value={l.travelled.toFixed(3)} />
            </div>
          )}
          <details className="mt-2 text-xs">
            <summary className="cursor-pointer text-lab-muted">Rewards (foraging lesson)</summary>
            <table className="mt-1 w-full">
              <tbody>
                {REWARD_TABLE.map(([k, v]) => (
                  <tr key={k}>
                    <td className="py-0.5 text-lab-muted">{k}</td>
                    <td className="text-right font-mono">{v}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-1 text-lab-muted">Dropping food outside the nest costs what picking it up earned, so the ants cannot farm the pick-up reward.</p>
          </details>
        </Step>

        <Step n={3} title="Evolution: over generations">
          <p className="text-xs text-lab-muted">
            A population of colony brains, each tested in the same seeded training worlds and scored by the lesson's rewards. Best ones
            survive; the rest come from crossover and mutation. Runs on {t.workers || 'several'} background workers.
          </p>
          {evo.status === 'idle' && !t.savedEvolution && (
            <div className="mt-2 space-y-1.5">
              <div className="flex flex-wrap items-center gap-1">
                <span className="w-16 text-xs text-lab-muted">Start from</span>
                <Segmented
                  label="Start from"
                  value={evoBase}
                  onChange={setEvoBase}
                  options={[
                    { value: 'pretrained', label: 'Pretrained', title: t.pretrained ? '' : 'Pretrain first, or it starts from random' },
                    { value: 'sandbox', label: 'Sandbox brain', title: 'The brain running in the sandbox now, including anything it learned' },
                    { value: 'random', label: 'Random' },
                  ]}
                />
              </div>
              <div className="flex flex-wrap items-center gap-1">
                <span className="w-16 text-xs text-lab-muted">Colonies</span>
                <Segmented label="Population" value={pop} onChange={setPop} options={['16', '32', '64'].map((v) => ({ value: v, label: v }))} />
              </div>
              <div className="flex flex-wrap items-center gap-1">
                <span className="w-16 text-xs text-lab-muted">Worlds each</span>
                <Segmented label="Worlds per test" value={worlds} onChange={setWorlds} options={['1', '2', '3'].map((v) => ({ value: v, label: v }))} />
              </div>
              <div className="flex flex-wrap items-center gap-1">
                <span className="w-16 text-xs text-lab-muted">Life</span>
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
              <Toggle label="Also learn during each life" checked={evoLearn} onChange={setEvoLearn} hint="Evolution then selects brains that learn well" />
              <label className="flex items-center gap-2 text-sm">
                <span className="text-xs text-lab-muted">Stop after</span>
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
                  className="w-20 rounded border border-lab-line bg-lab-bg px-2 py-1 font-mono"
                />
                <span className="text-xs text-lab-muted">generations</span>
              </label>
            </div>
          )}
          <div className="mt-2 flex flex-wrap gap-1">
            {evo.status === 'idle' && !t.savedEvolution && <button className={btn} onClick={startEvo} disabled={!world}>Start evolution</button>}
            {evo.status === 'idle' && t.savedEvolution && (
              <>
                <button className={btn} onClick={() => t.resumeEvolution()}>Resume saved run</button>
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
              <Row label="Started from" value={<span className="font-sans">{evo.baseLabel}</span>} />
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
                        { name: 'best colony', color: '#5eead4', values: history.map((h) => h.best) },
                        { name: 'average colony', color: '#9aabbf', values: history.map((h) => h.mean), dashed: true },
                      ]}
                    />
                  </div>
                </>
              )}
            </div>
          )}
        </Step>

        <Step n={4} title="Proof: test on new worlds">
          <p className="text-xs text-lab-muted">
            Every brain runs in worlds it never trained in, with learning switched off, so the score shows what it really knows.
          </p>
          <button className={`${btn} mt-2`} onClick={compare} disabled={t.compare.status === 'running' || !world}>
            {t.compare.status === 'running' ? 'Testing...' : 'Compare brains'}
          </button>
          {t.compare.status === 'done' && (
            <div className="mt-2">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-lab-muted">
                    <th className="py-0.5 text-left font-normal">Brain</th>
                    <th className="px-1 text-right font-normal">Score</th>
                    <th className="text-right font-normal">Food</th>
                  </tr>
                </thead>
                <tbody>
                  {t.compare.rows.map((r) => (
                    <tr key={r.name} className="border-t border-lab-line">
                      <td className="py-1 pr-1">{r.name}</td>
                      <td className="text-right font-mono whitespace-nowrap">
                        {mean(r.scores).toFixed(0)} ± {sd(r.scores).toFixed(0)}
                      </td>
                      <td className="text-right font-mono">{mean(r.delivered).toFixed(0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-1 text-xs text-lab-muted">
                Score is the average ± spread (standard deviation) over the worlds; food is the average delivered. {t.compare.note}
              </p>
            </div>
          )}
        </Step>
      </div>
    </Panel>
  );
}
