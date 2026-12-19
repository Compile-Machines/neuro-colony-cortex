import { useRef } from 'react';
import { JOB_NAMES } from '../engine/constants';
import { GOAL_NAMES, NEST_GOAL_NAMES, type AntMind, type EngineInfo, type NestMind } from '../engine/engine';
import { JOB_COLORS } from '../render/worldRenderer';
import { btnLink } from './controls';
import type { LiveFrame } from '../workers/protocol';

const CARRY = ['nothing', 'food', 'twig', 'pebble', 'soil'];
/** Frames of history kept per neuron (about 10 s at the usual frame rate). */
const HISTORY = 120;

/** This neuron's recent values as a small line (newest on the right). */
function Spark({ values, signed, color }: { values: number[]; signed: boolean; color: string }) {
  if (values.length < 2) return <span />;
  const W = 56, H = 14;
  const y = (v: number) => {
    const c = Math.max(-1, Math.min(1, v));
    return signed ? H / 2 - (c * H) / 2 : H - Math.max(0, c) * H;
  };
  const pts = values.map((v, i) => `${((i + HISTORY - values.length) / (HISTORY - 1)) * W},${y(v).toFixed(1)}`).join(' ');
  return (
    <svg width={W} height={H} className="block overflow-visible" aria-hidden="true">
      {signed && <line x1={0} x2={W} y1={H / 2} y2={H / 2} className="stroke-line" strokeWidth={1} />}
      <polyline points={pts} fill="none" stroke={color} strokeWidth={1.2} />
    </svg>
  );
}


/** The goals an ant weighed, what it expects from each, and how its last choice turned out. */
function Options({ names, m }: { names: string[]; m: Pick<NestMind, 'goal' | 'value' | 'tried' | 'possible' | 'surprise' | 'decisions'> }) {
  return (
    <>
      <table className="w-full tabular-nums">
        <thead>
          <tr className="text-left text-muted">
            <th className="font-normal">In this situation</th>
            <th className="text-right font-normal">expects</th>
            <th className="text-right font-normal">tried</th>
          </tr>
        </thead>
        <tbody>
          {names.map((n, g) => (
            <tr key={n} className={g === m.goal ? 'font-medium text-ink' : 'text-muted'}>
              <td>{n}</td>
              <td className="text-right">{m.possible[g] ? m.value[g].toFixed(2) : '-'}</td>
              <td className="text-right">{m.tried[g]}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-muted">
        {m.decisions} decisions so far. The last one turned out {Math.abs(m.surprise) < 0.05 ? 'as expected' : `${m.surprise > 0 ? 'better' : 'worse'} than expected (${m.surprise.toFixed(2)})`}.
      </p>
    </>
  );
}

/** What an ant inside the nest decided to do for the colony. */
function NestMindView({ m }: { m: NestMind }) {
  const knew =
    m.situation === 8
      ? ['it held soil']
      : [m.situation & 4 ? 'the queen was hungry' : '', m.situation & 2 ? 'larvae were hungry' : '', m.situation & 1 ? 'loose soil lay near' : ''].filter(Boolean);
  return (
    <section className="space-y-1 rounded-md bg-sunken p-2 text-xs">
      <h3 className="font-medium text-ink">In the nest, decided to {NEST_GOAL_NAMES[m.goal]}</h3>
      <p className="text-muted">When it decided: {knew.length ? knew.join(', ') : 'nobody it could smell was hungry, no loose soil near'}.</p>
      <Options names={NEST_GOAL_NAMES} m={m} />
    </section>
  );
}

/** What the ant is trying to do, what it expects from each goal, and what it remembers. */
function MindView({ m }: { m: AntMind }) {
  const trust = ['knows no food place', 'remembers a doubtful food place', 'remembers a reliable food place'][Math.floor(m.situation / 4)];
  const around = [m.situation & 2 ? 'on a trail' : 'off the trail', ...(m.situation & 1 ? ['just had trouble'] : [])];
  return (
    <section className="space-y-1 rounded-md bg-sunken p-2 text-xs">
      <h3 className="font-medium text-ink">Decided to {GOAL_NAMES[m.goal]}</h3>
      <p className="text-muted">When it decided: {[trust, ...around].join(', ')}.</p>
      <Options names={GOAL_NAMES} m={m} />
      {m.places.map((p, i) => (
        <p key={i} className="text-muted">
          Food at {p.x.toFixed(0)}, {p.y.toFixed(0)}: {(p.trust * 100).toFixed(0)}% trusted, {p.toldBy === null ? 'found it itself' : `told by ant ${p.toldBy}`}
        </p>
      ))}
    </section>
  );
}

/** One neuron as a labelled bar. Signed values grow left/right from the centre. */
function Bar({ label, value, signed, color, history }: { label: string; value: number; signed: boolean; color: string; history: number[] }) {
  const v = Math.max(-1, Math.min(1, value));
  const left = signed ? (v < 0 ? 50 + v * 50 : 50) : 0;
  const width = signed ? Math.abs(v) * 50 : Math.max(0, v) * 100;
  return (
    <div className="grid grid-cols-[7.5rem_1fr_2.8rem_3.5rem] items-center gap-1.5 text-xs" title={label}>
      <span className="truncate text-muted">{label}</span>
      <span className="relative h-2 rounded-sm bg-sunken">
        {signed && <span className="absolute top-0 left-1/2 h-2 w-px bg-line-strong" />}
        <span className="absolute top-0 h-2 rounded-sm" style={{ left: `${left}%`, width: `${width}%`, background: color }} />
      </span>
      <span className="text-right tabular-nums">{value.toFixed(2)}</span>
      <Spark values={history} signed={signed} color={color} />
    </div>
  );
}

export function Inspector({ frame, ant, info, onClear }: { frame: LiveFrame | null; ant: number | null; info: EngineInfo | null; onClear: () => void }) {
  // Recent values of every neuron of the inspected ant, one entry per new frame.
  const hist = useRef<{ ant: number | null; frame: LiveFrame | null; rows: number[][] }>({ ant: null, frame: null, rows: [] });
  const h = hist.current;
  if (ant !== h.ant) Object.assign(h, { ant, frame: null, rows: [] });
  if (ant !== null && frame && info && frame !== h.frame && frame.antAlive[ant]) {
    const nI = info.inputNames.length, nH = info.hiddenCount, nO = info.outputNames.length;
    const now = [...frame.antInputs.subarray(ant * nI, (ant + 1) * nI), ...frame.antHidden.subarray(ant * nH, (ant + 1) * nH), ...frame.antOutputs.subarray(ant * nO, (ant + 1) * nO)];
    now.forEach((v, i) => {
      const r = (h.rows[i] ??= []);
      r.push(v);
      if (r.length > HISTORY) r.shift();
    });
    h.frame = frame;
  }
  const past = (i: number) => h.rows[i] ?? [];
  if (ant === null || !frame || !info) {
    return <p className="text-sm text-muted">Click an ant in the world or a node in the brain to see its neurons live.</p>;
  }
  if (!frame.antAlive[ant]) {
    return (
      <p className="text-sm text-muted">
        Ant {ant} was removed. <button className="underline" onClick={onClear}>Clear</button>
      </p>
    );
  }
  const nI = info.inputNames.length, nH = info.hiddenCount, nO = info.outputNames.length;
  const job = frame.antJob[ant];
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-2 font-medium">
          <span className="inline-block size-3 rounded-full" style={{ background: JOB_COLORS[job] }} />
          Ant {ant}: {frame.underground?.below[ant] ? 'underground' : JOB_NAMES[job]}, carrying {CARRY[frame.antCarry[ant]]}
        </span>
        <button className={btnLink} onClick={onClear}>Clear</button>
      </div>
      <div className="text-xs text-muted">
        Colony neuron charge <span className="text-ink tabular-nums">{frame.potential[ant].toFixed(2)}</span>
        {frame.fired[ant] ? <span className="ml-2 rounded bg-accent-soft px-1.5 py-px text-accent">fired</span> : null}
      </div>
      {frame.antMind?.ant === ant && (frame.underground?.below[ant] && frame.antMind.nest ? <NestMindView m={frame.antMind.nest} /> : <MindView m={frame.antMind} />)}
      <h3 className="pt-1 text-xs font-medium text-ink">Senses (inputs)</h3>
      {info.inputNames.map((n, k) => (
        <Bar key={n} label={n} value={frame.antInputs[ant * nI + k]} signed={k === 4 || k === 5 || k === 7} color="var(--color-data-sense)" history={past(k)} />
      ))}
      <h3 className="pt-1 text-xs font-medium text-ink">Memory (left and right halves)</h3>
      {Array.from({ length: nH }, (_, k) => (
        <Bar key={k} label={k < nH / 2 ? `left ${k + 1}` : `right ${k + 1 - nH / 2}`} value={frame.antHidden[ant * nH + k]} signed color="var(--color-data-memory)" history={past(nI + k)} />
      ))}
      <h3 className="pt-1 text-xs font-medium text-ink">Actions (outputs)</h3>
      {info.outputNames.map((n, k) => (
        <Bar key={n} label={n} value={frame.antOutputs[ant * nO + k]} signed={k === 0} color="var(--color-data-action)" history={past(nI + nH + k)} />
      ))}
      <p className="text-xs text-muted">Actions other than turn and speed fire above 0.50. The small lines show each neuron over the last {HISTORY} frames.</p>
    </div>
  );
}
