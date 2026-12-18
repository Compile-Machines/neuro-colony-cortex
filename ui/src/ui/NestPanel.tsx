import { useEffect, useRef, useState } from 'react';
import { TICKS_PER_SECOND } from '../engine/constants';
import { UgEvent, type UndergroundFrame } from '../engine/engine';
import { ACTIVITY_COLORS } from '../render/nestRenderer';
import { Panel, Row, Segmented } from './controls';

const WORKERS = ['0', '20', '40', '80', '160'];
const LOG_ROWS = 12;
const LOG_REFRESH_MS = 1000;

function describe(e: UndergroundFrame['events'][number], ground: number): string {
  const depth = Math.max(0, e.y - ground);
  switch (e.kind) {
    case UgEvent.Dug:
      return `Worker ${e.ant} dug soil at depth ${depth}`;
    case UgEvent.Dumped:
      return `Worker ${e.ant} dumped a pellet on the mound`;
    case UgEvent.LeftLoose:
      return `Worker ${e.ant} put a pellet down at depth ${depth}`;
    default:
      return `Worker ${e.ant} picked up a loose pellet at depth ${depth}`;
  }
}

/** The underground nest: workers, what they have built, what each is doing, and a live log. */
export function NestPanel({
  nest, log, workers, setWorkers, showNest,
}: {
  nest: UndergroundFrame | null;
  log: UndergroundFrame['events'];
  workers: number;
  setWorkers: (n: number) => void;
  showNest: () => void;
}) {
  const total = nest ? nest.activity.reduce((a, b) => a + b, 0) : 0;
  // The log on screen refreshes at most once a second (at high speed it would be a blur), and
  // can be paused to read it.
  const [paused, setPaused] = useState(false);
  const latestLog = useRef(log);
  latestLog.current = log;
  const [view, setView] = useState(log);
  useEffect(() => {
    if (paused) return;
    setView(latestLog.current);
    const id = setInterval(() => setView(latestLog.current), LOG_REFRESH_MS);
    return () => clearInterval(id);
  }, [paused]);
  // A new nest (empty log) clears the screen at once.
  useEffect(() => {
    if (log.length === 0) setView(log);
  }, [log]);
  // Building events first: digging and hauling out are what shape the nest.
  const shown = view.filter((e) => e.kind === UgEvent.Dug || e.kind === UgEvent.Dumped).slice(-LOG_ROWS).reverse();
  return (
    <Panel title="Nest underground" aside={<button className="text-[13px] text-accent underline-offset-2 hover:underline" onClick={showNest}>Show</button>}>
      <p className="mb-3 text-xs text-muted">
        Nest workers run the same brain as the foragers. Underground, soil straight ahead feels like food and the entrance is
        home, so digging and hauling come from what the brain learned. No tunnel is programmed. A 2D slice, without gravity.
      </p>
      <div className="mb-3 space-y-1.5">
        <span className="block text-[13px] text-muted">Workers (a new nest)</span>
        <Segmented label="Nest workers" value={String(workers)} onChange={(v) => setWorkers(Number(v))} options={WORKERS.map((v) => ({ value: v, label: v === '0' ? 'Off' : v }))} />
      </div>
      {nest && (
        <>
          <Row label="Soil dug" value={`${nest.stats.pelletsDug.toLocaleString()} pellets`} />
          <Row label="Hauled out to the mound" value={nest.stats.pelletsDumped.toLocaleString()} />
          <Row label="Tunnel and chamber area" value={`${nest.stats.openCells.toLocaleString()} cells`} />
          <Row label="Deepest point" value={`${nest.stats.maxDepth} cells down`} />

          <h3 className="mt-4 mb-2 text-xs font-medium">What the workers are doing now</h3>
          <div className="flex h-2 overflow-hidden rounded-full bg-sunken" aria-hidden="true">
            {nest.activity.map((n, i) => (n ? <div key={i} style={{ width: `${(n / Math.max(1, total)) * 100}%`, background: ACTIVITY_COLORS[i] }} /> : null))}
          </div>
          <ul className="mt-2 space-y-0.5 text-xs">
            {nest.activityNames.map((name, i) => (
              <li key={name} className="flex items-center justify-between gap-2">
                <span className="flex min-w-0 items-center gap-1.5 text-muted">
                  <span className="size-2 shrink-0 rounded-full" style={{ background: ACTIVITY_COLORS[i] }} />
                  <span className="truncate first-letter:uppercase">{name}</span>
                </span>
                <span className="tabular-nums">{nest.activity[i]}</span>
              </li>
            ))}
          </ul>

          <div className="mt-4 mb-1.5 flex items-baseline justify-between">
            <h3 className="text-xs font-medium">Activity log</h3>
            <button className="text-xs text-accent underline-offset-2 hover:underline" aria-pressed={paused} onClick={() => setPaused(!paused)}>
              {paused ? 'Resume' : 'Pause log'}
            </button>
          </div>
          {/* Fixed height: rows coming and going never move the panels below. */}
          {shown.length === 0 ? (
            <p className="text-xs text-muted" style={{ height: LOG_ROWS * 18 }}>Nothing dug yet. Press Play.</p>
          ) : (
            <ol className="space-y-0.5 overflow-hidden text-xs leading-4" style={{ height: LOG_ROWS * 18 }} aria-live="off">
              {shown.map((e, i) => (
                <li key={`${e.tick}-${e.ant}-${i}`} className="flex gap-2">
                  <span className="w-12 shrink-0 text-right text-muted tabular-nums">{(e.tick / TICKS_PER_SECOND).toFixed(1)} s</span>
                  <span className="min-w-0 truncate">{describe(e, nest.ground)}</span>
                </li>
              ))}
            </ol>
          )}
        </>
      )}
      {!nest && <p className="text-xs text-muted">The nest is switched off.</p>}
    </Panel>
  );
}
