import { useEffect, useState } from 'react';
import { simTime } from '../report/digest';
import type { Report, useReporter } from '../report/useReporter';
import { btn, btnLink, btnPrimary, FieldLabel, Listbox, Panel, Segmented, Toggle } from './controls';

type Reporter = ReturnType<typeof useReporter>;

const EVERY = [
  { value: '30', label: '30 s' },
  { value: '60', label: '1 min' },
  { value: '120', label: '2 min' },
  { value: '300', label: '5 min' },
];

function ReportBody({ rep }: { rep: Report }) {
  return (
    <>
      <header className="mb-1 flex items-baseline justify-between gap-2 text-xs text-muted tabular-nums">
        <span>{simTime(rep.fromTick)} to {simTime(rep.toTick)} simulated</span>
        {rep.model && <span className="truncate">{rep.model}</span>}
      </header>
      {rep.status === 'facts-only' && <p className="text-[13px] text-muted">Measured facts only (no local AI).</p>}
      {(rep.status === 'writing' || rep.status === 'done') && (
        <p className="text-[13px] leading-relaxed whitespace-pre-wrap">
          {rep.text || <span className="text-muted">Writing</span>}
          {rep.status === 'writing' && <span className="ml-0.5 inline-block h-3 w-1.5 animate-pulse bg-accent align-middle" aria-hidden="true" />}
        </p>
      )}
      {rep.status === 'error' && <p className="text-[13px] text-danger">The local AI failed: {rep.error}</p>}
      <details className="mt-1.5 text-xs">
        <summary className="cursor-pointer text-muted">What was measured</summary>
        <ul className="mt-1 space-y-0.5 text-muted">
          {rep.facts.map((f, i) => (
            <li key={i} className={f.startsWith('  ') ? 'pl-3' : ''}>{f.trim()}</li>
          ))}
        </ul>
      </details>
    </>
  );
}

/**
 * Plain-language reports from the local AI, each with the measured facts it was given.
 * Collapsed by default. When open, the latest report sits in a fixed-height box so streaming
 * text never pushes the panels below (their buttons stay where the pointer is).
 */
export function ReportPanel({ r }: { r: Reporter }) {
  const [note, setNote] = useState<string | null>(null);
  const ai = r.ai;
  const [latest, ...earlier] = r.reports;
  // A hint like "let it run first" goes stale once a report arrives.
  useEffect(() => setNote(null), [latest?.id]);

  return (
    <Panel
      title="Colony reports"
      aside={
        <span className="flex items-baseline gap-3">
          <span className={`text-xs ${ai.state === 'ok' ? 'text-good' : 'text-muted'}`}>
            {ai.state === 'checking' ? 'Looking for local AI' : ai.state === 'ok' ? 'Local AI ready' : 'Local AI offline'}
          </span>
          <button className={btnLink} aria-expanded={r.open} onClick={() => r.setOpen(!r.open)}>
            {r.open ? 'Hide' : 'Show'}
          </button>
        </span>
      }
    >
      {!r.open ? (
        <p className="text-xs text-muted">
          Hidden. Automatic reports are paused while hidden.
          {latest && ` Last report: ${simTime(latest.fromTick)} to ${simTime(latest.toTick)} simulated.`}
        </p>
      ) : (
        <>
          {ai.state === 'offline' && (
            <div className="mb-3 rounded-md border border-line bg-sunken px-3 py-2 text-xs text-muted">
              <p>{ai.error} Start it with <code className="font-mono text-ink">ollama serve</code>, then retry.</p>
              <p className="mt-1">Reports still list the measured facts without it.</p>
              <button className={`${btnLink} mt-1 text-xs`} onClick={() => void r.checkAi()}>Retry</button>
            </div>
          )}
          <div className="space-y-3">
            {ai.state === 'ok' && ai.models.length > 1 && (
              <div className="space-y-1.5">
                <FieldLabel>Model</FieldLabel>
                <Listbox label="Model" value={r.model} onChange={r.setModel} options={ai.models.map((m) => ({ value: m.name, label: `${m.name} (${(m.size / 1e9).toFixed(1)} GB)` }))} />
              </div>
            )}
            <Toggle label="Report automatically" checked={r.auto} onChange={r.setAuto} hint="While the colony runs, counted in simulated time" />
            {r.auto && <Segmented label="Report every" value={String(r.every)} onChange={(v) => r.setEvery(Number(v))} options={EVERY} />}
            <div className="flex gap-1.5">
              <button className={`${btnPrimary} flex-1`} disabled={r.busy} onClick={async () => setNote(await r.report())}>
                {r.busy ? 'Writing report' : 'Report now'}
              </button>
              {r.busy && <button className={btn} onClick={r.stop}>Stop</button>}
              {!r.busy && r.reports.length > 0 && <button className={btn} onClick={r.clear}>Clear</button>}
            </div>
            {note && <p className="text-xs text-muted" role="status">{note}</p>}
          </div>

          {/* Fixed height: a report being written scrolls inside, the page does not move. */}
          <div className="mt-3 h-48 overflow-y-auto rounded-md border border-line bg-sunken px-3 py-2" aria-live="polite">
            {latest ? (
              <ReportBody rep={latest} />
            ) : (
              <p className="text-xs text-muted">
                No reports yet. Each report covers the simulated time since the last one: what the ants did, what changed and, with
                learning during life on, what the shared brain is learning.
              </p>
            )}
          </div>
          {earlier.length > 0 && (
            <details className="mt-2 text-xs">
              <summary className="cursor-pointer text-muted">Earlier reports ({earlier.length})</summary>
              <div className="mt-2 max-h-80 space-y-3 overflow-y-auto pr-1">
                {earlier.map((rep) => (
                  <article key={rep.id} className="border-t border-line pt-3 first:border-t-0 first:pt-0">
                    <ReportBody rep={rep} />
                  </article>
                ))}
              </div>
            </details>
          )}
        </>
      )}
    </Panel>
  );
}
