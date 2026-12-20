import { useEffect, useRef, useState } from 'react';
import { TICKS_PER_SECOND } from '../engine/constants';
import { UgEvent, type UndergroundFrame } from '../engine/engine';
import { ACTIVITY_COLORS, BROOD_COLORS } from '../render/nestRenderer';
import { Panel, Row, Segmented } from './controls';

const WORKERS = ['0', '20', '40', '80', '160'];
const LOG_ROWS = 12;
const LOG_REFRESH_MS = 1000;

function describe(e: UndergroundFrame['events'][number], ground: number): string {
  const depth = e.y;
  void ground;
  switch (e.kind) {
    case UgEvent.Dug:
      return `Ant ${e.ant} dug soil at depth ${depth}`;
    case UgEvent.CarriedUp:
      return `Ant ${e.ant} carried a pellet up and out`;
    case UgEvent.LeftLoose:
      return `Ant ${e.ant} put a pellet down at depth ${depth}`;
    case UgEvent.WentDown:
      return `Ant ${e.ant} went down the entrance`;
    case UgEvent.CameUp:
      return `Ant ${e.ant} came up empty-handed`;
    case UgEvent.EggLaid:
      return 'The queen laid an egg';
    case UgEvent.FedQueen:
      return `Ant ${e.ant} fed the queen`;
    case UgEvent.FedLarva:
      return `Ant ${e.ant} fed a larva`;
    case UgEvent.TookFood:
      return `Ant ${e.ant} took food from the store`;
    case UgEvent.LeftFood:
      return `Ant ${e.ant} put food down at depth ${depth}`;
    case UgEvent.Starved:
      return `Ant ${e.ant} starved`;
    case UgEvent.DiedOld:
      return `Ant ${e.ant} died of old age`;
    case UgEvent.Hatched:
      return `A new worker hatched: ant ${e.ant}`;
    default:
      return `Ant ${e.ant} picked up a loose pellet at depth ${depth}`;
  }
}

const secs = (ticks: number) => `${Math.round(ticks / TICKS_PER_SECOND)} s`;

/** The queen and her brood, with the rules she follows (engine/src/colony/queen.rs). */
function QueenSection({ q }: { q: NonNullable<UndergroundFrame['queen']> }) {
  const st = q.stats;
  const brood = [st.eggs, st.larvae, st.pupae];
  return (
    <>
      <h3 className="mt-4 mb-1 text-xs font-medium">Queen</h3>
      <div className="flex items-center justify-between gap-2 py-[3px] text-[13px]">
        <span className="text-muted">Brood now</span>
        <span className="flex gap-3 tabular-nums">
          {q.stageNames.map((n, i) => (
            <span key={n} className="flex items-center gap-1" title={n}>
              <span className="size-2 rounded-full" style={{ background: BROOD_COLORS[i] }} aria-hidden="true" />
              {brood[i]} <span className="text-muted">{['eggs', 'larvae', 'pupae'][i] ?? n}</span>
            </span>
          ))}
        </span>
      </div>
      <Row label="Eggs laid, workers born" value={`${st.eggsLaid.toLocaleString()}, ${st.workersBorn.toLocaleString()}`} />
      <Row label="Founding reserve left" value={`${st.reserve} eggs`} />
      <Row label="Food in the store" value={st.foodStore.toLocaleString()} />
      {q.needsCare && (
        <>
          <Row label="Meals ants gave the queen" value={`${st.queenMeals.toLocaleString()}${st.queenHungry ? ' (hungry now)' : ''}`} />
          <Row label="Meals ants gave the larvae" value={`${st.larvaMeals.toLocaleString()}${st.larvaeHungry ? ` (${st.larvaeHungry} hungry now)` : ''}`} />
          <Row label="Larvae starved" value={st.larvaeStarved.toLocaleString()} />
        </>
      )}
      <p className="mt-1 text-xs text-muted">
        She lays at most one egg every {secs(q.rules.layEvery)}. After her founding reserve, each egg costs {q.rules.eggCost} food.{' '}
        {q.needsCare
          ? `She eats only what ants put down beside her, and each larva needs ${q.rules.larvaMeals} meals or it starves. Ants can smell hunger along the tunnels; nothing in the program tells them to help. Colonies that did raised more young, and passed that on.`
          : 'Food goes to her straight from the store.'}{' '}
        Egg {secs(q.rules.stages[0])}, larva {secs(q.rules.stages[1])},
        pupa {secs(q.rules.stages[2])}, then a new worker with the colony's founding brain and its own small differences. Her
        rules are written, not learned.
      </p>
    </>
  );
}

/** The underground nest: who is down there, what they have dug, where the soil went, and a live log. */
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
  const shown = view.filter((e) => e.kind !== UgEvent.TookLoose).slice(-LOG_ROWS).reverse();
  return (
    <Panel title="Nest underground" aside={<button className="text-[13px] text-accent underline-offset-2 hover:underline" onClick={showNest}>View nest</button>}>
      <p className="mb-3 text-xs text-muted">
        The same ants that forage walk into the entrance at the centre of the nest, each with its own brain. Underground, soil
        straight ahead feels like food and the entrance is home, so digging and carrying soil up come from what each brain
        learned. Soil brought up is put down wherever the ant decides: the mound is only that soil. No tunnel is programmed.
        The nest is a 3D block of soil; ants walk on floors, walls and ceilings and fall with nothing to hold.
      </p>
      <div className="mb-3 space-y-1.5">
        <span className="block text-[13px] text-muted">Room underground, ants at once (a new nest)</span>
        <Segmented label="Room underground" value={String(workers)} onChange={(v) => setWorkers(Number(v))} options={WORKERS.map((v) => ({ value: v, label: v === '0' ? 'Off' : v }))} />
      </div>
      {nest && (
        <>
          <Row label="Ants underground now" value={`${nest.stats.undergroundNow} of ${nest.living}`} />
          <Row label="Trips down, back up" value={`${nest.stats.wentDown.toLocaleString()}, ${nest.stats.cameUp.toLocaleString()}`} />
          <Row label="Soil dug" value={`${nest.stats.pelletsDug.toLocaleString()} pellets`} />
          <Row label="Carried up and out" value={nest.stats.pelletsCarriedUp.toLocaleString()} />
          <Row label="Tunnel and chamber area" value={`${nest.stats.openCells.toLocaleString()} cells`} />
          <Row label="Deepest point" value={`${nest.stats.maxDepth} cells down`} />

          {nest.queen && <QueenSection q={nest.queen} />}

          {nest.life && (
            <>
              <h3 className="mt-4 mb-1 text-xs font-medium">Workers</h3>
              <Row label="Alive now" value={nest.living.toLocaleString()} />
              <Row label="Close to starving" value={nest.hungryWorkers.toLocaleString()} />
              <Row label="Meals they ate" value={nest.life.meals.toLocaleString()} />
              <Row label="Died of hunger, of old age" value={`${nest.life.diedHungry.toLocaleString()}, ${nest.life.diedOld.toLocaleString()}`} />
              <p className="mt-1 text-xs text-muted">
                A full worker starves after 20 minutes without food and lives 30 to 50 minutes. It feels its own hunger and can
                swallow food in its jaws; when to eat, carry or give food away is up to its network. The colony lasts only
                while it raises young faster than workers die.
              </p>
            </>
          )}

          <h3 className="mt-4 mb-1 text-xs font-medium">Where the dug soil is</h3>
          <Row label="On the surface (the mound)" value={nest.soil.surface.toLocaleString()} />
          <Row label="In ants' jaws" value={nest.soil.held.toLocaleString()} />
          <Row label="Left loose in tunnels" value={nest.soil.loose.toLocaleString()} />
          <p className="mt-1 text-xs text-muted">
            {nest.soil.surface + nest.soil.held + nest.soil.loose === nest.stats.pelletsDug
              ? 'Adds up to the soil dug: no pellet appears or disappears.'
              : 'Some soil left the count (removed ants or edits).'}
          </p>

          <h3 className="mt-4 mb-2 text-xs font-medium">What the ants underground are doing</h3>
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
