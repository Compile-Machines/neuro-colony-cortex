import { useEffect, useMemo, useRef, useState } from 'react';
import { DEFAULT_ANTS, JOB_NAMES, TICKS_PER_SECOND } from '../engine/constants';
import { BRAIN_LAYOUT, isGrown, Tool } from '../engine/engine';
import { JOB_COLORS } from '../render/worldRenderer';
import type { FollowMode, Interaction } from '../render3d/World3D';
import type { LiveFrame, RunRequest, SimSpeed } from '../workers/protocol';
import { BrainView } from './BrainView';
import { btn, btnLink, btnPrimary, FieldLabel, FoldArrow, Listbox, Panel, Row, Segmented, SidePanel, Toggle, useFolded } from './controls';
import { Inspector } from './Inspector';
import { LearningPanel } from './LearningPanel';
import { ReportPanel } from './ReportPanel';
import { useReporter } from '../report/useReporter';
import { NestPanel } from './NestPanel';
import { NestView } from './NestView';
import { AntBrainView } from './AntBrainView';
import { Splitter } from './Splitter';
import { COLONY_BRAIN, type BrainRecord, useTraining } from './useTraining';
import { useSimulation } from './useSimulation';
import { World3DView, WorldMapView } from './WorldView';

const JOB_KEYS = ['jobSearching', 'jobCarrying', 'jobBuilding', 'jobResting'];

/** The underground nest and its queen, worded for the colony reports (only engine numbers). */
function nestLines(f: LiveFrame | null): string[] {
  const u = f?.underground;
  if (!u) return [];
  const lines = [`Underground nest: ${u.stats.undergroundNow} ants below ground now, ${u.stats.pelletsDug} soil pellets dug so far, deepest point ${u.stats.maxDepth} cells down.`];
  const q = u.queen;
  if (q) {
    const st = q.stats;
    lines.push(
      `Queen: ${st.eggsLaid} eggs laid and ${st.workersBorn} new workers born so far; brood now ${st.eggs} eggs, ${st.larvae} larvae, ${st.pupae} pupae. Colony size now ${u.living} living ants.`,
      st.reserve > 0
        ? `The queen is still laying from her founding reserve (${st.reserve} eggs left).`
        : `Her founding reserve is used up: each egg now costs ${q.rules.eggCost} food, and ${st.foodStore} food is in the store.`,
    );
    if (q.needsCare)
      lines.push(
        `Ants brought ${st.queenMeals} meals to the queen and ${st.larvaMeals} to larvae so far. Hungry now: ${st.queenHungry ? 'the queen and ' : ''}${st.larvaeHungry} larvae. Larvae starved so far: ${st.larvaeStarved}.`,
      );
  }
  if (u.life)
    lines.push(
      `Workers get hungry and old. Died of hunger so far: ${u.life.diedHungry}; of old age: ${u.life.diedOld}. Meals workers ate themselves: ${u.life.meals}. Workers close to starving now: ${u.hungryWorkers}.`,
    );
  return lines;
}

/** Background training, worded for the colony reports (only real numbers from the training state). */
function trainingLines(t: ReturnType<typeof useTraining>): string[] {
  const lines: string[] = [];
  const pre = t.pretrain;
  const ep = pre.report?.history[pre.report.history.length - 1];
  if (pre.status === 'running' && pre.report)
    lines.push(`Supervised pretraining running: ${pre.report.done} of ${pre.report.total} steps${ep ? `, held-out action agreement with the demonstrator ${(ep.heldOut.actionAgreement * 100).toFixed(1)}%` : ''}.`);
  else if (pre.status === 'done' && ep)
    lines.push(`Supervised pretraining finished: held-out action agreement with the demonstrator ${(ep.heldOut.actionAgreement * 100).toFixed(1)}%.`);
  const evo = t.evolution;
  const h = evo.history;
  if (h.length && evo.status !== 'idle') {
    const last = h[h.length - 1];
    const old = h[Math.max(0, h.length - 11)];
    lines.push(
      `Evolution ${evo.status === 'running' ? 'running' : evo.status}: generation ${last.generation} of ${evo.maxGenerations}, best score ${last.best.toFixed(1)}, mean ${last.mean.toFixed(1)}` +
        (h.length > 1 ? `, best was ${old.best.toFixed(1)} at generation ${old.generation}` : '') + '.',
    );
  }
  return lines;
}

const SPEEDS: { label: string; value: SimSpeed }[] = [
  { label: '1x', value: TICKS_PER_SECOND },
  { label: '2x', value: TICKS_PER_SECOND * 2 },
  { label: '5x', value: TICKS_PER_SECOND * 5 },
  { label: '20x', value: TICKS_PER_SECOND * 20 },
  { label: 'Max', value: 'max' },
];

type ToolId = 'inspect' | 'food' | 'twig' | 'pebble' | 'wall' | 'water' | 'erase' | 'removeAnts';
const TOOLS: { value: ToolId; label: string; title: string; engine?: number }[] = [
  { value: 'inspect', label: 'Inspect', title: 'Click an ant to see its neurons; drag to orbit' },
  { value: 'food', label: 'Food', title: 'Paint food', engine: Tool.Food },
  { value: 'twig', label: 'Twig', title: 'Paint twigs', engine: Tool.Twig },
  { value: 'pebble', label: 'Pebble', title: 'Paint pebbles', engine: Tool.Pebble },
  { value: 'wall', label: 'Wall', title: 'Paint walls', engine: Tool.Wall },
  { value: 'water', label: 'Water', title: 'Pour water', engine: Tool.Water },
  { value: 'erase', label: 'Erase', title: 'Clear food, material, walls and water', engine: Tool.Erase },
  { value: 'removeAnts', label: 'Remove ants', title: 'Remove the ants under the brush', engine: Tool.RemoveAnts },
];

/** Optional URL settings, e.g. ?preset=stream&seed=7&ants=400&speed=3&autoplay=1&view=map */
const params = new URLSearchParams(window.location.search);
const urlSpeed = Number(params.get('speed'));
const MIN_ANTS = 50;
const LEFT_MIN = 180, LEFT_MAX = 520, RIGHT_MIN = 260, RIGHT_MAX = 700;
/** Width of a divider column, and the page padding (p-2). */
const DIVIDER = 10, PAD = 8;
/** Width of a side panel that is folded away. */
const STRIP = 34;
const MAX_ANTS = 1000;

/** Colours of the kinds of neuron, shared by both brain legends. */
const BRAIN_KEY = [['bg-data-sense', 'Senses'], ['bg-data-memory', 'Memory'], ['bg-data-assoc', 'Association'], ['bg-data-action', 'Actions']].map(([c, name]) => (
  <li key={name} className="flex items-center gap-1.5"><span className={`size-2 rounded-full ${c}`} />{name}</li>
));

export function App() {
  const [preset, setPreset] = useState(params.get('preset') ?? 'foraging');
  const [seed, setSeed] = useState(Math.max(0, Math.floor(Number(params.get('seed')) || 1)));
  const [antCount, setAntCount] = useState(Math.max(MIN_ANTS, Math.min(MAX_ANTS, Number(params.get('ants')) || DEFAULT_ANTS)));
  const [brain, setBrain] = useState<'neural' | 'random' | 'instinct'>(
    params.get('brain') === 'random' ? 'random' : params.get('brain') === 'instinct' ? 'instinct' : 'neural',
  );
  /** A trained brain loaded into the sandbox (null = the untrained one for this seed). Ants start
   *  with the evolved colony brain; ?brain= in the address starts them untrained. */
  const [loaded, setLoaded] = useState<BrainRecord | null>(params.has('brain') ? null : COLONY_BRAIN);
  const [learnOn, setLearnOn] = useState(false);
  const [learnRate, setLearnRate] = useState(0.001);
  const [signals, setSignalsState] = useState({ pheromones: true, antSignals: true, colonySignal: true });
  const [layers, setLayers] = useState({ jobRings: true, pheromone: true, scent: false, water: true });
  const [view, setView] = useState<'3d' | 'map' | 'nest'>(params.get('view') === 'map' ? 'map' : params.get('view') === 'nest' ? 'nest' : '3d');
  const [nestWorkers, setNestWorkersState] = useState(40);
  const [cutaway, setCutaway] = useState(false);
  /** Spectator camera in 3D: fly anywhere, through soil. */
  const [spectate, setSpectate] = useState(params.get('spectate') === '1');
  /** With an ant selected: show its own brain, the whole colony with the ant moving through it, or both. */
  const [brainTab, setBrainTab] = useState<'both' | 'ant' | 'colony'>('both');
  const [speedIdx, setSpeedIdx] = useState(urlSpeed >= 0 && urlSpeed < SPEEDS.length ? urlSpeed : 0);
  const [tool, setTool] = useState<ToolId>('inspect');
  const [brush, setBrush] = useState(2);
  const [removePct, setRemovePct] = useState(30);
  const [selected, setSelected] = useState<number | null>(params.get('ant') !== null ? Number(params.get('ant')) : null);
  const [follow, setFollow] = useState<FollowMode>(params.get('follow') === 'above' ? 'above' : params.get('follow') === '1' ? 'chase' : 'off');
  const showAntBrain = selected !== null && brain === 'neural' && brainTab !== 'colony';
  const showColonyBrain = !showAntBrain || brainTab === 'both';
  /** Panel sizes, all adjustable with the dividers and remembered: left and right panel widths
   *  in pixels, and the share of the centre given to the world view (the brain gets the rest). */
  const [layout, setLayoutState] = useState(() => {
    const d = { left: 272, right: 340, split: 0.5 };
    try {
      const v = JSON.parse(localStorage.getItem('layout') ?? '{}');
      return {
        left: v.left >= LEFT_MIN && v.left <= LEFT_MAX ? v.left : d.left,
        right: v.right >= RIGHT_MIN && v.right <= RIGHT_MAX ? v.right : d.right,
        split: v.split >= 0.2 && v.split <= 0.8 ? v.split : d.split,
      };
    } catch {
      return d;
    }
  });
  const setLayout = (k: 'left' | 'right' | 'split', v: number) =>
    setLayoutState((l) => {
      const next = { ...l, [k]: v };
      localStorage.setItem('layout', JSON.stringify(next));
      return next;
    });

  const [leftFolded, setLeftFolded] = useFolded('left panel');
  const [rightFolded, setRightFolded] = useFolded('right panel');
  const [barFolded, setBarFolded] = useFolded('bottom bar');

  const setup = (kind = brain, b = loaded): RunRequest => ({
    presetId: preset,
    seed,
    antCount,
    pheromonesEnabled: signals.pheromones,
    controller: kind,
    ...(kind === 'neural' && b ? { genome: b.genome, brainLabel: b.label } : {}),
  });
  const sim = useSimulation(setup(), SPEEDS[speedIdx].value, params.get('autoplay') === '1');
  const training = useTraining();
  // Escape stops following; deselecting (or clicking empty ground) stops it too.
  useEffect(() => {
    // While the mouse is captured for looking, the browser takes Escape to release it; the next
    // Escape leaves the spectator camera.
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      setFollow('off');
      if (!document.pointerLockElement) setSpectate(false);
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, []);
  useEffect(() => {
    if (selected === null) setFollow('off');
  }, [selected]);
  // The worker sends the selected ant's own weights.
  const watched = brain === 'neural' ? selected : null;
  useEffect(() => {
    sim.watchAnt(watched);
  }, [watched]);
  const presetWorld = sim.info?.presets.find((p) => p.id === preset)?.config ?? null;
  const s = sim.stats;
  const reporter = useReporter({
    frame: s,
    info: sim.info,
    getGenome: sim.getGenome,
    context: {
      worldLabel: sim.info?.presets.find((p) => p.id === preset)?.label ?? preset,
      brainKind: brain,
      brainLabel: s?.controller ?? '',
      signals,
      learnRate,
      nest: nestLines(s),
    },
    training: trainingLines(training),
  });
  const running = s?.running ?? false;

  // Event handlers read the latest tool/brush through refs, so views never need re-binding.
  const toolRef = useRef(tool);
  toolRef.current = tool;
  const brushRef = useRef(brush);
  brushRef.current = brush;
  const simRef = useRef(sim);
  simRef.current = sim;
  const worldEvents = useMemo(
    () => ({
      onSelectAnt: (a: number | null) => setSelected(a),
      onPaint: (x: number, y: number) => {
        const t = TOOLS.find((o) => o.value === toolRef.current);
        if (t?.engine !== undefined) simRef.current.edit(t.engine, x, y, brushRef.current);
      },
    }),
    [],
  );
  const brainEvents = useMemo(() => ({ onSelectAnt: (a: number | null) => setSelected(a) }), []);
  const interaction: Interaction = useMemo(
    () => (tool === 'inspect' ? { mode: 'inspect' } : { mode: 'paint', radius: brush }),
    [tool, brush],
  );

  const setLayer = (k: keyof typeof layers, v: boolean) => {
    const next = { ...layers, [k]: v };
    setLayers(next);
    sim.layersRef.current = next;
    sim.redraw();
  };
  const setSignal = (k: keyof typeof signals, v: boolean) => {
    const next = { ...signals, [k]: v };
    setSignalsState(next);
    sim.setSignals(next.pheromones, next.antSignals, next.colonySignal);
  };
  const rebuild = (kind = brain, b = loaded) => {
    setSelected(null);
    sim.init(setup(kind, b));
    sim.setSignals(signals.pheromones, signals.antSignals, signals.colonySignal);
    // A new world keeps playing if the old one was.
    if (running) sim.play();
  };
  const loadBrain = (b: BrainRecord | null) => {
    setLoaded(b);
    setBrain('neural');
    rebuild('neural', b);
  };
  const setLearn = (on: boolean, rate: number) => {
    setLearnOn(on);
    setLearnRate(rate);
    sim.setLearning(on, rate);
  };
  const sandboxBrain = async (): Promise<BrainRecord | null> => {
    const g = await sim.getGenome();
    return g ? { genome: Array.from(g), label: s?.controller ?? 'sandbox brain', detail: 'taken from the running sandbox' } : null;
  };

  // Association neurons differ from ant to ant, so count the ones that exist.
  const neurons = useMemo(() => {
    const { nI, nM, nH, nO } = BRAIN_LAYOUT;
    let n = 0;
    if (s)
      for (let a = 0; a < s.antAlive.length; a++) {
        if (!s.antAlive[a]) continue;
        n += nI + nM + nO + 1;
        for (let i = a * nH + nM; i < (a + 1) * nH; i++) if (isGrown(s.antHidden[i])) n++;
      }
    return n;
  }, [s]);

  return (
    <div
      className="grid h-full grid-rows-[auto_1fr_auto] gap-y-2 p-2"
      style={{ gridTemplateColumns: `${leftFolded ? STRIP : layout.left}px ${DIVIDER}px minmax(0, 1fr) ${DIVIDER}px ${rightFolded ? STRIP : layout.right}px` }}
    >
      {/* Top: name and lesson */}
      <header className="col-span-full flex flex-wrap items-center gap-x-8 gap-y-2 px-2 pt-1">
        <div className="min-w-0">
          <h1 className="text-[17px] font-semibold tracking-tight">Neuro Colony Cortex</h1>
          <p className="text-xs text-muted">A simplified model of a colony as one brain, not an exact ant brain.</p>
        </div>
        <label className="flex min-w-72 flex-1 items-center gap-3">
          <span className="shrink-0 text-[13px] text-muted">Lesson</span>
          <input
            disabled
            placeholder="Describe what the colony should learn (lesson generator comes in Stage 6)"
            className="w-full rounded-md border border-line bg-surface px-3 py-1.5 text-[13px] placeholder:text-muted disabled:cursor-not-allowed"
          />
        </label>
        <p className="text-[13px] text-muted">
          Current lesson <span className="ml-1 text-ink">none (sandbox)</span>
        </p>
      </header>

      {/* Left: world, sandbox and experiment settings */}
      <SidePanel label="Settings" side="left" folded={leftFolded} onFold={setLeftFolded}>
        <Panel title="World">
          <div className="space-y-3">
            <div className="space-y-1.5">
              <FieldLabel>Preset</FieldLabel>
              <Listbox label="Preset" value={preset} onChange={setPreset} options={(sim.info?.presets ?? []).map((p) => ({ value: p.id, label: p.label }))} />
            </div>
            <label className="block space-y-1.5">
              <FieldLabel>Seed</FieldLabel>
              <div className="flex gap-1.5">
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))}
                  className="w-full min-w-0 rounded-md border border-line bg-sunken px-3 py-1.5 text-[13px] tabular-nums hover:border-line-strong"
                />
                <button className={btn} onClick={() => setSeed(Math.floor(Math.random() * 1e6))}>New</button>
              </div>
            </label>
            <label className="block space-y-1.5">
              <FieldLabel value={antCount}>Ants</FieldLabel>
              <input type="range" min={MIN_ANTS} max={MAX_ANTS} step={10} value={antCount} onChange={(e) => setAntCount(Number(e.target.value))} className="w-full" />
            </label>
            <div className="space-y-1.5">
              <FieldLabel>Ant brains</FieldLabel>
              <Segmented
                label="Ant brains"
                value={brain}
                onChange={setBrain}
                options={[
                  { value: 'neural', label: 'Network', title: 'Ant networks: untrained, or a trained brain loaded from Machine learning' },
                  { value: 'instinct', label: 'Demonstrator', title: 'The hand-written rules supervised learning imitates (not a network)' },
                  { value: 'random', label: 'None', title: 'Random actions, the baseline' },
                ]}
              />
              {brain === 'neural' && (
                <p className="text-xs text-muted">
                  {loaded ? loaded.label : 'Untrained (random weights)'}
                  {loaded && (
                    <button className={`${btnLink} mt-0.5 block text-xs`} onClick={() => loadBrain(null)}>
                      Switch to untrained
                    </button>
                  )}
                  {loaded !== COLONY_BRAIN && (
                    <button className={`${btnLink} mt-0.5 block text-xs`} onClick={() => loadBrain(COLONY_BRAIN)}>
                      Switch to the evolved colony brain
                    </button>
                  )}
                </p>
              )}
            </div>
            <button className={`${btnPrimary} w-full`} onClick={() => rebuild()}>Build world</button>
          </div>
        </Panel>

        <Panel title="Sandbox tools">
          <Segmented label="Tool" value={tool} onChange={setTool} options={TOOLS} />
          {tool !== 'inspect' && (
            <label className="mt-3 block space-y-1.5">
              <FieldLabel value={brush}>Brush size</FieldLabel>
              <input type="range" min={1} max={8} step={0.5} value={brush} onChange={(e) => setBrush(Number(e.target.value))} className="w-full" />
            </label>
          )}
          <p className="mt-2 text-xs text-muted">
            {tool === 'inspect' ? 'Click an ant to inspect it.' : 'Left-drag on the world to paint, right-drag to orbit.'} Edits apply live.
          </p>
        </Panel>

        <Panel title="Experiments">
          <label className="block space-y-1.5">
            <FieldLabel value={`${removePct}%`}>Remove ants</FieldLabel>
            <input type="range" min={10} max={80} step={5} value={removePct} onChange={(e) => setRemovePct(Number(e.target.value))} className="w-full" />
          </label>
          <button className={`${btn} mt-2 w-full`} onClick={() => sim.removeFraction(removePct / 100)}>Remove {removePct}% now</button>
          <div className="mt-3">
            <Toggle label="Pheromones" checked={signals.pheromones} onChange={(v) => setSignal('pheromones', v)} />
            <Toggle label="Ant-to-ant signals" checked={signals.antSignals} onChange={(v) => setSignal('antSignals', v)} hint="Spikes carried between ants that touch" />
            <Toggle label="Colony signal" checked={signals.colonySignal} onChange={(v) => setSignal('colonySignal', v)} hint="Average colony activity fed back to every ant" />
          </div>
        </Panel>

        <Panel title="Show">
          <Toggle label="Job rings under ants" checked={layers.jobRings} onChange={(v) => setLayer('jobRings', v)} />
          <Toggle label="Pheromone trails" checked={layers.pheromone} onChange={(v) => setLayer('pheromone', v)} />
          <Toggle label="Food scent" checked={layers.scent} onChange={(v) => setLayer('scent', v)} />
          <Toggle label="Water" checked={layers.water} onChange={(v) => setLayer('water', v)} />
        </Panel>
      </SidePanel>
      {leftFolded ? (
        <div />
      ) : (
        <Splitter
          label="Resize left panel"
          value={layout.left}
          min={LEFT_MIN}
          max={LEFT_MAX}
          step={10}
          reset={272}
          onChange={(v) => setLayout('left', v)}
          fromPointer={(x, box) => x - box.left - PAD - DIVIDER / 2}
        />
      )}

      {/* Center: colony world and brain side by side */}
      <main className="grid min-h-0" style={{ gridTemplateColumns: `minmax(0, ${layout.split}fr) ${DIVIDER}px minmax(0, ${1 - layout.split}fr)` }}>
        <div className="relative min-h-0 overflow-hidden rounded-lg border border-line bg-stage">
          {view === 'nest' ? (
            <>
              <NestView attach={sim.attachNest} selected={selected} follow={follow !== 'off'} onSelectAnt={setSelected} />
              {(() => {
                // Say why the nest might look empty: paused, switched off, or ants that cannot dig yet.
                const untrained = brain === 'neural' && !loaded;
                if (running && !untrained && s?.underground) return null;
                return (
                  <div className="absolute inset-x-3 top-14 mx-auto max-w-sm rounded-lg border border-line bg-surface/95 p-3 text-[13px] shadow-lg">
                    {!s?.underground ? (
                      <p>The nest is switched off. Choose how many ants fit underground in the Nest underground panel.</p>
                    ) : (
                      <>
                        {!running && <p className="mb-2">Paused. Ants only walk in and dig while the simulation runs.</p>}
                        {untrained && (
                          <p className="mb-2 text-muted">
                            The ants have untrained brains (random weights), so few find the entrance and those that do barely dig. With
                            the evolved colony brain they dig, carry soil up, and feed the queen and larvae.
                          </p>
                        )}
                        <div className="flex flex-wrap gap-1.5">
                          {!running && <button className={btnPrimary} onClick={() => sim.play()}>Play</button>}
                          {untrained && (
                            <button className={running ? btnPrimary : btn} onClick={() => { loadBrain(COLONY_BRAIN); sim.play(); }}>
                              Use the evolved colony brain
                            </button>
                          )}
                        </div>
                      </>
                    )}
                  </div>
                );
              })()}
            </>
          ) : view === '3d' ? (
            <World3DView attach={sim.attach} interaction={interaction} events={worldEvents} selected={selected} follow={spectate ? 'off' : follow} cutaway={cutaway} onCutaway={setCutaway} spectate={spectate} onSpectate={setSpectate} />
          ) : (
            <WorldMapView attach={sim.attach} onResize={sim.redraw} interaction={interaction} events={worldEvents} selected={selected} follow={follow} />
          )}
          <div className="absolute top-2.5 left-2.5 flex gap-1.5">
            <div className="rounded-md bg-canvas/85 backdrop-blur-sm">
              <Segmented label="World view" value={view} onChange={setView} options={[{ value: '3d', label: '3D' }, { value: 'map', label: 'Map' }, { value: 'nest', label: 'Nest' }]} />
            </div>
            {view === '3d' && (
              <button aria-pressed={cutaway} onClick={() => setCutaway(!cutaway)} className={`${btn} ${cutaway ? 'border-accent text-accent' : ''}`}>
                {cutaway ? 'Hide nest' : 'Show nest'}
              </button>
            )}
            {view === '3d' && (
              <button aria-pressed={spectate} onClick={() => setSpectate(!spectate)} className={`${btn} ${spectate ? 'border-accent text-accent' : ''}`}>
                {spectate ? 'Leave spectator' : 'Spectator'}
              </button>
            )}
            {selected !== null && (
              <div className="rounded-md bg-canvas/85">
                <Segmented
                  label={`Camera for ant ${selected}`}
                  value={follow}
                  onChange={setFollow}
                  options={[
                    { value: 'off', label: 'Free' },
                    { value: 'chase', label: `Follow ${selected}` },
                    ...(view === '3d' ? [{ value: 'above' as const, label: 'Above' }] : []),
                  ]}
                />
              </div>
            )}
          </div>
          {view !== 'map' && (
            <p className="pointer-events-none absolute right-2.5 bottom-2.5 rounded-md bg-canvas/80 px-2 py-1 text-xs text-muted">
              {view === '3d' && spectate
                ? 'Spectator: W A S D fly, Space up, Shift down, Ctrl faster. Click to look with the mouse (or drag), scroll for speed, Esc to leave'
                : view === '3d' ? 'Drag to orbit, scroll to zoom, right-drag to pan' : 'Scroll to zoom, drag to pan, double-click to reset. Hover an ant to see what it is doing, click to select it'}
            </p>
          )}
        </div>

        <Splitter
          label="Resize world and brain views"
          value={layout.split}
          min={0.2}
          max={0.8}
          step={0.02}
          reset={0.5}
          onChange={(v) => setLayout('split', v)}
          fromPointer={(x, box) => (x - box.left) / box.width}
        />
        <div className="relative min-h-0 overflow-hidden rounded-lg border border-line bg-stage">
          {showAntBrain && (
            <div className={`absolute inset-x-0 top-0 ${showColonyBrain ? 'h-[58%] border-b border-line' : 'h-full'}`}>
              <AntBrainView attach={sim.attachAntBrain} info={sim.info} />
              <ul className={`pointer-events-none absolute inset-x-3.5 flex flex-wrap gap-x-3 text-[11px] text-muted ${showColonyBrain ? 'bottom-1.5' : 'bottom-8'}`}>
                {BRAIN_KEY}
                <li className="flex items-center gap-1.5"><span className="size-2 rounded-full bg-data-grown" />Grown while learning</li>
                <li className="flex items-center gap-1.5"><span className="h-0.5 w-3 bg-[#3f7fc4]" />Wiring</li>
                <li className="flex items-center gap-1.5"><span className="h-0.5 w-3 bg-[#ffe3ae]" />Excites now</li>
                <li className="flex items-center gap-1.5"><span className="h-0.5 w-3 bg-[#f0705c]" />Inhibits now</li>
              </ul>
            </div>
          )}
          {showColonyBrain && (
            <div className={`absolute inset-x-0 bottom-0 ${showAntBrain ? 'h-[42%]' : 'h-full'}`}>
              <BrainView attachBrain={sim.attachBrain} events={brainEvents} selected={selected} />
              {showAntBrain && <h2 className="pointer-events-none absolute top-2.5 left-3.5 text-[13px] font-semibold">Ant {selected} in the colony brain</h2>}
            </div>
          )}
          <div className="pointer-events-none absolute top-3 left-3.5">
            <h2 className="text-[13px] font-semibold">{showAntBrain ? `Ant ${selected}'s own brain` : 'Colony brain'}</h2>
            {!showAntBrain && (
              <ul className="mt-1.5 space-y-0.5 text-xs text-muted">
                {BRAIN_KEY}
                <li className="flex items-center gap-2"><span className="size-2 rounded-full bg-ink" />Colony neuron (job colour)</li>
              </ul>
            )}
          </div>
          <p className="pointer-events-none absolute right-3.5 bottom-2.5 text-right text-xs text-muted tabular-nums">
            {!s
              ? ''
              : showAntBrain
                ? s.antBrain
                  ? `Its weights differ from the founding brain by ${s.antBrain.drift.toFixed(3)} (RMS)${s.learning.on ? `, reward earned ${s.antBrain.reward.toFixed(1)}, ${s.antBrain.grown} neurons grown` : ''}`
                  : ''
                : brain === 'neural'
                ? `${neurons.toLocaleString()} neurons, ${s.stats.links} connections, ${s.stats.firing} firing`
                : brain === 'instinct'
                  ? 'Demonstrator: hand-written rules, no neurons to show'
                  : 'No brain: ants act at random (baseline)'}
          </p>
          {selected !== null && (
            <div className="absolute top-2.5 right-2.5 flex gap-1.5">
              {brain === 'neural' && (
                <div className="rounded-md bg-canvas/85">
                  <Segmented label="Brain view" value={brainTab} onChange={setBrainTab} options={[{ value: 'both', label: 'Both' }, { value: 'ant', label: `Ant ${selected}` }, { value: 'colony', label: 'Colony' }]} />
                </div>
              )}
              <button className={btn} onClick={() => setSelected(null)}>Deselect</button>
            </div>
          )}
        </div>
      </main>

      {rightFolded ? (
        <div />
      ) : (
        <Splitter
          label="Resize right panel"
          value={layout.right}
          min={RIGHT_MIN}
          max={RIGHT_MAX}
          step={10}
          reset={340}
          onChange={(v) => setLayout('right', v)}
          fromPointer={(x, box) => box.right - PAD - DIVIDER / 2 - x}
        />
      )}
      {/* Right: current brain, learning, inspector, readouts */}
      <SidePanel label="Details" side="right" folded={rightFolded} onFold={setRightFolded}>
        <Panel title="Running now">
          <p className="text-[15px] font-medium">{s?.controller ?? 'Starting'}</p>
          <p className="mt-1 text-xs text-muted">
            {brain === 'instinct'
              ? 'Fixed hand-written rules: the teacher for supervised learning. Nothing here learns.'
              : brain === 'random'
                ? 'No network: random actions, the baseline every brain is compared with.'
                : loaded
                  ? loaded.detail
                  : 'Real neurons with random weights: activity is real, behaviour is aimless until it learns.'}
            {s?.learning.on && ' Learning while living is on, so the weights are changing now.'}
          </p>
        </Panel>
        <ReportPanel r={reporter} />
        <NestPanel
          nest={s?.underground ?? null}
          log={sim.nestLog}
          workers={nestWorkers}
          setWorkers={(n) => {
            setNestWorkersState(n);
            sim.setUnderground(n);
          }}
          showNest={() => setView('nest')}
        />
        <LearningPanel
          t={training}
          frame={s}
          brainKind={brain}
          seed={seed}
          world={presetWorld}
          learnOn={learnOn}
          learnRate={learnRate}
          setLearn={setLearn}
          loadBrain={loadBrain}
          watchDemonstrator={() => {
            setBrain('instinct');
            rebuild('instinct');
          }}
          sandboxBrain={sandboxBrain}
        />
        <Panel title="Ant inspector">
          <Inspector frame={s} ant={selected} info={sim.info} onClear={() => setSelected(null)} />
        </Panel>
        <Panel title="Colony">
          <Row label="Simulated time" value={s ? `${(s.stats.tick / TICKS_PER_SECOND).toFixed(1)} s` : '-'} />
          <Row label="Ants alive" value={s?.stats.antsAlive ?? '-'} />
          <Row label="Colony signal" value={s ? s.stats.colonySignal.toFixed(3) : '-'} />
          <Row label="Food delivered" value={s?.stats.foodDelivered ?? '-'} />
          <Row label="Food on ground" value={s?.stats.foodOnGround ?? '-'} />
          <Row label="Material picked / dropped" value={s ? `${s.stats.materialPickedUp} / ${s.stats.materialDropped}` : '-'} />
          <div className="mt-2 border-t border-line pt-2">
            {JOB_NAMES.map((n, j) => (
              <div key={n} className="flex items-center justify-between py-[3px] text-[13px]">
                <span className="flex items-center gap-2 capitalize"><span className="size-2.5 rounded-full" style={{ background: JOB_COLORS[j] }} />{n}</span>
                <span className="tabular-nums">{s ? s.stats[JOB_KEYS[j]] : '-'}</span>
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Water">
          <Row label="In per sim second" value={s ? s.waterInPerSec.toFixed(3) : '-'} />
          <Row label="Out per sim second" value={s ? s.waterOutPerSec.toFixed(3) : '-'} />
          <Row label="Standing water" value={s ? s.stats.waterStored.toFixed(1) : '-'} />
        </Panel>
        <Panel title="Run fingerprint">
          <p className="font-mono text-xs break-all">{s?.stateHash ?? '-'}</p>
          <p className="mt-1 text-xs text-muted">Same settings and no edits give the same fingerprint at the same tick.</p>
        </Panel>
      </SidePanel>

      {/* Bottom: playback. Folded, it keeps only Play and the speed readout. */}
      <footer className={`col-span-full flex flex-wrap items-center gap-2 rounded-lg border border-line bg-surface px-3 ${barFolded ? 'py-0.5' : 'py-2'}`}>
        <button className={barFolded ? `${btnLink} min-w-12 py-1 text-left` : `${btnPrimary} min-w-24`} onClick={() => (running ? sim.pause() : sim.play())}>{running ? 'Pause' : 'Play'}</button>
        {!barFolded && (
          <>
            <button className={btn} disabled={running} onClick={() => sim.step(1)}>Step 1 tick</button>
            <button className={btn} disabled={running} onClick={() => sim.step(TICKS_PER_SECOND)}>Step 1 s</button>
            <span className="ml-5 text-[13px] text-muted">Speed</span>
            <div className="w-64">
              <Segmented
                label="Speed"
                value={String(speedIdx)}
                onChange={(v) => {
                  const i = Number(v);
                  setSpeedIdx(i);
                  sim.setSpeed(SPEEDS[i].value);
                }}
                options={SPEEDS.map((sp, i) => ({ value: String(i), label: sp.label }))}
              />
            </div>
          </>
        )}
        {sim.error && <span className="text-[13px] text-danger">Error: {sim.error}</span>}
        <span className="ml-auto text-xs text-muted tabular-nums">
          {running ? (s?.measuredTicksPerSec ?? 0).toFixed(0) : 0} ticks/s measured, {TICKS_PER_SECOND} ticks = 1 simulated second
        </span>
        <button
          className="flex items-center rounded-md p-1.5 text-muted hover:bg-raised hover:text-ink"
          aria-expanded={!barFolded}
          aria-label="Playback bar"
          title={barFolded ? 'Open the playback bar' : 'Fold the playback bar'}
          onClick={() => setBarFolded(!barFolded)}
        >
          <FoldArrow to={barFolded ? 'up' : 'down'} />
        </button>
      </footer>
    </div>
  );
}
