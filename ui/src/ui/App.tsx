import { useMemo, useRef, useState } from 'react';
import { DEFAULT_ANTS, JOB_NAMES, TICKS_PER_SECOND } from '../engine/constants';
import { Tool } from '../engine/engine';
import { JOB_COLORS } from '../render/worldRenderer';
import type { Interaction } from '../render3d/World3D';
import type { RunRequest, SimSpeed } from '../workers/protocol';
import { BrainView } from './BrainView';
import { btn, Panel, Row, Segmented, Toggle } from './controls';
import { Inspector } from './Inspector';
import { LearningPanel } from './LearningPanel';
import { Splitter } from './Splitter';
import { type BrainRecord, useTraining } from './useTraining';
import { useSimulation } from './useSimulation';
import { World3DView, WorldMapView } from './WorldView';

const JOB_KEYS = ['jobSearching', 'jobCarrying', 'jobBuilding', 'jobResting'];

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
const MAX_ANTS = 1000;

export function App() {
  const [preset, setPreset] = useState(params.get('preset') ?? 'foraging');
  const [seed, setSeed] = useState(Math.max(0, Math.floor(Number(params.get('seed')) || 1)));
  const [antCount, setAntCount] = useState(Math.max(MIN_ANTS, Math.min(MAX_ANTS, Number(params.get('ants')) || DEFAULT_ANTS)));
  const [brain, setBrain] = useState<'neural' | 'random' | 'instinct'>(
    params.get('brain') === 'random' ? 'random' : params.get('brain') === 'instinct' ? 'instinct' : 'neural',
  );
  /** A trained brain loaded into the sandbox (null = the untrained one for this seed). */
  const [loaded, setLoaded] = useState<BrainRecord | null>(null);
  const [learnOn, setLearnOn] = useState(false);
  const [learnRate, setLearnRate] = useState(0.002);
  const [signals, setSignalsState] = useState({ pheromones: true, antSignals: true, colonySignal: true });
  const [layers, setLayers] = useState({ jobRings: true, pheromone: true, scent: false, water: true });
  const [view, setView] = useState<'3d' | 'map'>(params.get('view') === 'map' ? 'map' : '3d');
  const [speedIdx, setSpeedIdx] = useState(urlSpeed >= 0 && urlSpeed < SPEEDS.length ? urlSpeed : 0);
  const [tool, setTool] = useState<ToolId>('inspect');
  const [brush, setBrush] = useState(2);
  const [removePct, setRemovePct] = useState(30);
  const [selected, setSelected] = useState<number | null>(params.get('ant') !== null ? Number(params.get('ant')) : null);
  const [follow, setFollow] = useState(params.get('follow') === '1');
  /** Panel sizes, all adjustable with the dividers and remembered: left and right panel widths
   *  in pixels, and the share of the centre given to the world view (the brain gets the rest). */
  const [layout, setLayoutState] = useState(() => {
    const d = { left: 250, right: 330, split: 0.5 };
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
  const presetWorld = sim.info?.presets.find((p) => p.id === preset)?.config ?? null;
  const s = sim.stats;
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

  const alive = s?.stats.antsAlive ?? 0;
  const neurons = alive * 32;

  return (
    <div
      className="grid h-full grid-rows-[auto_1fr_auto] gap-y-2 p-2"
      style={{ gridTemplateColumns: `${layout.left}px ${DIVIDER}px minmax(0, 1fr) ${DIVIDER}px ${layout.right}px` }}
    >
      {/* Top: goal and current lesson */}
      <header className="col-span-full flex flex-wrap items-center gap-4 rounded-md border border-lab-line bg-lab-panel px-4 py-2">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">Neuro Colony Cortex</h1>
          <p className="text-xs text-lab-muted">A simplified model of a colony as one brain. Not an exact ant brain.</p>
        </div>
        <label className="flex min-w-72 flex-1 flex-col gap-1">
          <span className="text-xs text-lab-muted">What should this colony learn?</span>
          <input disabled placeholder="Lesson generator arrives in Stage 6" className="rounded border border-lab-line bg-lab-bg px-2 py-1.5 placeholder:text-lab-muted" />
        </label>
        <div className="text-sm">
          <span className="text-lab-muted">Current lesson: </span>none (sandbox)
        </div>
      </header>

      {/* Left: world, sandbox and experiment settings */}
      <aside className="flex min-h-0 flex-col gap-2 overflow-y-auto">
        <Panel title="World">
          <label className="mb-2 flex flex-col gap-1">
            <span className="text-lab-muted">Preset</span>
            <select value={preset} onChange={(e) => setPreset(e.target.value)} className="rounded border border-lab-line bg-lab-bg px-2 py-1.5">
              {(sim.info?.presets ?? []).map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
            </select>
          </label>
          <label className="mb-2 flex flex-col gap-1">
            <span className="text-lab-muted">Seed</span>
            <div className="flex gap-1">
              <input type="number" value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} className="w-full rounded border border-lab-line bg-lab-bg px-2 py-1.5 font-mono" />
              <button className={btn} onClick={() => setSeed(Math.floor(Math.random() * 1e6))}>New</button>
            </div>
          </label>
          <label className="mb-2 flex flex-col gap-1">
            <span className="flex justify-between text-lab-muted">Ants <span className="font-mono text-lab-text">{antCount}</span></span>
            <input type="range" min={MIN_ANTS} max={MAX_ANTS} step={10} value={antCount} onChange={(e) => setAntCount(Number(e.target.value))} className="accent-lab-accent" />
          </label>
          <div className="mb-3 flex flex-col gap-1">
            <span className="text-lab-muted">Ant brains</span>
            <Segmented
              label="Ant brains"
              value={brain}
              onChange={setBrain}
              options={[
                { value: 'neural', label: 'Neural network', title: 'Ant networks: untrained, or a trained brain loaded from Machine learning' },
                { value: 'instinct', label: 'Demonstrator', title: 'The hand-written rules supervised learning imitates (not a network)' },
                { value: 'random', label: 'No brain', title: 'Random actions, the baseline' },
              ]}
            />
            {brain === 'neural' && (
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="text-lab-muted">{loaded ? loaded.label : 'untrained (random weights)'}</span>
                {loaded && (
                  <button className="text-lab-accent underline" onClick={() => loadBrain(null)}>
                    untrained
                  </button>
                )}
              </div>
            )}
          </div>
          <button className={`${btn} w-full`} onClick={() => rebuild()}>Build world</button>
        </Panel>

        <Panel title="Sandbox tools">
          <Segmented label="Tool" value={tool} onChange={setTool} options={TOOLS} />
          {tool !== 'inspect' && (
            <label className="mt-2 flex flex-col gap-1">
              <span className="flex justify-between text-lab-muted">Brush <span className="font-mono text-lab-text">{brush}</span></span>
              <input type="range" min={1} max={8} step={0.5} value={brush} onChange={(e) => setBrush(Number(e.target.value))} className="accent-lab-accent" />
            </label>
          )}
          <p className="mt-2 text-xs text-lab-muted">
            {tool === 'inspect' ? 'Click an ant to inspect it.' : 'Left-drag on the world to paint. Right-drag orbits.'} Edits apply live.
          </p>
        </Panel>

        <Panel title="Experiments">
          <label className="flex flex-col gap-1">
            <span className="flex justify-between text-lab-muted">Remove ants <span className="font-mono text-lab-text">{removePct}%</span></span>
            <input type="range" min={10} max={80} step={5} value={removePct} onChange={(e) => setRemovePct(Number(e.target.value))} className="accent-lab-accent" />
          </label>
          <button className={`${btn} mt-1 w-full`} onClick={() => sim.removeFraction(removePct / 100)}>Remove {removePct}% now</button>
          <div className="mt-3 space-y-1">
            <Toggle label="Pheromones" checked={signals.pheromones} onChange={(v) => setSignal('pheromones', v)} />
            <Toggle label="Ant-to-ant signals" checked={signals.antSignals} onChange={(v) => setSignal('antSignals', v)} hint="Spikes carried between ants that touch" />
            <Toggle label="Colony signal" checked={signals.colonySignal} onChange={(v) => setSignal('colonySignal', v)} hint="Average colony activity fed back to every ant" />
          </div>
          <p className="mt-2 text-xs text-lab-muted">Recovery measurement and trained-vs-untrained comparisons arrive with training.</p>
        </Panel>

        <Panel title="Show layers">
          <Toggle label="Job rings under ants" checked={layers.jobRings} onChange={(v) => setLayer('jobRings', v)} />
          <Toggle label="Pheromone trails" checked={layers.pheromone} onChange={(v) => setLayer('pheromone', v)} />
          <Toggle label="Food scent" checked={layers.scent} onChange={(v) => setLayer('scent', v)} />
          <Toggle label="Water" checked={layers.water} onChange={(v) => setLayer('water', v)} />
        </Panel>
      </aside>
      <Splitter
        label="Resize left panel"
        value={layout.left}
        min={LEFT_MIN}
        max={LEFT_MAX}
        step={10}
        reset={250}
        onChange={(v) => setLayout('left', v)}
        fromPointer={(x, box) => x - box.left - PAD - DIVIDER / 2}
      />

      {/* Center: colony world and brain side by side */}
      <main className="grid min-h-0" style={{ gridTemplateColumns: `minmax(0, ${layout.split}fr) ${DIVIDER}px minmax(0, ${1 - layout.split}fr)` }}>
        <div className="relative min-h-0 overflow-hidden rounded-md border border-lab-line bg-black">
          {view === '3d' ? (
            <World3DView attach={sim.attach} interaction={interaction} events={worldEvents} selected={selected} follow={follow} />
          ) : (
            <WorldMapView attach={sim.attach} onResize={sim.redraw} interaction={interaction} events={worldEvents} selected={selected} follow={false} />
          )}
          <div className="absolute top-2 left-2 flex gap-1" role="group" aria-label="World view">
            {(['3d', 'map'] as const).map((v) => (
              <button
                key={v}
                aria-pressed={view === v}
                onClick={() => setView(v)}
                className={`rounded border px-2.5 py-1 text-xs font-medium ${view === v ? 'border-lab-accent bg-lab-panel/90 text-lab-accent' : 'border-lab-line bg-lab-panel/80 text-lab-text hover:border-lab-accent'}`}
              >
                {v === '3d' ? '3D' : 'Map'}
              </button>
            ))}
            {view === '3d' && selected !== null && (
              <button
                aria-pressed={follow}
                onClick={() => setFollow(!follow)}
                className={`rounded border px-2.5 py-1 text-xs font-medium ${follow ? 'border-lab-accent bg-lab-panel/90 text-lab-accent' : 'border-lab-line bg-lab-panel/80 text-lab-text hover:border-lab-accent'}`}
              >
                Follow ant #{selected}
              </button>
            )}
          </div>
          {view === '3d' && (
            <p className="pointer-events-none absolute right-2 bottom-2 rounded bg-lab-panel/80 px-2 py-1 text-xs text-lab-muted">
              Drag to orbit, scroll to zoom, right-drag to pan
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
        <div className="relative min-h-0 overflow-hidden rounded-md border border-lab-line bg-black">
          <BrainView attachBrain={sim.attachBrain} events={brainEvents} selected={selected} />
          <div className="pointer-events-none absolute top-2 left-3 text-xs text-lab-muted">
            <div className="font-semibold tracking-wide text-lab-text">LIVE COLONY BRAIN</div>
            <div className="mt-1 flex flex-col gap-0.5">
              <span><span className="mr-1.5 inline-block size-2 rounded-full bg-[#4fa3ff]" />senses</span>
              <span><span className="mr-1.5 inline-block size-2 rounded-full bg-[#c58bff]" />memory</span>
              <span><span className="mr-1.5 inline-block size-2 rounded-full bg-[#ffd27a]" />actions</span>
              <span><span className="mr-1.5 inline-block size-2 rounded-full bg-white" />colony neuron (job colour)</span>
            </div>
          </div>
          <p className="pointer-events-none absolute right-3 bottom-2 text-right font-mono text-xs text-lab-muted italic">
            {!s
              ? ''
              : brain === 'neural'
                ? `${neurons.toLocaleString()} neurons · ${s.stats.links} connections · ${s.stats.firing} firing`
                : brain === 'instinct'
                  ? 'demonstrator: hand-written rules, no neurons to show'
                  : 'no brain: ants act at random (baseline)'}
          </p>
          {selected !== null && (
            <button className="absolute top-2 right-2 rounded border border-lab-line bg-lab-panel/80 px-2.5 py-1 text-xs hover:border-lab-accent" onClick={() => setSelected(null)}>
              Whole brain
            </button>
          )}
        </div>
      </main>

      <Splitter
        label="Resize right panel"
        value={layout.right}
        min={RIGHT_MIN}
        max={RIGHT_MAX}
        step={10}
        reset={330}
        onChange={(v) => setLayout('right', v)}
        fromPointer={(x, box) => box.right - PAD - DIVIDER / 2 - x}
      />
      {/* Right: controller, ant inspector, readouts */}
      <aside className="flex min-h-0 flex-col gap-2 overflow-y-auto">
        <Panel title="Ant brains">
          <p className="font-mono text-sm text-lab-warn">{s?.controller ?? '...'}</p>
          <p className="mt-1 text-xs text-lab-muted">
            {brain === 'instinct'
              ? 'Fixed hand-written rules: the teacher for supervised learning. Nothing here learns.'
              : brain === 'random'
                ? 'No network: random actions, the baseline every brain is compared with.'
                : loaded
                  ? loaded.detail
                  : 'Real neurons with random weights: activity is real, behaviour is aimless until it learns.'}
            {s?.learning.on && ' Learning while living is on: the weights are changing now.'}
          </p>
        </Panel>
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
          <div className="mt-2 border-t border-lab-line pt-2">
            {JOB_NAMES.map((n, j) => (
              <div key={n} className="flex items-center justify-between py-0.5">
                <span className="flex items-center gap-2"><span className="inline-block size-3 rounded-full" style={{ background: JOB_COLORS[j] }} />{n}</span>
                <span className="font-mono tabular-nums">{s ? s.stats[JOB_KEYS[j]] : '-'}</span>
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
          <p className="mt-1 text-xs text-lab-muted">Same settings and no edits give the same fingerprint at the same tick.</p>
        </Panel>
      </aside>

      {/* Bottom: playback */}
      <footer className="col-span-full flex flex-wrap items-center gap-2 rounded-md border border-lab-line bg-lab-panel px-4 py-2">
        <button className={`${btn} min-w-20`} onClick={() => (running ? sim.pause() : sim.play())}>{running ? 'Pause' : 'Play'}</button>
        <button className={btn} disabled={running} onClick={() => sim.step(1)}>Step 1</button>
        <button className={btn} disabled={running} onClick={() => sim.step(TICKS_PER_SECOND)}>Step 1 s</button>
        <span className="ml-4 text-lab-muted">Speed</span>
        <div className="flex gap-1" role="group" aria-label="Speed">
          {SPEEDS.map((sp, i) => (
            <button
              key={sp.label}
              aria-pressed={i === speedIdx}
              className={`${btn} ${i === speedIdx ? 'border-lab-accent text-lab-accent' : ''}`}
              onClick={() => { setSpeedIdx(i); sim.setSpeed(sp.value); }}
            >
              {sp.label}
            </button>
          ))}
        </div>
        <span className="ml-auto font-mono text-sm text-lab-muted">
          measured {running ? (s?.measuredTicksPerSec ?? 0).toFixed(0) : 0} ticks/s ({TICKS_PER_SECOND} ticks = 1 sim second)
        </span>
        {sim.error && <span className="text-red-400">Error: {sim.error}</span>}
      </footer>
    </div>
  );
}
