import { useState, type ReactNode } from 'react';
import { JOB_COLORS } from '../render/worldRenderer';
import { DEFAULT_ANTS, JOB_NAMES, TICKS_PER_SECOND } from '../engine/constants';
import type { RunRequest, SimSpeed } from '../workers/protocol';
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

function Panel({ title, children, className = '' }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-md border border-lab-line bg-lab-panel p-3 ${className}`}>
      <h2 className="mb-2 text-xs font-semibold tracking-wider text-lab-muted uppercase">{title}</h2>
      {children}
    </section>
  );
}

function Row({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex justify-between gap-2 py-0.5">
      <span className="text-lab-muted">{label}</span>
      <span className="font-mono tabular-nums">{value}</span>
    </div>
  );
}

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center gap-2 py-0.5">
      <input type="checkbox" className="accent-lab-accent" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

const btn =
  'rounded border border-lab-line bg-lab-raised px-3 py-1.5 font-medium hover:border-lab-accent disabled:opacity-40';

/** Optional URL settings, e.g. ?preset=stream&seed=7&ants=400&speed=3&autoplay=1 */
const params = new URLSearchParams(window.location.search);
const urlPreset = params.get('preset');
const urlSpeed = Number(params.get('speed'));
const MIN_ANTS = 50;
const MAX_ANTS = 1000;

export function App() {
  const [preset, setPreset] = useState(urlPreset ?? 'foraging');
  const [seed, setSeed] = useState(Math.max(0, Math.floor(Number(params.get('seed')) || 1)));
  const [antCount, setAntCount] = useState(
    Math.max(MIN_ANTS, Math.min(MAX_ANTS, Number(params.get('ants')) || DEFAULT_ANTS)),
  );
  const [pheromones, setPheromones] = useState(true);
  const [layers, setLayers] = useState({ jobRings: true, pheromone: true, scent: false, water: true });
  const [view, setView] = useState<'3d' | 'map'>(params.get('view') === 'map' ? 'map' : '3d');
  const [speedIdx, setSpeedIdx] = useState(urlSpeed >= 0 && urlSpeed < SPEEDS.length ? urlSpeed : 0);

  const setup = (): RunRequest => ({ presetId: preset, seed, antCount, pheromonesEnabled: pheromones });
  const sim = useSimulation(setup(), SPEEDS[speedIdx].value, params.get('autoplay') === '1');
  const s = sim.stats;
  const running = s?.running ?? false;

  const setLayer = (k: keyof typeof layers, v: boolean) => {
    const next = { ...layers, [k]: v };
    setLayers(next);
    sim.layersRef.current = next;
    sim.redraw();
  };

  return (
    <div className="grid h-full grid-cols-[260px_1fr_300px] grid-rows-[auto_1fr_auto] gap-2 p-2">
      {/* Top: goal and current lesson */}
      <header className="col-span-3 flex flex-wrap items-center gap-4 rounded-md border border-lab-line bg-lab-panel px-4 py-2">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">CortiColony</h1>
          <p className="text-xs text-lab-muted">A simplified model of a colony as one brain. Not an exact ant brain.</p>
        </div>
        <label className="flex min-w-72 flex-1 flex-col gap-1">
          <span className="text-xs text-lab-muted">What should this colony learn?</span>
          <input
            disabled
            placeholder="Lesson generator arrives in Stage 6"
            className="rounded border border-lab-line bg-lab-bg px-2 py-1.5 placeholder:text-lab-muted"
          />
        </label>
        <div className="text-sm">
          <span className="text-lab-muted">Current lesson: </span>
          none (Stage 1 world sandbox)
        </div>
      </header>

      {/* Left: world and experiment settings */}
      <aside className="flex flex-col gap-2 overflow-y-auto">
        <Panel title="World">
          <label className="mb-2 flex flex-col gap-1">
            <span className="text-lab-muted">Preset</span>
            <select value={preset} onChange={(e) => setPreset(e.target.value)} className="rounded border border-lab-line bg-lab-bg px-2 py-1.5">
              {(sim.info?.presets ?? []).map((p) => (
                <option key={p.id} value={p.id}>{p.label}</option>
              ))}
            </select>
          </label>
          <label className="mb-2 flex flex-col gap-1">
            <span className="text-lab-muted">Seed</span>
            <div className="flex gap-1">
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))}
                className="w-full rounded border border-lab-line bg-lab-bg px-2 py-1.5 font-mono"
              />
              <button className={btn} onClick={() => setSeed(Math.floor(Math.random() * 1e6))}>New</button>
            </div>
          </label>
          <label className="mb-3 flex flex-col gap-1">
            <span className="flex justify-between text-lab-muted">Ants <span className="font-mono text-lab-text">{antCount}</span></span>
            <input type="range" min={MIN_ANTS} max={MAX_ANTS} step={10} value={antCount} onChange={(e) => setAntCount(Number(e.target.value))} className="accent-lab-accent" />
          </label>
          <button className={`${btn} w-full`} onClick={() => sim.init(setup())}>Build world</button>
          <p className="mt-2 text-xs text-lab-muted">Same preset, seed and ant count always build the same world and run.</p>
        </Panel>
        <Panel title="Colony signals">
          <Toggle label="Pheromones" checked={pheromones} onChange={(v) => { setPheromones(v); sim.setPheromones(v); }} />
          <p className="mt-1 text-xs text-lab-muted">Ant-to-ant signals and the colony signal arrive in Stage 2.</p>
        </Panel>
        <Panel title="Show layers">
          <Toggle label="Job rings under ants (3D)" checked={layers.jobRings} onChange={(v) => setLayer('jobRings', v)} />
          <Toggle label="Pheromone trails" checked={layers.pheromone} onChange={(v) => setLayer('pheromone', v)} />
          <Toggle label="Food scent" checked={layers.scent} onChange={(v) => setLayer('scent', v)} />
          <Toggle label="Water" checked={layers.water} onChange={(v) => setLayer('water', v)} />
        </Panel>
        <Panel title="Legend">
          <ul className="space-y-1 text-sm">
            {[
              ['#facc46', 'Food'], ['#c48c48', 'Twig'], ['#bec4ce', 'Pebble'], ['#5c626e', 'Wall'],
              ['#9660c8', 'Nest'], ['#1e6eeb', 'Water'], ['#46e682', 'Pheromone'],
            ].map(([c, n]) => (
              <li key={n} className="flex items-center gap-2"><span className="inline-block size-3 rounded-sm" style={{ background: c }} />{n}</li>
            ))}
          </ul>
        </Panel>
      </aside>

      {/* Center: world and brain view */}
      <main className="grid min-h-0 grid-cols-2 gap-2">
        <div className="relative min-h-0 overflow-hidden rounded-md border border-lab-line bg-black">
          {view === '3d' ? <World3DView attach={sim.attach} /> : <WorldMapView attach={sim.attach} onResize={sim.redraw} />}
          <div className="absolute top-2 left-2 flex gap-1" role="group" aria-label="World view">
            {(['3d', 'map'] as const).map((v) => (
              <button
                key={v}
                aria-pressed={view === v}
                onClick={() => setView(v)}
                className={`rounded border px-2.5 py-1 text-xs font-medium backdrop-blur ${view === v ? 'border-lab-accent bg-lab-panel/90 text-lab-accent' : 'border-lab-line bg-lab-panel/70 text-lab-text hover:border-lab-accent'}`}
              >
                {v === '3d' ? '3D' : 'Map'}
              </button>
            ))}
          </div>
          {view === '3d' && (
            <p className="pointer-events-none absolute right-2 bottom-2 rounded bg-lab-panel/80 px-2 py-1 text-xs text-lab-muted">
              Drag to orbit, scroll to zoom, right-drag to pan
            </p>
          )}
        </div>
        <div className="flex min-h-0 flex-col items-center justify-center rounded-md border border-dashed border-lab-line bg-lab-panel p-6 text-center">
          <h2 className="mb-2 font-semibold">Live brain view (3D)</h2>
          <p className="max-w-sm text-sm text-lab-muted">
            Arrives in Stage 4 as an orbitable 3D network, one node per ant. Right now ants have no neural network, so
            there is no neuron activity to show, and nothing is drawn here.
          </p>
        </div>
      </main>

      {/* Right: training controls, readouts */}
      <aside className="flex flex-col gap-2 overflow-y-auto">
        <Panel title="Controller">
          <p className="font-mono text-lab-warn">{s?.controller ?? '...'}</p>
          <p className="mt-1 text-xs text-lab-muted">
            Stage 1: ants act at random. Their senses are computed every tick but nothing uses them yet. Brains arrive
            in Stage 2, training in Stage 3.
          </p>
        </Panel>
        <Panel title="Colony">
          <Row label="Simulated time" value={s ? `${(s.stats.tick / TICKS_PER_SECOND).toFixed(1)} s` : '-'} />
          <Row label="Food delivered" value={s?.stats.foodDelivered ?? '-'} />
          <Row label="Food picked up" value={s?.stats.foodPickedUp ?? '-'} />
          <Row label="Food on ground" value={s?.stats.foodOnGround ?? '-'} />
          <Row label="Material picked / dropped" value={s ? `${s.stats.materialPickedUp} / ${s.stats.materialDropped}` : '-'} />
          <Row label="Material pushed" value={s?.stats.materialPushed ?? '-'} />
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
          <p className="mt-1 text-xs text-lab-muted">Hash of the full state at this tick. Rebuild with the same settings and step to the same tick: it matches.</p>
        </Panel>
      </aside>

      {/* Bottom: playback */}
      <footer className="col-span-3 flex flex-wrap items-center gap-2 rounded-md border border-lab-line bg-lab-panel px-4 py-2">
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
