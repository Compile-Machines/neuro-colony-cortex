import { TICKS_PER_SECOND } from '../engine/constants';
import { Engine, Field, type Sim } from '../engine/engine';
import wasmUrl from '../engine/cortex_engine.wasm?url';
import type { FromSimWorker, LiveFrame, SimSpeed, StaticFrame, ToSimWorker } from './protocol';

const ctx = self as unknown as {
  postMessage(msg: FromSimWorker, transfer?: Transferable[]): void;
  onmessage: ((e: MessageEvent<ToSimWorker>) => void) | null;
};

const FRAME_MS = 33;
const SLICE_MS = 12;
/** Ticks per engine call: big enough to amortise the call, small enough to keep frames smooth. */
const BATCH = 8;

let engine: Engine | null = null;
let sim: Sim | null = null;
let running = false;
let speed: SimSpeed = TICKS_PER_SECOND;
let carry = 0;
let lastLoop = 0;
let lastFrame = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
let windowStart = 0;
let windowTicks = 0;
let measuredTps = 0;
let inRate = 0;
let outRate = 0;
let prevSourced = 0;
let prevDrained = 0;
let lastStatsTick: number | null = null;
let staticVersion = 0;
let controllerName = '';
let learningOn = false;
let learningRate = 0.001;
let nestWorkers = 40;
let watchedAnt: number | null = null;
let nestSeed = 0;
/** The 3D nest grids are heavy (about 1.5 MB): sent only when they changed, at most 4 times a second. */
let gridsSentVersion = -1;
let gridsSentAt = 0;
function wantGrids(): boolean {
  const now = performance.now();
  const v = sim?.undergroundVersion() ?? -1;
  if (v === gridsSentVersion && now - gridsSentAt < 1000) return false;
  if (now - gridsSentAt < 250) return false;
  gridsSentVersion = v;
  gridsSentAt = now;
  return true;
}
/** A new nest: send its grids with the next frame. */
function resetGrids(): void {
  gridsSentVersion = -1;
  gridsSentAt = 0;
}

const post = (m: FromSimWorker, t?: Transferable[]) => ctx.postMessage(m, t);

/** Run up to n ticks, stopping at the deadline. Returns ticks done. */
function runTicks(n: number, deadline: number): number {
  if (!sim) return 0;
  let done = 0;
  while (done < n && performance.now() < deadline) {
    const k = Math.min(BATCH, n - done);
    sim.step(k);
    done += k;
  }
  windowTicks += done;
  return done;
}

function sendStatic(): void {
  if (!sim) return;
  const msg: StaticFrame = {
    type: 'static',
    width: sim.width,
    height: sim.height,
    elevation: sim.f32(Field.Elevation).slice(),
    wall: sim.u8(Field.Wall).slice(),
    nest: sim.u8(Field.Nest).slice(),
  };
  post(msg);
}

function sendFrame(): void {
  if (!sim) return;
  if (sim.staticVersion() !== staticVersion) {
    staticVersion = sim.staticVersion();
    sendStatic();
  }
  const stats = sim.stats();
  const links = sim.links();
  // Water rates per simulated second, smoothed between frames.
  const ticks = Math.max(1, stats.tick - (lastStatsTick ?? stats.tick - 1));
  const inNow = ((stats.waterSourced - prevSourced) / ticks) * TICKS_PER_SECOND;
  const outNow = ((stats.waterDrained - prevDrained) / ticks) * TICKS_PER_SECOND;
  if (stats.tick !== lastStatsTick) {
    inRate += (inNow - inRate) * 0.2;
    outRate += (outNow - outRate) * 0.2;
  }
  prevSourced = stats.waterSourced;
  prevDrained = stats.waterDrained;
  lastStatsTick = stats.tick;

  const msg: LiveFrame = {
    type: 'frame',
    running,
    width: sim.width,
    height: sim.height,
    water: sim.f32(Field.Water).slice(),
    pheromone: sim.f32(Field.Pheromone).slice(),
    scent: sim.f32(Field.Scent).slice(),
    food: sim.u8(Field.Food).slice(),
    materialType: sim.u8(Field.MaterialType).slice(),
    materialCount: sim.u8(Field.MaterialCount).slice(),
    antX: sim.f32(Field.AntX).slice(),
    antY: sim.f32(Field.AntY).slice(),
    antHeading: sim.f32(Field.AntHeading).slice(),
    antJob: sim.u8(Field.AntJob).slice(),
    antCarry: sim.u8(Field.AntCarrying).slice(),
    antAlive: sim.u8(Field.AntAlive).slice(),
    antInputs: sim.f32(Field.AntInputs).slice(),
    antHidden: sim.f32(Field.AntHidden).slice(),
    antOutputs: sim.f32(Field.AntOutputs).slice(),
    potential: sim.f32(Field.ColonyPotential).slice(),
    fired: sim.u8(Field.ColonyFired).slice(),
    linkPairs: links.pairs.slice(),
    linkData: links.data.slice(),
    antEvents: sim.u8(Field.AntEvents).slice(),
    learning: sim.learningStats(),
    underground: sim.underground(wantGrids()),
    antBrain: watchedAnt !== null && watchedAnt < sim.antCount ? sim.antBrain(watchedAnt) : null,
    antMind: watchedAnt !== null && watchedAnt < sim.antCount ? sim.antMind(watchedAnt) : null,
    stats,
    waterInPerSec: inRate,
    waterOutPerSec: outRate,
    measuredTicksPerSec: measuredTps,
    controller: controllerName,
    stateHash: sim.hash(),
  };
  post(msg, [
    msg.water.buffer, msg.pheromone.buffer, msg.scent.buffer, msg.food.buffer,
    msg.materialType.buffer, msg.materialCount.buffer, msg.antX.buffer, msg.antY.buffer,
    msg.antHeading.buffer, msg.antJob.buffer, msg.antCarry.buffer, msg.antAlive.buffer,
    msg.antInputs.buffer, msg.antHidden.buffer, msg.antOutputs.buffer, msg.potential.buffer,
    msg.fired.buffer, msg.linkPairs.buffer, msg.linkData.buffer, msg.antEvents.buffer,
  ]);
  lastFrame = performance.now();
}
function loop(): void {
  timer = null;
  if (!running || !sim) return;
  const now = performance.now();
  const dt = Math.min(250, now - lastLoop);
  lastLoop = now;
  if (speed === 'max') {
    runTicks(Infinity, now + SLICE_MS);
  } else {
    carry += (dt * speed) / 1000;
    const n = Math.floor(carry);
    const done = runTicks(n, now + SLICE_MS);
    // If the CPU cannot keep up, drop the backlog instead of piling it up.
    carry = done < n ? 0 : carry - n;
  }
  if (now - windowStart >= 1000) {
    measuredTps = (windowTicks * 1000) / (now - windowStart);
    windowStart = now;
    windowTicks = 0;
  }
  if (performance.now() - lastFrame >= FRAME_MS) sendFrame();
  timer = setTimeout(loop, speed === 'max' ? 0 : 8);
}

function start(): void {
  if (running || !sim) return;
  running = true;
  lastLoop = windowStart = performance.now();
  windowTicks = 0;
  carry = 0;
  if (!timer) timer = setTimeout(loop, 0);
}

let mindsOn = false;

// Messages that arrive before the engine has loaded wait here.
const queue: ToSimWorker[] = [];

function handle(m: ToSimWorker): void {
  if (!engine) {
    queue.push(m);
    return;
  }
  switch (m.type) {
    case 'init': {
      running = false;
      sim?.free();
      sim = null;
      const preset = engine.info.presets.find((p) => p.id === m.run.presetId);
      const world = m.run.world ?? preset?.config;
      if (!world) throw new Error(`unknown world preset "${m.run.presetId}"`);
      sim = engine.createSim({
        world,
        antCount: m.run.antCount,
        seed: m.run.seed,
        pheromonesEnabled: m.run.pheromonesEnabled,
        controller: m.run.controller ?? 'neural',
        genome: m.run.genome,
        brainLabel: m.run.brainLabel,
      });
      if (learningOn) sim.setLearning(true, learningRate);
      if (mindsOn) sim.setMinds(true, m.run.seed);
      nestSeed = m.run.seed;
      sim.setUnderground(nestSeed, nestWorkers);
      resetGrids();
      staticVersion = sim.staticVersion();
      controllerName = sim.controllerName();
      inRate = outRate = prevSourced = prevDrained = 0;
      lastStatsTick = null;
      measuredTps = 0;
      sendStatic();
      sendFrame();
      break;
    }
    case 'play':
      start();
      break;
    case 'watchAnt':
      watchedAnt = m.ant;
      if (!running) sendFrame();
      break;
    case 'underground':
      nestWorkers = m.workers;
      sim?.setUnderground(nestSeed, nestWorkers);
      resetGrids();
      sendFrame();
      break;
    case 'pause':
      running = false;
      measuredTps = 0;
      sendFrame();
      break;
    case 'step':
      running = false;
      runTicks(m.ticks, Infinity);
      sendFrame();
      break;
    case 'speed':
      speed = m.speed;
      break;
    case 'signals':
      sim?.setSignals(m.pheromones, m.antSignals, m.colonySignal);
      break;
    case 'edit':
      sim?.edit(m.tool, m.x, m.y, m.radius);
      if (!running) sendFrame();
      break;
    case 'removeFraction':
      sim?.removeFraction(m.fraction);
      if (!running) sendFrame();
      break;
    case 'learning':
      learningOn = m.on;
      learningRate = m.rate;
      sim?.setLearning(m.on, m.rate);
      if (!running) sendFrame();
      break;
    case 'minds':
      mindsOn = m.on;
      sim?.setMinds(m.on, nestSeed);
      if (!running) sendFrame();
      break;
    case 'getGenome':
      post({ type: 'genome', requestId: m.requestId, genome: sim?.genome() ?? null, label: controllerName });
      break;
  }
}

ctx.onmessage = (e) => {
  try {
    handle(e.data);
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};

Engine.load(fetch(wasmUrl))
  .then((e) => {
    engine = e;
    post({ type: 'ready', info: e.info });
    for (const m of queue.splice(0)) ctx.onmessage!(new MessageEvent('message', { data: m }));
  })
  .catch((err) => post({ type: 'error', message: `engine failed to load: ${err}` }));
