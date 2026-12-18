import { TICKS_PER_SECOND } from '../sim/constants';
import { Simulation } from '../sim/simulation';
import { sumArray } from '../sim/world';
import type { FromSimWorker, LiveFrame, SimSpeed, StaticFrame, ToSimWorker } from './protocol';

const ctx = self as unknown as {
  postMessage(msg: FromSimWorker, transfer?: Transferable[]): void;
  onmessage: ((e: MessageEvent<ToSimWorker>) => void) | null;
};

const FRAME_MS = 33;
const SLICE_MS = 12;

let sim: Simulation | null = null;
let running = false;
let speed: SimSpeed = TICKS_PER_SECOND;
let carry = 0;
let lastLoop = 0;
let lastFrame = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
// measured throughput
let windowStart = 0;
let windowTicks = 0;
let measuredTps = 0;
// smoothed water rates
let inRate = 0;
let outRate = 0;

function runTicks(n: number, deadline: number): number {
  if (!sim) return 0;
  let done = 0;
  while (done < n && performance.now() < deadline) {
    sim.step();
    inRate += (sim.lastSourced - inRate) * 0.02;
    outRate += (sim.lastDrain - outRate) * 0.02;
    done++;
  }
  windowTicks += done;
  return done;
}

function sendStatic(): void {
  if (!sim) return;
  const w = sim.world;
  const msg: StaticFrame = {
    type: 'static',
    width: w.width,
    height: w.height,
    elevation: w.elevation.slice(),
    wall: w.wall.slice(),
    nest: w.nest.slice(),
    waterDrain: w.waterDrain.slice(),
    waterSources: w.waterSources.slice(),
  };
  ctx.postMessage(msg);
}

function sendFrame(): void {
  if (!sim) return;
  const w = sim.world, a = sim.ants;
  let foodOnGround = 0;
  for (let i = 0; i < w.size; i++) foodOnGround += w.food[i];
  const msg: LiveFrame = {
    type: 'frame',
    tick: sim.tick,
    running,
    water: w.water.slice(),
    pheromone: w.pheromone.slice(),
    scent: w.scent.slice(),
    food: w.food.slice(),
    materialType: w.materialType.slice(),
    materialCount: w.materialCount.slice(),
    antX: a.x.slice(),
    antY: a.y.slice(),
    antHeading: a.heading.slice(),
    antJob: a.job.slice(),
    antCarry: a.carrying.slice(),
    antAlive: a.alive.slice(),
    metrics: { ...sim.metrics },
    jobs: sim.jobCounts(),
    waterInPerSec: inRate * TICKS_PER_SECOND,
    waterOutPerSec: outRate * TICKS_PER_SECOND,
    waterStored: sumArray(w.water),
    foodOnGround,
    measuredTicksPerSec: measuredTps,
    controller: sim.controller.name,
    stateHash: sim.stateHash(),
  };
  ctx.postMessage(msg, [
    msg.water.buffer, msg.pheromone.buffer, msg.scent.buffer, msg.food.buffer,
    msg.materialType.buffer, msg.materialCount.buffer, msg.antX.buffer, msg.antY.buffer,
    msg.antHeading.buffer, msg.antJob.buffer, msg.antCarry.buffer, msg.antAlive.buffer,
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
  if (running) return;
  running = true;
  lastLoop = windowStart = performance.now();
  windowTicks = 0;
  carry = 0;
  if (!timer) timer = setTimeout(loop, 0);
}

ctx.onmessage = (e) => {
  const m = e.data;
  try {
    switch (m.type) {
      case 'init':
        running = false;
        sim = new Simulation(m.setup);
        inRate = outRate = 0;
        measuredTps = 0;
        sendStatic();
        sendFrame();
        break;
      case 'play':
        start();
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
      case 'pheromones':
        if (sim) sim.pheromonesEnabled = m.enabled;
        break;
    }
  } catch (err) {
    ctx.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
