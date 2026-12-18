# Neuro Colony Cortex

A local web app where an ant colony works as one brain. A simplified model, not an exact ant brain.

## Requirements

- Node 20+ and Rust (stable) with the WebAssembly target: `rustup target add wasm32-unknown-unknown`
- Runs fully offline after `npm install` and the first engine build.

## Run

    cd ui
    npm install
    npm run dev        # builds the engine, then http://localhost:5173
    npm test           # Rust engine tests + WebAssembly tests
    npm run build      # engine + type check + production build

URL options: `?preset=stream&seed=7&ants=400&speed=3&autoplay=1&brain=random&view=map&ant=7&follow=1`
(speed index: 0=1x, 1=2x, 2=5x, 3=20x, 4=max)

## Sandbox

- **World (left of centre):** 3D or flat map. Drag to orbit, scroll to zoom. Click an ant to
  select it; "Follow ant" gives a chase camera.
- **Colony brain (right of centre):** every ant is a cluster of its 32 real neurons
  (13 senses blue, 12 memory violet, 6 actions gold, 1 colony neuron in its job colour).
  Clusters sit where their ants are (a topographic map), so ants that meet are neighbours and
  the links between them are short. Brightness is the real value; a pulse runs along a link
  only when the engine reports a spike crossing it. Click a cluster to select that ant.
- **Sandbox tools:** paint food, twigs, pebbles, walls or water, erase, or remove ants under the
  brush (left-drag; right-drag orbits). Edits apply to the live run.
- **Experiments:** remove 10-80% of ants at once; switch pheromones, ant-to-ant signals or the
  colony signal off and on while it runs.
- **Ant inspector:** every input, memory and action value of the selected ant, live.

The ant brains are real networks but **untrained** (random weights) until Stage 3, so the
activity is genuine and the behaviour is still aimless. "No brain" is the random baseline.

## Stack, and why

- **Engine: Rust compiled to WebAssembly** (`engine/`). Simulation, and later the
  neural networks and evolution, are the hot path, so they are compiled code with
  no garbage collector. Math uses the `libm` crate, so sin/cos/exp give identical
  bits on every machine and browser: the same seed gives the same result anywhere.
  A golden fingerprint test proves native Rust and the WebAssembly build match.
- **Workers:** each Web Worker loads its own engine instance. Nothing is shared
  between them, so results cannot depend on how many workers run.
- **Zero-copy:** the page reads grid and ant arrays straight from engine memory.
- **UI: TypeScript + React + Tailwind** (`ui/`) for panels only.
- **3D view: three.js (WebGL).** Procedural ant models drawn with GPU instancing (one draw
  call for all ants); legs walk in a tripod gait driven by how far each ant really moved.
  A flat 2D map view is kept as a toggle.

## Layout

- `engine/src/` Rust engine
  - `world.rs` grid as flat arrays; `worldgen.rs` builds a world from plain-data `WorldConfig` (+ presets)
  - `water.rs` height-field water: flows downhill, walls stop it, material slows it, gaps leak
  - `field.rs` trail pheromone and food scent: spread and evaporate
  - `ants.rs` senses (13 inputs) and actions (6 outputs); `controller.rs` decides outputs
  - `brain.rs` recurrent ant network (12 memory neurons) from a flat genome
  - `colony.rs` colony brain: each ant is a spiking neuron; encounters make temporary links
  - `edit.rs` sandbox edits (paint, erase, remove ants)
  - `sim.rs` one seeded run; `rng.rs` seeded random numbers; `ffi.rs` the WebAssembly interface
- `engine/tests/` water, field, ant-action, brain, colony and determinism tests
- `ui/` the frontend (Vite app)
  - `ui/scripts/build-engine.mjs` compiles `engine/` to WebAssembly into `ui/src/engine/`
  - `ui/src/engine/` TypeScript wrapper for the engine and its WebAssembly test
  - `ui/src/workers/` simulation worker and its message protocol
  - `ui/src/render3d/` 3D world (`World3D.ts`), colony brain (`Brain3D.ts`), ant model (`antModel.ts`)
  - `ui/src/render/` 2D map renderer; `ui/src/ui/` React shell

## Build stages

1. World, ants, pheromones and water (done: ants act at random, no brain)
2. Ant brains, colony signals and inspector (done, with the 3D brain view and sandbox pulled forward)
3. Training engine with foraging
4. Live brain view
5. Lesson system and ready-made plans
6. Ollama lesson generator
7. Experiments, replay and save/load
