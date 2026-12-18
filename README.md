# CortiColony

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

URL options: `?preset=stream&seed=7&ants=400&speed=3&autoplay=1`
(speed index: 0=1x, 1=2x, 2=5x, 3=20x, 4=max)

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
  - `sim.rs` one seeded run; `rng.rs` seeded random numbers; `ffi.rs` the WebAssembly interface
- `engine/tests/` water, field, ant-action and determinism tests
- `ui/` the frontend (Vite app)
  - `ui/scripts/build-engine.mjs` compiles `engine/` to WebAssembly into `ui/src/engine/`
  - `ui/src/engine/` TypeScript wrapper for the engine and its WebAssembly test
  - `ui/src/workers/` simulation worker and its message protocol
  - `ui/src/render3d/` 3D world (`World3D.ts`) and the procedural ant model (`antModel.ts`)
  - `ui/src/render/` 2D map renderer; `ui/src/ui/` React shell

## Build stages

1. World, ants, pheromones and water (done: ants act at random, no brain)
2. Ant brains, colony signals and inspector
3. Training engine with foraging
4. Live brain view
5. Lesson system and ready-made plans
6. Ollama lesson generator
7. Experiments, replay and save/load
