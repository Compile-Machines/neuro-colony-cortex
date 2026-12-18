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

Ant brains: "Neural network" (untrained, or a trained brain loaded from Machine learning),
"Demonstrator" (the hand-written rules supervised learning imitates; not a network) or
"No brain" (random actions, the baseline).

## Nest underground

"Nest underground" (beside 3D and Map) shows a cross-section of the soil under the entrance,
dug live by nest workers (`engine/src/underground.rs`). The workers run the same controller
as the foragers (the shared brain, the demonstrator, or random actions) with senses re-mapped
to the soil: soil straight ahead plays the part of food, the entrance plays the nest. So "pick
up" digs a pellet, "carry home" hauls it out, and dropping it at the entrance builds the spoil
mound. No tunnel or chamber is programmed. The panel shows what each worker is doing and a
log of every dig and dump. Simplified: a 2D slice, no gravity, nest workers do not learn, and
the nest never changes the surface simulation (tested).

## Machine learning (all from scratch, no ML libraries)

The ant brain is a small recurrent network (13 senses, 12 memory neurons in mirrored
left/right halves, 6 actions). All ants share one set of weights. Three kinds of learning:

1. **Supervised pretraining** (`engine/src/supervised.rs`). A demonstrator of general ant
   instincts (`instinct.rs`: wander, follow trails, carry food home by path integration, lay a
   trail) labels what an ant should do for what it senses. The network imitates it with
   backpropagation through time and Adam. DAgger: later rounds let the network drive while the
   demonstrator labels, so it learns to recover from its own mistakes. 10% of the data is held
   out and reported separately. Gradients are checked against finite differences in a test.
2. **Reinforcement learning during life** (`learning.rs`). Reward-modulated node perturbation:
   neurons are slightly noisy; each ant keeps an eligibility trace; rewards and penalties from
   events (find food, deliver it, drop it outside the nest, bump, wade) move the shared weights
   along those traces. An elastic pull toward the starting weights stops it forgetting.
3. **Evolution** (`evolve.rs`). A population of shared brains scored by the lesson's rewards in
   seeded worlds: elitism, tournament selection, crossover, mutation, adaptive mutation size.
   Runs on a pool of workers; identical results for any worker count. Autosaves every 10
   generations (IndexedDB) and resumes.

**Proof:** "Compare brains" runs every brain in worlds never used in training, with learning
off. The tests in `engine/tests/learning.rs` check, on unseen worlds: pretrained beats
untrained, learning during life improves a pretrained colony, evolution improves on its start.
Nothing in the demonstrator or rewards knows about walls or dams: building has to be learned.

## Colony reports (local AI)

The "Colony reports" panel gives a short plain-language report every 30 s to 5 min of simulated
time (or on "Report now"): what the ants are doing, what changed since the last report and,
with learning during life on, what the shared brain is learning and whether it pays off.
The numbers are measured by the app (`ui/src/report/digest.ts`): behaviour rates against the
previous window, reward trend, which part of the brain's weights moved, and which
sense-to-action pathways got stronger or weaker (a linear estimate from the weights). A local
Ollama model (`ollama serve`, any text model) only puts those facts into words; each report
lists the facts under "What was measured" so it can be checked. Without Ollama the facts
still appear. Nothing leaves the machine.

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
  - `instinct.rs` the demonstrator; `supervised.rs` pretraining; `learning.rs` rewards and
    learning during life; `evolve.rs` evolution; `ffi_learn.rs` their WebAssembly interface
  - `sim.rs` one seeded run; `rng.rs` seeded random numbers; `ffi.rs` the WebAssembly interface
- `engine/tests/` water, field, ant-action, brain, colony, determinism, gradient-check and learning tests
- `ui/` the frontend (Vite app)
  - `ui/scripts/build-engine.mjs` compiles `engine/` to WebAssembly into `ui/src/engine/`
  - `ui/src/engine/` TypeScript wrapper for the engine and its WebAssembly test
  - `ui/src/workers/` simulation worker, learning workers (pretraining, evaluations) and protocols
  - `ui/src/render3d/` 3D world (`World3D.ts`), colony brain (`Brain3D.ts`), ant model (`antModel.ts`)
  - `ui/src/report/` colony reports: measured facts (`digest.ts`), Ollama client, report hook
  - `ui/src/render/` 2D map renderer; `ui/src/ui/` React shell

## Build stages

1. World, ants, pheromones and water (done: ants act at random, no brain)
2. Ant brains, colony signals and inspector (done, with the 3D brain view and sandbox pulled forward)
3. Training engine with foraging (done: supervised pretraining, learning during life, evolution, proof on unseen worlds)
4. Live brain view
5. Lesson system and ready-made plans
6. Ollama lesson generator
7. Experiments, replay and save/load
