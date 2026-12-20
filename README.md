# Neuro Colony Cortex

## A local web app where an ant colony works as one brain.

<img width="1820" height="897" alt="image" src="https://github.com/user-attachments/assets/f0d83a0d-2d37-4086-a1d6-45febba4d946" />
<img width="1841" height="872" alt="image" src="https://github.com/user-attachments/assets/77b51c59-7979-43bb-94e3-5fb07b4e91f4" />
<img width="1116" height="812" alt="image" src="https://github.com/user-attachments/assets/316ce131-b840-4a2d-8c4c-b5157b5d8fd5" />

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

## Desktop app

The same UI in its own window (Electron). It asks for the fast graphics card, which browsers on
laptops with two cards usually don't use. Run `npm install` in `ui` once first, then:

    cd desktop
    npm install
    npm start          # builds the engine and UI, then opens the window
    npm run open       # opens the last build without rebuilding

F11 is full screen, F12 opens the developer tools. Brains and layout saved in a browser are not
shared with the desktop app.

## Sandbox

- **World (left of centre):** 3D or flat map. Drag to orbit, scroll to zoom. Click an ant to
  select it; "Follow ant" gives a chase camera.
- **Colony brain (right of centre):** every ant is a cluster of its real neurons
  (30 senses green, 20 memory pink, 8 to 24 association violet, 7 actions gold, 1 colony neuron
  in its job colour).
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

"Nest" (beside 3D and Map) shows a cross-section of the soil under the entrance; "Show nest" in
3D cuts the world open there. There is one colony (`engine/src/colony/underground/`): the same ants
that forage walk into the entrance hole at the centre of the nest (if they are not carrying
food and there is room) and climb back out at the top of the shaft. Underground their senses
are re-mapped to the soil (soil straight ahead plays the part of food, the entrance plays home),
so "pick up" digs a pellet and "carry home" brings it up. Soil brought up is ordinary surface
material: each ant puts it down where its own brain decides (not inside the nest), loose soil
slides to its angle of repose, and the mound is only that soil. Every pellet is accounted for
(dug = loose in tunnels + in ants' jaws + on the surface, tested). No tunnel or chamber is
programmed. The nest is a 3D block of soil (80 x 128 x 80 cells, harder layers with depth, rock
blobs). Ants walk on whatever soil touches them (floor, wall or ceiling): the brain steers left
and right on that surface, walking into soil means climbing onto it, and with nothing to hold an
ant falls. The head looks slightly down at the surface ahead, so digging forward also digs
downward. "Home" underground is the shortest way out along the dug tunnels (the ant's route
memory); where that points off the surface it stands on, the ant goes straight until it meets a
wall to climb. In 3D the nest is drawn as a smooth surface over the dug cells, seen through the
soil. "Spectator" (3D view) is a free camera that flies through soil, like a game's
spectator mode: W A S D to fly, Space and Shift for up and down, Ctrl for faster, click (or
drag) to look with the mouse, scroll to change speed, Escape to leave. Tunnel walls face into
their tunnels, so from inside the soil the near walls fall away and the tunnels around the
camera show; a lamp travels with the camera, and the surface is hidden while it is underground. Simplified: soil does not cave in, one entrance, the food store is at the entrance.

**The queen** (`engine/src/colony/queen.rs`) lives in the founding chamber while the nest is open.
She lays at most one egg every 10 simulated seconds: the first 8 from her founding reserve,
then each costs 2 food the foragers delivered, so the colony grows as fast as it forages.
Egg 30 s, larva 45 s, pupa 30 s, then a new worker joins the colony underground with the
founding brain plus its own small differences (not what older ants learned). Up to 1000 ants.
Her rules are written, not learned. With the nest closed there is no queen and no growth, so
training and comparisons are unaffected. Tests: `engine/tests/queen.rs`.

**Caring for the colony**: food only helps once it lies beside a hungry queen or larva, who then
eats it. An unfed queen stops laying; an unfed larva stops growing and starves after 3 minutes.
Ants get senses (the smell of hunger along the tunnels, food within reach, food in their jaws) and
a body that can pick up and put down. No rule tells them to nurse and nothing steers them: it was
found by evolution, scored by meals eaten and workers raised (`learning/evolve/`), starting from brains
that had only learned to forage. On 12 worlds never trained on (200 ants, 20 simulated
minutes), evolved colonies raised 63 workers on average; with the foraging-only brain 0.1, untrained 0.
The app starts with that brain (`ui/src/engine/colonyBrain.json`; `?brain=neural` starts untrained).
Designed by hand: the body, the senses, the queen's rules, and what counts as reward.
Make a new one: `cargo run --release --example evolve_nest -- out.json 100 40 2 4000 100 1`. Check it:
`cargo run --release --example care_eval -- out.json 12 12000 200 900 40`. Tests: `engine/tests/care.rs`.

**Hunger and old age** (`engine/src/colony/life.rs`, on together with caring): a full worker starves after
20 simulated minutes without food and dies of old age at 30 to 50 minutes, so a colony lasts only
while it feeds itself and raises young. An ant feels its own hunger and age, and has an "eat" action
that swallows food in its jaws if it has room for it. When to eat, carry or give food away is up to its
network. Newborns take the places of the dead, each with its own brain.

**Harder worlds** (presets): "Behind the wall" and "Across the water" put all food past a wall or deep
water with two gaps, in different places for every seed; in "Food runs out" a patch eaten bare is gone
and a new one appears elsewhere. Antennae feel walls and deep water to each side. Nothing tells ants
where the gaps are.

## Following and inspecting one ant

Click an ant (in 3D, Map or Nest). The brain panel shows that ant's own brain as a
connectome: all its neurons and connections, placed by its wiring (strongly connected neurons sit
closer). Blue is the wiring; a connection lights up with the signal it carries this tick (its weight
times the activity feeding it). Neurons the ant grew while learning are near white. Point at a neuron to see only its connections. Below it, the whole
colony brain stays in view with that ant marked and its path drawn. Underneath: how far its weights have drifted
from the founding brain and the reward it has earned. The Inspector shows every neuron with a
short history line. "Follow" keeps the camera on it (behind it or from above in 3D, centred in
Map and Nest), and follows it down into the cutaway when it goes underground. Escape stops.

## Machine learning (all from scratch, no ML libraries)

The ant brain is a small recurrent network with two hidden layers: 30 senses, 20 memory neurons,
8 association neurons with room to grow to 24, and 7 actions, in mirrored left/right halves.
(Brains saved by older versions still load and act the same; tested.) Every ant has its own copy: at birth, the founding brain plus
small random differences (`brain::individual`), so no two ants are wired alike. (32 memory
neurons were measured and not kept: 2.5 to 3 times slower and worse at imitation for the same
training.) Three kinds of learning:

1. **Supervised pretraining** (`engine/src/learning/supervised/`). A demonstrator of general ant
   instincts (`instinct.rs`: wander, follow trails, carry food home by path integration, lay a
   trail, put down material) labels what an ant should do for what it senses. The data is
   recorded with the nest open, so it covers digging and soil carried up too. The network imitates it with
   backpropagation through time and Adam. DAgger: later rounds let the network drive while the
   demonstrator labels, so it learns to recover from its own mistakes. 10% of the data is held
   out and reported separately. Gradients are checked against finite differences in a test.
2. **Reinforcement learning during life** (`learning/lifetime/`). Reward-modulated node perturbation:
   neurons are slightly noisy; each ant keeps an eligibility trace; rewards and penalties from
   events (find food, deliver it, drop it outside the nest, bump, wade) move that ant's own
   weights along its own trace: each ant learns only from what happened to it (tested). When
   two ants touch, the less successful one moves a little toward the other's weights (social
   learning). An elastic pull toward each ant's starting weights stops it forgetting. The gain
   within 10 minutes is small (about 0 to +20% deliveries depending on the run); the test checks
   it does not harm.
3. **Evolution** (`learning/evolve/`). A population of shared brains scored by the lesson's rewards in
   seeded worlds: elitism, tournament selection, crossover, mutation, adaptive mutation size.
   Runs on a pool of workers; identical results for any worker count. Autosaves every 10
   generations (IndexedDB) and resumes.

**Proof:** "Compare brains" runs every brain in worlds never used in training, with learning
off. The tests in `engine/tests/learning.rs` check, on unseen worlds: pretrained beats
untrained, personal learning during life does not harm a pretrained colony, evolution improves
on its start. With the Lamarckian option, the learned weights an individual passes on are those of its colony's best ant.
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

- `engine/src/` Rust engine. A folder's `mod.rs` holds its main type; the files beside it hold one
  job each
  - `sim/` one seeded run: the order of a tick (`mod.rs`), `setup`, `nest`, `food`, `stats`
  - `environment/` `world.rs` grid as flat arrays; `water.rs` height-field water: flows downhill,
    walls stop it, material slows it, gaps leak; `field.rs` trail pheromone and food scent: spread
    and evaporate; `edit.rs` sandbox edits (paint, erase, remove ants)
    - `worldgen/` builds a world from plain data: `config`, `presets`, `generate`, `patches`
  - `colony/` `life.rs` hunger, eating, old age; `queen.rs` queen and brood; `signals.rs` colony
    brain: each ant is a spiking neuron; encounters make temporary links
    - `ants/` the ants on the surface: `channels` (30 inputs, 7 outputs), `sense`, `act`, `events`
    - `underground/` the nest: `space` (soil), `founding`, `entrance`, `paths`, `sense`, `act`,
      `records` (activities, event log, totals), `vectors`
  - `brain/` `controller.rs` decides outputs; `instinct.rs` the demonstrator
    - `network/` recurrent ant network (memory layer + growing association layer) from a flat
      genome: `layout`, `forward`, `growth`, `upgrade` (older brains), `individuals` (a brain per
      ant), `colony_params`
  - `learning/`
    - `supervised/` pretraining: `config`, `data`, `backprop`, `adam`
    - `lifetime/` learning during life: `rewards`, `params`, `traces`, `social`, `growth`
    - `evolve/` evolution: `config`, `evaluate`, `breeding`, `snapshot`
  - `common/` `constants.rs`; `rng.rs` seeded random numbers
  - `wasm/` the WebAssembly interface, a file per area: `memory`, `simulation`, `fields`,
    `learning`, `pretraining`, `evolution`, `nest`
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
