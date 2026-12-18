# CortiColony

A local web app where an ant colony works as one brain. A simplified model, not an exact ant brain.

## Run

    npm install
    npm run dev        # http://localhost:5173
    npm test           # water, pheromone, ant action and determinism tests
    npm run build      # type check + production build

URL options: `?preset=stream&seed=7&ants=400&speed=3&autoplay=1`
(speed index: 0=1x, 1=2x, 2=5x, 3=20x, 4=max)

## Layout

- `src/sim/` simulation core, plain TypeScript, no DOM; runs in workers and in tests
  - `world.ts` grid as typed arrays; `worldgen.ts` builds a world from a plain-data `WorldConfig`
  - `water.ts` height-field water: flows downhill, walls stop it, material slows it, gaps leak
  - `pheromone.ts` trail pheromone and food scent: spread and evaporate
  - `ants.ts` senses (13 inputs) and actions (6 outputs); `controller.ts` decides outputs
  - `simulation.ts` one seeded run; `rng.ts` seeded random numbers
- `src/workers/` the simulation worker and its message protocol
- `src/render/` Canvas 2D world renderer
- `src/ui/` React shell

## Build stages

1. World, ants, pheromones and water (done: ants act at random, no brain)
2. Ant brains, colony signals and inspector
3. Training engine with foraging
4. Live brain view
5. Lesson system and ready-made plans
6. Ollama lesson generator
7. Experiments, replay and save/load
