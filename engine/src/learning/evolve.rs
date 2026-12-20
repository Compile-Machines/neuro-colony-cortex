//! Evolution (neuroevolution, from scratch): a population of shared colony brains.
//!
//! Each generation every individual (one genome = the brain all ants of a colony share)
//! runs in the same few seeded headless worlds and is scored by the lesson's rewards.
//! Then: elitism (best few copied unchanged), tournament selection, uniform crossover,
//! Gaussian mutation, and an adaptive mutation size (grows when progress stalls, shrinks
//! while it improves). Now and then a child grows a pair of neurons its parents did not have;
//! a child inherits each pair of association neurons whole, from one parent.
//!
//! Determinism: evaluation is a pure function of (genome, config, world seed), and every
//! random choice of the algorithm comes from one seeded Rng here. So the same seed and
//! settings give the same result whether 1 or 16 workers do the evaluations.
//!
//! Optional learning during life: ants also learn by reinforcement while they are being
//! evaluated (Baldwinian: the genome is unchanged, only how well it learns counts), or,
//! with `lamarckian`, what they learned is written back into the genome.

use serde::{Deserialize, Serialize};

use crate::colony::ants::{Metrics, N_MEMORY};
use crate::brain::network::{Brain, GENOME_LEN, NeuralController, PAIRS, gene, grow, pair_genes, upgrade};
use crate::learning::lifetime::{OnlineLearner, Rewards, RlParams};
use crate::common::rng::{Rng, derive_seed};
use crate::sim::{ControllerKind, SimSetup, Simulation};
use crate::environment::worldgen::WorldConfig;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct EvolveConfig {
    pub seed: u32,
    pub world: WorldConfig,
    pub rewards: Rewards,
    pub population: usize,
    pub elite: usize,
    pub tournament: usize,
    pub worlds_per_eval: u32,
    pub ticks: u32,
    pub ant_count: usize,
    pub mutation: f32,
    pub crossover: f32,
    pub learn_in_life: bool,
    pub lamarckian: bool,
    pub rl: RlParams,
    /// Room in the nest (0 = nest closed). Open, the queen and larvae live only on food ants
    /// bring them, and a colony is also scored by how well it raised its young.
    pub nest_room: usize,
    /// Several kinds of world to be good at (empty: just `world`). Each generation tests every
    /// colony in `worlds_per_eval` of them, in turn, and each kind counts equally.
    pub worlds: Vec<WorldConfig>,
}

impl EvolveConfig {
    /// The world for a seed: seeds carry which kind they stand for (see `world_seed`).
    fn world_for(&self, seed: u32) -> &WorldConfig {
        if self.worlds.is_empty() { &self.world } else { &self.worlds[seed as usize % self.worlds.len()] }
    }

    /// `seed`, nudged so that it stands for world kind `k`.
    pub fn world_seed(&self, seed: u32, k: u32) -> u32 {
        let n = self.worlds.len() as u32;
        if n == 0 { seed } else { (seed / n).min(u32::MAX / n - 1) * n + k % n }
    }
}

/// Score of one worker raised to adulthood, and of one meal eaten by the queen or a larva.
/// This is the colony's reproduction: what natural selection acts on. Nothing says how.
pub const BORN: f64 = 10.0;
pub const MEAL: f64 = 2.0;

impl Default for EvolveConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            world: WorldConfig::foraging(),
            rewards: Rewards::foraging(),
            population: 32,
            elite: 2,
            tournament: 3,
            worlds_per_eval: 2,
            ticks: 1500,
            ant_count: 100,
            mutation: 0.05,
            crossover: 0.5,
            learn_in_life: false,
            lamarckian: false,
            rl: RlParams::default(),
            nest_room: 0,
            worlds: Vec::new(),
        }
    }
}

/// Result of one colony life.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalResult {
    /// Lesson score per 100 ants (sum of rewards over the whole life).
    pub fitness: f64,
    pub food_delivered: u32,
    pub food_picked_up: u32,
    pub material_picked_up: u32,
    pub blocked_moves: u32,
    #[serde(default)]
    pub meals_eaten: u32,
    #[serde(default)]
    pub workers_born: u32,
    #[serde(default)]
    pub workers_starved: u32,
    /// Genome after learning during life (only when learning was on).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learned: Option<Vec<f32>>,
}

/// Lesson score from what happened: the same reward numbers as learning during life.
pub fn score(m: &Metrics, r: &Rewards, ants: usize) -> f64 {
    let s = f64::from(m.food_picked_up) * f64::from(r.food_picked)
        + f64::from(m.food_delivered) * f64::from(r.food_delivered)
        + f64::from(m.material_picked_up) * f64::from(r.material_picked)
        + f64::from(m.material_dropped) * f64::from(r.material_dropped)
        + f64::from(m.material_pushed) * f64::from(r.material_pushed)
        + f64::from(m.blocked_moves) * f64::from(r.blocked)
        + f64::from(m.wading) * f64::from(r.in_water)
        + f64::from(m.food_dropped) * f64::from(r.food_dropped)
        + f64::from(m.meals_eaten) * MEAL
        + f64::from(m.workers_born) * BORN
        - f64::from(m.workers_starved) * BORN;
    s * 100.0 / ants.max(1) as f64
}

/// Run one colony with this brain in one seeded world. Pure: same inputs, same result.
pub fn evaluate(cfg: &EvolveConfig, genome: &[f32], world_seed: u32) -> EvalResult {
    let setup = SimSetup {
        world: cfg.world_for(world_seed).clone(),
        ant_count: cfg.ant_count,
        seed: world_seed,
        pheromones_enabled: true,
        controller: ControllerKind::Neural,
        genome: Some(genome.to_vec()),
        brain_label: None,
    };
    let mut sim = Simulation::new(&setup);
    let n = sim.ants.count;
    if cfg.learn_in_life {
        if let Some(nc) = sim.controller.as_neural() {
            nc.learner = Some(OnlineLearner::new(n, cfg.rewards, cfg.rl));
        }
    }
    if cfg.nest_room > 0 {
        sim.set_underground(world_seed, cfg.nest_room);
        sim.set_care(true);
    }
    sim.run(cfg.ticks);
    let m = sim.metrics;
    // Learned genes: those of the ant whose own experience earned the most.
    let learned = if cfg.learn_in_life {
        sim.controller.as_neural().and_then(|nc| nc.best_ant().map(|a| nc.ant_brains[a].genome().to_vec()))
    } else {
        None
    };
    EvalResult {
        fitness: score(&m, &cfg.rewards, n),
        food_delivered: m.food_delivered,
        food_picked_up: m.food_picked_up,
        material_picked_up: m.material_picked_up,
        blocked_moves: m.blocked_moves,
        meals_eaten: m.meals_eaten,
        workers_born: m.workers_born,
        workers_starved: m.workers_starved,
        learned,
    }
}

/// Seeds used for training worlds in generation `gen`.
pub fn train_seed(seed: u32, generation: u32, w: u32) -> u32 {
    derive_seed(seed, &[10, generation, w])
}

/// Seeds never used in training: for checking that a skill generalises.
pub fn validation_seed(seed: u32, k: u32) -> u32 {
    derive_seed(seed, &[99, k])
}

/// Mean score over `k` unseen worlds.
pub fn validate(cfg: &EvolveConfig, genome: &[f32], k: u32) -> f64 {
    (0..k).map(|i| evaluate(cfg, genome, cfg.world_seed(validation_seed(cfg.seed, i), i)).fitness).sum::<f64>() / f64::from(k.max(1))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenReport {
    pub generation: u32,
    pub best: f64,
    pub mean: f64,
    pub worst: f64,
    pub mutation: f32,
    pub best_ever: f64,
}

pub struct Evolution {
    pub cfg: EvolveConfig,
    pub population: Vec<Vec<f32>>,
    pub generation: u32,
    pub mutation: f32,
    rng: Rng,
    pub best: Vec<f32>,
    pub best_fitness: f64,
    stall: u32,
    pub history: Vec<GenReport>,
}

impl Evolution {
    /// Start from `base` (e.g. a pretrained brain): individual 0 is `base` itself, the rest
    /// are mutated copies. Without a base, every individual is a fresh random brain.
    pub fn new(cfg: EvolveConfig, base: Option<Vec<f32>>) -> Self {
        let mut rng = Rng::new(derive_seed(cfg.seed, &[30]));
        let base = base.map(upgrade);
        let p = cfg.population.max(2);
        let population: Vec<Vec<f32>> = match &base {
            Some(b) if b.len() == GENOME_LEN => (0..p)
                .map(|i| {
                    let mut g = b.clone();
                    if i > 0 {
                        mutate(&mut g, cfg.mutation, &mut rng);
                    }
                    g
                })
                .collect(),
            _ => (0..p).map(|_| Brain::random(&mut rng).genome().to_vec()).collect(),
        };
        let best = population[0].clone();
        let mutation = cfg.mutation;
        Self { cfg, population, generation: 0, mutation, rng, best, best_fitness: f64::NEG_INFINITY, stall: 0, history: Vec::new() }
    }

    /// The evaluations this generation needs: (individual, world seed).
    pub fn tasks(&self) -> Vec<(usize, u32)> {
        let mut t = Vec::new();
        for i in 0..self.population.len() {
            for w in 0..self.cfg.worlds_per_eval.max(1) {
                let kind = self.generation * self.cfg.worlds_per_eval.max(1) + w;
                t.push((i, self.cfg.world_seed(train_seed(self.cfg.seed, self.generation, w), kind)));
            }
        }
        t
    }

    /// Run this generation's evaluations here (single-threaded; workers do the same in parallel).
    pub fn evaluate_all(&self) -> Vec<EvalResult> {
        self.tasks().iter().map(|&(i, s)| evaluate(&self.cfg, &self.population[i], s)).collect()
    }

    /// Breed the next generation from `results`, in the order of `tasks()`.
    pub fn advance(&mut self, results: &[EvalResult]) -> GenReport {
        let p = self.population.len();
        let wpe = self.cfg.worlds_per_eval.max(1) as usize;
        let mut fit = vec![0.0f64; p];
        // Several kinds of world: score against the average colony there, so that rich worlds do
        // not count for more than hard ones.
        let mut scale = vec![1.0f64; wpe];
        if !self.cfg.worlds.is_empty() {
            for (w, s) in scale.iter_mut().enumerate() {
                let mean = (0..p).filter_map(|i| results.get(i * wpe + w)).map(|r| r.fitness.abs()).sum::<f64>() / p as f64;
                *s = 100.0 / mean.max(1.0);
            }
        }
        for (k, r) in results.iter().enumerate().take(p * wpe) {
            fit[k / wpe] += r.fitness * scale[k % wpe] / wpe as f64;
        }
        if self.cfg.lamarckian {
            // Keep what was learned during life (from the first world of each individual).
            for i in 0..p {
                if let Some(g) = results.get(i * wpe).and_then(|r| r.learned.clone()) {
                    self.population[i] = g;
                }
            }
        }
        let mut order: Vec<usize> = (0..p).collect();
        order.sort_by(|&a, &b| fit[b].total_cmp(&fit[a]).then(a.cmp(&b)));
        let best_i = order[0];
        let (best, mean, worst) = (fit[best_i], fit.iter().sum::<f64>() / p as f64, fit[order[p - 1]]);
        if self.cfg.worlds.is_empty() {
            if best > self.best_fitness * 1.01 + 1e-9 || self.best_fitness == f64::NEG_INFINITY {
                self.stall = 0;
                self.mutation = (self.mutation * 0.95).max(0.005);
            } else {
                self.stall += 1;
                if self.stall >= 3 {
                    self.mutation = (self.mutation * 1.25).min(0.3);
                }
            }
        } else if best_i >= self.cfg.elite {
            // Scores from different worlds cannot be compared across generations, but the elite
            // was tested in the same worlds as its children: a child beat it, so steps are fine.
            self.stall = 0;
        } else {
            self.stall += 1;
            if self.stall >= 3 {
                self.mutation = (self.mutation * 0.85).max(0.01);
            }
        }
        if best > self.best_fitness {
            self.best_fitness = best;
            self.best = self.population[best_i].clone();
        }

        let mut next: Vec<Vec<f32>> = order.iter().take(self.cfg.elite.min(p)).map(|&i| self.population[i].clone()).collect();
        while next.len() < p {
            let a = self.tournament(&fit);
            let b = self.tournament(&fit);
            let mut child = self.population[a].clone();
            if self.rng.next_f32() < self.cfg.crossover {
                let other = &self.population[b];
                for i in (0..gene::A_IN).chain(gene::A_GATE + PAIRS..GENOME_LEN) {
                    if self.rng.next_f32() < 0.5 {
                        child[i] = other[i];
                    }
                }
                for p in 0..PAIRS {
                    if self.rng.next_f32() < 0.5 {
                        for i in pair_genes(p).chain([gene::A_GATE + p]) {
                            child[i] = other[i];
                        }
                    }
                }
            }
            if self.rng.next_f32() < GROW_CHANCE {
                let listen: Vec<f32> = (0..N_MEMORY).map(|_| self.rng.normal() as f32).collect();
                grow(&mut child, &listen, &mut self.rng);
            }
            mutate(&mut child, self.mutation, &mut self.rng);
            next.push(child);
        }
        self.population = next;
        let report = GenReport { generation: self.generation, best, mean, worst, mutation: self.mutation, best_ever: self.best_fitness };
        self.history.push(report.clone());
        self.generation += 1;
        report
    }

    fn tournament(&mut self, fit: &[f64]) -> usize {
        let mut best = self.rng.int(fit.len());
        for _ in 1..self.cfg.tournament.max(1) {
            let c = self.rng.int(fit.len());
            if fit[c] > fit[best] {
                best = c;
            }
        }
        best
    }
}

/// Everything needed to resume an evolution exactly where it stopped (autosave).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub cfg: EvolveConfig,
    pub population: Vec<Vec<f32>>,
    pub generation: u32,
    pub mutation: f32,
    pub rng_state: u32,
    pub best: Vec<f32>,
    pub best_fitness: Option<f64>,
    pub stall: u32,
    pub history: Vec<GenReport>,
}

impl Evolution {
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            cfg: self.cfg.clone(),
            population: self.population.clone(),
            generation: self.generation,
            mutation: self.mutation,
            rng_state: self.rng.state(),
            best: self.best.clone(),
            best_fitness: self.best_fitness.is_finite().then_some(self.best_fitness),
            stall: self.stall,
            history: self.history.clone(),
        }
    }

    pub fn restore(mut s: Snapshot) -> Option<Self> {
        s.population = s.population.into_iter().map(upgrade).collect();
        s.best = upgrade(s.best);
        let ok = !s.population.is_empty() && s.population.iter().chain([&s.best]).all(|g| g.len() == GENOME_LEN && g.iter().all(|v| v.is_finite()));
        ok.then(|| Self {
            cfg: s.cfg,
            population: s.population,
            generation: s.generation,
            mutation: s.mutation,
            rng: Rng::new(s.rng_state),
            best: s.best,
            best_fitness: s.best_fitness.unwrap_or(f64::NEG_INFINITY),
            stall: s.stall,
            history: s.history,
        })
    }
}

/// Chance that a child grows a pair of association neurons.
const GROW_CHANCE: f32 = 0.05;

/// Gaussian mutation of every gene except those that say which neurons exist.
pub fn mutate(g: &mut [f32], sd: f32, rng: &mut Rng) {
    for (i, v) in g.iter_mut().enumerate() {
        if !(gene::A_GATE..gene::A_GATE + PAIRS).contains(&i) {
            *v += rng.normal() as f32 * sd;
        }
    }
}

/// Convenience used by tests and comparisons.
pub fn run_generation(evo: &mut Evolution) -> GenReport {
    let r = evo.evaluate_all();
    evo.advance(&r)
}

/// Make a controller that runs this genome (for the live sandbox).
pub fn controller_for(genome: &[f32], label: &str) -> Option<NeuralController> {
    Brain::from_genome(genome.to_vec()).map(|b| NeuralController::new(b, label))
}
