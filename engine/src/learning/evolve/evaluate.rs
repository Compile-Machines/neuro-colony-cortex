//! One colony's life, scored.

use serde::{Deserialize, Serialize};

use crate::brain::network::{Brain, NeuralController};
use crate::colony::ants::Metrics;
use crate::common::rng::derive_seed;
use crate::learning::lifetime::{OnlineLearner, Rewards};
use crate::sim::{ControllerKind, SimSetup, Simulation};

use super::EvolveConfig;

/// Score of one worker raised to adulthood, and of one meal eaten by the queen or a larva.
/// This is the colony's reproduction: what natural selection acts on. Nothing says how.
pub const BORN: f64 = 10.0;
pub const MEAL: f64 = 2.0;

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

/// Make a controller that runs this genome (for the live sandbox).
pub fn controller_for(genome: &[f32], label: &str) -> Option<NeuralController> {
    Brain::from_genome(genome.to_vec()).map(|b| NeuralController::new(b, label))
}
