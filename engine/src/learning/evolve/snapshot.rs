//! Saving an evolution and resuming it exactly.

use serde::{Deserialize, Serialize};

use crate::brain::network::{GENOME_LEN, upgrade};
use crate::common::rng::Rng;

use super::{Evolution, EvolveConfig, GenReport};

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
