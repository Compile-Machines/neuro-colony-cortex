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

mod breeding;
mod config;
mod evaluate;
mod snapshot;

pub use breeding::mutate;
pub use config::EvolveConfig;
pub use evaluate::{BORN, EvalResult, MEAL, controller_for, evaluate, score, train_seed, validate, validation_seed};
pub use snapshot::Snapshot;

use serde::{Deserialize, Serialize};

use crate::brain::network::{Brain, GENOME_LEN, PAIRS, gene, grow, pair_genes, upgrade};
use crate::colony::ants::N_MEMORY;
use crate::common::rng::{Rng, derive_seed};

use self::breeding::GROW_CHANCE;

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
}

/// Convenience used by tests and comparisons.
pub fn run_generation(evo: &mut Evolution) -> GenReport {
    let r = evo.evaluate_all();
    evo.advance(&r)
}
