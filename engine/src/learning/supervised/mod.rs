//! Supervised pretraining: ant networks learn to imitate the ant-instinct demonstrator.
//!
//! Method, all from scratch:
//! - Data: sequences of (what an ant senses, what the demonstrator would do), recorded in
//!   seeded worlds. Labels come from `instinct::instinct` (the demonstrator's intent).
//! - DAgger (Ross et al. 2011): in round 0 the demonstrator drives every ant; in later rounds
//!   more and more ants are driven by the network itself while the demonstrator still labels
//!   what it *should* do. The network then also learns to recover from its own mistakes,
//!   which plain imitation does not teach.
//! - Training: backpropagation through time over windows of the recurrent network, with
//!   Adam. Gradients are folded back through the left/right mirror onto the genome.
//! - Honesty: 10% of windows are held out and never trained on; their loss and agreement
//!   are reported separately, so overfitting is visible.

mod adam;
mod backprop;
mod config;
mod data;

pub use adam::Adam;
pub use backprop::{Fit, bptt_window};
pub use config::PretrainConfig;
pub use data::{Dataset, collect};

use serde::Serialize;

use crate::brain::network::{Brain, EXPANDED_LEN, GENOME_LEN, fold};
use crate::colony::ants::{N_INPUTS, N_OUTPUTS};
use crate::common::rng::{Rng, derive_seed};

use self::backprop::fit_of;

/// One full report line per training epoch.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EpochReport {
    pub round: u32,
    pub epoch: u32,
    /// Share of ants the demonstrator drove while this round's data was recorded.
    pub demo_fraction: f32,
    pub samples: usize,
    pub train: Fit,
    pub held_out: Fit,
}

/// Runs pretraining in small steps so a UI can show progress.
pub struct Pretrainer {
    pub cfg: PretrainConfig,
    pub brain: Brain,
    train: Dataset,
    held: Dataset,
    adam: Adam,
    rng: Rng,
    round: u32,
    epoch: u32,
    collected: bool,
    pos_weight: [f32; N_OUTPUTS],
    pub history: Vec<EpochReport>,
}

impl Pretrainer {
    /// Starts from `brain` (usually an untrained random one).
    pub fn new(cfg: PretrainConfig, brain: Brain) -> Self {
        let window = cfg.window.max(cfg.burn_in + 2);
        let lr = cfg.learning_rate;
        let seed = cfg.seed;
        Self {
            cfg: PretrainConfig { window, ..cfg },
            brain,
            train: Dataset { window, ..Default::default() },
            held: Dataset { window, ..Default::default() },
            adam: Adam::new(GENOME_LEN, lr),
            rng: Rng::new(derive_seed(seed, &[20])),
            round: 0,
            epoch: 0,
            collected: false,
            pos_weight: [1.0; N_OUTPUTS],
            history: Vec::new(),
        }
    }

    pub fn done(&self) -> bool {
        self.round >= self.cfg.rounds
    }

    /// Total steps (collections + epochs) and how many are done, for a progress bar.
    pub fn progress(&self) -> (u32, u32) {
        let per = 1 + self.cfg.epochs_per_round;
        (self.round * per + u32::from(self.collected) + self.epoch, self.cfg.rounds * per)
    }

    /// Share of ants the demonstrator drives in a round: 1, then halving, last round 0.
    pub fn demo_fraction(&self, round: u32) -> f32 {
        if round + 1 >= self.cfg.rounds && round > 0 { 0.0 } else { libm::powf(0.5, round as f32) }
    }

    pub fn dataset_samples(&self) -> (usize, usize) {
        (self.train.samples(), self.held.samples())
    }

    /// Do one unit of work: record a round's data, or train one epoch. Returns true when finished.
    pub fn step(&mut self) -> bool {
        if self.done() {
            return true;
        }
        if !self.collected {
            self.collect_round();
            self.collected = true;
            return false;
        }
        self.train_epoch();
        self.epoch += 1;
        if self.epoch >= self.cfg.epochs_per_round {
            self.epoch = 0;
            self.collected = false;
            self.round += 1;
        }
        self.done()
    }

    fn collect_round(&mut self) {
        let frac = self.demo_fraction(self.round);
        let (w, n_in, n_out) = (self.cfg.window, N_INPUTS, N_OUTPUTS);
        for (wi, world) in self.cfg.worlds.clone().iter().enumerate() {
            let seed = derive_seed(self.cfg.seed, &[21, self.round, wi as u32]);
            let d = collect(&self.brain, world, self.cfg.ant_count, self.cfg.ticks, seed, frac, w, self.cfg.nest_room);
            // Every 10th window is held out, never trained on.
            for i in 0..d.len() {
                let xs = &d.x[i * w * n_in..(i + 1) * w * n_in];
                let ys = &d.y[i * w * n_out..(i + 1) * w * n_out];
                let target = if i % 10 == 9 { &mut self.held } else { &mut self.train };
                target.x.extend_from_slice(xs);
                target.y.extend_from_slice(ys);
            }
        }
        // Rare "on" actions get more weight, from how rare they are in the data (capped).
        let mut pos = [0u64; N_OUTPUTS];
        for row in self.train.y.chunks_exact(N_OUTPUTS) {
            for o in 0..N_OUTPUTS {
                if row[o] > 0.5 {
                    pos[o] += 1;
                }
            }
        }
        let total = (self.train.y.len() / N_OUTPUTS).max(1) as f32;
        for o in 1..N_OUTPUTS {
            let p = (pos[o] as f32 / total).max(1e-4);
            self.pos_weight[o] = ((1.0 - p) / p).sqrt().clamp(1.0, 8.0);
        }
    }

    fn train_epoch(&mut self) {
        let n = self.train.len();
        let (w, burn) = (self.cfg.window, self.cfg.burn_in);
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, self.rng.int(i + 1));
        }
        let mut grad_e = vec![0.0f32; EXPANDED_LEN];
        let mut grad_g = vec![0.0f32; GENOME_LEN];
        let mut sums = (0.0f32, 0.0f32, 0u32, 0u32);
        for chunk in order.chunks(self.cfg.batch.max(1)) {
            grad_e.fill(0.0);
            let weights = self.brain.weights();
            for &i in chunk {
                let xs = &self.train.x[i * w * N_INPUTS..(i + 1) * w * N_INPUTS];
                let ys = &self.train.y[i * w * N_OUTPUTS..(i + 1) * w * N_OUTPUTS];
                let r = bptt_window(weights, xs, ys, w, burn, &self.pos_weight, Some(&mut grad_e));
                sums = (sums.0 + r.0, sums.1 + r.1, sums.2 + r.2, sums.3 + r.3);
            }
            grad_g.fill(0.0);
            fold(&grad_e, &mut grad_g);
            let scale = 1.0 / (chunk.len() * (w - burn)) as f32;
            for g in &mut grad_g {
                *g *= scale;
            }
            let adam = &mut self.adam;
            self.brain.update_genome(|genes| adam.step(genes, &grad_g));
        }
        let train = fit_of(sums);
        let held_out = self.evaluate_held();
        self.history.push(EpochReport {
            round: self.round,
            epoch: self.epoch,
            demo_fraction: self.demo_fraction(self.round),
            samples: self.train.samples(),
            train,
            held_out,
        });
    }

    fn evaluate_held(&self) -> Fit {
        let (w, burn) = (self.cfg.window, self.cfg.burn_in);
        let mut sums = (0.0f32, 0.0f32, 0u32, 0u32);
        for i in 0..self.held.len() {
            let xs = &self.held.x[i * w * N_INPUTS..(i + 1) * w * N_INPUTS];
            let ys = &self.held.y[i * w * N_OUTPUTS..(i + 1) * w * N_OUTPUTS];
            let r = bptt_window(self.brain.weights(), xs, ys, w, burn, &self.pos_weight, None);
            sums = (sums.0 + r.0, sums.1 + r.1, sums.2 + r.2, sums.3 + r.3);
        }
        fit_of(sums)
    }
}
