//! Reinforcement learning during life: ants learn from what they run into.
//!
//! Rule: reward-modulated node perturbation (a policy-gradient method; Williams 1992,
//! Fiete & Seung 2006). Every neuron is a little noisy (spontaneous activity). Each ant
//! keeps an eligibility trace: which weights, through that noise, recently pushed its
//! behaviour which way. When the ant then gets a reward (or a penalty), the weights move
//! along that trace: noise that came before good outcomes becomes more likely, noise that
//! came before bad ones less likely.
//!
//!   trace   e  <- decay * e + (noise / sd^2) * presynaptic activity
//!   update  dw  = rate * mean over ants of (reward - that ant's usual reward) * e
//!
//! Growing: an ant whose rewards keep surprising it has something left to learn. Once the
//! surprise adds up (and it has earned something at all) it grows a pair of association neurons
//! tuned to what it was going through at that moment. Each further pair takes more. New neurons
//! start without a say in its actions. (Making them learn faster than old ones was measured: worse.)
//!
//! Nothing here knows the task: it only sees reward numbers attached to events.

mod growth;
mod params;
mod rewards;
mod social;
mod traces;

pub use params::RlParams;
pub use rewards::Rewards;

use crate::brain::network::{Brain, EXPANDED_LEN, LEARNABLE, PAIRS, pair_genes};
use crate::colony::ants::{Ants, event};

/// How fast each ant's longer-term success (what neighbours judge it by) follows its rewards.
const SUCCESS_RATE: f32 = 0.002;

/// Live learning numbers for the UI.
#[derive(Clone, Copy, Debug, Default)]
pub struct RlStats {
    pub total_reward: f64,
    pub tick_reward: f32,
    pub updates: u64,
    /// Size of the last weight change (L2 norm).
    pub last_step: f32,
    /// Total distance the weights have moved since learning started (sum of step sizes).
    pub travelled: f64,
    /// Neurons grown since learning started (both sides counted).
    pub grown: u64,
}

pub struct OnlineLearner {
    pub params: RlParams,
    weights: [f32; event::COUNT],
    rewards: Rewards,
    /// count * LEARNABLE eligibility traces, one set per ant.
    elig: Vec<f32>,
    baseline: Vec<f32>,
    /// Reward each ant got in the last tick (for the UI).
    pub ant_reward: Vec<f32>,
    scratch: Vec<f32>,
    grad: Vec<f32>,
    /// Each ant's genes when learning started (what `anchor` pulls toward), count * LEARNABLE.
    start: Vec<f32>,
    /// Reward each ant has earned since learning started.
    pub ant_total: Vec<f64>,
    /// Each ant's recent success (slow average of its reward).
    success: Vec<f32>,
    /// Surprise since each ant last grew.
    surprise: Vec<f32>,
    /// Pairs each ant grew in its life (bit p = association pair p).
    grown: Vec<u32>,
    ticks: u32,
    /// Social-learning contacts so far.
    pub contacts: u64,
    pub stats: RlStats,
}

impl OnlineLearner {
    /// Room for `n` ants (new workers are born during a run). Their anchor genes are added on
    /// their first update, like everyone's.
    pub fn ensure(&mut self, n: usize) {
        if self.baseline.len() >= n {
            return;
        }
        self.elig.resize(n * LEARNABLE, 0.0);
        self.baseline.resize(n, 0.0);
        self.ant_reward.resize(n, 0.0);
        self.ant_total.resize(n, 0.0);
        self.success.resize(n, 0.0);
        self.surprise.resize(n, 0.0);
        self.grown.resize(n, 0);
    }

    pub fn new(ant_count: usize, rewards: Rewards, params: RlParams) -> Self {
        Self {
            params,
            weights: rewards.weights(),
            rewards,
            elig: vec![0.0; ant_count * LEARNABLE],
            baseline: vec![0.0; ant_count],
            ant_reward: vec![0.0; ant_count],
            scratch: vec![0.0; EXPANDED_LEN],
            grad: vec![0.0; LEARNABLE],
            start: Vec::new(),
            ant_total: vec![0.0; ant_count],
            success: vec![0.0; ant_count],
            surprise: vec![0.0; ant_count],
            grown: vec![0; ant_count],
            ticks: 0,
            contacts: 0,
            stats: RlStats::default(),
        }
    }

    /// Ant `a` is now a newborn with brain `b`: forget everything about the ant before it.
    pub fn reborn(&mut self, a: usize, b: &Brain) {
        let genes = a * LEARNABLE..(a + 1) * LEARNABLE;
        if a < self.baseline.len() {
            self.elig[genes.clone()].fill(0.0);
            (self.baseline[a], self.ant_reward[a], self.ant_total[a], self.success[a]) = (0.0, 0.0, 0.0, 0.0);
            (self.surprise[a], self.grown[a]) = (0.0, 0);
        }
        if genes.end <= self.start.len() {
            self.start[genes].copy_from_slice(&b.genome()[..LEARNABLE]);
        }
    }

    pub fn rewards(&self) -> Rewards {
        self.rewards
    }

    pub fn set_rewards(&mut self, r: Rewards) {
        self.rewards = r;
        self.weights = r.weights();
    }

    /// The ant with the most reward earned since learning started.
    pub fn best_ant(&self) -> usize {
        let mut best = 0;
        for (a, &t) in self.ant_total.iter().enumerate() {
            if t > self.ant_total[best] {
                best = a;
            }
        }
        best
    }

    /// After ants act: turn each ant's events into its reward and nudge that ant's own brain.
    /// An ant learns only from what happened to itself.
    pub fn apply(&mut self, ants: &Ants, brains: &mut [Brain]) {
        let n = ants.count.min(self.baseline.len()).min(brains.len());
        if self.start.len() < n * LEARNABLE {
            for b in &brains[self.start.len() / LEARNABLE..n] {
                self.start.extend_from_slice(&b.genome()[..LEARNABLE]);
            }
        }
        let mut tick_reward = 0.0f32;
        let (beta, rate, pull, cap) = (self.params.baseline_rate, self.params.rate, self.params.anchor, self.params.max_step);
        let (mut moved, mut updated, mut last) = (0.0f64, 0u32, 0.0f32);
        for a in 0..n {
            if ants.alive[a] == 0 {
                self.ant_reward[a] = 0.0;
                continue;
            }
            let r = Rewards::score(&self.weights, ants.events[a]);
            self.ant_reward[a] = r;
            self.ant_total[a] += f64::from(r);
            self.success[a] += SUCCESS_RATE * (r - self.success[a]);
            tick_reward += r;
            let adv = r - self.baseline[a];
            self.baseline[a] += beta * (r - self.baseline[a]);
            if adv == 0.0 {
                continue;
            }
            let e = &self.elig[a * LEARNABLE..(a + 1) * LEARNABLE];
            let mut norm = 0.0f32;
            for (g, &v) in self.grad.iter_mut().zip(e) {
                *g = rate * adv * v;
                norm += *g * *g;
            }
            let mut norm = norm.sqrt();
            if norm > cap {
                let c = cap / norm;
                for g in &mut self.grad {
                    *g *= c;
                }
                norm = cap;
            }
            let young = self.params.young;
            for i in (0..PAIRS).filter(|p| self.grown[a] & (1 << p) != 0).flat_map(pair_genes) {
                self.grad[i] *= young;
            }
            if norm > 0.0 {
                let (grad, start) = (&self.grad, &self.start[a * LEARNABLE..(a + 1) * LEARNABLE]);
                brains[a].update_genome(|genes| {
                    for ((w, d), s) in genes[..LEARNABLE].iter_mut().zip(grad).zip(start) {
                        *w += d - pull * (*w - s);
                    }
                });
                updated += 1;
                moved += f64::from(norm);
                last = norm;
            }
            if r != 0.0 {
                self.surprise[a] += adv.abs();
                self.maybe_grow(a, ants, &mut brains[a]);
            }
        }
        self.ticks += 1;
        if self.params.social > 0.0 && self.params.social_every > 0 && self.ticks % self.params.social_every == 0 {
            self.learn_from_neighbours(ants, brains, n);
        }
        self.stats.tick_reward = tick_reward;
        self.stats.total_reward += f64::from(tick_reward);
        if updated > 0 {
            self.stats.updates += u64::from(updated);
            self.stats.travelled += moved / n.max(1) as f64;
            self.stats.last_step = last;
        }
    }
}
