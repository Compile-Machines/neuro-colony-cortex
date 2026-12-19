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
//! All ants feed one shared brain, so the colony learns from every ant's experience.
//! Nothing here knows the task: it only sees reward numbers attached to events.

use serde::{Deserialize, Serialize};

use crate::ants::{Ants, N_HIDDEN, N_INPUTS, N_OUTPUTS, event};
use crate::brain::{B_H, B_OUT, Brain, EXPANDED_LEN, LEARNABLE, W_IN, W_OUT, W_REC, fold};
use crate::constants::{MOTOR_NOISE, NEURAL_NOISE};

/// Reward (or penalty, if negative) for each event, per ant per tick.
/// Lessons define these; the same numbers drive learning during life and evolution's score.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Rewards {
    pub food_picked: f32,
    pub food_delivered: f32,
    pub material_picked: f32,
    pub material_dropped: f32,
    pub material_pushed: f32,
    pub blocked: f32,
    pub in_water: f32,
    pub food_dropped: f32,
    /// A hungry queen or larva ate food this ant put down.
    pub fed_nestmate: f32,
    /// Ate while hungry.
    pub ate: f32,
}

impl Default for Rewards {
    fn default() -> Self {
        Self::foraging()
    }
}

impl Rewards {
    /// Foraging: find food, bring it home. Mild costs for bumping into things and wading.
    pub fn foraging() -> Self {
        Self {
            food_picked: 1.0,
            food_delivered: 5.0,
            material_picked: -0.1,
            material_dropped: 0.0,
            material_pushed: 0.0,
            blocked: -0.005,
            in_water: -0.01,
            // Cancels the pick-up reward, so dropping food and picking it up again earns nothing
            // (without this, learning finds that loophole and farms it).
            food_dropped: -1.0,
            fed_nestmate: 5.0,
            ate: 1.0,
        }
    }

    /// In the order of `event::NAMES`.
    pub fn weights(&self) -> [f32; event::COUNT] {
        [
            self.food_picked,
            self.food_delivered,
            self.material_picked,
            self.material_dropped,
            self.material_pushed,
            self.blocked,
            self.in_water,
            self.food_dropped,
            self.fed_nestmate,
            self.ate,
        ]
    }

    /// Reward for one ant's events this tick.
    #[inline]
    pub fn score(w: &[f32; event::COUNT], ev: u16) -> f32 {
        let mut r = 0.0;
        for (i, &wi) in w.iter().enumerate() {
            if ev & (1 << i) != 0 {
                r += wi;
            }
        }
        r
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RlParams {
    /// Learning rate.
    pub rate: f32,
    /// How long an action stays "responsible" for later rewards (per tick; 0.97 is about 3 s).
    pub trace_decay: f32,
    /// How fast each ant's usual reward (the baseline) adapts.
    pub baseline_rate: f32,
    /// Largest weight change in one tick (keeps learning stable).
    pub max_step: f32,
    /// Pull back toward the weights learning started from, per tick (L2-SP). Stops random
    /// drift from wearing away what the ants already know (catastrophic forgetting).
    pub anchor: f32,
    /// Social learning: when two ants touch, the less successful one moves this fraction of the
    /// way toward the other's weights. Each ant keeps its own brain; experience spreads by contact.
    pub social: f32,
    /// Ticks between social-learning contacts checks.
    pub social_every: u32,
}

impl Default for RlParams {
    fn default() -> Self {
        Self { rate: 0.001, trace_decay: 0.97, baseline_rate: 0.01, max_step: 0.01, anchor: 0.002, social: 0.05, social_every: 10 }
    }
}

/// How fast each ant's longer-term success (what neighbours judge it by) follows its rewards.
const SUCCESS_RATE: f32 = 0.002;
/// Ants closer than this (cells) are touching.
const CONTACT: f32 = 1.5;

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

    /// Record how this tick's noise moved ant `a`'s neurons (called right after its forward pass).
    pub fn observe(&mut self, a: usize, x: &[f32], h_prev: &[f32], h_new: &[f32], xi: &[f32], zeta: &[f32]) {
        let s = &mut self.scratch;
        s.fill(0.0);
        let inv_h = 1.0 / (NEURAL_NOISE * NEURAL_NOISE);
        let inv_m = 1.0 / (MOTOR_NOISE * MOTOR_NOISE);
        for j in 0..N_HIDDEN {
            let n = xi[j] * inv_h;
            for k in 0..N_INPUTS {
                s[W_IN + j * N_INPUTS + k] = n * x[k];
            }
            for k in 0..N_HIDDEN {
                s[W_REC + j * N_HIDDEN + k] = n * h_prev[k];
            }
            s[B_H + j] = n;
        }
        for o in 0..N_OUTPUTS {
            let n = zeta[o] * inv_m;
            for k in 0..N_HIDDEN {
                s[W_OUT + o * N_HIDDEN + k] = n * h_new[k];
            }
            s[B_OUT + o] = n;
        }
        let e = &mut self.elig[a * LEARNABLE..(a + 1) * LEARNABLE];
        let d = self.params.trace_decay;
        for v in e.iter_mut() {
            *v *= d;
        }
        fold(s, e);
    }

    /// Each touching pair: the less successful ant copies part of the more successful one's
    /// weights (and of what it anchors to). Every ant imitates at most its best neighbour.
    fn learn_from_neighbours(&mut self, ants: &Ants, brains: &mut [Brain], n: usize) {
        let mix = self.params.social;
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for a in 0..n {
            if !ants.on_surface(a) {
                continue;
            }
            let mut best: Option<usize> = None;
            for b in 0..n {
                if b == a || !ants.on_surface(b) || self.success[b] <= self.success[a] {
                    continue;
                }
                let (dx, dy) = (ants.x[b] - ants.x[a], ants.y[b] - ants.y[a]);
                if dx * dx + dy * dy < CONTACT * CONTACT && best.is_none_or(|k| self.success[b] > self.success[k]) {
                    best = Some(b);
                }
            }
            if let Some(b) = best {
                pairs.push((a, b));
            }
        }
        // Read every teacher's weights before anyone changes (order does not matter).
        let teach: Vec<Vec<f32>> = pairs.iter().map(|&(_, b)| brains[b].genome()[..LEARNABLE].to_vec()).collect();
        let anchors: Vec<Vec<f32>> = pairs.iter().map(|&(_, b)| self.start[b * LEARNABLE..(b + 1) * LEARNABLE].to_vec()).collect();
        for (k, &(a, _)) in pairs.iter().enumerate() {
            brains[a].update_genome(|genes| {
                for (w, t) in genes[..LEARNABLE].iter_mut().zip(&teach[k]) {
                    *w += mix * (t - *w);
                }
            });
            for (s, t) in self.start[a * LEARNABLE..(a + 1) * LEARNABLE].iter_mut().zip(&anchors[k]) {
                *s += mix * (t - *s);
            }
        }
        self.contacts += pairs.len() as u64;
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
