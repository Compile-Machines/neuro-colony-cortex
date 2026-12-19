//! The ant brain: a small recurrent neural network, written from scratch.
//!
//!   22 inputs -> 20 hidden neurons with short-term memory -> 7 outputs
//!
//! Each hidden neuron keeps part of its previous value (a leaky memory):
//!   h = (1 - tau) * h_prev + tau * tanh(W_in . x + W_rec . h_prev + b)
//! A small tau means a long memory. All ants in a colony share one set of
//! weights (one genome); each ant has its own hidden state.
//!
//! The genome also holds four colony-neuron parameters (see colony.rs), so
//! evolution can tune how ants signal each other.
//!
//! Bilateral, like an insect brain: hidden neurons 0..10 are the left half and
//! 10..20 the right half, wired as mirror images. The genome stores only the
//! left half; the right half is its reflection (left senses <-> right senses).
//! Turning is driven by left minus right, so a brain that senses the same on
//! both sides walks straight on average: there is no built-in turn bias, and
//! steering has to come from what the ant senses (or from neural noise).

use crate::ants::{Ants, N_HIDDEN, N_INPUTS, N_OUTPUTS};
use std::sync::OnceLock;

use crate::constants::{MOTOR_NOISE, NEURAL_NOISE};
use crate::controller::Controller;
use crate::learning::OnlineLearner;
use crate::rng::Rng;

/// Hidden neurons per side.
pub const HALF: usize = N_HIDDEN / 2;
const TURN: usize = 0;

// Genome layout (left half only).
const G_W_IN: usize = 0;
const G_W_REC: usize = G_W_IN + HALF * N_INPUTS;
const G_B_H: usize = G_W_REC + HALF * N_HIDDEN;
const G_TAU: usize = G_B_H + HALF;
const G_W_OUT: usize = G_TAU + HALF;
/// Output biases for every output except turn (a turn bias would break the symmetry).
const G_B_OUT: usize = G_W_OUT + N_OUTPUTS * HALF;
/// Where parts of the genome start, for tools that look inside one.
pub mod gene {
    pub const W_REC: usize = super::G_W_REC;
    pub const W_OUT: usize = super::G_W_OUT;
    pub const B_OUT: usize = super::G_B_OUT;
}
/// Offset of the 4 colony-neuron parameters.
pub const COLONY: usize = G_B_OUT + N_OUTPUTS - 1;
pub const GENOME_LEN: usize = COLONY + 4;

// Expanded (full, both halves) weight layout used by the forward pass and by learning.
pub const W_IN: usize = 0;
pub const W_REC: usize = W_IN + N_HIDDEN * N_INPUTS;
pub const B_H: usize = W_REC + N_HIDDEN * N_HIDDEN;
pub const TAU: usize = B_H + N_HIDDEN;
pub const W_OUT: usize = TAU + N_HIDDEN;
pub const B_OUT: usize = W_OUT + N_OUTPUTS * N_HIDDEN;
pub const EXPANDED_LEN: usize = B_OUT + N_OUTPUTS;

/// Mirror image of each input: (index it swaps with, sign). Pheromone left <-> right,
/// and the nest's side direction changes sign; everything else is the same on both sides.
const MIRROR_IN: [(usize, f32); N_INPUTS] = [
    (2, 1.0), (1, 1.0), (0, 1.0), (3, 1.0), (4, -1.0), (5, 1.0), (6, 1.0),
    (7, 1.0), (8, 1.0), (9, 1.0), (10, 1.0), (11, 1.0), (12, 1.0),
    (13, -1.0), (14, 1.0), (15, 1.0), (16, 1.0), (17, 1.0),
    (18, 1.0), (19, 1.0), (21, 1.0), (20, 1.0),
];

#[inline]
fn mirror_hidden(k: usize) -> usize {
    if k < HALF { k + HALF } else { k - HALF }
}

/// No gene: this expanded weight is fixed at zero (the turn bias).
const NONE: usize = usize::MAX;

/// For every expanded weight: which gene it comes from and with what sign.
/// The left half reads its genes directly; the right half is their mirror image.
pub fn ties() -> &'static [(usize, f32)] {
    static T: OnceLock<Vec<(usize, f32)>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = vec![(NONE, 0.0f32); EXPANDED_LEN];
        for j in 0..HALF {
            let r = j + HALF;
            for k in 0..N_INPUTS {
                let gene = G_W_IN + j * N_INPUTS + k;
                t[W_IN + j * N_INPUTS + k] = (gene, 1.0);
                let (mk, sign) = MIRROR_IN[k];
                t[W_IN + r * N_INPUTS + mk] = (gene, sign);
            }
            for k in 0..N_HIDDEN {
                let gene = G_W_REC + j * N_HIDDEN + k;
                t[W_REC + j * N_HIDDEN + k] = (gene, 1.0);
                t[W_REC + r * N_HIDDEN + mirror_hidden(k)] = (gene, 1.0);
            }
            t[B_H + j] = (G_B_H + j, 1.0);
            t[B_H + r] = (G_B_H + j, 1.0);
            t[TAU + j] = (G_TAU + j, 1.0);
            t[TAU + r] = (G_TAU + j, 1.0);
            for o in 0..N_OUTPUTS {
                let gene = G_W_OUT + o * HALF + j;
                t[W_OUT + o * N_HIDDEN + j] = (gene, 1.0);
                // Turn reads left minus right; every other action reads both sides alike.
                t[W_OUT + o * N_HIDDEN + r] = (gene, if o == TURN { -1.0 } else { 1.0 });
            }
        }
        for o in 1..N_OUTPUTS {
            t[B_OUT + o] = (G_B_OUT + o - 1, 1.0);
        }
        t
    })
}

/// Builds the full two-sided network from a left-half genome.
fn expand(g: &[f32], e: &mut [f32]) {
    for (w, &(gene, sign)) in e.iter_mut().zip(ties()) {
        *w = if gene == NONE { 0.0 } else { g[gene] * sign };
    }
}

/// Chain rule through the mirror: a gradient on the full network, summed onto the genes.
pub fn fold(expanded_grad: &[f32], genome_grad: &mut [f32]) {
    for (&d, &(gene, sign)) in expanded_grad.iter().zip(ties()) {
        if gene != NONE {
            genome_grad[gene] += d * sign;
        }
    }
}

/// Sizes (inputs, hidden neurons per side, outputs) of brains saved by earlier versions.
const OLD_SIZES: [(usize, usize, usize); 2] = [(13, 6, 6), (18, 6, 6)];

const fn genome_len(n_in: usize, half: usize, n_out: usize) -> usize {
    half * (n_in + 2 * half + 2 + n_out) + n_out - 1 + 4
}

/// Whether `n` genes are a brain this engine can use (today's size or an earlier one).
pub fn known_length(n: usize) -> bool {
    n == GENOME_LEN || OLD_SIZES.iter().any(|&(i, h, o)| n == genome_len(i, h, o))
}

/// Brings an older brain up to today's size without changing what it does. New senses start
/// unconnected. New neurons listen (small weights, always the same ones) but drive nothing yet:
/// learning and evolution decide what becomes of them.
pub fn upgrade(g: Vec<f32>) -> Vec<f32> {
    let Some(&(ni, half, no)) = OLD_SIZES.iter().find(|&&(i, h, o)| g.len() == genome_len(i, h, o)) else { return g };
    let mut n = vec![0.0f32; GENOME_LEN];
    let mut rng = Rng::new(7);
    for v in &mut n[HALF_START * N_INPUTS..G_W_REC] {
        *v = rng.normal() as f32 / (N_INPUTS as f32).sqrt();
    }
    let (rec, bh) = (half * ni, half * ni + half * 2 * half);
    let (tau, w_out) = (bh + half, bh + 2 * half);
    let b_out = w_out + no * half;
    for j in 0..half {
        n[G_W_IN + j * N_INPUTS..][..ni].copy_from_slice(&g[j * ni..(j + 1) * ni]);
        for k in 0..2 * half {
            let to = if k < half { k } else { k - half + HALF };
            n[G_W_REC + j * N_HIDDEN + to] = g[rec + j * 2 * half + k];
        }
        n[G_B_H + j] = g[bh + j];
        n[G_TAU + j] = g[tau + j];
        for o in 0..no {
            n[G_W_OUT + o * HALF + j] = g[w_out + o * half + j];
        }
    }
    n[G_B_OUT..G_B_OUT + no - 1].copy_from_slice(&g[b_out..b_out + no - 1]);
    n[COLONY..].copy_from_slice(&g[b_out + no - 1..]);
    n
}
/// First of the neurons (per side) that older brains did not have.
const HALF_START: usize = 6;

/// Genes that learning may change (everything except the colony-neuron settings).
pub const LEARNABLE: usize = COLONY;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x))
}

#[inline]
pub fn tau_of(gene_value: f32) -> f32 {
    0.1 + 0.9 * sigmoid(gene_value)
}

#[derive(Clone, Debug)]
pub struct Brain {
    genome: Vec<f32>,
    /// Both halves, built from the genome.
    weights: Vec<f32>,
}

impl Brain {
    /// Untrained brain: small random weights scaled by fan-in.
    pub fn random(rng: &mut Rng) -> Self {
        let mut g = vec![0.0f32; GENOME_LEN];
        let mut fill = |from: usize, to: usize, scale: f32, rng: &mut Rng| {
            for v in &mut g[from..to] {
                *v = rng.normal() as f32 * scale;
            }
        };
        // Small random start: neurons sit in their responsive range instead of saturating, so
        // senses and spontaneous activity both move behaviour. Learning can grow any weight.
        fill(G_W_IN, G_W_REC, 1.0 / (N_INPUTS as f32).sqrt(), rng);
        fill(G_W_REC, G_B_H, 0.8 / (N_HIDDEN as f32).sqrt(), rng);
        fill(G_B_H, G_TAU, 0.1, rng);
        fill(G_TAU, G_W_OUT, 1.0, rng);
        fill(G_W_OUT, G_B_OUT, 1.0 / (N_HIDDEN as f32).sqrt(), rng);
        fill(G_B_OUT, COLONY, 0.3, rng);
        // Colony-neuron genes start neutral (mid-range); evolution moves them.
        Self::from_genome(g).expect("finite")
    }

    pub fn from_genome(genome: Vec<f32>) -> Option<Self> {
        let genome = upgrade(genome);
        if genome.len() != GENOME_LEN || !genome.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut weights = vec![0.0; EXPANDED_LEN];
        expand(&genome, &mut weights);
        Some(Self { genome, weights })
    }

    pub fn genome(&self) -> &[f32] {
        &self.genome
    }

    /// The full two-sided weights (read-only; change the genome instead).
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Change genes in place (learning), then rebuild both halves.
    pub fn update_genome(&mut self, f: impl FnOnce(&mut [f32])) {
        f(&mut self.genome);
        for v in &mut self.genome {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        expand(&self.genome, &mut self.weights);
    }

    /// One noise-free step for one ant. Updates `hidden` in place and writes `out`.
    pub fn forward(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32]) {
        self.forward_noisy(x, hidden, out, &[0.0; N_HIDDEN], &[0.0; N_OUTPUTS]);
    }

    /// One step with spontaneous activity: `noise[j]` is added to memory neuron j's input and
    /// `motor[o]` to action o's input. This noise is also what reinforcement learning explores with.
    pub fn forward_noisy(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32], noise: &[f32], motor: &[f32]) {
        let g = &self.weights;
        let mut next = [0.0f32; N_HIDDEN];
        for (j, n) in next.iter_mut().enumerate() {
            let mut z = g[B_H + j] + noise[j];
            let wi = &g[W_IN + j * N_INPUTS..W_IN + (j + 1) * N_INPUTS];
            for k in 0..N_INPUTS {
                z += wi[k] * x[k];
            }
            let wr = &g[W_REC + j * N_HIDDEN..W_REC + (j + 1) * N_HIDDEN];
            for k in 0..N_HIDDEN {
                z += wr[k] * hidden[k];
            }
            let tau = tau_of(g[TAU + j]);
            *n = (1.0 - tau) * hidden[j] + tau * libm::tanhf(z);
        }
        hidden.copy_from_slice(&next);
        for (o, v) in out.iter_mut().enumerate() {
            let mut z = g[B_OUT + o] + motor[o];
            let wo = &g[W_OUT + o * N_HIDDEN..W_OUT + (o + 1) * N_HIDDEN];
            for k in 0..N_HIDDEN {
                z += wo[k] * hidden[k];
            }
            // turn is -1..1, every other output 0..1
            *v = if o == TURN { libm::tanhf(z) } else { sigmoid(z) };
        }
    }

    /// Colony-neuron parameters decoded into usable ranges.
    pub fn colony_params(&self) -> ColonyParams {
        let c = &self.genome[COLONY..COLONY + 4];
        ColonyParams {
            self_gain: 0.02 + 0.3 * sigmoid(c[0]),
            social_gain: 0.02 + 0.25 * sigmoid(c[1]),
            leak: 0.02 + 0.2 * sigmoid(c[2]),
            threshold: 0.15 + 0.5 * sigmoid(c[3]),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ColonyParams {
    /// How strongly an ant's own network activity charges its colony neuron.
    pub self_gain: f32,
    /// How strongly spikes from connected ants charge it.
    pub social_gain: f32,
    /// Fraction of charge lost each tick.
    pub leak: f32,
    /// Charge needed to fire.
    pub threshold: f32,
}

/// Uniform noise with the given standard deviation (cheaper than Gaussian, same role here).
#[inline]
pub fn noise(rng: &mut Rng, sd: f32) -> f32 {
    (rng.next_f32() * 2.0 - 1.0) * sd * 1.732_050_8
}

/// How much each ant's inherited weights differ from the colony's founding brain at birth
/// (standard deviation added to every learnable gene). Real ants are never identical.
pub const INDIVIDUALITY: f32 = 0.03;

/// Ant indices stay below this, so later births never repeat a founder's differences.
const MAX_INDEX: usize = 1_000_000;

/// Every ant has its own brain: its own copy of the weights, born from the founding brain with
/// small individual differences, and (with learning on) changed only by its own experience.
pub struct NeuralController {
    /// The founding brain every ant inherits from (also supplies the colony-neuron settings).
    pub brain: Brain,
    /// One brain per ant, by ant index (made on the first tick, when the ant count is known).
    pub ant_brains: Vec<Brain>,
    pub label: String,
    /// Reinforcement learning during life. None = weights stay fixed.
    pub learner: Option<OnlineLearner>,
}

/// Ant `a`'s brain at birth: the founder plus its own small differences. Seeded from the founder's
/// genes and the ant index, so the same founder always gives the same individuals.
pub fn individual(founder: &Brain, a: usize) -> Brain {
    let mut h: u32 = 0x811c_9dc5;
    for g in founder.genome() {
        for b in g.to_le_bytes() {
            h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
        }
    }
    let mut rng = Rng::new(crate::rng::derive_seed(h, &[51, a as u32]));
    let mut b = founder.clone();
    b.update_genome(|genes| {
        for g in &mut genes[..LEARNABLE] {
            *g += noise(&mut rng, INDIVIDUALITY);
        }
    });
    b
}

impl NeuralController {
    pub fn new(brain: Brain, label: impl Into<String>) -> Self {
        Self { brain, ant_brains: Vec::new(), label: label.into(), learner: None }
    }

    fn ensure(&mut self, n: usize) {
        while self.ant_brains.len() < n {
            let a = self.ant_brains.len();
            self.ant_brains.push(individual(&self.brain, a));
        }
        if let Some(l) = &mut self.learner {
            l.ensure(n);
        }
    }

    /// A newborn took the place of dead ant `a`: give it a brain of its own. `birth` makes each
    /// newborn different.
    pub fn reborn(&mut self, a: usize, birth: u32) {
        if a < self.ant_brains.len() {
            self.ant_brains[a] = individual(&self.brain, MAX_INDEX + birth as usize);
            if let Some(l) = &mut self.learner {
                l.reborn(a, &self.ant_brains[a]);
            }
        }
    }

    /// The ant whose own experience earned it the most reward (with learning), else ant 0.
    pub fn best_ant(&self) -> Option<usize> {
        if self.ant_brains.is_empty() {
            return None;
        }
        Some(self.learner.as_ref().map_or(0, |l| l.best_ant().min(self.ant_brains.len() - 1)))
    }
}

impl Controller for NeuralController {
    fn name(&self) -> &str {
        &self.label
    }

    fn compute(&mut self, ants: &mut Ants, rng: &mut Rng) {
        self.ensure(ants.count);
        let mut xi = [0.0f32; N_HIDDEN];
        let mut zeta = [0.0f32; N_OUTPUTS];
        let mut h_prev = [0.0f32; N_HIDDEN];
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            for v in &mut xi {
                *v = noise(rng, NEURAL_NOISE);
            }
            for v in &mut zeta {
                *v = noise(rng, MOTOR_NOISE);
            }
            let x = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            let h = &mut ants.hidden[a * N_HIDDEN..(a + 1) * N_HIDDEN];
            h_prev.copy_from_slice(h);
            let o = &mut ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
            self.ant_brains[a].forward_noisy(x, h, o, &xi, &zeta);
            if let Some(l) = &mut self.learner {
                l.observe(a, x, &h_prev, h, &xi, &zeta);
            }
        }
    }

    fn ant_brain(&self, a: usize) -> Option<&Brain> {
        self.ant_brains.get(a)
    }

    fn compute_frozen(&mut self, ants: &mut Ants, rng: &mut Rng) {
        let learner = self.learner.take();
        self.compute(ants, rng);
        self.learner = learner;
    }

    fn learn(&mut self, ants: &Ants) {
        if let Some(l) = &mut self.learner {
            l.apply(ants, &mut self.ant_brains);
        }
    }

    fn colony_params(&self) -> Option<ColonyParams> {
        Some(self.brain.colony_params())
    }

    fn brain(&self) -> Option<&Brain> {
        Some(&self.brain)
    }

    fn as_neural(&mut self) -> Option<&mut NeuralController> {
        Some(self)
    }
}
