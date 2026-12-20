//! The ant brain: a small recurrent neural network, written from scratch.
//!
//!   30 senses -> 20 memory neurons -> 8 to 24 association neurons -> 7 actions
//!                        (memory neurons also drive the actions directly)
//!
//! Each memory neuron keeps part of its previous value (a leaky memory):
//!   h = (1 - tau) * h_prev + tau * tanh(W_in . x + W_rec . h_prev + b)
//! A small tau means a long memory. Association neurons, the second hidden layer, combine what the
//! memory neurons hold: c = tanh(W_a . h + b_a).
//!
//! The second layer grows. A brain is born with BORN_PAIRS left/right pairs of association neurons
//! and has room for PAIRS. `grow` adds a pair: while an ant learns (lifetime.rs) or as a mutation
//! (evolve.rs). A new pair listens but has no say at first (its output weights are zero), so
//! growing never changes what an ant already does; learning then gives it a role. Which pairs
//! exist is part of the genome, so a saved brain keeps them.
//!
//! All ants in a colony share one set of
//! weights (one genome); each ant has its own hidden state.
//!
//! The genome also holds four colony-neuron parameters (see signals.rs), so
//! evolution can tune how ants signal each other.
//!
//! Bilateral, like an insect brain: the first half of each hidden layer is the left side and
//! the second half the right side, wired as mirror images. The genome stores only the
//! left half; the right half is its reflection (left senses <-> right senses).
//! Turning is driven by left minus right, so a brain that senses the same on
//! both sides walks straight on average: there is no built-in turn bias, and
//! steering has to come from what the ant senses (or from neural noise).

use crate::colony::ants::{Ants, N_ASSOC, N_HIDDEN, N_INPUTS, N_MEMORY, N_OUTPUTS};
use std::sync::OnceLock;

use crate::common::constants::{MOTOR_NOISE, NEURAL_NOISE};
use crate::brain::controller::Controller;
use crate::learning::lifetime::OnlineLearner;
use crate::common::rng::Rng;

/// Memory neurons per side.
pub const HALF: usize = N_MEMORY / 2;
/// Most association neurons per side (each with its mirror image: a pair).
pub const PAIRS: usize = N_ASSOC / 2;
/// Pairs of association neurons a new brain starts with.
pub const BORN_PAIRS: usize = 4;
const TURN: usize = 0;

// Genome layout (left half only).
const G_W_IN: usize = 0;
const G_W_REC: usize = G_W_IN + HALF * N_INPUTS;
const G_B_H: usize = G_W_REC + HALF * N_MEMORY;
const G_TAU: usize = G_B_H + HALF;
const G_W_OUT: usize = G_TAU + HALF;
/// Output biases for every output except turn (a turn bias would break the symmetry).
const G_B_OUT: usize = G_W_OUT + N_OUTPUTS * HALF;
/// Association pairs: what each hears from memory (a row per pair), its bias, its say in each
/// action (a row per pair), and whether the pair exists (above 0).
const G_A_IN: usize = G_B_OUT + N_OUTPUTS - 1;
const G_A_B: usize = G_A_IN + PAIRS * N_MEMORY;
const G_A_OUT: usize = G_A_B + PAIRS;
const G_A_GATE: usize = G_A_OUT + PAIRS * N_OUTPUTS;
/// Where parts of the genome start, for tools that look inside one.
pub mod gene {
    pub const W_REC: usize = super::G_W_REC;
    pub const W_OUT: usize = super::G_W_OUT;
    pub const B_OUT: usize = super::G_B_OUT;
    pub const A_IN: usize = super::G_A_IN;
    pub const A_OUT: usize = super::G_A_OUT;
    pub const A_GATE: usize = super::G_A_GATE;
}

/// The learnable genes of association pair `p` (all but the one that says it exists).
pub fn pair_genes(p: usize) -> impl Iterator<Item = usize> {
    (G_A_IN + p * N_MEMORY..G_A_IN + (p + 1) * N_MEMORY)
        .chain([G_A_B + p])
        .chain(G_A_OUT + p * N_OUTPUTS..G_A_OUT + (p + 1) * N_OUTPUTS)
}
/// Offset of the 4 colony-neuron parameters.
pub const COLONY: usize = G_A_GATE + PAIRS;
pub const GENOME_LEN: usize = COLONY + 4;

// Expanded (full, both halves) weight layout used by the forward pass and by learning.
pub const W_IN: usize = 0;
pub const W_REC: usize = W_IN + N_MEMORY * N_INPUTS;
pub const B_H: usize = W_REC + N_MEMORY * N_MEMORY;
pub const TAU: usize = B_H + N_MEMORY;
pub const W_OUT: usize = TAU + N_MEMORY;
pub const B_OUT: usize = W_OUT + N_OUTPUTS * N_MEMORY;
/// Memory -> association, association biases, association -> actions, and 1 or 0 for each
/// association neuron: whether this brain has it. Weights of neurons it does not have are 0.
pub const W_A: usize = B_OUT + N_OUTPUTS;
pub const B_A: usize = W_A + N_ASSOC * N_MEMORY;
pub const W_AO: usize = B_A + N_ASSOC;
pub const GATE: usize = W_AO + N_OUTPUTS * N_ASSOC;
pub const EXPANDED_LEN: usize = GATE + N_ASSOC;

/// Mirror image of each input: (index it swaps with, sign). Pheromone left <-> right,
/// and the nest's side direction changes sign; everything else is the same on both sides.
const MIRROR_IN: [(usize, f32); N_INPUTS] = [
    (2, 1.0), (1, 1.0), (0, 1.0), (3, 1.0), (4, -1.0), (5, 1.0), (6, 1.0),
    (7, 1.0), (8, 1.0), (9, 1.0), (10, 1.0), (11, 1.0), (12, 1.0),
    (13, -1.0), (14, 1.0), (15, 1.0), (16, 1.0), (17, 1.0),
    (18, 1.0), (19, 1.0), (21, 1.0), (20, 1.0),
    (23, 1.0), (22, 1.0), (25, 1.0), (24, 1.0), (27, 1.0), (26, 1.0), (28, 1.0), (29, 1.0),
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
            for k in 0..N_MEMORY {
                let gene = G_W_REC + j * N_MEMORY + k;
                t[W_REC + j * N_MEMORY + k] = (gene, 1.0);
                t[W_REC + r * N_MEMORY + mirror_hidden(k)] = (gene, 1.0);
            }
            t[B_H + j] = (G_B_H + j, 1.0);
            t[B_H + r] = (G_B_H + j, 1.0);
            t[TAU + j] = (G_TAU + j, 1.0);
            t[TAU + r] = (G_TAU + j, 1.0);
            for o in 0..N_OUTPUTS {
                let gene = G_W_OUT + o * HALF + j;
                t[W_OUT + o * N_MEMORY + j] = (gene, 1.0);
                // Turn reads left minus right; every other action reads both sides alike.
                t[W_OUT + o * N_MEMORY + r] = (gene, if o == TURN { -1.0 } else { 1.0 });
            }
        }
        for p in 0..PAIRS {
            let r = p + PAIRS;
            for k in 0..N_MEMORY {
                let gene = G_A_IN + p * N_MEMORY + k;
                t[W_A + p * N_MEMORY + k] = (gene, 1.0);
                t[W_A + r * N_MEMORY + mirror_hidden(k)] = (gene, 1.0);
            }
            for o in 0..N_OUTPUTS {
                let gene = G_A_OUT + p * N_OUTPUTS + o;
                t[W_AO + o * N_ASSOC + p] = (gene, 1.0);
                t[W_AO + o * N_ASSOC + r] = (gene, if o == TURN { -1.0 } else { 1.0 });
            }
            for n in [p, r] {
                t[B_A + n] = (G_A_B + p, 1.0);
                t[GATE + n] = (G_A_GATE + p, 1.0);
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
    for n in 0..N_ASSOC {
        let has = e[GATE + n] > 0.0;
        e[GATE + n] = f32::from(u8::from(has));
        if !has {
            e[W_A + n * N_MEMORY..W_A + (n + 1) * N_MEMORY].fill(0.0);
            e[B_A + n] = 0.0;
            for o in 0..N_OUTPUTS {
                e[W_AO + o * N_ASSOC + n] = 0.0;
            }
        }
    }
}

/// Chain rule through the mirror: a gradient on the full network, summed onto the genes
/// (as many of them as `genome_grad` holds).
pub fn fold(expanded_grad: &[f32], genome_grad: &mut [f32]) {
    for (&d, &(gene, sign)) in expanded_grad.iter().zip(ties()) {
        if let Some(g) = genome_grad.get_mut(gene) {
            *g += d * sign;
        }
    }
}

/// Sizes (inputs, hidden neurons per side, outputs) of brains saved by earlier versions.
const OLD_SIZES: [(usize, usize, usize); 3] = [(13, 6, 6), (18, 6, 6), (22, 10, 7)];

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
    for v in &mut n[half * N_INPUTS..G_W_REC] {
        *v = rng.normal() as f32 / (N_INPUTS as f32).sqrt();
    }
    let (rec, bh) = (half * ni, half * ni + half * 2 * half);
    let (tau, w_out) = (bh + half, bh + 2 * half);
    let b_out = w_out + no * half;
    for j in 0..half {
        n[G_W_IN + j * N_INPUTS..][..ni].copy_from_slice(&g[j * ni..(j + 1) * ni]);
        for k in 0..2 * half {
            let to = if k < half { k } else { k - half + HALF };
            n[G_W_REC + j * N_MEMORY + to] = g[rec + j * 2 * half + k];
        }
        n[G_B_H + j] = g[bh + j];
        n[G_TAU + j] = g[tau + j];
        for o in 0..no {
            n[G_W_OUT + o * HALF + j] = g[w_out + o * half + j];
        }
    }
    n[G_B_OUT..G_B_OUT + no - 1].copy_from_slice(&g[b_out..b_out + no - 1]);
    n[G_A_GATE..COLONY].fill(-1.0);
    for _ in 0..BORN_PAIRS {
        let listen: Vec<f32> = (0..N_MEMORY).map(|_| rng.normal() as f32).collect();
        grow(&mut n, &listen, &mut rng);
    }
    n[COLONY..].copy_from_slice(&g[b_out + no - 1..]);
    n
}

/// Adds a pair of association neurons to a genome, tuned to the memory activity `memory`: the left
/// one answers when the memory neurons look like this, the right one when they look like its mirror
/// image. It starts with no say in any action. Returns the pair, or None when there is no room.
pub fn grow(g: &mut [f32], memory: &[f32], rng: &mut Rng) -> Option<usize> {
    let p = (0..PAIRS).find(|&p| !has_pair(g, p))?;
    let size = memory.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
    for (w, m) in g[G_A_IN + p * N_MEMORY..][..N_MEMORY].iter_mut().zip(memory) {
        *w = m / size + rng.normal() as f32 * 0.1;
    }
    g[G_A_B + p] = 0.0;
    g[G_A_OUT + p * N_OUTPUTS..][..N_OUTPUTS].fill(0.0);
    g[G_A_GATE + p] = 1.0;
    Some(p)
}

/// Whether a genome has association pair `p`.
pub fn has_pair(g: &[f32], p: usize) -> bool {
    g[G_A_GATE + p] > 0.0
}

/// Genes that learning may change (all except which neurons exist and the colony-neuron settings).
pub const LEARNABLE: usize = G_A_GATE;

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
        fill(G_W_REC, G_B_H, 0.8 / (N_MEMORY as f32).sqrt(), rng);
        fill(G_B_H, G_TAU, 0.1, rng);
        fill(G_TAU, G_W_OUT, 1.0, rng);
        fill(G_W_OUT, G_B_OUT, 1.0 / (N_MEMORY as f32).sqrt(), rng);
        fill(G_B_OUT, G_A_IN, 0.3, rng);
        fill(G_A_IN, G_A_IN + BORN_PAIRS * N_MEMORY, 1.0 / (N_MEMORY as f32).sqrt(), rng);
        fill(G_A_B, G_A_B + BORN_PAIRS, 0.1, rng);
        fill(G_A_OUT, G_A_OUT + BORN_PAIRS * N_OUTPUTS, 0.5 / (N_MEMORY as f32).sqrt(), rng);
        for p in 0..PAIRS {
            g[G_A_GATE + p] = if p < BORN_PAIRS { 1.0 } else { -1.0 };
        }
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

    /// Grow a pair of association neurons (see the free function `grow`).
    pub fn grow(&mut self, memory: &[f32], rng: &mut Rng) -> Option<usize> {
        let p = grow(&mut self.genome, memory, rng)?;
        expand(&self.genome, &mut self.weights);
        Some(p)
    }

    /// Association neurons this brain has (both sides).
    pub fn assoc_count(&self) -> usize {
        self.weights[GATE..].iter().filter(|&&v| v > 0.0).count()
    }

    /// Spontaneous activity for one step: every neuron this brain has gets its own.
    pub fn draw_noise(&self, rng: &mut Rng, xi: &mut [f32; N_HIDDEN], motor: &mut [f32; N_OUTPUTS]) {
        for (j, v) in xi.iter_mut().enumerate() {
            let has = j < N_MEMORY || self.weights[GATE + j - N_MEMORY] > 0.0;
            *v = if has { noise(rng, NEURAL_NOISE) } else { 0.0 };
        }
        for v in motor {
            *v = noise(rng, MOTOR_NOISE);
        }
    }

    /// One step with spontaneous activity: `noise[j]` is added to hidden neuron j's input and
    /// `motor[o]` to action o's input. This noise is also what reinforcement learning explores with.
    pub fn forward_noisy(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32], noise: &[f32], motor: &[f32]) {
        let g = &self.weights;
        let mut next = [0.0f32; N_MEMORY];
        let (memory, assoc) = hidden.split_at_mut(N_MEMORY);
        for (j, n) in next.iter_mut().enumerate() {
            let mut z = g[B_H + j] + noise[j];
            let wi = &g[W_IN + j * N_INPUTS..W_IN + (j + 1) * N_INPUTS];
            for k in 0..N_INPUTS {
                z += wi[k] * x[k];
            }
            let wr = &g[W_REC + j * N_MEMORY..W_REC + (j + 1) * N_MEMORY];
            for k in 0..N_MEMORY {
                z += wr[k] * memory[k];
            }
            let tau = tau_of(g[TAU + j]);
            *n = (1.0 - tau) * memory[j] + tau * libm::tanhf(z);
        }
        memory.copy_from_slice(&next);
        for (n, c) in assoc.iter_mut().enumerate() {
            if g[GATE + n] == 0.0 {
                *c = 0.0;
                continue;
            }
            let mut z = g[B_A + n] + noise[N_MEMORY + n];
            let wa = &g[W_A + n * N_MEMORY..W_A + (n + 1) * N_MEMORY];
            for k in 0..N_MEMORY {
                z += wa[k] * next[k];
            }
            *c = libm::tanhf(z);
        }
        for (o, v) in out.iter_mut().enumerate() {
            let mut z = g[B_OUT + o] + motor[o];
            let wo = &g[W_OUT + o * N_MEMORY..W_OUT + (o + 1) * N_MEMORY];
            for k in 0..N_MEMORY {
                z += wo[k] * next[k];
            }
            let wc = &g[W_AO + o * N_ASSOC..W_AO + (o + 1) * N_ASSOC];
            for k in 0..N_ASSOC {
                z += wc[k] * assoc[k];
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
    let mut rng = Rng::new(crate::common::rng::derive_seed(h, &[51, a as u32]));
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
            self.ant_brains[a].draw_noise(rng, &mut xi, &mut zeta);
            let x = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            let h = &mut ants.hidden[a * N_HIDDEN..(a + 1) * N_HIDDEN];
            h_prev.copy_from_slice(h);
            let o = &mut ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
            self.ant_brains[a].forward_noisy(x, h, o, &xi, &zeta);
            if let Some(l) = &mut self.learner {
                l.observe(a, self.ant_brains[a].weights(), x, &h_prev, h, &xi, &zeta);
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
