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
//! and has room for PAIRS. `grow` adds a pair: while an ant learns (learning/lifetime) or as a mutation
//! (learning/evolve). A new pair listens but has no say at first (its output weights are zero), so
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

mod colony_params;
mod forward;
mod growth;
mod individuals;
mod layout;
mod upgrade;

pub use colony_params::ColonyParams;
pub use forward::{noise, sigmoid, tau_of};
pub use growth::{grow, has_pair};
pub use individuals::{INDIVIDUALITY, NeuralController, individual};
pub use layout::{BORN_PAIRS, B_A, B_H, B_OUT, COLONY, EXPANDED_LEN, GATE, GENOME_LEN, HALF, LEARNABLE, PAIRS, TAU, W_A, W_AO, W_IN, W_OUT, W_REC, fold, gene, pair_genes, ties};
pub use upgrade::{known_length, upgrade};

use crate::colony::ants::{N_INPUTS, N_MEMORY, N_OUTPUTS};
use crate::common::rng::Rng;

use self::layout::{G_A_B, G_A_GATE, G_A_IN, G_A_OUT, G_B_H, G_B_OUT, G_TAU, G_W_IN, G_W_OUT, G_W_REC, expand};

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
}
