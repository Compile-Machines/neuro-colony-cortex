//! Growing new association neurons.

use crate::colony::ants::{N_MEMORY, N_OUTPUTS};
use crate::common::rng::Rng;

use super::{Brain, GATE, PAIRS};
use super::layout::{G_A_B, G_A_GATE, G_A_IN, G_A_OUT, expand};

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

impl Brain {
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
}
