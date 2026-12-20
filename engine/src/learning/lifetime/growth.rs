//! Surprised ants grow neurons.

use crate::brain::network::{Brain, LEARNABLE, pair_genes};
use crate::colony::ants::{Ants, N_HIDDEN, N_MEMORY};
use crate::common::rng::{Rng, derive_seed};

use super::OnlineLearner;

impl OnlineLearner {
    /// Neurons ant `a` grew in its life (both sides counted).
    pub fn grown_by(&self, a: usize) -> u32 {
        self.grown.get(a).map_or(0, |g| 2 * g.count_ones())
    }

    /// Grow a pair of association neurons in ant `a`'s brain if it has been surprised enough.
    pub(super) fn maybe_grow(&mut self, a: usize, ants: &Ants, brain: &mut Brain) {
        let need = self.params.grow_at * (1 + self.grown[a].count_ones()) as f32;
        if self.params.grow_at <= 0.0 || self.ant_total[a] <= 0.0 || self.surprise[a] < need {
            return;
        }
        let memory = &ants.hidden[a * N_HIDDEN..a * N_HIDDEN + N_MEMORY];
        let mut rng = Rng::new(derive_seed(self.ticks, &[61, a as u32]));
        let Some(p) = brain.grow(memory, &mut rng) else { return };
        self.surprise[a] = 0.0;
        self.grown[a] |= 1 << p;
        self.stats.grown += 2;
        // Its starting weights are the ones it was born with, and it has no past.
        for i in pair_genes(p) {
            self.start[a * LEARNABLE + i] = brain.genome()[i];
            self.elig[a * LEARNABLE + i] = 0.0;
        }
    }
}
