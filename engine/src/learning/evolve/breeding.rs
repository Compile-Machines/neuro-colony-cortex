//! Choosing parents and changing genes.

use crate::brain::network::{PAIRS, gene};
use crate::common::rng::Rng;

use super::Evolution;

impl Evolution {
    pub(super) fn tournament(&mut self, fit: &[f64]) -> usize {
        let mut best = self.rng.int(fit.len());
        for _ in 1..self.cfg.tournament.max(1) {
            let c = self.rng.int(fit.len());
            if fit[c] > fit[best] {
                best = c;
            }
        }
        best
    }
}

/// Chance that a child grows a pair of association neurons.
pub(super) const GROW_CHANCE: f32 = 0.05;

/// Gaussian mutation of every gene except those that say which neurons exist.
pub fn mutate(g: &mut [f32], sd: f32, rng: &mut Rng) {
    for (i, v) in g.iter_mut().enumerate() {
        if !(gene::A_GATE..gene::A_GATE + PAIRS).contains(&i) {
            *v += rng.normal() as f32 * sd;
        }
    }
}
