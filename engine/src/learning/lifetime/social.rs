//! Ants that touch learn from each other.

use crate::brain::network::{Brain, LEARNABLE, PAIRS, pair_genes};
use crate::colony::ants::Ants;

use super::OnlineLearner;

/// Ants closer than this (cells) are touching.
const CONTACT: f32 = 1.5;

impl OnlineLearner {
    /// Each touching pair: the less successful ant copies part of the more successful one's
    /// weights (and of what it anchors to). Every ant imitates at most its best neighbour.
    pub(super) fn learn_from_neighbours(&mut self, ants: &Ants, brains: &mut [Brain], n: usize) {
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
        // Read every teacher's weights before anyone changes (order does not matter). Association
        // neurons that either ant grew for itself mean different things in each: leave those out.
        let mut teach: Vec<Vec<f32>> = pairs.iter().map(|&(_, b)| brains[b].genome()[..LEARNABLE].to_vec()).collect();
        let mut anchors: Vec<Vec<f32>> = pairs.iter().map(|&(_, b)| self.start[b * LEARNABLE..(b + 1) * LEARNABLE].to_vec()).collect();
        for (k, &(a, b)) in pairs.iter().enumerate() {
            let own = self.grown[a] | self.grown[b];
            for i in (0..PAIRS).filter(|p| own & (1 << p) != 0).flat_map(pair_genes) {
                teach[k][i] = brains[a].genome()[i];
                anchors[k][i] = self.start[a * LEARNABLE + i];
            }
        }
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
}
