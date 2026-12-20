//! Settings of learning during life.

use serde::{Deserialize, Serialize};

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
    /// Surprise (reward that differed from the usual, added up) it takes to grow the first pair of
    /// neurons; the second takes twice as much, and so on. 0 = brains do not grow.
    pub grow_at: f32,
    /// How many times faster than the rest the neurons grown in this life learn (1 = the same).
    pub young: f32,
}

impl Default for RlParams {
    fn default() -> Self {
        Self { rate: 0.001, trace_decay: 0.97, baseline_rate: 0.01, max_step: 0.01, anchor: 0.002, social: 0.05, social_every: 10, grow_at: 15.0, young: 1.0 }
    }
}
