//! The colony-neuron settings a genome carries.

use super::{Brain, COLONY, sigmoid};

impl Brain {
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
