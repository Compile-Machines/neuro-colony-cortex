//! Settings of a pretraining run.

use serde::Deserialize;

use crate::environment::worldgen::WorldConfig;

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PretrainConfig {
    pub seed: u32,
    /// Worlds the teaching data is recorded in (mixed, so instincts cover water and material too).
    pub worlds: Vec<WorldConfig>,
    pub ant_count: usize,
    /// Simulated ticks recorded per world per round.
    pub ticks: u32,
    /// DAgger rounds; round 0 is pure demonstration.
    pub rounds: u32,
    pub epochs_per_round: u32,
    /// Window length for backpropagation through time; the first `burn_in` steps only warm up memory.
    pub window: usize,
    pub burn_in: usize,
    pub learning_rate: f32,
    pub batch: usize,
    /// Room in the nest while recording (0 = nest closed). Open by default, as in the sandbox.
    pub nest_room: usize,
}

impl Default for PretrainConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            worlds: vec![WorldConfig::foraging(), WorldConfig::stream()],
            ant_count: 80,
            ticks: 500,
            rounds: 4,
            epochs_per_round: 3,
            window: 32,
            burn_in: 8,
            learning_rate: 0.01,
            batch: 32,
            nest_room: 40,
        }
    }
}
