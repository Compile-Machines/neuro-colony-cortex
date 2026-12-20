//! Settings of an evolution run, and which world a seed stands for.

use serde::{Deserialize, Serialize};

use crate::environment::worldgen::WorldConfig;
use crate::learning::lifetime::{Rewards, RlParams};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct EvolveConfig {
    pub seed: u32,
    pub world: WorldConfig,
    pub rewards: Rewards,
    pub population: usize,
    pub elite: usize,
    pub tournament: usize,
    pub worlds_per_eval: u32,
    pub ticks: u32,
    pub ant_count: usize,
    pub mutation: f32,
    pub crossover: f32,
    pub learn_in_life: bool,
    pub lamarckian: bool,
    pub rl: RlParams,
    /// Room in the nest (0 = nest closed). Open, the queen and larvae live only on food ants
    /// bring them, and a colony is also scored by how well it raised its young.
    pub nest_room: usize,
    /// Several kinds of world to be good at (empty: just `world`). Each generation tests every
    /// colony in `worlds_per_eval` of them, in turn, and each kind counts equally.
    pub worlds: Vec<WorldConfig>,
}

impl EvolveConfig {
    /// The world for a seed: seeds carry which kind they stand for (see `world_seed`).
    pub(super) fn world_for(&self, seed: u32) -> &WorldConfig {
        if self.worlds.is_empty() { &self.world } else { &self.worlds[seed as usize % self.worlds.len()] }
    }

    /// `seed`, nudged so that it stands for world kind `k`.
    pub fn world_seed(&self, seed: u32, k: u32) -> u32 {
        let n = self.worlds.len() as u32;
        if n == 0 { seed } else { (seed / n).min(u32::MAX / n - 1) * n + k % n }
    }
}

impl Default for EvolveConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            world: WorldConfig::foraging(),
            rewards: Rewards::foraging(),
            population: 32,
            elite: 2,
            tournament: 3,
            worlds_per_eval: 2,
            ticks: 1500,
            ant_count: 100,
            mutation: 0.05,
            crossover: 0.5,
            learn_in_life: false,
            lamarckian: false,
            rl: RlParams::default(),
            nest_room: 0,
            worlds: Vec::new(),
        }
    }
}
