//! How a run is described.

use serde::Deserialize;

use crate::environment::worldgen::WorldConfig;

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimSetup {
    pub world: WorldConfig,
    pub ant_count: usize,
    pub seed: u32,
    #[serde(default = "yes")]
    pub pheromones_enabled: bool,
    /// "neural" (default): ants run neural networks. "random": no brain, baseline.
    #[serde(default)]
    pub controller: ControllerKind,
    /// Trained weights to load; if absent, an untrained brain with random weights from the seed.
    #[serde(default)]
    pub genome: Option<Vec<f32>>,
    /// Shown as the controller name when `genome` is given (e.g. "pretrained").
    #[serde(default)]
    pub brain_label: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum ControllerKind {
    #[default]
    Neural,
    Random,
    /// The hand-written demonstrator that supervised pretraining imitates (not a network).
    Instinct,
}

fn yes() -> bool {
    true
}
