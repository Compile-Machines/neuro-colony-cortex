//! What a world is made of, as plain data.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Terrain {
    pub roughness: f64,
    pub slope: f64,
    /// Height of broad hills and valleys (0 = none). Rain runs off them into the low ground.
    #[serde(default)]
    pub hills: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestConfig {
    pub x: f64,
    pub y: f64,
    pub radius: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FoodConfig {
    pub clusters: u32,
    pub per_cluster: u32,
    pub spread: f64,
    pub min_nest_distance: f64,
    /// New food units per simulated minute, appearing around the food patches (0 = never).
    /// A patch never grows back past its starting amount.
    #[serde(default)]
    pub regrow_per_minute: f64,
    /// A patch that is eaten bare is gone, and a new one appears somewhere else.
    #[serde(default)]
    pub moves: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BarrierKind {
    #[default]
    None,
    Wall,
    Water,
}

/// A line right across the map between the nest and all the food, with a few gaps to get through.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Barrier {
    pub kind: BarrierKind,
    pub x: f64,
    pub thickness: f64,
    pub gaps: u32,
    pub gap_width: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamConfig {
    pub enabled: bool,
    pub x: f64,
    pub width: f64,
    pub depth: f64,
    /// Water added per source cell per tick.
    pub flow: f64,
    pub meander: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PondConfig {
    pub enabled: bool,
    pub x: f64,
    pub y: f64,
    pub radius: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldConfig {
    pub width: usize,
    pub height: usize,
    pub terrain: Terrain,
    pub nest: NestConfig,
    pub food: FoodConfig,
    pub twigs: u32,
    pub pebbles: u32,
    pub walls: u32,
    pub stream: StreamConfig,
    pub pond: PondConfig,
    #[serde(default)]
    pub barrier: Barrier,
}
