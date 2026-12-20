//! Ready-made worlds.

use serde::Serialize;

use super::{Barrier, BarrierKind, FoodConfig, NestConfig, PondConfig, StreamConfig, Terrain, WorldConfig};

impl WorldConfig {
    /// Open field with food clusters, scattered material, a few walls and a pond.
    pub fn foraging() -> Self {
        Self {
            width: 128,
            height: 96,
            terrain: Terrain { roughness: 0.25, slope: 0.0, hills: 0.0 },
            nest: NestConfig { x: 0.3, y: 0.5, radius: 3 },
            food: FoodConfig { clusters: 5, per_cluster: 40, spread: 3.0, min_nest_distance: 18.0, regrow_per_minute: 90.0, moves: false },
            twigs: 60,
            pebbles: 60,
            walls: 6,
            stream: StreamConfig { enabled: false, x: 0.65, width: 5.0, depth: 0.6, flow: 0.012, meander: 4.0 },
            pond: PondConfig { enabled: true, x: 0.75, y: 0.25, radius: 7.0 },
            barrier: Barrier::default(),
        }
    }

    /// All the food lies behind a long wall with two gaps, in different places every time.
    pub fn walled() -> Self {
        let mut w = Self::foraging();
        w.pond.enabled = false;
        w.barrier = Barrier { kind: BarrierKind::Wall, x: 0.48, thickness: 2.0, gaps: 2, gap_width: 9.0 };
        w
    }

    /// All the food lies across deep water, with two dry crossings.
    pub fn river() -> Self {
        let mut w = Self::foraging();
        w.pond.enabled = false;
        w.terrain.roughness = 0.05;
        w.barrier = Barrier { kind: BarrierKind::Water, x: 0.48, thickness: 6.0, gaps: 2, gap_width: 9.0 };
        w
    }

    /// Few patches; each is eaten bare once, then food is somewhere else.
    pub fn scarce() -> Self {
        let mut w = Self::foraging();
        w.food = FoodConfig { clusters: 3, per_cluster: 80, spread: 3.0, min_nest_distance: 18.0, regrow_per_minute: 0.0, moves: true };
        w
    }

    /// Steep valley with a stream running top to bottom and plenty of loose material.
    /// The water model moves water in proportion to height difference, so the
    /// valley must be steep enough for the channel to carry the inflow.
    pub fn stream() -> Self {
        Self {
            width: 128,
            height: 96,
            terrain: Terrain { roughness: 0.2, slope: 4.0, hills: 0.0 },
            nest: NestConfig { x: 0.22, y: 0.5, radius: 3 },
            food: FoodConfig { clusters: 3, per_cluster: 30, spread: 3.0, min_nest_distance: 16.0, regrow_per_minute: 15.0, moves: false },
            twigs: 220,
            pebbles: 220,
            walls: 0,
            stream: StreamConfig { enabled: true, x: 0.62, width: 5.0, depth: 0.6, flow: 0.012, meander: 4.0 },
            pond: PondConfig { enabled: false, x: 0.5, y: 0.5, radius: 6.0 },
            barrier: Barrier::default(),
        }
    }

    /// Large wild landscape: broad hills and valleys, a stream, a pond, many food patches and
    /// plenty of loose material. Four times the area of the other presets.
    pub fn wild() -> Self {
        Self {
            width: 256,
            height: 192,
            terrain: Terrain { roughness: 0.3, slope: 1.5, hills: 2.2 },
            nest: NestConfig { x: 0.32, y: 0.48, radius: 3 },
            food: FoodConfig { clusters: 14, per_cluster: 40, spread: 3.5, min_nest_distance: 20.0, regrow_per_minute: 160.0, moves: false },
            twigs: 300,
            pebbles: 260,
            walls: 0,
            stream: StreamConfig { enabled: true, x: 0.7, width: 5.0, depth: 0.7, flow: 0.012, meander: 9.0 },
            pond: PondConfig { enabled: true, x: 0.5, y: 0.8, radius: 10.0 },
            barrier: Barrier::default(),
        }
    }
}

#[derive(Serialize)]
pub struct Preset {
    pub id: &'static str,
    pub label: &'static str,
    pub config: WorldConfig,
}

pub fn presets() -> Vec<Preset> {
    vec![
        Preset { id: "wild", label: "Wild valley (large, hills, stream, pond)", config: WorldConfig::wild() },
        Preset { id: "foraging", label: "Open field (food, pond)", config: WorldConfig::foraging() },
        Preset { id: "walled", label: "Behind the wall (food past two gaps)", config: WorldConfig::walled() },
        Preset { id: "river", label: "Across the water (two crossings)", config: WorldConfig::river() },
        Preset { id: "scarce", label: "Food runs out (and turns up elsewhere)", config: WorldConfig::scarce() },
        Preset { id: "stream", label: "Stream valley (water, material)", config: WorldConfig::stream() },
    ]
}
