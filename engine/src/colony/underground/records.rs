//! What ants do below ground: activities, the event log, and totals.

use crate::colony::ants::Ants;
use crate::common::constants::{carry, material};
use crate::environment::world::World;

use super::{L, Underground, W};

/// What each ant underground is doing, derived from what it actually did this tick.
pub mod activity {
    pub const DIGGING: u8 = 0;
    pub const HAULING: u8 = 1;
    pub const DROPPING: u8 = 2;
    pub const FOLLOWING: u8 = 3;
    pub const EXPLORING: u8 = 4;
    pub const RESTING: u8 = 5;
    /// Holding food inside the nest.
    pub const NURSING: u8 = 6;
    pub const COUNT: usize = 7;
    pub const NAMES: [&str; COUNT] = ["digging", "hauling soil", "dropping soil", "following a trail", "exploring", "resting", "carrying food"];
}

/// Logged events (kind values).
pub mod log {
    pub const DUG: u8 = 0;
    /// Climbed out holding a pellet.
    pub const CARRIED_UP: u8 = 1;
    pub const LEFT_LOOSE: u8 = 2;
    pub const TOOK_LOOSE: u8 = 3;
    pub const WENT_DOWN: u8 = 4;
    /// Climbed out empty-handed.
    pub const CAME_UP: u8 = 5;
    /// The queen laid an egg (ant = the colony size then; position = the egg).
    pub const EGG_LAID: u8 = 6;
    /// A new worker hatched (ant = its index).
    pub const HATCHED: u8 = 7;
    pub const FED_QUEEN: u8 = 8;
    pub const FED_LARVA: u8 = 9;
    pub const TOOK_FOOD: u8 = 10;
    pub const LEFT_FOOD: u8 = 11;
    /// A worker died of hunger, or of old age.
    pub const STARVED: u8 = 12;
    pub const DIED_OLD: u8 = 13;
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Event {
    pub tick: u64,
    pub ant: u32,
    pub kind: u8,
    pub x: u16,
    /// Depth (cells below the surface).
    pub y: u16,
    pub z: u16,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    pub pellets_dug: u64,
    /// Pellets carried up and out of the entrance.
    pub pellets_carried_up: u64,
    pub pellets_left_loose: u64,
    /// Trips down the entrance and back up.
    pub went_down: u64,
    pub came_up: u64,
    /// Ants underground right now.
    pub underground_now: u32,
    /// Open cells below ground (dug out or initially open).
    pub open_cells: u32,
    /// Deepest open cell, in cells below the surface.
    pub max_depth: u32,
}

impl Underground {
    /// Log something about ant `a` where it is (at the entrance if it is above ground).
    pub(crate) fn log_ant(&mut self, a: usize, kind: u8, below: bool) {
        let p = if below { self.body(a).0 } else { self.exit() };
        self.log(a, kind, Self::cell(p).unwrap_or(0));
    }

    pub(super) fn log(&mut self, ant: usize, kind: u8, c: usize) {
        let (x, z, y) = (c % W, (c / W) % L, c / (W * L));
        self.events.push(Event { tick: self.tick, ant: ant as u32, kind, x: x as u16, y: y as u16, z: z as u16 });
        if self.events.len() > 400 {
            self.events.drain(..200);
        }
    }

    /// Ants underground doing each activity.
    pub fn activity_counts(&self, ants: &Ants) -> [u32; activity::COUNT] {
        let mut c = [0u32; activity::COUNT];
        for a in 0..ants.count {
            if ants.alive[a] != 0 && ants.underground[a] != 0 {
                c[self.activity[a] as usize] += 1;
            }
        }
        c
    }

    /// Pellets of soil dug out of the ground, where they are now:
    /// (loose in tunnels, held by ants, on the surface). Together they equal `pellets_dug`.
    pub fn soil_accounted(&self, w: &World, ants: &Ants) -> (u64, u64, u64) {
        let loose: u64 = self.loose.iter().map(|&v| u64::from(v)).sum();
        let held = ants.carrying.iter().filter(|&&c| c == carry::SOIL).count() as u64;
        let surface: u64 = (0..w.size).filter(|&i| w.material_type[i] == material::SOIL).map(|i| u64::from(w.material_count[i])).sum();
        (loose, held, surface)
    }

    /// FNV-1a over the state, for determinism checks.
    pub fn hash(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        let mut eat = |b: &[u8]| {
            for &x in b {
                h ^= u32::from(x);
                h = h.wrapping_mul(0x0100_0193);
            }
        };
        eat(&self.soil);
        eat(&self.loose);
        eat(&self.lock);
        for v in &self.pos {
            eat(&v.to_le_bytes());
        }
        h
    }
}
