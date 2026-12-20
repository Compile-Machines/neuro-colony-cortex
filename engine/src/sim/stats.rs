//! Live numbers for the UI, and the fingerprint of a run.

use crate::environment::world::sum;

use super::Simulation;

/// Live numbers exposed to the UI as one flat f64 array (layout mirrored in TypeScript).
pub const STAT_FIELDS: [&str; 23] = [
    "tick", "foodDelivered", "foodPickedUp", "materialPickedUp", "materialDropped", "materialPushed",
    "blockedMoves", "waterSourced", "waterDrained", "waterEvaporated", "lastSourced", "lastDrained",
    "waterStored", "foodOnGround", "jobSearching", "jobCarrying", "jobBuilding", "jobResting", "antsAlive",
    "colonySignal", "firing", "links", "foodDropped",
];

impl Simulation {
    pub fn job_counts(&self) -> [u32; 4] {
        let mut c = [0; 4];
        for a in 0..self.ants.count {
            if self.ants.alive[a] != 0 {
                c[self.ants.job[a] as usize] += 1;
            }
        }
        c
    }

    /// Refresh `stats` (see STAT_FIELDS for the layout).
    pub fn update_stats(&mut self) -> &[f64] {
        let m = &self.metrics;
        let jobs = self.job_counts();
        let food_on_ground: u32 = self.world.food.iter().map(|&f| u32::from(f)).sum();
        let alive = self.ants.alive.iter().filter(|&&v| v != 0).count();
        self.stats = [
            self.tick as f64,
            f64::from(m.food_delivered),
            f64::from(m.food_picked_up),
            f64::from(m.material_picked_up),
            f64::from(m.material_dropped),
            f64::from(m.material_pushed),
            f64::from(m.blocked_moves),
            m.water_sourced,
            m.water_drained,
            m.water_evaporated,
            self.last_sourced,
            self.last_drained,
            sum(&self.world.water),
            f64::from(food_on_ground),
            f64::from(jobs[0]),
            f64::from(jobs[1]),
            f64::from(jobs[2]),
            f64::from(jobs[3]),
            alive as f64,
            f64::from(self.colony.global),
            self.colony.fired.iter().filter(|&&f| f != 0).count() as f64,
            self.colony.links.len() as f64,
            f64::from(m.food_dropped),
        ];
        &self.stats
    }

    /// FNV-1a hash over the full mutable state. Equal hashes mean identical runs.
    pub fn state_hash(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
            }
        };
        let w = &self.world;
        let a = &self.ants;
        for f in [&w.water, &w.pheromone, &w.scent, &a.x, &a.y, &a.heading, &a.outputs, &a.hidden, &a.energy] {
            for v in f.iter() {
                eat(&v.to_bits().to_le_bytes());
            }
        }
        for b in [&w.food, &w.material_type, &w.material_count, &a.carrying, &a.job, &a.alive] {
            eat(b);
        }
        eat(&w.wall);
        self.colony.hash_into(&mut eat);
        eat(&self.tick.to_le_bytes());
        h
    }
}
