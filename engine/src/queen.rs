//! The queen: she lives in the founding chamber of the underground nest and lays eggs; eggs
//! become larvae, then pupae, then new workers that join the colony.
//!
//! - Eggs are paid for with food: each costs `EGG_COST` food the foragers delivered to the nest
//!   (the colony's store). She starts with a founding reserve, as a real founding queen lives on
//!   her own body reserves until the first workers forage. No food, no eggs: how fast the colony
//!   grows depends on how well the foragers forage.
//! - She lays at most one egg every `LAY_EVERY` ticks, and never past `MAX_ANTS` ants plus brood.
//! - A new worker is born with the colony's founding brain plus its own small differences
//!   (`brain::individual`), like every ant. It does not inherit what older ants learned in life.
//! - The queen is not a neural ant: she does not walk, forage or dig. Her rules are written here.
//!
//! No randomness: the same run gives the same eggs at the same ticks.

use crate::sim::MAX_ANTS;

/// Ticks between eggs at most (15 simulated seconds).
pub const LAY_EVERY: u64 = 150;
/// Food from the store per egg.
pub const EGG_COST: u64 = 2;
/// Eggs she can lay from her own reserves before the colony must feed her.
pub const FOUNDING_RESERVE: u64 = 8;
/// Stage lengths in ticks: egg, larva, pupa (30 s, 45 s, 30 s simulated).
pub const STAGES: [u64; 3] = [300, 450, 300];
pub const STAGE_NAMES: [&str; 3] = ["egg", "larva", "pupa"];

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Brood {
    /// Where it lies in the chamber (x, depth, z; underground cells).
    pub pos: [f32; 3],
    pub laid_at: u64,
}

impl Brood {
    /// 0 egg, 1 larva, 2 pupa, 3 ready to hatch.
    pub fn stage(&self, tick: u64) -> u8 {
        let mut age = tick.saturating_sub(self.laid_at);
        for (i, &len) in STAGES.iter().enumerate() {
            if age < len {
                return i as u8;
            }
            age -= len;
        }
        3
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QueenStats {
    pub eggs_laid: u64,
    pub workers_born: u64,
    /// Food from the store she has used for eggs.
    pub food_used: u64,
    /// Eggs left from her founding reserve.
    pub reserve: u64,
    /// Delivered food not yet used (what she can lay from now).
    pub food_store: u64,
    pub eggs: u32,
    pub larvae: u32,
    pub pupae: u32,
}

pub struct Queen {
    /// Where she sits (x, depth, z; underground cells), on the floor of the founding chamber.
    pub pos: [f32; 3],
    /// Heading in the x-z plane (she turns slowly while laying, for the view).
    pub heading: f32,
    pub brood: Vec<Brood>,
    pub stats: QueenStats,
    /// Centre of the chamber floor, for laying brood around her.
    floor: [f32; 3],
    last_lay: u64,
    /// Food delivered when the nest opened: only food delivered after that reaches her.
    food_base: u64,
}

impl Queen {
    /// A queen in the founding chamber centred at (`cx`, `floor_depth`, `cz`).
    pub fn new(cx: f32, floor_depth: f32, cz: f32, tick: u64, food_delivered: u64) -> Self {
        Self {
            pos: [cx + 1.6, floor_depth, cz + 0.4],
            heading: 0.0,
            brood: Vec::new(),
            stats: QueenStats { reserve: FOUNDING_RESERVE, ..QueenStats::default() },
            floor: [cx, floor_depth, cz],
            last_lay: tick,
            food_base: food_delivered,
        }
    }

    /// One tick. `food_delivered` is the colony's running total; `room` is how many more ants
    /// fit underground now (a pupa waits to hatch while the nest is full). Returns where each
    /// worker that hatched this tick should appear (the caller adds the ants).
    pub fn step(&mut self, tick: u64, food_delivered: u64, colony: usize, room: usize) -> Vec<[f32; 3]> {
        let delivered = food_delivered.saturating_sub(self.food_base);
        self.stats.food_store = delivered.saturating_sub(self.stats.food_used);

        // Hatch: pupae that finished become workers (oldest first; room permitting).
        let mut born = Vec::new();
        let mut n = colony;
        self.brood.retain(|b| {
            if b.stage(tick) == 3 && n < MAX_ANTS && born.len() < room {
                born.push(b.pos);
                n += 1;
                false
            } else {
                true
            }
        });
        self.stats.workers_born += born.len() as u64;

        // Lay.
        if tick >= self.last_lay + LAY_EVERY && n + self.brood.len() < MAX_ANTS {
            let paid = if self.stats.reserve > 0 {
                self.stats.reserve -= 1;
                true
            } else if self.stats.food_store >= EGG_COST {
                self.stats.food_used += EGG_COST;
                self.stats.food_store -= EGG_COST;
                true
            } else {
                false
            };
            if paid {
                let k = self.stats.eggs_laid as f32;
                // A spiral around the chamber floor (golden angle), clear of where she sits.
                let ang = k * 2.399_963;
                let r = 1.2 + (k * 0.37) % 2.0;
                let pos = [self.floor[0] + libm::cosf(ang) * r, self.floor[1] + 0.2, self.floor[2] + libm::sinf(ang) * r];
                self.brood.push(Brood { pos, laid_at: tick });
                self.stats.eggs_laid += 1;
                self.last_lay = tick;
                self.heading = ang;
            }
        }

        let mut c = [0u32; 3];
        for b in &self.brood {
            let s = b.stage(tick) as usize;
            if s < 3 {
                c[s] += 1;
            }
        }
        [self.stats.eggs, self.stats.larvae, self.stats.pupae] = c;
        born
    }
}
