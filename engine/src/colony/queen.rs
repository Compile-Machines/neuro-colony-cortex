//! The queen: she lives in the founding chamber of the underground nest and lays eggs; eggs
//! become larvae, then pupae, then new workers that join the colony.
//!
//! - Eggs are paid for with food: each costs `EGG_COST` pieces. She starts with a founding
//!   reserve, as a real founding queen lives on her own body reserves until workers forage.
//! - With care on (`Simulation::care`), food only counts once an ant has put it down within her
//!   reach: hungry, she eats it, and so do larvae. Nothing leads ants to do that. Larvae must be fed too (`LARVA_MEALS`): a hungry larva stops growing
//!   and in the end starves. So the colony grows only as well as its ants forage AND care.
//! - With care off, eggs are paid straight from the store and
//!   larvae grow by themselves (the simpler model used for baselines).
//! - She lays at most one egg every `LAY_EVERY` ticks, and never past `MAX_ANTS` ants plus brood.
//! - A new worker is born with the colony's founding brain plus its own small differences
//!   (`brain::individual`), like every ant. It does not inherit what older ants learned in life.
//! - The queen is not a neural ant: she does not walk, forage or dig. Her rules are written here.
//!
//! No randomness: the same run gives the same eggs at the same ticks.

use crate::sim::MAX_ANTS;

/// Ticks between eggs at most (10 simulated seconds). With workers living 30 to 50 minutes, the
/// most workers she can keep up is about 240.
pub const LAY_EVERY: u64 = 100;
/// Food from the store per egg.
pub const EGG_COST: u64 = 2;
/// Eggs she can lay from her own reserves before the colony must feed her.
pub const FOUNDING_RESERVE: u64 = 8;
/// Stage lengths in ticks: egg, larva, pupa (30 s, 45 s, 30 s simulated).
pub const STAGES: [u64; 3] = [300, 450, 300];
/// Pieces of food a larva needs, spread over its growth.
pub const LARVA_MEALS: u32 = 3;
/// A larva left hungry this long dies (3 simulated minutes).
pub const STARVE: u32 = 1800;
/// How far the queen and larvae reach for food lying near them (cells).
pub const REACH: f32 = 2.0;
/// The queen asks for food while she holds less than this.
pub const QUEEN_FULL: u64 = 2 * EGG_COST;
pub const STAGE_NAMES: [&str; 3] = ["egg", "larva", "pupa"];

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Brood {
    /// Where it lies in the chamber (x, depth, z; underground cells).
    pub pos: [f32; 3],
    /// Ticks of growth so far (a hungry larva does not grow).
    pub age: u64,
    pub meals: u32,
    /// Ticks it has gone hungry since its last meal.
    pub unfed: u32,
    /// It is cared for by ants, so it must be fed (see `Queen::step`).
    pub needs_care: bool,
}

impl Brood {
    /// 0 egg, 1 larva, 2 pupa, 3 ready to hatch.
    pub fn stage(&self) -> u8 {
        let mut age = self.age;
        for (i, &len) in STAGES.iter().enumerate() {
            if age < len {
                return i as u8;
            }
            age -= len;
        }
        3
    }

    /// A larva that has had fewer meals than its growth needs.
    pub fn hungry(&self) -> bool {
        self.needs_care && self.stage() == 1 && u64::from(self.meals) <= (self.age - STAGES[0]) * u64::from(LARVA_MEALS) / STAGES[1]
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QueenStats {
    pub eggs_laid: u64,
    pub workers_born: u64,
    /// Food taken from the store so far.
    pub food_used: u64,
    /// Eggs left from her founding reserve.
    pub reserve: u64,
    /// Delivered food not yet used (what she can lay from now).
    pub food_store: u64,
    pub eggs: u32,
    pub larvae: u32,
    pub pupae: u32,
    /// Food ants have handed to the queen, and what she still holds of it.
    pub queen_meals: u64,
    pub queen_holds: u64,
    pub queen_hungry: bool,
    /// Food ants have handed to larvae.
    pub larva_meals: u64,
    pub larvae_hungry: u32,
    pub larvae_starved: u64,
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
    /// fit underground now (a pupa waits to hatch while the nest is full).
    /// `care`: queen and larvae depend on food that ants bring them. Returns where each
    /// worker that hatched this tick should appear (the caller adds the ants).
    pub fn step(&mut self, tick: u64, food_delivered: u64, colony: usize, room: usize, care: bool) -> Vec<[f32; 3]> {
        let delivered = food_delivered.saturating_sub(self.food_base);
        self.stats.food_store = delivered.saturating_sub(self.stats.food_used);

        for b in &mut self.brood {
            b.needs_care = care;
            if b.hungry() {
                b.unfed += 1;
            } else {
                b.age += 1;
            }
        }
        let before = self.brood.len();
        self.brood.retain(|b| b.unfed < STARVE);
        self.stats.larvae_starved += (before - self.brood.len()) as u64;

        // Hatch: pupae that finished become workers (oldest first; room permitting).
        let mut born = Vec::new();
        let mut n = colony;
        self.brood.retain(|b| {
            if b.stage() == 3 && n < MAX_ANTS && born.len() < room {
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
            } else if self.stats.queen_holds >= EGG_COST {
                self.stats.queen_holds -= EGG_COST;
                true
            } else if !care && self.stats.food_store >= EGG_COST {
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
                let r = 1.0 + (k * 0.37) % 1.8;
                let pos = [self.floor[0] + libm::cosf(ang) * r, self.floor[1] + 0.2, self.floor[2] + libm::sinf(ang) * r];
                self.brood.push(Brood { pos, age: 0, meals: 0, unfed: 0, needs_care: care });
                self.stats.eggs_laid += 1;
                self.last_lay = tick;
                self.heading = ang;
            }
        }

        let mut c = [0u32; 3];
        for b in &self.brood {
            let s = b.stage() as usize;
            if s < 3 {
                c[s] += 1;
            }
        }
        [self.stats.eggs, self.stats.larvae, self.stats.pupae] = c;
        self.stats.queen_hungry = care && self.hungry();
        self.stats.larvae_hungry = self.brood.iter().filter(|b| b.hungry()).count() as u32;
        born
    }

    /// She asks for food before her reserve runs out.
    pub fn hungry(&self) -> bool {
        self.stats.reserve <= 2 && self.stats.queen_holds < QUEEN_FULL
    }

    /// The hungry larva nearest to `p`.
    pub fn hungry_larva(&self, p: [f32; 3]) -> Option<usize> {
        let d = |i: usize| (0..3).map(|k| (self.brood[i].pos[k] - p[k]).powi(2)).sum::<f32>();
        (0..self.brood.len()).filter(|&i| self.brood[i].hungry()).min_by(|&i, &j| d(i).total_cmp(&d(j)))
    }

    /// Food lies at `p`: whoever is hungry within reach eats it (the nearest larva, else the
    /// queen). Returns what happened, for the log.
    pub fn eat(&mut self, p: [f32; 3]) -> Option<u8> {
        let near = |t: [f32; 3]| (0..3).map(|k| (t[k] - p[k]).powi(2)).sum::<f32>() < REACH * REACH;
        if let Some(i) = self.hungry_larva(p).filter(|&i| near(self.brood[i].pos)) {
            self.feed_larva(i);
            return Some(crate::colony::underground::log::FED_LARVA);
        }
        (self.hungry() && near(self.pos)).then(|| {
            self.feed_queen();
            crate::colony::underground::log::FED_QUEEN
        })
    }

    pub fn feed_queen(&mut self) {
        self.stats.queen_meals += 1;
        self.stats.queen_holds += 1;
    }

    pub fn feed_larva(&mut self, i: usize) {
        self.brood[i].meals += 1;
        self.brood[i].unfed = 0;
        self.stats.larva_meals += 1;
    }

    /// An ant takes one piece from the store. False if it is empty.
    pub fn take_food(&mut self) -> bool {
        let ok = self.stats.food_store > 0;
        if ok {
            self.stats.food_store -= 1;
            self.stats.food_used += 1;
        }
        ok
    }

    pub fn put_back(&mut self) {
        self.stats.food_store += 1;
        self.stats.food_used -= 1;
    }
}
