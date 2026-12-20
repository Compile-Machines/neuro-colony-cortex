//! Workers hunger, age and die, so a colony lasts only as long as it feeds itself and raises
//! young. On together with care (`Simulation::set_care`); off, ants neither hunger nor age.
//!
//! This is the body, not behaviour: an ant feels its own hunger and age, and "eat" swallows the
//! food in its jaws if there is room for it. When to pick food up, eat it, carry it home or give
//! it away is up to each ant's network.

use crate::colony::ants::{Ants, N_INPUTS, N_OUTPUTS, OWN_AGE, OWN_HUNGER, event, out};
use crate::common::constants::carry;
use crate::common::rng::{Rng, derive_seed};
use crate::sim::Simulation;
use crate::colony::underground::log;

/// A full ant starves after this long without food (20 simulated minutes).
pub const FULL_LASTS: f32 = 12_000.0;
/// There is room for a meal once an ant is this empty; a meal fills it.
pub const ROOM_FOR_MEAL: f32 = 0.5;
/// Shortest and longest lives (30 and 50 simulated minutes; real workers live months).
pub const LIFESPAN: (f64, f64) = (18_000.0, 30_000.0);
/// How long a dead ant's place stays empty.
const BURIAL: u64 = 50;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LifeStats {
    pub died_hungry: u64,
    pub died_old: u64,
    /// Meals workers ate: all, and those taken from the store.
    pub meals: u64,
    pub meals_below: u64,
}

pub struct Life {
    pub stats: LifeStats,
    rng: Rng,
    births: u32,
}

impl Life {
    /// The founding workers start at mixed ages and half-fed to full.
    pub fn new(seed: u32, ants: &mut Ants) -> Self {
        let mut rng = Rng::new(derive_seed(seed, &[70]));
        for a in 0..ants.count {
            ants.lifespan[a] = rng.range(LIFESPAN.0, LIFESPAN.1) as u32;
            ants.age[a] = (f64::from(ants.lifespan[a]) * rng.range(0.0, 0.8)) as u32;
            ants.energy[a] = rng.range(0.5, 1.0) as f32;
        }
        Self { stats: LifeStats::default(), rng, births: 0 }
    }

    /// What each ant feels of its own body.
    pub fn sense(&self, ants: &mut Ants) {
        for a in 0..ants.count {
            if ants.alive[a] != 0 {
                ants.inputs[a * N_INPUTS + OWN_HUNGER] = 1.0 - ants.energy[a];
                ants.inputs[a * N_INPUTS + OWN_AGE] = (ants.age[a] as f32 / LIFESPAN.1 as f32).min(1.0);
            }
        }
    }

    /// A newborn's own lifespan and number.
    pub fn born(&mut self, ants: &mut Ants, a: usize) -> u32 {
        ants.lifespan[a] = self.rng.range(LIFESPAN.0, LIFESPAN.1) as u32;
        self.births += 1;
        self.births
    }
}

/// The place of an ant dead long enough for a newborn to take it.
pub fn empty_place(ants: &Ants, tick: u64) -> Option<usize> {
    (0..ants.count).find(|&a| free(ants, a, tick))
}
pub fn empty_places(ants: &Ants, tick: u64) -> usize {
    (0..ants.count).filter(|&a| free(ants, a, tick)).count()
}
fn free(ants: &Ants, a: usize, tick: u64) -> bool {
    // A body still holding soil keeps its place, so no pellet is ever lost.
    ants.alive[a] == 0 && ants.carrying[a] == carry::NONE && tick >= ants.died[a] + BURIAL
}

impl Simulation {
    /// One tick of eating, hunger and age, after the ants acted.
    pub(crate) fn life_step(&mut self) {
        let Some(life) = &mut self.life else { return };
        let ants = &mut self.ants;
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            ants.age[a] += 1;
            ants.energy[a] -= 1.0 / FULL_LASTS;
            let below = ants.underground[a] != 0;
            if ants.outputs[a * N_OUTPUTS + out::EAT] > 0.5 && ants.carrying[a] == carry::FOOD && ants.energy[a] <= ROOM_FOR_MEAL {
                ants.carrying[a] = carry::NONE;
                ants.energy[a] = 1.0;
                ants.events[a] |= event::ATE;
                life.stats.meals += 1;
                life.stats.meals_below += u64::from(below);
            }
            let hungry = ants.energy[a] <= 0.0;
            if hungry || ants.age[a] >= ants.lifespan[a] {
                ants.alive[a] = 0;
                ants.died[a] = self.tick;
                // On the surface its food is lost with it; below, it falls where it stood.
                if !below && ants.carrying[a] == carry::FOOD {
                    ants.carrying[a] = carry::NONE;
                }
                if hungry {
                    life.stats.died_hungry += 1;
                    self.metrics.workers_starved += 1;
                } else {
                    life.stats.died_old += 1;
                }
                if let Some(u) = &mut self.underground {
                    u.log_ant(a, if hungry { log::STARVED } else { log::DIED_OLD }, below);
                }
            }
        }
    }
}
