//! Ant bodies: what they sense and how their decisions change the world.
//! All ants are stored as parallel arrays ("structure of arrays") for speed.

mod act;
mod channels;
mod events;
mod sense;

pub use act::act_all;
pub use channels::{ANT_SIDES, BUMPED, FEELER_ANGLE, FOOD_SIDES, INPUT_NAMES, MATERIAL_SIDES, N_ASSOC, N_HIDDEN, N_INPUTS, N_MEMORY, N_OUTPUTS, OBSTACLE, OUTPUT_NAMES, OWN_AGE, OWN_HUNGER, RECENT_FOOD, out};
pub use events::{Metrics, event};
pub use sense::{build_occupancy, sense_all, sense_events};

use core::f32::consts::PI;

use crate::common::rng::Rng;
use crate::environment::world::World;

#[derive(Clone)]
pub struct Ants {
    pub count: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub heading: Vec<f32>,
    pub carrying: Vec<u8>,
    pub job: Vec<u8>,
    pub alive: Vec<u8>,
    /// count * N_INPUTS
    pub inputs: Vec<f32>,
    /// count * N_OUTPUTS
    pub outputs: Vec<f32>,
    /// State of both hidden layers, count * N_HIDDEN: first the memory neurons, then the
    /// association neurons. Owned by the ant, used by its brain.
    pub hidden: Vec<f32>,
    /// Colony signal fed back to each ant (set by the colony brain each tick).
    pub colony_signal: Vec<f32>,
    /// What happened to each ant this tick (bit flags from `event`): what rewards are computed from.
    pub events: Vec<u16>,
    /// 1 while the ant is down in the nest. Its body is then in `Underground` and surface
    /// sensing, acting and contacts skip it; its brain and memory are the same.
    pub underground: Vec<u8>,
    /// 1 = full, 0 = starved. Changes only while ants live and die (life.rs).
    pub energy: Vec<f32>,
    /// Ticks lived, and the age at which this ant dies.
    pub age: Vec<u32>,
    pub lifespan: Vec<u32>,
    /// Tick it died (its place is taken by a newborn some time later).
    pub died: Vec<u64>,
    /// 1 when it just found, delivered, gave or ate food, then fading.
    pub recent_food: Vec<f32>,
}

impl Ants {
    pub fn new(count: usize) -> Self {
        Self {
            count,
            x: vec![0.0; count],
            y: vec![0.0; count],
            heading: vec![0.0; count],
            carrying: vec![0; count],
            job: vec![0; count],
            alive: vec![0; count],
            inputs: vec![0.0; count * N_INPUTS],
            outputs: vec![0.0; count * N_OUTPUTS],
            hidden: vec![0.0; count * N_HIDDEN],
            colony_signal: vec![0.0; count],
            events: vec![0; count],
            underground: vec![0; count],
            energy: vec![1.0; count],
            age: vec![0; count],
            lifespan: vec![u32::MAX; count],
            died: vec![0; count],
            recent_food: vec![0.0; count],
        }
    }

    /// Add one living ant (a newborn worker) at the end; returns its index. Everything else
    /// that keeps per-ant state grows to match on its own (see `Simulation::add_ant`).
    pub fn push(&mut self, x: f32, y: f32, heading: f32) -> usize {
        let a = self.count;
        self.count += 1;
        self.x.push(x);
        self.y.push(y);
        self.heading.push(heading);
        self.carrying.push(0);
        self.job.push(0);
        self.alive.push(1);
        self.inputs.extend_from_slice(&[0.0; N_INPUTS]);
        self.outputs.extend_from_slice(&[0.0; N_OUTPUTS]);
        self.hidden.extend_from_slice(&[0.0; N_HIDDEN]);
        self.colony_signal.push(0.0);
        self.events.push(0);
        self.underground.push(0);
        self.energy.push(1.0);
        self.age.push(0);
        self.lifespan.push(u32::MAX);
        self.died.push(0);
        self.recent_food.push(0.0);
        a
    }

    /// A newborn takes the place of dead ant `a`.
    pub fn replace(&mut self, a: usize, x: f32, y: f32, heading: f32) {
        (self.x[a], self.y[a], self.heading[a]) = (x, y, heading);
        (self.carrying[a], self.job[a], self.alive[a], self.events[a], self.underground[a]) = (0, 0, 1, 0, 0);
        (self.energy[a], self.age[a], self.lifespan[a], self.died[a]) = (1.0, 0, u32::MAX, 0);
        self.colony_signal[a] = 0.0;
        self.recent_food[a] = 0.0;
        self.inputs[a * N_INPUTS..(a + 1) * N_INPUTS].fill(0.0);
        self.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS].fill(0.0);
        self.hidden[a * N_HIDDEN..(a + 1) * N_HIDDEN].fill(0.0);
    }

    /// Alive and above ground.
    #[inline]
    pub fn on_surface(&self, a: usize) -> bool {
        self.alive[a] != 0 && self.underground[a] == 0
    }

    /// Place ants on random cells of nest 1, with random headings.
    pub fn spawn(w: &World, count: usize, rng: &mut Rng) -> Self {
        let mut ants = Self::new(count);
        let cells: Vec<usize> = (0..w.size).filter(|&i| w.nest[i] == 1).collect();
        for a in 0..count {
            let c = if cells.is_empty() { w.size / 2 } else { cells[rng.int(cells.len())] };
            ants.x[a] = (c % w.width) as f32 + rng.next_f32();
            ants.y[a] = (c / w.width) as f32 + rng.next_f32();
            ants.heading[a] = rng.range(-f64::from(PI), f64::from(PI)) as f32;
            ants.alive[a] = 1;
        }
        ants
    }
}

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    while a > PI { a -= 2.0 * PI; }
    while a < -PI { a += 2.0 * PI; }
    a
}
