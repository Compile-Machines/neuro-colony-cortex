//! Sandbox edits: change the live world while it runs.
//! Edits are ordinary state changes; the simulation simply continues from them.

use crate::common::constants::{MAX_FOOD_PER_CELL, MAX_STACK, material};
use crate::sim::Simulation;

pub mod tool {
    pub const FOOD: u32 = 0;
    pub const TWIG: u32 = 1;
    pub const PEBBLE: u32 = 2;
    pub const WALL: u32 = 3;
    pub const WATER: u32 = 4;
    pub const ERASE: u32 = 5;
    pub const REMOVE_ANTS: u32 = 6;
}

/// Apply `tool` to every cell within `radius` of (x, y). Returns cells (or ants) changed.
pub fn apply(sim: &mut Simulation, t: u32, x: f32, y: f32, radius: f32) -> u32 {
    let r = radius.clamp(0.5, 20.0);
    let mut changed = 0;
    if t == tool::REMOVE_ANTS {
        for a in 0..sim.ants.count {
            let (dx, dy) = (sim.ants.x[a] - x, sim.ants.y[a] - y);
            if sim.ants.alive[a] != 0 && dx * dx + dy * dy <= r * r {
                sim.ants.alive[a] = 0;
                changed += 1;
            }
        }
        return changed;
    }

    let w = &mut sim.world;
    let (x0, x1) = ((x - r).floor().max(0.0) as usize, ((x + r).ceil() as usize).min(w.width));
    let (y0, y1) = ((y - r).floor().max(0.0) as usize, ((y + r).ceil() as usize).min(w.height));
    let mut walls_changed = false;
    for cy in y0..y1 {
        for cx in x0..x1 {
            let (dx, dy) = (cx as f32 + 0.5 - x, cy as f32 + 0.5 - y);
            if dx * dx + dy * dy > r * r {
                continue;
            }
            let i = cy * w.width + cx;
            match t {
                tool::FOOD if w.wall[i] == 0 && w.food[i] < MAX_FOOD_PER_CELL => {
                    w.food[i] += 1;
                    changed += 1;
                }
                tool::TWIG | tool::PEBBLE if w.wall[i] == 0 && w.nest[i] == 0 => {
                    let kind = if t == tool::TWIG { material::TWIG } else { material::PEBBLE };
                    let n = w.material_count[i];
                    if n == 0 || (w.material_type[i] == kind && n < MAX_STACK) {
                        w.material_type[i] = kind;
                        w.material_count[i] = n + 1;
                        changed += 1;
                    }
                }
                tool::WALL if w.wall[i] == 0 && w.nest[i] == 0 => {
                    w.wall[i] = 1;
                    w.food[i] = 0;
                    w.material_count[i] = 0;
                    w.material_type[i] = material::NONE;
                    w.water[i] = 0.0;
                    w.pheromone[i] = 0.0;
                    walls_changed = true;
                    changed += 1;
                }
                tool::WATER if w.wall[i] == 0 => {
                    w.water[i] += 0.3;
                    changed += 1;
                }
                tool::ERASE => {
                    if w.wall[i] != 0 {
                        w.wall[i] = 0;
                        walls_changed = true;
                    }
                    w.food[i] = 0;
                    w.material_count[i] = 0;
                    w.material_type[i] = material::NONE;
                    w.water[i] = 0.0;
                    changed += 1;
                }
                _ => {}
            }
        }
    }
    if walls_changed {
        w.static_version += 1;
    }
    changed
}

/// Remove a fraction (0..1) of the living ants, chosen with the run's seeded random numbers.
pub fn remove_fraction(sim: &mut Simulation, fraction: f32) -> u32 {
    let mut alive: Vec<usize> = (0..sim.ants.count).filter(|&a| sim.ants.alive[a] != 0).collect();
    let k = ((alive.len() as f32) * fraction.clamp(0.0, 1.0)).round() as usize;
    // Partial Fisher-Yates shuffle: the first k entries are a uniform random pick.
    for i in 0..k {
        let j = i + sim.rng.int(alive.len() - i);
        alive.swap(i, j);
        sim.ants.alive[alive[i]] = 0;
    }
    k as u32
}
