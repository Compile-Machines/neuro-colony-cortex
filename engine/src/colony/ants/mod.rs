//! Ant bodies: what they sense and how their decisions change the world.
//! All ants are stored as parallel arrays ("structure of arrays") for speed.

use core::f32::consts::PI;

use crate::common::constants::*;
use crate::common::rng::Rng;
use crate::environment::world::World;

/// What each ant senses, normalised to roughly -1..1.
pub const INPUT_NAMES: [&str; 30] = [
    "pheromone left",
    "pheromone center",
    "pheromone right",
    "food smell",
    "nest direction (side)",
    "nest direction (ahead)",
    "nest distance",
    "carrying",
    "nearby ants",
    "water nearby",
    "material nearby",
    "wall height ahead",
    "colony signal",
    // Only felt inside the nest (0 on the surface); see underground.rs.
    "hunger smell (side)",
    "hunger smell (ahead)",
    "hunger smell (strength)",
    "food within reach",
    "food in jaws (nest)",
    // Its own body (0 while ants neither hunger nor age; see life.rs).
    "own hunger",
    "own age",
    // Antennae touching a wall, deep water or soil to either side.
    "obstacle left",
    "obstacle right",
    // The same things as above, but told apart by side, so an ant can steer by them. Underground,
    // soil plays the part of food smell here too.
    "food smell left",
    "food smell right",
    "ants left",
    "ants right",
    "material left",
    "material right",
    // What just happened to it.
    "bumped",
    "recent food",
];
pub const OWN_HUNGER: usize = 18;
pub const OWN_AGE: usize = 19;
pub const OBSTACLE: usize = 20;
/// Left one of each pair; the right one follows it.
pub const FOOD_SIDES: usize = 22;
pub const ANT_SIDES: usize = 24;
pub const MATERIAL_SIDES: usize = 26;
pub const BUMPED: usize = 28;
pub const RECENT_FOOD: usize = 29;
/// "Recent food" left after one tick (it halves in about 14 simulated seconds).
const RECENT_FOOD_DECAY: f32 = 0.995;
/// Angle of the antennae that feel for obstacles.
pub const FEELER_ANGLE: f32 = 0.9;
pub const N_INPUTS: usize = INPUT_NAMES.len();

/// What each ant decides. Turn is -1..1, the rest 0..1; actions fire above 0.5.
pub const OUTPUT_NAMES: [&str; 7] = ["turn", "speed", "release pheromone", "pick up", "drop", "push", "eat"];
pub const N_OUTPUTS: usize = OUTPUT_NAMES.len();
pub mod out {
    pub const TURN: usize = 0;
    pub const SPEED: usize = 1;
    pub const PHEROMONE: usize = 2;
    pub const PICK_UP: usize = 3;
    pub const DROP: usize = 4;
    pub const PUSH: usize = 5;
    /// Eat the food in its jaws (only a hungry ant can).
    pub const EAT: usize = 6;
}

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

/// Things an ant can run into or do in one tick. Lessons attach rewards to these.
pub mod event {
    pub const FOOD_PICKED: u16 = 1;
    pub const FOOD_DELIVERED: u16 = 2;
    pub const MATERIAL_PICKED: u16 = 4;
    pub const MATERIAL_DROPPED: u16 = 8;
    pub const MATERIAL_PUSHED: u16 = 16;
    pub const BLOCKED: u16 = 32;
    pub const IN_WATER: u16 = 64;
    /// Food put down anywhere except the nest.
    pub const FOOD_DROPPED: u16 = 128;
    /// Food it put down was eaten on the spot by a hungry nestmate (queen or larva).
    pub const FED_NESTMATE: u16 = 256;
    /// Ate, and was hungry.
    pub const ATE: u16 = 512;
    pub const COUNT: usize = 10;
    pub const NAMES: [&str; COUNT] = [
        "foodPicked", "foodDelivered", "materialPicked", "materialDropped", "materialPushed", "blocked", "inWater", "foodDropped", "fedNestmate", "ate",
    ];
}

/// First hidden layer: neurons with short-term memory.
pub const N_MEMORY: usize = 20;
/// Second hidden layer: room for this many association neurons. A brain starts with some of them
/// and grows the others (see network.rs); the ones it has not grown stay silent.
pub const N_ASSOC: usize = 24;
/// Hidden neurons per ant brain, both layers.
pub const N_HIDDEN: usize = N_MEMORY + N_ASSOC;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    pub food_delivered: u32,
    pub food_picked_up: u32,
    /// Food put down outside the nest.
    pub food_dropped: u32,
    pub material_picked_up: u32,
    pub material_dropped: u32,
    pub material_pushed: u32,
    pub blocked_moves: u32,
    /// Ant-ticks spent standing in water.
    pub wading: u32,
    /// Meals the queen and larvae ate, and workers raised, with the nest open.
    pub meals_eaten: u32,
    pub workers_born: u32,
    pub workers_starved: u32,
    pub water_sourced: f64,
    pub water_drained: f64,
    pub water_evaporated: f64,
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

/// Living ants per cell, for the "nearby ants" sense.
pub fn build_occupancy(w: &World, ants: &Ants, occ: &mut [u16]) {
    occ.fill(0);
    for a in 0..ants.count {
        if !ants.on_surface(a) {
            continue;
        }
        if let Some(c) = w.cell_at(ants.x[a], ants.y[a]) {
            occ[c] = occ[c].saturating_add(1);
        }
    }
}

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    while a > PI { a -= 2.0 * PI; }
    while a < -PI { a += 2.0 * PI; }
    a
}

const PHER_SENSE_DIST: f32 = 2.0;
const PHER_SENSE_ANGLE: f32 = 0.7;

/// Fill each ant's input vector from what is physically around it.
pub fn sense_all(w: &World, ants: &mut Ants, occ: &[u16]) {
    let nest = &w.nests[0];
    let width = w.width as i32;
    let height = w.height as i32;
    for a in 0..ants.count {
        let o = a * N_INPUTS;
        if ants.alive[a] == 0 {
            ants.inputs[o..o + N_INPUTS].fill(0.0);
            continue;
        }
        if ants.underground[a] != 0 {
            continue; // sensed by Underground
        }
        let (x, y, h) = (ants.x[a], ants.y[a], ants.heading[a]);
        let inp = &mut ants.inputs[o..o + N_INPUTS];

        for s in 0..3 {
            let ang = h + (s as f32 - 1.0) * PHER_SENSE_ANGLE;
            let p = match w.cell_at(x + libm::cosf(ang) * PHER_SENSE_DIST, y + libm::sinf(ang) * PHER_SENSE_DIST) {
                Some(c) if w.wall[c] == 0 => w.pheromone[c],
                _ => 0.0,
            };
            inp[s] = p / (p + 3.0);
        }

        let (ch, sh) = (libm::cosf(h), libm::sinf(h));
        let sc = w.cell_at(x + ch * 1.5, y + sh * 1.5).map_or(0.0, |c| w.scent[c]);
        inp[3] = sc / (sc + 1.0);

        let (dx, dy) = (nest.x - x, nest.y - y);
        let rel = wrap_angle(libm::atan2f(dy, dx) - h);
        inp[4] = libm::sinf(rel);
        inp[5] = libm::cosf(rel);
        inp[6] = ((dx * dx + dy * dy).sqrt() / 64.0).min(1.0);

        inp[7] = match ants.carrying[a] {
            carry::NONE => 0.0,
            carry::FOOD => 1.0,
            _ => -1.0,
        };

        // 3x3 neighbourhood: ants, water, material.
        let (cx, cy) = (x as i32, y as i32);
        let (mut n_ants, mut wet, mut mat) = (0u32, 0u32, 0u32);
        for yy in (cy - 1)..=(cy + 1) {
            if yy < 0 || yy >= height { continue; }
            for xx in (cx - 1)..=(cx + 1) {
                if xx < 0 || xx >= width { continue; }
                let i = (yy * width + xx) as usize;
                n_ants += u32::from(occ[i]);
                if w.water[i] > 0.02 { wet += 1; }
                if w.material_count[i] != 0 { mat += 1; }
            }
        }
        inp[8] = (n_ants.saturating_sub(1) as f32 / 8.0).min(1.0);
        inp[9] = wet as f32 / 9.0;
        inp[10] = mat as f32 / 9.0;

        // Obstacle ahead: walls and the map edge are full height, stacked material partial.
        inp[11] = match w.cell_at(x + ch, y + sh) {
            None => 1.0,
            Some(c) if w.wall[c] != 0 => 1.0,
            Some(c) => (f32::from(w.material_count[c]) / f32::from(MAX_STACK)).min(1.0),
        };

        inp[12] = ants.colony_signal[a];
        inp[13..].fill(0.0);
        for (s, side) in [-FEELER_ANGLE, FEELER_ANGLE].into_iter().enumerate() {
            let free = w.cell_at(x + libm::cosf(h + side) * 1.5, y + libm::sinf(h + side) * 1.5).is_some_and(|c| w.wall[c] == 0 && w.water[c] <= WADE_DEPTH);
            inp[OBSTACLE + s] = if free { 0.0 } else { 1.0 };
            let ang = h + if s == 0 { -PHER_SENSE_ANGLE } else { PHER_SENSE_ANGLE };
            let sc = w.cell_at(x + libm::cosf(ang) * 1.5, y + libm::sinf(ang) * 1.5).map_or(0.0, |c| w.scent[c]);
            inp[FOOD_SIDES + s] = sc / (sc + 1.0);
        }
        // Two cells around, split by which side of the body they are on.
        let (mut by_ants, mut by_mat) = ([0u32; 2], [0u32; 2]);
        for dy in -2..=2i32 {
            for dx in -2..=2i32 {
                let side = ch * dy as f32 - sh * dx as f32;
                let (xx, yy) = (cx + dx, cy + dy);
                if side.abs() < 0.5 || xx < 0 || yy < 0 || xx >= width || yy >= height { continue; }
                let (i, s) = ((yy * width + xx) as usize, usize::from(side > 0.0));
                by_ants[s] += u32::from(occ[i]);
                by_mat[s] += u32::from(w.material_count[i] != 0);
            }
        }
        for s in 0..2 {
            inp[ANT_SIDES + s] = (by_ants[s] as f32 / 8.0).min(1.0);
            inp[MATERIAL_SIDES + s] = by_mat[s] as f32 / 10.0;
        }
    }
}

/// What happened to each ant in the last tick, felt the same above and below ground.
pub fn sense_events(ants: &mut Ants) {
    const FOOD: u16 = event::FOOD_PICKED | event::FOOD_DELIVERED | event::FED_NESTMATE | event::ATE;
    for a in 0..ants.count {
        if ants.alive[a] == 0 {
            continue;
        }
        let ev = ants.events[a];
        ants.recent_food[a] = if ev & FOOD != 0 { 1.0 } else { ants.recent_food[a] * RECENT_FOOD_DECAY };
        ants.inputs[a * N_INPUTS + BUMPED] = if ev & event::BLOCKED != 0 { 1.0 } else { 0.0 };
        ants.inputs[a * N_INPUTS + RECENT_FOOD] = ants.recent_food[a];
    }
}

/// Apply each ant's outputs: turn, lay pheromone, pick up / drop / push, move.
/// Ants are processed in index order, so results are deterministic.
pub fn act_all(w: &mut World, ants: &mut Ants, m: &mut Metrics) {
    for a in 0..ants.count {
        ants.events[a] = 0;
        if !ants.on_surface(a) {
            continue;
        }
        let mut ev = 0u16;
        let o = &ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
        let (turn, speed) = (o[out::TURN].clamp(-1.0, 1.0), o[out::SPEED].clamp(0.0, 1.0));
        let (ph, pick, drop, push) = (o[out::PHEROMONE], o[out::PICK_UP], o[out::DROP], o[out::PUSH]);

        let h = wrap_angle(ants.heading[a] + turn * ANT_MAX_TURN);
        ants.heading[a] = h;
        let (x, y) = (ants.x[a], ants.y[a]);
        let Some(here) = w.cell_at(x, y) else { continue };
        let (ch, sh) = (libm::cosf(h), libm::sinf(h));
        let ahead = w.cell_at(x + ch, y + sh);
        let mut built = false;

        if ph > 0.5 {
            w.pheromone[here] = (w.pheromone[here] + PHEROMONE_DEPOSIT * ph).min(PHEROMONE_MAX);
        }

        let holding = ants.carrying[a];
        if holding != carry::NONE {
            if drop > 0.5 {
                if holding == carry::FOOD {
                    if w.nest[here] != 0 {
                        m.food_delivered += 1;
                        ev |= event::FOOD_DELIVERED;
                        ants.carrying[a] = carry::NONE;
                    } else if w.food[here] < MAX_FOOD_PER_CELL {
                        w.food[here] += 1;
                        ants.carrying[a] = carry::NONE;
                        m.food_dropped += 1;
                        ev |= event::FOOD_DROPPED;
                    }
                } else {
                    let kind = match holding {
                        carry::TWIG => material::TWIG,
                        carry::SOIL => material::SOIL,
                        _ => material::PEBBLE,
                    };
                    // Drop in front if possible, else where the ant stands.
                    for c in [ahead, Some(here)].into_iter().flatten() {
                        if w.wall[c] != 0 || w.nest[c] != 0 {
                            continue;
                        }
                        let n = w.material_count[c];
                        if n == 0 || (w.material_type[c] == kind && n < max_stack(kind)) {
                            w.material_type[c] = kind;
                            w.material_count[c] = n + 1;
                            ants.carrying[a] = carry::NONE;
                            m.material_dropped += 1;
                            ev |= event::MATERIAL_DROPPED;
                            built = true;
                            if kind == material::SOIL {
                                crate::environment::world::settle_soil(w, c);
                            }
                            break;
                        }
                    }
                }
            }
        } else if pick > 0.5 && pick >= push {
            for c in [Some(here), ahead].into_iter().flatten() {
                if w.food[c] != 0 {
                    w.food[c] -= 1;
                    ants.carrying[a] = carry::FOOD;
                    m.food_picked_up += 1;
                    ev |= event::FOOD_PICKED;
                    break;
                }
                if w.material_count[c] != 0 {
                    ants.carrying[a] = match w.material_type[c] {
                        material::TWIG => carry::TWIG,
                        material::SOIL => carry::SOIL,
                        _ => carry::PEBBLE,
                    };
                    w.material_count[c] -= 1;
                    if w.material_count[c] == 0 {
                        w.material_type[c] = material::NONE;
                    }
                    m.material_picked_up += 1;
                    ev |= event::MATERIAL_PICKED;
                    built = true;
                    break;
                }
            }
        } else if push > 0.5 {
            // Shove one unit from the cell ahead one more cell forward.
            if let (Some(src), Some(dest)) = (ahead, w.cell_at(x + ch * 2.0, y + sh * 2.0)) {
                if w.material_count[src] != 0 && dest != src && w.wall[dest] == 0 && w.nest[dest] == 0 {
                    let kind = w.material_type[src];
                    let n = w.material_count[dest];
                    if n == 0 || (w.material_type[dest] == kind && n < max_stack(kind)) {
                        w.material_type[dest] = kind;
                        w.material_count[dest] = n + 1;
                        w.material_count[src] -= 1;
                        if w.material_count[src] == 0 {
                            w.material_type[src] = material::NONE;
                        }
                        m.material_pushed += 1;
                        ev |= event::MATERIAL_PUSHED;
                        built = true;
                    }
                }
            }
        }

        // Move. Walls, the map edge and deep water block movement.
        if speed > 0.0 {
            let passable = |px: f32, py: f32| match w.cell_at(px, py) {
                Some(c) => w.wall[c] == 0 && (c == here || w.water[c] <= WADE_DEPTH),
                None => false,
            };
            let (dx, dy) = (ch * speed * ANT_MAX_SPEED, sh * speed * ANT_MAX_SPEED);
            if passable(x + dx, y + dy) {
                ants.x[a] = x + dx;
                ants.y[a] = y + dy;
            } else {
                // Body contact (physics, not a decision): the body slides along the obstacle and
                // lines up with it, the way a real ant is deflected, instead of pushing in place.
                m.blocked_moves += 1;
                ev |= event::BLOCKED;
                let slide_x = dx.abs() >= 1e-4 && passable(x + dx, y);
                let slide_y = dy.abs() >= 1e-4 && passable(x, y + dy);
                if slide_x && (!slide_y || dx.abs() >= dy.abs()) {
                    ants.x[a] = x + dx;
                    ants.heading[a] = if dx > 0.0 { 0.0 } else { core::f32::consts::PI };
                } else if slide_y {
                    ants.y[a] = y + dy;
                    ants.heading[a] = if dy > 0.0 { core::f32::consts::FRAC_PI_2 } else { -core::f32::consts::FRAC_PI_2 };
                } else {
                    // Dead end: the body turns toward whichever side is open (right if both or neither).
                    let side = |s: f32| passable(x + libm::cosf(h + s) , y + libm::sinf(h + s));
                    let turn = if side(core::f32::consts::FRAC_PI_2) {
                        core::f32::consts::FRAC_PI_2
                    } else if side(-core::f32::consts::FRAC_PI_2) {
                        -core::f32::consts::FRAC_PI_2
                    } else {
                        core::f32::consts::PI
                    };
                    ants.heading[a] = wrap_angle(h + turn);
                }
            }
        }

        if let Some(c) = w.cell_at(ants.x[a], ants.y[a]) {
            if w.water[c] > 0.05 {
                ev |= event::IN_WATER;
                m.wading += 1;
            }
        }
        ants.events[a] = ev;

        let now = ants.carrying[a];
        ants.job[a] = if now == carry::FOOD {
            job::CARRYING
        } else if now != carry::NONE || built {
            job::BUILDING
        } else if speed < 0.15 {
            job::RESTING
        } else {
            job::SEARCHING
        };
    }
}
