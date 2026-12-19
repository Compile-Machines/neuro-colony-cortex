//! The colony underground: a vertical slice of soil below the nest entrance.
//!
//! There is one colony. The same ants that forage walk into the entrance hole at the centre
//! of the nest and come back out of it; nothing assigns them to "nest work". Down here their
//! senses are re-mapped to life in the soil (the brain is the ant's own, unchanged):
//!
//! - "food smell" is soil straight ahead (a tunnel face, or a loose pellet), so "pick up" digs;
//! - "carrying" reads as carrying food while the ant holds a soil pellet, so it heads "home";
//! - the nest-direction senses point to the entrance, so home is the way out;
//! - pheromone is a separate underground field, laid and followed with the same outputs.
//!
//! An ant that reaches the top of the shaft climbs out holding whatever it holds. Soil it
//! brings up is ordinary surface material: where it is put down is the ant's own decision,
//! and the mound is only what has been put down. Every pellet is accounted for (see
//! `soil_accounted`). Ants carrying food stay on the surface: food is stored at the surface nest
//! in this model. Simplifications: a 2D slice, no gravity (ants cling to tunnel walls), no water
//! underground, and one entrance.

use core::f32::consts::PI;

use crate::ants::{Ants, N_INPUTS, N_OUTPUTS, event, out};
use crate::constants::{ANT_MAX_SPEED, ANT_MAX_TURN, carry, job, material};
use crate::rng::Rng;
use crate::world::World;

pub const WIDTH: usize = 96;
pub const HEIGHT: usize = 64;
/// Rows 0..GROUND are open air above the ground (the surface profile is drawn there); soil below.
pub const GROUND: usize = 10;
/// Soil value of a rock: cannot be dug.
pub const ROCK: u8 = 255;
const MAX_LOOSE: u8 = 6;
const PHER_MAX: f32 = 20.0;
const PHER_KEEP: f32 = 0.996;
const SENSE_DIST: f32 = 2.0;
const SENSE_ANGLE: f32 = 0.7;
/// Chance per tick that a digging attempt loosens a pellet (digging takes effort).
const DIG_CHANCE: f32 = 0.35;
/// An underground ant this close to the top of the shaft climbs out.
const EXIT_RADIUS: f32 = 2.56;
/// A surface ant this close to the centre of the nest walks into the entrance hole.
pub const HOLE_RADIUS: f32 = 1.0;
/// Surface cells per underground cell (the slice is drawn at half the surface scale).
pub const CELL: f32 = 0.5;

/// What each worker is doing, derived from what it actually did this tick.
pub mod activity {
    pub const DIGGING: u8 = 0;
    pub const HAULING: u8 = 1;
    pub const DROPPING: u8 = 2;
    pub const FOLLOWING: u8 = 3;
    pub const EXPLORING: u8 = 4;
    pub const RESTING: u8 = 5;
    pub const NAMES: [&str; 6] = ["digging", "hauling soil", "dropping soil", "following a trail", "exploring", "resting"];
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
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Event {
    pub tick: u64,
    pub ant: u32,
    pub kind: u8,
    pub x: u16,
    pub y: u16,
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
    /// Cells below ground that are open (dug out or initially open).
    pub open_cells: u32,
    /// Deepest open cell, in rows below the ground.
    pub max_depth: u32,
}

pub struct Underground {
    pub entrance_x: usize,
    /// Pellets left in each cell (0 = open, ROCK = undiggable).
    pub soil: Vec<u8>,
    /// Loose pellets lying in open cells.
    pub loose: Vec<u8>,
    pub pheromone: Vec<f32>,
    /// Soil on the surface along the slice (pellets per column), read from the world each tick.
    pub mound: Vec<f32>,
    /// Bodies of the colony's ants while they are underground (x, y, heading; slice cells).
    /// Indexed like the colony's `Ants`; meaningful where `Ants::underground` is set.
    pub ants: Ants,
    pub activity: Vec<u8>,
    hold: Vec<u8>,
    /// Set when an ant has just come through the hole, until it has moved away from it.
    lock: Vec<u8>,
    /// Most ants underground at once (room in the nest).
    pub capacity: usize,
    occ: Vec<u16>,
    rng: Rng,
    pub stats: Stats,
    pub events: Vec<Event>,
    pub tick: u64,
}

#[inline]
fn idx(x: usize, y: usize) -> usize {
    y * WIDTH + x
}

fn wrap_angle(a: f32) -> f32 {
    let mut a = a;
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

impl Underground {
    /// A fresh nest: an entrance shaft and the small founding chamber (the queen digs these
    /// before there are workers), in soil that gets harder with depth, with some rocks.
    pub fn new(seed: u32, capacity: usize, colony: usize) -> Self {
        let mut rng = Rng::new(seed);
        let ex = WIDTH / 2;
        let mut soil = vec![0u8; WIDTH * HEIGHT];
        for y in GROUND..HEIGHT {
            let d = y - GROUND;
            let hard = if d < 8 { 1 } else if d < 26 { 2 } else { 3 };
            for x in 0..WIDTH {
                soil[idx(x, y)] = hard;
            }
        }
        // Rocks: seeded blobs, kept away from the founding chamber.
        for _ in 0..14 {
            let cx = rng.range(2.0, (WIDTH - 2) as f64) as f32;
            let cy = rng.range((GROUND + 8) as f64, (HEIGHT - 2) as f64) as f32;
            if (cx - ex as f32).abs() < 9.0 && cy < (GROUND + 14) as f32 {
                continue;
            }
            let (rx, ry) = (1.2 + rng.next_f32() * 2.8, 1.0 + rng.next_f32() * 1.6);
            for y in GROUND..HEIGHT {
                for x in 0..WIDTH {
                    let (dx, dy) = ((x as f32 + 0.5 - cx) / rx, (y as f32 + 0.5 - cy) / ry);
                    if dx * dx + dy * dy < 1.0 {
                        soil[idx(x, y)] = ROCK;
                    }
                }
            }
        }
        // Entrance shaft (2 wide) and founding chamber.
        for y in GROUND..GROUND + 6 {
            soil[idx(ex - 1, y)] = 0;
            soil[idx(ex, y)] = 0;
        }
        for y in GROUND + 5..GROUND + 8 {
            for x in ex - 4..ex + 4 {
                soil[idx(x, y)] = 0;
            }
        }
        let mut u = Self {
            entrance_x: ex,
            soil,
            loose: vec![0; WIDTH * HEIGHT],
            pheromone: vec![0.0; WIDTH * HEIGHT],
            mound: vec![0.0; WIDTH],
            ants: Ants::new(colony),
            activity: vec![activity::EXPLORING; colony],
            hold: vec![0; colony],
            lock: vec![0; colony],
            capacity,
            occ: vec![0; WIDTH * HEIGHT],
            rng,
            stats: Stats::default(),
            events: Vec::new(),
            tick: 0,
        };
        u.recount();
        u
    }

    /// Entrance position (top of the shaft).
    pub fn exit(&self) -> (f32, f32) {
        (self.entrance_x as f32, GROUND as f32 + 0.5)
    }

    fn recount(&mut self) {
        let (mut open, mut deepest) = (0u32, 0u32);
        for y in GROUND..HEIGHT {
            for x in 0..WIDTH {
                if self.soil[idx(x, y)] == 0 {
                    open += 1;
                    deepest = deepest.max((y - GROUND) as u32 + 1);
                }
            }
        }
        self.stats.open_cells = open;
        self.stats.max_depth = deepest;
    }

    #[inline]
    fn cell(x: f32, y: f32) -> Option<usize> {
        if x < 0.0 || y < 0.0 {
            return None;
        }
        let (cx, cy) = (x as usize, y as usize);
        (cx < WIDTH && cy < HEIGHT).then(|| idx(cx, cy))
    }

    /// Open soil cell an ant can stand in (not above ground, not soil or rock).
    #[inline]
    fn passable(&self, x: f32, y: f32) -> bool {
        y >= GROUND as f32 && Self::cell(x, y).is_some_and(|c| self.soil[c] == 0)
    }

    /// First cell straight ahead (1 then 1.8 cells) holding a loose pellet or diggable soil.
    fn face_ahead(&self, x: f32, y: f32, h: f32) -> Option<usize> {
        let (ch, sh) = (libm::cosf(h), libm::sinf(h));
        for d in [1.0f32, 1.8] {
            let (px, py) = (x + ch * d, y + sh * d);
            if py < GROUND as f32 {
                return None;
            }
            match Self::cell(px, py) {
                Some(c) if self.loose[c] > 0 => return Some(c),
                Some(c) if self.soil[c] != 0 && self.soil[c] != ROCK => return Some(c),
                Some(c) if self.soil[c] == ROCK => return None,
                Some(_) => {}
                None => return None,
            }
        }
        None
    }

    /// Fill the inputs of every colony ant that is underground, from its body down here.
    pub fn sense(&mut self, ants: &mut Ants) {
        self.occ.fill(0);
        for a in 0..ants.count {
            if ants.alive[a] != 0 && ants.underground[a] != 0 {
                if let Some(c) = Self::cell(self.ants.x[a], self.ants.y[a]) {
                    self.occ[c] = self.occ[c].saturating_add(1);
                }
            }
        }
        let (exx, exy) = self.exit();
        for a in 0..ants.count {
            if ants.alive[a] == 0 || ants.underground[a] == 0 {
                continue;
            }
            let (x, y, h) = (self.ants.x[a], self.ants.y[a], self.ants.heading[a]);
            let mut inp = [0.0f32; N_INPUTS];
            for s in 0..3 {
                let ang = h + (s as f32 - 1.0) * SENSE_ANGLE;
                let p = match Self::cell(x + libm::cosf(ang) * SENSE_DIST, y + libm::sinf(ang) * SENSE_DIST) {
                    Some(c) if self.soil[c] == 0 => self.pheromone[c],
                    _ => 0.0,
                };
                inp[s] = p / (p + 3.0);
            }
            // Soil straight ahead plays the part of food smell.
            inp[3] = match self.face_ahead(x, y, h) {
                Some(c) if self.loose[c] > 0 => 0.6,
                Some(_) => 0.75,
                None => 0.0,
            };
            let (dx, dy) = (exx - x, exy - y);
            let rel = wrap_angle(libm::atan2f(dy, dx) - h);
            inp[4] = libm::sinf(rel);
            inp[5] = libm::cosf(rel);
            inp[6] = ((dx * dx + dy * dy).sqrt() / 64.0).min(1.0);
            inp[7] = if ants.carrying[a] == carry::SOIL { 1.0 } else { 0.0 };
            let (cx, cy) = (x as i32, y as i32);
            let (mut n, mut loose) = (0u32, 0u32);
            for yy in (cy - 1)..=(cy + 1) {
                for xx in (cx - 1)..=(cx + 1) {
                    if xx < 0 || yy < 0 || xx >= WIDTH as i32 || yy >= HEIGHT as i32 {
                        continue;
                    }
                    let i = idx(xx as usize, yy as usize);
                    n += u32::from(self.occ[i]);
                    if self.loose[i] > 0 {
                        loose += 1;
                    }
                }
            }
            inp[8] = (n.saturating_sub(1) as f32 / 8.0).min(1.0);
            inp[9] = 0.0;
            inp[10] = loose as f32 / 9.0;
            inp[11] = if self.passable(x + libm::cosf(h), y + libm::sinf(h)) { 0.0 } else { 1.0 };
            inp[12] = ants.colony_signal[a];
            ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS].copy_from_slice(&inp);
        }
    }

    fn log(&mut self, ant: usize, kind: u8, c: usize) {
        self.events.push(Event { tick: self.tick, ant: ant as u32, kind, x: (c % WIDTH) as u16, y: (c / WIDTH) as u16 });
        if self.events.len() > 400 {
            self.events.drain(..200);
        }
    }

    /// Apply the outputs of every underground ant: dig, carry, drop, move. Sets its events
    /// (digging counts as picking up material, a pellet put down as dropping it) so rewards
    /// see what it did down here too.
    pub fn act(&mut self, ants: &mut Ants) {
        for a in 0..ants.count {
            if ants.underground[a] == 0 {
                continue;
            }
            let (x, y) = (self.ants.x[a], self.ants.y[a]);
            let here = Self::cell(x, y).unwrap_or(0);
            if ants.alive[a] == 0 {
                // A removed ant's pellet falls where it was: soil is never lost.
                if ants.carrying[a] == carry::SOIL {
                    self.loose[here] = self.loose[here].saturating_add(1);
                    ants.carrying[a] = carry::NONE;
                }
                continue;
            }
            let o: [f32; N_OUTPUTS] = ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS].try_into().unwrap();
            let (turn, speed) = (o[out::TURN].clamp(-1.0, 1.0), o[out::SPEED].clamp(0.0, 1.0));
            let h = wrap_angle(self.ants.heading[a] + turn * ANT_MAX_TURN);
            self.ants.heading[a] = h;
            let mut did = None;
            let mut ev = 0u8;

            if o[out::PHEROMONE] > 0.5 {
                self.pheromone[here] = (self.pheromone[here] + 1.0).min(PHER_MAX);
            }
            let holding = ants.carrying[a];
            if holding == carry::NONE && o[out::PICK_UP] > 0.5 {
                if self.loose[here] > 0 {
                    self.loose[here] -= 1;
                    ants.carrying[a] = carry::SOIL;
                    self.log(a, log::TOOK_LOOSE, here);
                    did = Some(activity::DIGGING);
                    ev |= event::MATERIAL_PICKED;
                } else if let Some(c) = self.face_ahead(x, y, h) {
                    did = Some(activity::DIGGING);
                    if self.loose[c] > 0 {
                        self.loose[c] -= 1;
                        ants.carrying[a] = carry::SOIL;
                        self.log(a, log::TOOK_LOOSE, c);
                        ev |= event::MATERIAL_PICKED;
                    } else if self.rng.next_f32() < DIG_CHANCE {
                        self.soil[c] -= 1;
                        ants.carrying[a] = carry::SOIL;
                        self.stats.pellets_dug += 1;
                        if self.soil[c] == 0 {
                            self.stats.open_cells += 1;
                            self.stats.max_depth = self.stats.max_depth.max((c / WIDTH - GROUND) as u32 + 1);
                        }
                        self.log(a, log::DUG, c);
                        ev |= event::MATERIAL_PICKED;
                    }
                }
            } else if holding == carry::SOIL && o[out::DROP] > 0.5 && self.loose[here] < MAX_LOOSE {
                // A full spot keeps the pellet in the ant's jaws.
                ants.carrying[a] = carry::NONE;
                self.loose[here] += 1;
                self.stats.pellets_left_loose += 1;
                self.log(a, log::LEFT_LOOSE, here);
                did = Some(activity::DROPPING);
                ev |= event::MATERIAL_DROPPED;
            }

            // Move, sliding along tunnel walls like on the surface.
            let step = speed * ANT_MAX_SPEED;
            let (ch, sh) = (libm::cosf(h), libm::sinf(h));
            let (nx, ny) = (x + ch * step, y + sh * step);
            if self.passable(nx, ny) {
                self.ants.x[a] = nx;
                self.ants.y[a] = ny;
            } else if step > 0.0 {
                ev |= event::BLOCKED;
                if self.passable(nx, y) {
                    self.ants.x[a] = nx;
                    self.ants.heading[a] = if ch >= 0.0 { 0.0 } else { PI };
                } else if self.passable(x, ny) {
                    self.ants.y[a] = ny;
                    self.ants.heading[a] = if sh >= 0.0 { PI / 2.0 } else { -PI / 2.0 };
                } else {
                    let l = h - PI / 2.0;
                    let r = h + PI / 2.0;
                    self.ants.heading[a] = if self.passable(x + libm::cosf(l), y + libm::sinf(l)) {
                        l
                    } else if self.passable(x + libm::cosf(r), y + libm::sinf(r)) {
                        r
                    } else {
                        wrap_angle(h + PI)
                    };
                }
            }
            ants.events[a] = ev;

            // Activity shown for this ant (actions are held briefly so they can be seen).
            if let Some(d) = did {
                self.activity[a] = d;
                self.hold[a] = 6;
            } else if self.hold[a] > 0 {
                self.hold[a] -= 1;
            } else {
                let inp = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
                self.activity[a] = if ants.carrying[a] == carry::SOIL {
                    activity::HAULING
                } else if speed < 0.15 {
                    activity::RESTING
                } else if inp[1] > 0.05 {
                    activity::FOLLOWING
                } else {
                    activity::EXPLORING
                };
            }
            ants.job[a] = match self.activity[a] {
                activity::DIGGING | activity::HAULING | activity::DROPPING => job::BUILDING,
                activity::RESTING => job::RESTING,
                _ => job::SEARCHING,
            };
        }
        for p in &mut self.pheromone {
            *p *= PHER_KEEP;
        }
        self.tick += 1;
    }

    /// Ants pass through the entrance hole: a surface ant at the centre of the nest that is not
    /// carrying food walks in (while there is room), and an underground ant at the top of the
    /// shaft climbs out, holding whatever it holds. Coming through the hole puts an ant just
    /// past it; it can pass again once it has moved away.
    pub fn exchange(&mut self, w: &World, ants: &mut Ants) {
        let Some(nest) = w.nests.first() else { return };
        let (hx, hy) = (nest.x, nest.y);
        let (exx, exy) = self.exit();
        let mut down = ants.underground.iter().zip(&ants.alive).filter(|&(&u, &l)| u != 0 && l != 0).count();
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            if ants.underground[a] != 0 {
                let d = ((self.ants.x[a] - exx).powi(2) + (self.ants.y[a] - exy).powi(2)).sqrt();
                if self.lock[a] != 0 {
                    if d > EXIT_RADIUS * 1.5 {
                        self.lock[a] = 0;
                    }
                    continue;
                }
                if d < EXIT_RADIUS {
                    let t = self.rng.range(-f64::from(PI), f64::from(PI)) as f32;
                    ants.underground[a] = 0;
                    ants.x[a] = hx + libm::cosf(t) * 0.3;
                    ants.y[a] = hy + libm::sinf(t) * 0.3;
                    ants.heading[a] = t;
                    self.lock[a] = 1;
                    down -= 1;
                    let c = Self::cell(self.ants.x[a], self.ants.y[a]).unwrap_or(0);
                    if ants.carrying[a] == carry::SOIL {
                        self.stats.pellets_carried_up += 1;
                        self.log(a, log::CARRIED_UP, c);
                    } else {
                        self.log(a, log::CAME_UP, c);
                    }
                    self.stats.came_up += 1;
                }
            } else {
                let d = ((ants.x[a] - hx).powi(2) + (ants.y[a] - hy).powi(2)).sqrt();
                if self.lock[a] != 0 {
                    if d > HOLE_RADIUS * 2.0 {
                        self.lock[a] = 0;
                    }
                    continue;
                }
                let can_carry = matches!(ants.carrying[a], carry::NONE | carry::SOIL);
                if d < HOLE_RADIUS && can_carry && down < self.capacity {
                    ants.underground[a] = 1;
                    self.ants.x[a] = exx + (self.rng.next_f32() - 0.5) * 0.8;
                    self.ants.y[a] = exy + 0.6;
                    self.ants.heading[a] = PI / 2.0 + (self.rng.next_f32() - 0.5) * 0.6;
                    self.activity[a] = activity::EXPLORING;
                    self.hold[a] = 0;
                    self.lock[a] = 1;
                    down += 1;
                    self.stats.went_down += 1;
                    let c = Self::cell(self.ants.x[a], self.ants.y[a]).unwrap_or(0);
                    self.log(a, log::WENT_DOWN, c);
                }
            }
        }
        self.stats.underground_now = down as u32;
        // The surface along the slice, for drawing: soil pellets in the surface cell above each column.
        for c in 0..WIDTH {
            let wx = hx + (c as f32 + 0.5 - self.entrance_x as f32) * CELL;
            self.mound[c] = match w.cell_at(wx, hy) {
                Some(i) if w.material_type[i] == material::SOIL => f32::from(w.material_count[i]),
                _ => 0.0,
            };
        }
    }

    /// Ants underground doing each activity.
    pub fn activity_counts(&self, ants: &Ants) -> [u32; 6] {
        let mut c = [0u32; 6];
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
        for v in self.ants.x.iter().chain(&self.ants.y) {
            eat(&v.to_le_bytes());
        }
        h
    }
}
