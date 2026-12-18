//! The colony underground: a vertical slice of soil below the nest entrance, dug by a group
//! of nest workers.
//!
//! Nothing here is scripted. The workers are ordinary `Ants` driven by the same controller as
//! the surface colony (the same shared brain, or the demonstrator, or random actions). Only
//! their senses are re-mapped to life in the soil:
//!
//! - "food smell" is soil straight ahead (a tunnel face, or a loose pellet), so "pick up" digs;
//! - "carrying" is set while an ant holds a soil pellet;
//! - the nest-direction senses point to the entrance, so "carry home" hauls pellets out;
//! - pheromone is a separate underground field, laid and followed with the same outputs.
//!
//! Dropping a pellet at the entrance adds it to the spoil mound outside; dropping it anywhere
//! else leaves it loose in the tunnel. Tunnels and chambers are whatever the digging produces.
//! Simplifications: a 2D slice, no gravity (ants cling to tunnel walls), no water underground.

use core::f32::consts::PI;

use crate::ants::{Ants, N_INPUTS, N_OUTPUTS, out};
use crate::constants::{ANT_MAX_SPEED, ANT_MAX_TURN};
use crate::controller::Controller;
use crate::rng::Rng;

pub const WIDTH: usize = 96;
pub const HEIGHT: usize = 64;
/// Rows 0..GROUND are open air above the ground (the spoil mound is drawn there); soil below.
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
/// Within this many cells of the entrance a dropped pellet goes onto the mound
/// (the surface "inside the nest" distance: 0.04 of 64).
const EXIT_RADIUS: f32 = 2.56;
/// Mound slope limit, in pellets between neighbouring columns.
const REPOSE: f32 = 3.0;

/// What each worker is doing, derived from what it actually did this tick.
pub mod activity {
    pub const DIGGING: u8 = 0;
    pub const HAULING: u8 = 1;
    pub const DUMPING: u8 = 2;
    pub const FOLLOWING: u8 = 3;
    pub const EXPLORING: u8 = 4;
    pub const RESTING: u8 = 5;
    pub const NAMES: [&str; 6] = ["digging", "hauling soil", "dumping on the mound", "following a trail", "exploring", "resting"];
}

/// Logged events (kind values).
pub mod log {
    pub const DUG: u8 = 0;
    pub const DUMPED: u8 = 1;
    pub const LEFT_LOOSE: u8 = 2;
    pub const TOOK_LOOSE: u8 = 3;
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
    pub pellets_dumped: u64,
    pub pellets_left_loose: u64,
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
    /// Spoil mound outside, pellets per column.
    pub mound: Vec<f32>,
    pub ants: Ants,
    pub activity: Vec<u8>,
    hold: Vec<u8>,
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
    pub fn new(seed: u32, workers: usize) -> Self {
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
        let mut ants = Ants::new(workers);
        let open: Vec<usize> = (idx(0, GROUND + 5)..idx(0, GROUND + 8)).filter(|&i| soil[i] == 0).collect();
        for a in 0..workers {
            let c = open[rng.int(open.len())];
            ants.x[a] = (c % WIDTH) as f32 + rng.next_f32();
            ants.y[a] = (c / WIDTH) as f32 + rng.next_f32();
            ants.heading[a] = rng.range(-f64::from(PI), f64::from(PI)) as f32;
            ants.alive[a] = 1;
        }
        let mut u = Self {
            entrance_x: ex,
            soil,
            loose: vec![0; WIDTH * HEIGHT],
            pheromone: vec![0.0; WIDTH * HEIGHT],
            mound: vec![0.0; WIDTH],
            ants,
            activity: vec![activity::EXPLORING; workers],
            hold: vec![0; workers],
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

    fn sense(&mut self, colony_signal: f32) {
        self.occ.fill(0);
        for a in 0..self.ants.count {
            if let Some(c) = Self::cell(self.ants.x[a], self.ants.y[a]) {
                self.occ[c] = self.occ[c].saturating_add(1);
            }
        }
        let (exx, exy) = self.exit();
        for a in 0..self.ants.count {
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
            inp[7] = if self.ants.carrying[a] != 0 { 1.0 } else { 0.0 };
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
            inp[12] = colony_signal;
            self.ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS].copy_from_slice(&inp);
        }
    }

    fn log(&mut self, ant: usize, kind: u8, c: usize) {
        self.events.push(Event { tick: self.tick, ant: ant as u32, kind, x: (c % WIDTH) as u16, y: (c / WIDTH) as u16 });
        if self.events.len() > 400 {
            self.events.drain(..200);
        }
    }

    /// Pile a pellet on the mound near the entrance and let it slide to its angle of repose.
    fn dump(&mut self) {
        let mut c = (self.entrance_x as i32 + self.rng.int(7) as i32 - 3).clamp(0, WIDTH as i32 - 1) as usize;
        // Keep the entrance itself clear.
        if c == self.entrance_x || c + 1 == self.entrance_x {
            c = if self.rng.chance(0.5) { self.entrance_x.saturating_sub(2) } else { (self.entrance_x + 1).min(WIDTH - 1) };
        }
        self.mound[c] += 1.0;
        for _ in 0..WIDTH {
            let l = if c > 0 { self.mound[c] - self.mound[c - 1] } else { 0.0 };
            let r = if c + 1 < WIDTH { self.mound[c] - self.mound[c + 1] } else { 0.0 };
            let next = if l > REPOSE && (l >= r || self.rng.chance(0.5)) {
                c - 1
            } else if r > REPOSE {
                c + 1
            } else {
                break;
            };
            self.mound[c] -= 1.0;
            self.mound[next] += 1.0;
            c = next;
        }
    }

    fn act(&mut self) {
        let (exx, exy) = self.exit();
        for a in 0..self.ants.count {
            let o: [f32; N_OUTPUTS] = self.ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS].try_into().unwrap();
            let (turn, speed) = (o[out::TURN].clamp(-1.0, 1.0), o[out::SPEED].clamp(0.0, 1.0));
            let h = wrap_angle(self.ants.heading[a] + turn * ANT_MAX_TURN);
            self.ants.heading[a] = h;
            let (x, y) = (self.ants.x[a], self.ants.y[a]);
            let here = Self::cell(x, y).unwrap_or(0);
            let mut did = None;

            if o[out::PHEROMONE] > 0.5 {
                self.pheromone[here] = (self.pheromone[here] + 1.0).min(PHER_MAX);
            }
            if self.ants.carrying[a] == 0 && o[out::PICK_UP] > 0.5 {
                if self.loose[here] > 0 {
                    self.loose[here] -= 1;
                    self.ants.carrying[a] = 1;
                    self.log(a, log::TOOK_LOOSE, here);
                    did = Some(activity::DIGGING);
                } else if let Some(c) = self.face_ahead(x, y, h) {
                    if self.loose[c] > 0 {
                        self.loose[c] -= 1;
                        self.ants.carrying[a] = 1;
                        self.log(a, log::TOOK_LOOSE, c);
                        did = Some(activity::DIGGING);
                    } else if self.rng.next_f32() < DIG_CHANCE {
                        self.soil[c] -= 1;
                        self.ants.carrying[a] = 1;
                        self.stats.pellets_dug += 1;
                        if self.soil[c] == 0 {
                            self.stats.open_cells += 1;
                            self.stats.max_depth = self.stats.max_depth.max((c / WIDTH - GROUND) as u32 + 1);
                        }
                        self.log(a, log::DUG, c);
                        did = Some(activity::DIGGING);
                    } else {
                        did = Some(activity::DIGGING);
                    }
                }
            } else if self.ants.carrying[a] != 0 && o[out::DROP] > 0.5 {
                let (dx, dy) = (exx - x, exy - y);
                let at_exit = (dx * dx + dy * dy).sqrt() < EXIT_RADIUS;
                // A full spot keeps the pellet in the ant's jaws (soil is never lost).
                if at_exit || self.loose[here] < MAX_LOOSE {
                    self.ants.carrying[a] = 0;
                }
                if at_exit {
                    self.dump();
                    self.stats.pellets_dumped += 1;
                    self.log(a, log::DUMPED, here);
                    did = Some(activity::DUMPING);
                } else if self.ants.carrying[a] == 0 {
                    self.loose[here] += 1;
                    self.stats.pellets_left_loose += 1;
                    self.log(a, log::LEFT_LOOSE, here);
                }
            }

            // Move, sliding along tunnel walls like on the surface.
            let step = speed * ANT_MAX_SPEED;
            let (ch, sh) = (libm::cosf(h), libm::sinf(h));
            let (nx, ny) = (x + ch * step, y + sh * step);
            if self.passable(nx, ny) {
                self.ants.x[a] = nx;
                self.ants.y[a] = ny;
            } else if step > 0.0 {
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

            // Activity shown for this worker (actions are held briefly so they can be seen).
            if let Some(d) = did {
                self.activity[a] = d;
                self.hold[a] = 6;
            } else if self.hold[a] > 0 {
                self.hold[a] -= 1;
            } else {
                let inp = &self.ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
                self.activity[a] = if self.ants.carrying[a] != 0 {
                    activity::HAULING
                } else if speed < 0.15 {
                    activity::RESTING
                } else if inp[1] > 0.05 {
                    activity::FOLLOWING
                } else {
                    activity::EXPLORING
                };
            }
        }
    }

    /// One tick: sense, think with `ctrl` (no learning from these ants), act, evaporate.
    pub fn step(&mut self, ctrl: &mut dyn Controller, colony_signal: f32) {
        self.sense(colony_signal);
        ctrl.compute_frozen(&mut self.ants, &mut self.rng);
        self.act();
        for p in &mut self.pheromone {
            *p *= PHER_KEEP;
        }
        self.tick += 1;
    }

    /// Number of workers doing each activity.
    pub fn activity_counts(&self) -> [u32; 6] {
        let mut c = [0u32; 6];
        for &a in &self.activity {
            c[a as usize] += 1;
        }
        c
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
        for v in self.ants.x.iter().chain(&self.ants.y).chain(&self.mound) {
            eat(&v.to_le_bytes());
        }
        h
    }
}
