//! The colony underground: a 3D block of soil below the nest entrance.
//!
//! There is one colony. The same ants that forage walk into the entrance hole at the centre
//! of the nest and come back out of it; nothing assigns them to "nest work". Down here their
//! senses are re-mapped to life in the soil (the brain is the ant's own, unchanged):
//!
//! - "food smell" is soil just ahead of the head (a tunnel face, or a loose pellet), so "pick
//!   up" digs;
//! - "carrying" reads as carrying food while the ant holds a soil pellet, so it heads "home";
//! - the nest-direction senses point to the entrance, so home is the way out;
//! - pheromone is a separate underground field, laid and followed with the same outputs.
//!
//! Bodies walk on surfaces, as real ants do: an ant stands on whatever soil touches it (floor,
//! wall or ceiling), its brain steers left and right on that surface, and walking into a wall
//! means climbing onto it. With nothing to hold on to it falls. The head looks slightly down
//! at the surface ahead, so digging forward also digs downward: tunnels can descend without
//! any rule saying so.
//!
//! An ant that reaches the top of the shaft climbs out holding whatever it holds. Soil it
//! brings up is ordinary surface material, put down where the ant decides. Every pellet is
//! accounted for (`soil_accounted`). Foragers leave food at the nest entrance, which is the
//! colony's store. With care on (`Simulation::care`) an ant can pick a piece up there, carry it in
//! its jaws and put it down anywhere; a hungry queen or larva eats what lies within its reach.
//! Ants smell hunger along the tunnels (`hunger smell` senses) and feel food near and in their
//! jaws. What they do with those senses is up to each ant's network: nothing steers them. Loose
//! pellets fall to the tunnel floor. Simplifications: soil does not cave in, one entrance.

use crate::colony::ants::{ANT_SIDES, Ants, FEELER_ANGLE, FOOD_SIDES, MATERIAL_SIDES, N_INPUTS, N_OUTPUTS, OBSTACLE, event, out};
use crate::common::constants::{ANT_MAX_SPEED, ANT_MAX_TURN, carry, job, material};
use crate::colony::queen::Queen;
use crate::common::rng::Rng;
use crate::environment::world::World;

/// Cells across (x), down (depth) and along (z).
pub const W: usize = 80;
pub const D: usize = 128;
pub const L: usize = 80;
pub const CELLS: usize = W * D * L;
/// Soil value of a rock: cannot be dug.
pub const ROCK: u8 = 255;
const MAX_LOOSE: u8 = 6;
const PHER_MAX: f32 = 20.0;
const PHER_KEEP: f32 = 0.996;
/// Pheromone evaporates in steps of this many ticks (same rate, less work).
const PHER_EVERY: u64 = 8;
const SENSE_DIST: f32 = 2.0;
const SENSE_ANGLE: f32 = 0.7;
/// Chance per tick that a digging attempt loosens a pellet (digging takes effort).
const DIG_CHANCE: f32 = 0.35;
/// How far the head looks down toward the surface it walks on (0 = straight ahead).
const HEAD_TILT: f32 = 0.4;
/// Falling speed (cells per tick) with nothing to hold on to.
const FALL: f32 = 0.5;
/// An underground ant this close to the top of the shaft climbs out.
const EXIT_RADIUS: f32 = 2.56;
/// A surface ant this close to the centre of the nest walks into the entrance hole.
pub const HOLE_RADIUS: f32 = 1.0;
/// Surface cells per underground cell.
pub const CELL: f32 = 0.5;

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

pub(crate) type V3 = [f32; 3];

#[inline]
pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub(crate) fn add(a: V3, b: V3, k: f32) -> V3 {
    [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
}
#[inline]
fn norm(a: V3) -> Option<V3> {
    let l = dot(a, a).sqrt();
    (l > 1e-5).then(|| [a[0] / l, a[1] / l, a[2] / l])
}
/// `h` turned by `angle` around the unit axis `up` (Rodrigues).
fn rotate(h: V3, up: V3, angle: f32) -> V3 {
    let (c, s) = (libm::cosf(angle), libm::sinf(angle));
    let k = cross(up, h);
    let d = dot(up, h) * (1.0 - c);
    [h[0] * c + k[0] * s + up[0] * d, h[1] * c + k[1] * s + up[1] * d, h[2] * c + k[2] * s + up[2] * d]
}
/// `h` flattened onto the surface whose normal is `up`, as a unit vector.
fn tangent(h: V3, up: V3) -> V3 {
    norm(add(h, up, -dot(up, h))).unwrap_or_else(|| {
        let other = if up[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
        norm(cross(up, other)).unwrap_or([1.0, 0.0, 0.0])
    })
}

#[inline]
pub fn idx(x: usize, y: usize, z: usize) -> usize {
    (y * L + z) * W + x
}

/// Breadth-first distances through open cells from `seeds` into `dist` (u16::MAX: unreachable).
/// `cells` lists what the last flood reached, so only that is cleared.
fn flood(soil: &[u8], dist: &mut [u16], cells: &mut Vec<u32>, seeds: &[usize]) {
    for &c in cells.iter() {
        dist[c as usize] = u16::MAX;
    }
    cells.clear();
    for &c in seeds {
        if soil[c] == 0 {
            dist[c] = 0;
            cells.push(c as u32);
        }
    }
    let mut head = 0;
    while head < cells.len() {
        let c = cells[head] as usize;
        head += 1;
        let (x, z, y) = ((c % W) as i32, ((c / W) % L) as i32, (c / (W * L)) as i32);
        let d = dist[c] + 1;
        for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
            if nx < 0 || ny < 0 || nz < 0 || nx >= W as i32 || ny >= D as i32 || nz >= L as i32 {
                continue;
            }
            let n = idx(nx as usize, ny as usize, nz as usize);
            if soil[n] == 0 && dist[n] == u16::MAX {
                dist[n] = d;
                cells.push(n as u32);
            }
        }
    }
}

pub struct Underground {
    pub entrance_x: usize,
    pub entrance_z: usize,
    /// Pellets left in each cell (0 = open, ROCK = undiggable). Index with `idx`.
    pub soil: Vec<u8>,
    /// Loose pellets lying in open cells.
    pub loose: Vec<u8>,
    pub pheromone: Vec<f32>,
    /// Soil on the surface along the line through the entrance (pellets per column of x),
    /// read from the world each tick, for the side view.
    pub mound: Vec<f32>,
    /// Bodies while underground, indexed like the colony's ants: position (x, depth, z, in
    /// cells), heading and the normal of the surface the ant stands on (unit vectors, depth
    /// axis pointing down). Meaningful where `Ants::underground` is set.
    pub pos: Vec<f32>,
    pub head: Vec<f32>,
    pub up: Vec<f32>,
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
    /// Bumped whenever soil or loose pellets change (views rebuild from it).
    pub version: u32,
    /// Steps along open tunnels to the top of the shaft (u16::MAX: not connected). Recomputed
    /// when a cell is dug open; this is the ant's memory of the way out along its tunnels.
    home: Vec<u16>,
    home_cells: Vec<u32>,
    opened: u32,
    home_for: u32,
    /// The same from whoever is hungry: how their smell spreads along the tunnels.
    hunger: Vec<u16>,
    hunger_cells: Vec<u32>,
    /// Cells where food lies in the tunnels, one entry per piece.
    pub food: Vec<u32>,
    /// Pieces at the entrance store, as of this tick.
    store: u64,
    /// Loose pellets fall to the floor. On with care (see `Simulation::care`); off in the simpler model that
    /// networks are pretrained and compared in.
    pub settling: bool,
}

impl Underground {
    /// A fresh nest: an entrance shaft and the small founding chamber (the queen digs these
    /// before there are workers), in soil that gets harder with depth, with rocks.
    pub fn new(seed: u32, capacity: usize, colony: usize) -> Self {
        let mut rng = Rng::new(seed);
        let (ex, ez) = (W / 2, L / 2);
        let mut soil = vec![0u8; CELLS];
        for y in 0..D {
            let hard = if y < 14 { 1 } else if y < 56 { 2 } else { 3 };
            soil[idx(0, y, 0)..idx(0, y, 0) + W * L].fill(hard);
        }
        // Rocks: seeded ellipsoids, kept away from the founding chamber.
        for _ in 0..90 {
            let c = [rng.range(1.0, (W - 1) as f64) as f32, rng.range(10.0, (D - 1) as f64) as f32, rng.range(1.0, (L - 1) as f64) as f32];
            if (c[0] - ex as f32).abs() < 9.0 && (c[2] - ez as f32).abs() < 9.0 && c[1] < 20.0 {
                continue;
            }
            let r = [1.2 + rng.next_f32() * 3.5, 1.0 + rng.next_f32() * 2.0, 1.2 + rng.next_f32() * 3.5];
            let lo = |i: usize| (c[i] - r[i]).max(0.0) as usize;
            let hi = |i: usize, n: usize| ((c[i] + r[i]).ceil() as usize).min(n - 1);
            for y in lo(1)..=hi(1, D) {
                for z in lo(2)..=hi(2, L) {
                    for x in lo(0)..=hi(0, W) {
                        let d = [(x as f32 + 0.5 - c[0]) / r[0], (y as f32 + 0.5 - c[1]) / r[1], (z as f32 + 0.5 - c[2]) / r[2]];
                        if dot(d, d) < 1.0 {
                            soil[idx(x, y, z)] = ROCK;
                        }
                    }
                }
            }
        }
        // Entrance shaft (2 x 2) and founding chamber.
        for y in 0..8 {
            for (x, z) in [(ex - 1, ez - 1), (ex, ez - 1), (ex - 1, ez), (ex, ez)] {
                soil[idx(x, y, z)] = 0;
            }
        }
        for y in 7..11 {
            for z in ez - 4..ez + 4 {
                for x in ex - 4..ex + 4 {
                    let d = [(x as f32 + 0.5 - ex as f32) / 4.0, (y as f32 + 0.5 - 9.0) / 2.2, (z as f32 + 0.5 - ez as f32) / 4.0];
                    if dot(d, d) < 1.0 {
                        soil[idx(x, y, z)] = 0;
                    }
                }
            }
        }
        let mut u = Self {
            entrance_x: ex,
            entrance_z: ez,
            soil,
            loose: vec![0; CELLS],
            pheromone: vec![0.0; CELLS],
            mound: vec![0.0; W],
            pos: vec![0.0; colony * 3],
            head: vec![0.0; colony * 3],
            up: vec![0.0; colony * 3],
            activity: vec![activity::EXPLORING; colony],
            hold: vec![0; colony],
            lock: vec![0; colony],
            capacity,
            occ: vec![0; CELLS],
            rng,
            stats: Stats::default(),
            events: Vec::new(),
            tick: 0,
            version: 0,
            home: vec![u16::MAX; CELLS],
            home_cells: Vec::new(),
            opened: 0,
            home_for: u32::MAX,
            hunger: vec![u16::MAX; CELLS],
            hunger_cells: Vec::new(),
            food: Vec::new(),
            store: 0,
            settling: false,
        };
        u.recount();
        u
    }

    /// Top of the shaft (x, depth, z).
    pub fn exit(&self) -> V3 {
        [self.entrance_x as f32, 0.0, self.entrance_z as f32]
    }

    /// Centre of the founding chamber's floor (x, depth, z), where the queen lives.
    pub fn chamber_floor(&self) -> V3 {
        [self.entrance_x as f32, 10.6, self.entrance_z as f32]
    }

    /// A newborn worker `a` (just added to the colony's ants) appears at `p`, standing on the
    /// chamber floor. Grows the per-ant arrays to the colony size.
    pub fn add_newborn(&mut self, ants: &mut Ants, a: usize, p: V3, heading: f32) {
        let n = ants.count;
        self.pos.resize(n * 3, 0.0);
        self.head.resize(n * 3, 0.0);
        self.up.resize(n * 3, 0.0);
        self.activity.resize(n, activity::RESTING);
        self.hold.resize(n, 0);
        self.lock.resize(n, 0);
        ants.underground[a] = 1;
        self.hold[a] = 0;
        self.lock[a] = 0;
        self.set_body(a, p, [libm::cosf(heading), 0.0, libm::sinf(heading)], [0.0, -1.0, 0.0]);
        self.activity[a] = activity::RESTING;
        self.events.push(Event { tick: self.tick, ant: a as u32, kind: log::HATCHED, x: p[0] as u16, y: p[1] as u16, z: p[2] as u16 });
    }

    fn recount(&mut self) {
        let (mut open, mut deepest) = (0u32, 0u32);
        for y in 0..D {
            let base = idx(0, y, 0);
            let n = self.soil[base..base + W * L].iter().filter(|&&s| s == 0).count() as u32;
            if n > 0 {
                deepest = y as u32 + 1;
            }
            open += n;
        }
        self.stats.open_cells = open;
        self.stats.max_depth = deepest;
    }

    #[inline]
    fn cell(p: V3) -> Option<usize> {
        if p[0] < 0.0 || p[1] < 0.0 || p[2] < 0.0 {
            return None;
        }
        let (x, y, z) = (p[0] as usize, p[1] as usize, p[2] as usize);
        (x < W && y < D && z < L).then(|| idx(x, y, z))
    }

    /// Soil (or the block's sides and bottom) at integer cell coordinates. The air above the
    /// surface is not soil.
    #[inline]
    fn solid_at(&self, x: i32, y: i32, z: i32) -> bool {
        if y < 0 {
            return false;
        }
        if x < 0 || z < 0 || x >= W as i32 || y >= D as i32 || z >= L as i32 {
            return true;
        }
        self.soil[idx(x as usize, y as usize, z as usize)] != 0
    }

    #[inline]
    fn passable(&self, p: V3) -> bool {
        Self::cell(p).is_some_and(|c| self.soil[c] == 0)
    }

    /// Normal of the soil around `p` (pointing away from it), or None with nothing to hold on to.
    fn substrate(&self, p: V3) -> Option<V3> {
        let (cx, cy, cz) = (p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32);
        let mut n = [0.0f32; 3];
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if (dx, dy, dz) == (0, 0, 0) || !self.solid_at(cx + dx, cy + dy, cz + dz) {
                        continue;
                    }
                    // Nearer soil (faces before edges before corners) counts more.
                    let w = 1.0 / ((dx * dx + dy * dy + dz * dz) as f32);
                    n = add(n, [-dx as f32, -dy as f32, -dz as f32], w);
                }
            }
        }
        norm(n)
    }

    /// First cell just ahead of the head (looking slightly down at the surface walked on) that
    /// holds a loose pellet or diggable soil.
    fn face_ahead(&self, p: V3, h: V3, up: V3) -> Option<usize> {
        let dir = norm(add(h, up, -HEAD_TILT)).unwrap_or(h);
        for d in [1.0f32, 1.7] {
            let c = Self::cell(add(p, dir, d))?;
            if self.loose[c] > 0 {
                return Some(c);
            }
            match self.soil[c] {
                0 => {}
                ROCK => return None,
                _ => return Some(c),
            }
        }
        None
    }

    pub(crate) fn body(&self, a: usize) -> (V3, V3, V3) {
        let g = |v: &Vec<f32>| [v[a * 3], v[a * 3 + 1], v[a * 3 + 2]];
        (g(&self.pos), g(&self.head), g(&self.up))
    }

    fn set_body(&mut self, a: usize, p: V3, h: V3, up: V3) {
        self.pos[a * 3..a * 3 + 3].copy_from_slice(&p);
        self.head[a * 3..a * 3 + 3].copy_from_slice(&h);
        self.up[a * 3..a * 3 + 3].copy_from_slice(&up);
    }

    /// Breadth-first distances through open cells from the top of the shaft.
    fn update_home(&mut self) {
        if self.home_for == self.opened {
            return;
        }
        self.home_for = self.opened;
        let (ex, ez) = (self.entrance_x, self.entrance_z);
        let top = [(ex - 1, ez - 1), (ex, ez - 1), (ex - 1, ez), (ex, ez)].map(|(x, z)| idx(x, 0, z));
        flood(&self.soil, &mut self.home, &mut self.home_cells, &top);
    }

    /// Let the smell of everyone hungry spread through the open tunnels.
    fn update_hunger(&mut self, q: Option<&Queen>) {
        let mut from: Vec<usize> = Vec::new();
        if let Some(q) = q {
            from.extend(Self::cell(q.pos).filter(|_| q.hungry()));
            from.extend(q.brood.iter().filter(|b| b.hungry()).filter_map(|b| Self::cell(b.pos)));
        }
        if !from.is_empty() || !self.hunger_cells.is_empty() {
            flood(&self.soil, &mut self.hunger, &mut self.hunger_cells, &from);
        }
    }

    /// In the very cell of someone hungry: the smell is all around.
    fn at_hunger(&self, p: V3) -> Option<(V3, u16)> {
        (self.hunger[Self::cell(p)?] == 0).then_some(([0.0; 3], 0))
    }

    /// Where `t` lies for an ant with head `h` standing on `up`: (side, ahead) on its surface.
    /// Straight ahead when `t` points off that surface (it then walks until it can climb).
    fn bearing(t: V3, h: V3, up: V3) -> (f32, f32) {
        let flat = add(t, up, -dot(up, t));
        if dot(flat, flat) < 0.35 * 0.35 {
            return (0.0, 1.0);
        }
        let rel = libm::atan2f(dot(up, cross(h, flat)), dot(h, flat));
        (libm::sinf(rel), libm::cosf(rel))
    }

    /// Lying food the ant at `p` can take in its jaws: the piece's place in `food`.
    fn food_in_reach(&self, p: V3) -> Option<usize> {
        self.food.iter().position(|&c| {
            let t = add(Self::centre(c as usize), p, -1.0);
            dot(t, t) < 1.5 * 1.5
        })
    }

    /// Whether the store at the entrance is within reach and holds food.
    fn store_in_reach(&self, p: V3) -> bool {
        let t = add(self.exit(), p, -1.0);
        self.store > 0 && dot(t, t) < EXIT_RADIUS * EXIT_RADIUS
    }

    /// Direction of the next step on the way out along the tunnels, with the remaining steps.
    pub(crate) fn way_out(&self, p: V3) -> Option<(V3, u16)> {
        let c = Self::cell(p)?;
        let here = self.home[c];
        if here == u16::MAX {
            return None;
        }
        if here == 0 {
            let t = add(self.exit(), p, -1.0);
            return Some((norm(t).unwrap_or([0.0, -1.0, 0.0]), 0));
        }
        Self::next_step(&self.home, p)
    }

    /// Downhill on a distance field: direction of the next cell and the steps left.
    fn next_step(dist: &[u16], p: V3) -> Option<(V3, u16)> {
        let here = dist[Self::cell(p)?];
        if here == u16::MAX {
            return None;
        }
        let (x, y, z) = (p[0] as i32, p[1] as i32, p[2] as i32);
        let mut best: Option<(u16, i32, V3)> = None;
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                    if nx < 0 || ny < 0 || nz < 0 || nx >= W as i32 || ny >= D as i32 || nz >= L as i32 {
                        continue;
                    }
                    let d = dist[idx(nx as usize, ny as usize, nz as usize)];
                    if d >= here {
                        continue;
                    }
                    let k = dx * dx + dy * dy + dz * dz;
                    if best.is_none_or(|(bd, bk, _)| d < bd || (d == bd && k < bk)) {
                        // Toward the centre of that cell.
                        let t = [nx as f32 + 0.5 - p[0], ny as f32 + 0.5 - p[1], nz as f32 + 0.5 - p[2]];
                        best = Some((d, k, t));
                    }
                }
            }
        }
        best.and_then(|(_, _, t)| norm(t)).map(|t| (t, here))
    }

    /// Centre of cell `c`.
    pub(crate) fn centre(c: usize) -> V3 {
        [(c % W) as f32 + 0.5, (c / (W * L)) as f32 + 0.5, ((c / W) % L) as f32 + 0.5]
    }

    /// Loose pellets in cell `c` fall to the floor below (as far as there is room).
    fn settle(&mut self, mut c: usize) {
        while self.settling && self.loose[c] > 0 && c + W * L < CELLS && self.soil[c + W * L] == 0 {
            let n = self.loose[c].min(MAX_LOOSE.saturating_sub(self.loose[c + W * L]));
            if n == 0 {
                return;
            }
            self.loose[c] -= n;
            self.loose[c + W * L] += n;
            c += W * L;
        }
    }

    /// Room appeared in cell `c`: whatever is stacked above it comes down.
    fn settle_above(&mut self, mut c: usize) {
        while self.settling && c >= W * L && self.loose[c - W * L] > 0 {
            c -= W * L;
            self.settle(c);
        }
    }

    /// Fill the inputs of every colony ant that is underground, from its body down here.
    /// `q`: the queen, when she and her larvae depend on the ants (care on).
    pub fn sense(&mut self, ants: &mut Ants, q: Option<&Queen>) {
        self.update_home();
        self.update_hunger(q);
        self.store = q.map_or(0, |q| q.stats.food_store);
        let here: Vec<(usize, usize)> = (0..ants.count)
            .filter(|&a| ants.alive[a] != 0 && ants.underground[a] != 0)
            .filter_map(|a| Self::cell(self.body(a).0).map(|c| (a, c)))
            .collect();
        for &(_, c) in &here {
            self.occ[c] = self.occ[c].saturating_add(1);
        }
        let exit = self.exit();
        for &(a, _) in &here {
            let (p, h, up) = self.body(a);
            let mut inp = [0.0f32; N_INPUTS];
            for s in 0..3 {
                let dir = rotate(h, up, (s as f32 - 1.0) * SENSE_ANGLE);
                let v = match Self::cell(add(p, dir, SENSE_DIST)) {
                    Some(c) if self.soil[c] == 0 => self.pheromone[c],
                    _ => 0.0,
                };
                inp[s] = v / (v + 3.0);
            }
            // Soil just ahead (or to a side) plays the part of food smell.
            let soil_at = |dir: V3| match self.face_ahead(p, dir, up) {
                Some(c) if self.loose[c] > 0 => 0.6,
                Some(_) => 0.75,
                None => 0.0,
            };
            inp[3] = soil_at(h);
            inp[FOOD_SIDES] = soil_at(rotate(h, up, -SENSE_ANGLE));
            inp[FOOD_SIDES + 1] = soil_at(rotate(h, up, SENSE_ANGLE));
            let right = cross(up, h);
            // The way out along the tunnels, on the surface the ant stands on. When it points
            // off that surface (the exit is overhead), the ant keeps going straight until it
            // meets a wall it can climb.
            let (t, steps) = self.way_out(p).unwrap_or_else(|| {
                let t = add(exit, p, -1.0);
                (norm(t).unwrap_or(h), dot(t, t).sqrt() as u16)
            });
            let (s, c) = Self::bearing(t, h, up);
            inp[4] = s;
            inp[5] = c;
            inp[6] = (f32::from(steps) / 64.0).min(1.0);
            inp[7] = if ants.carrying[a] == carry::SOIL { 1.0 } else { 0.0 };
            if let Some((t, steps)) = Self::next_step(&self.hunger, p).or_else(|| self.at_hunger(p)) {
                (inp[13], inp[14]) = Self::bearing(t, h, up);
                inp[15] = 1.0 / (1.0 + f32::from(steps) / 8.0);
            }
            inp[16] = if self.food_in_reach(p).is_some() || self.store_in_reach(p) { 1.0 } else { 0.0 };
            inp[17] = if ants.carrying[a] == carry::FOOD { 1.0 } else { 0.0 };
            let (cx, cy, cz) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let (mut n, mut loose, mut seen) = (0u32, 0u32, 0u32);
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        let (x, y, z) = (cx + dx, cy + dy, cz + dz);
                        if x < 0 || y < 0 || z < 0 || x >= W as i32 || y >= D as i32 || z >= L as i32 {
                            continue;
                        }
                        let i = idx(x as usize, y as usize, z as usize);
                        if self.soil[i] != 0 {
                            continue;
                        }
                        seen += 1;
                        n += u32::from(self.occ[i]);
                        if self.loose[i] > 0 {
                            loose += 1;
                        }
                        let side = dot(right, [dx as f32, dy as f32, dz as f32]);
                        if side.abs() >= 0.5 {
                            let s = usize::from(side > 0.0);
                            inp[ANT_SIDES + s] += f32::from(self.occ[i]) / 8.0;
                            inp[MATERIAL_SIDES + s] += if self.loose[i] > 0 { 1.0 / 9.0 } else { 0.0 };
                        }
                    }
                }
            }
            inp[8] = (n.saturating_sub(1) as f32 / 8.0).min(1.0);
            for v in &mut inp[ANT_SIDES..MATERIAL_SIDES + 2] {
                *v = v.min(1.0);
            }
            inp[9] = 0.0;
            inp[10] = if seen > 0 { (loose as f32 / seen as f32).min(1.0) } else { 0.0 };
            inp[11] = if self.passable(add(p, h, 1.0)) { 0.0 } else { 1.0 };
            inp[12] = ants.colony_signal[a];
            for (s, side) in [-FEELER_ANGLE, FEELER_ANGLE].into_iter().enumerate() {
                inp[OBSTACLE + s] = if self.passable(add(p, rotate(h, up, side), 1.0)) { 0.0 } else { 1.0 };
            }
            ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS].copy_from_slice(&inp);
        }
        for &(_, c) in &here {
            self.occ[c] = 0;
        }
    }

    /// Log something about ant `a` where it is (at the entrance if it is above ground).
    pub(crate) fn log_ant(&mut self, a: usize, kind: u8, below: bool) {
        let p = if below { self.body(a).0 } else { self.exit() };
        self.log(a, kind, Self::cell(p).unwrap_or(0));
    }

    fn log(&mut self, ant: usize, kind: u8, c: usize) {
        let (x, z, y) = (c % W, (c / W) % L, c / (W * L));
        self.events.push(Event { tick: self.tick, ant: ant as u32, kind, x: x as u16, y: y as u16, z: z as u16 });
        if self.events.len() > 400 {
            self.events.drain(..200);
        }
    }

    /// Apply the outputs of every underground ant: dig, carry, drop, walk. Sets its events
    /// (digging counts as picking up material, a pellet put down as dropping it) so rewards see
    /// what it did down here too.
    pub fn act(&mut self, ants: &mut Ants, mut q: Option<&mut Queen>) {
        // Food lying in the tunnels falls to the floor, and whoever is hungry near it eats it.
        for i in (0..self.food.len()).rev() {
            let mut c = self.food[i] as usize;
            while c + W * L < CELLS && self.soil[c + W * L] == 0 {
                c += W * L;
            }
            self.food[i] = c as u32;
            if q.as_mut().is_some_and(|q| q.eat(Self::centre(c)).is_some()) {
                self.food.swap_remove(i);
            }
        }
        for a in 0..ants.count {
            if ants.underground[a] == 0 {
                continue;
            }
            let (p, h0, up0) = self.body(a);
            let here = Self::cell(p).unwrap_or(0);
            if ants.alive[a] == 0 {
                // A removed ant's pellet falls where it was: soil is never lost.
                if ants.carrying[a] == carry::SOIL {
                    self.loose[here] = self.loose[here].saturating_add(1);
                    self.settle(here);
                    ants.carrying[a] = carry::NONE;
                    self.version += 1;
                } else if ants.carrying[a] == carry::FOOD {
                    self.food.push(here as u32);
                    ants.carrying[a] = carry::NONE;
                }
                continue;
            }
            let o: [f32; N_OUTPUTS] = ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS].try_into().unwrap();
            let (turn, speed) = (o[out::TURN].clamp(-1.0, 1.0), o[out::SPEED].clamp(0.0, 1.0));
            let mut did = None;
            let mut ev = 0u16;

            // Stand on the soil that touches the body; with none, fall.
            let support = self.substrate(p);
            let up = match support {
                Some(n) => norm(add(up0, n, 1.0)).unwrap_or(n),
                None => [0.0, -1.0, 0.0],
            };
            let h = tangent(rotate(tangent(h0, up), up, turn * ANT_MAX_TURN), up);

            if o[out::PHEROMONE] > 0.5 {
                self.pheromone[here] = (self.pheromone[here] + 1.0).min(PHER_MAX);
            }
            let holding = ants.carrying[a];
            if holding == carry::NONE && o[out::PICK_UP] > 0.5 {
                if let Some(i) = self.food_in_reach(p).filter(|_| q.is_some()) {
                    self.food.swap_remove(i);
                    ants.carrying[a] = carry::FOOD;
                } else if self.store_in_reach(p) && q.as_mut().is_some_and(|q| q.take_food()) {
                    self.store -= 1;
                    ants.carrying[a] = carry::FOOD;
                    self.log(a, log::TOOK_FOOD, here);
                } else if self.loose[here] > 0 {
                    self.loose[here] -= 1;
                    self.settle_above(here);
                    ants.carrying[a] = carry::SOIL;
                    self.version += 1;
                    self.log(a, log::TOOK_LOOSE, here);
                    did = Some(activity::DIGGING);
                    ev |= event::MATERIAL_PICKED;
                } else if let Some(c) = self.face_ahead(p, h, up) {
                    did = Some(activity::DIGGING);
                    if self.loose[c] > 0 {
                        self.loose[c] -= 1;
                        self.settle_above(c);
                        ants.carrying[a] = carry::SOIL;
                        self.version += 1;
                        self.log(a, log::TOOK_LOOSE, c);
                        ev |= event::MATERIAL_PICKED;
                    } else if self.rng.next_f32() < DIG_CHANCE {
                        self.soil[c] -= 1;
                        ants.carrying[a] = carry::SOIL;
                        self.stats.pellets_dug += 1;
                        if self.soil[c] == 0 {
                            self.opened += 1;
                            // Pellets lying on it fall in.
                            self.settle_above(c);
                            self.stats.open_cells += 1;
                            self.stats.max_depth = self.stats.max_depth.max((c / (W * L)) as u32 + 1);
                        }
                        self.version += 1;
                        self.log(a, log::DUG, c);
                        ev |= event::MATERIAL_PICKED;
                    }
                }
            } else if holding == carry::SOIL && o[out::DROP] > 0.5 && self.loose[here] < MAX_LOOSE {
                // A full spot keeps the pellet in the ant's jaws.
                ants.carrying[a] = carry::NONE;
                self.loose[here] += 1;
                self.settle(here);
                self.version += 1;
                self.stats.pellets_left_loose += 1;
                self.log(a, log::LEFT_LOOSE, here);
                did = Some(activity::DROPPING);
                ev |= event::MATERIAL_DROPPED;
            }

            if holding == carry::FOOD && o[out::DROP] > 0.5 {
                ants.carrying[a] = carry::NONE;
                match q.as_mut().and_then(|q| q.eat(p)) {
                    Some(kind) => {
                        ev |= event::FED_NESTMATE;
                        self.log(a, kind, here);
                    }
                    None => {
                        self.food.push(here as u32);
                        self.log(a, log::LEFT_FOOD, here);
                    }
                }
            }

            // Walk on the surface; walking into soil means climbing onto it.
            let (mut np, mut nh, mut nup) = (p, h, up);
            if support.is_none() {
                let fall = add(p, [0.0, 1.0, 0.0], FALL);
                if self.passable(fall) {
                    np = fall;
                }
            } else {
                let step = speed * ANT_MAX_SPEED;
                if step > 0.0 {
                    let ahead = add(p, h, step);
                    if self.passable(ahead) {
                        np = ahead;
                    } else {
                        // The soil ahead becomes the floor: head turns to where "up" was.
                        let climb = add(p, up, step);
                        if self.passable(climb) {
                            np = climb;
                            nh = up;
                            nup = [-h[0], -h[1], -h[2]];
                        } else {
                            ev |= event::BLOCKED;
                            let side = cross(up, h);
                            nh = if self.passable(add(p, side, 1.0)) { side } else if self.passable(add(p, side, -1.0)) { [-side[0], -side[1], -side[2]] } else { [-h[0], -h[1], -h[2]] };
                        }
                    }
                }
            }
            self.set_body(a, np, nh, nup);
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
                } else if ants.carrying[a] == carry::FOOD {
                    activity::NURSING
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
                activity::NURSING => job::CARRYING,
                _ => job::SEARCHING,
            };
        }
        self.tick += 1;
        if self.tick % PHER_EVERY == 0 {
            let k = PHER_KEEP.powi(PHER_EVERY as i32);
            for v in &mut self.pheromone {
                if *v != 0.0 {
                    *v = if *v < 0.01 { 0.0 } else { *v * k };
                }
            }
        }
    }

    /// Ants pass through the entrance hole: a surface ant at the centre of the nest that is not
    /// carrying food walks in (while there is room), and an underground ant at the top of the
    /// shaft climbs out, holding whatever it holds. Coming through the hole puts an ant just
    /// past it; it can pass again once it has moved away.
    pub fn exchange(&mut self, w: &World, ants: &mut Ants, queen: &mut Option<Queen>) {
        let Some(nest) = w.nests.first() else { return };
        let (hx, hy) = (nest.x, nest.y);
        let exit = self.exit();
        let mut down = (0..ants.count).filter(|&a| ants.underground[a] != 0 && ants.alive[a] != 0).count();
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            if ants.underground[a] != 0 {
                let (p, _, _) = self.body(a);
                let t = add(p, exit, -1.0);
                let d = dot(t, t).sqrt();
                // An ant that picked up soil right at the entrance may leave with it at once.
                if self.settling && ants.carrying[a] == carry::SOIL {
                    self.lock[a] = 0;
                }
                if self.lock[a] != 0 {
                    if d > EXIT_RADIUS * 1.5 {
                        self.lock[a] = 0;
                    }
                    continue;
                }
                if d < EXIT_RADIUS {
                    // Food stays at the store as it climbs out past it.
                    if ants.carrying[a] == carry::FOOD {
                        if let Some(q) = queen {
                            q.put_back();
                        }
                        ants.carrying[a] = carry::NONE;
                    }
                    let th = self.rng.range(-core::f64::consts::PI, core::f64::consts::PI) as f32;
                    ants.underground[a] = 0;
                    ants.x[a] = hx + libm::cosf(th) * 0.3;
                    ants.y[a] = hy + libm::sinf(th) * 0.3;
                    ants.heading[a] = th;
                    self.lock[a] = 1;
                    down -= 1;
                    let c = Self::cell(p).unwrap_or(0);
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
                    let p = [exit[0] + (self.rng.next_f32() - 0.5) * 0.8, 0.6, exit[2] + (self.rng.next_f32() - 0.5) * 0.8];
                    let th = self.rng.range(-core::f64::consts::PI, core::f64::consts::PI) as f32;
                    // Head first down the shaft, feet on its wall.
                    self.set_body(a, p, [0.0, 1.0, 0.0], [libm::cosf(th), 0.0, libm::sinf(th)]);
                    self.activity[a] = activity::EXPLORING;
                    self.hold[a] = 0;
                    self.lock[a] = 1;
                    down += 1;
                    self.stats.went_down += 1;
                    let c = Self::cell(p).unwrap_or(0);
                    self.log(a, log::WENT_DOWN, c);
                }
            }
        }
        self.stats.underground_now = down as u32;
        // The surface along the line through the entrance, for the side view.
        for c in 0..W {
            let wx = hx + (c as f32 + 0.5 - self.entrance_x as f32) * CELL;
            self.mound[c] = match w.cell_at(wx, hy) {
                Some(i) if w.material_type[i] == material::SOIL => f32::from(w.material_count[i]),
                _ => 0.0,
            };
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
