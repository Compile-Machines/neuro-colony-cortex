//! A fresh nest, and newborns joining it.

use crate::colony::ants::Ants;
use crate::common::rng::Rng;

use super::{CELLS, D, Event, L, ROCK, Stats, Underground, V3, W, activity, dot, idx, log};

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
}
