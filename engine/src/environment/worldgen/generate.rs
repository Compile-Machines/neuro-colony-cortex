//! Build a world from its description and a seed.

use crate::common::constants::{MAX_FOOD_PER_CELL, TICKS_PER_SECOND, material};
use crate::common::rng::Rng;
use crate::environment::world::{FoodPatch, NestSite, World};

use super::{BarrierKind, WorldConfig};

/// Smooth random terrain: bilinear interpolation of a coarse random grid.
fn value_noise(rng: &mut Rng, w: usize, h: usize, cell: f64) -> Vec<f64> {
    let gw = (w as f64 / cell).ceil() as usize + 2;
    let gh = (h as f64 / cell).ceil() as usize + 2;
    let g: Vec<f64> = (0..gw * gh).map(|_| rng.next_f64()).collect();
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 / cell, y as f64 / cell);
            let (x0, y0) = (fx as usize, fy as usize);
            let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
            let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
            let a = g[y0 * gw + x0];
            let b = g[y0 * gw + x0 + 1];
            let c = g[(y0 + 1) * gw + x0];
            let d = g[(y0 + 1) * gw + x0 + 1];
            out[y * w + x] = a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
        }
    }
    out
}

pub fn generate_world(cfg: &WorldConfig, seed: u32) -> World {
    let (w, h) = (cfg.width.clamp(16, 512), cfg.height.clamp(16, 512));
    let mut b = Builder { cfg, w, h, rng: Rng::new(seed), world: World::new(w, h), channel: vec![0; w * h], pond: vec![0; w * h], nest: (0, 0, 0) };
    // The order matters: every step draws from the same random numbers.
    b.terrain();
    b.stream();
    b.still_water();
    b.barrier();
    b.nest();
    b.walls();
    b.food();
    b.material();
    b.world
}

/// A world under construction: one method per thing that is put into it.
struct Builder<'a> {
    cfg: &'a WorldConfig,
    w: usize,
    h: usize,
    rng: Rng,
    world: World,
    /// Cells of the stream, and of still water.
    channel: Vec<u8>,
    pond: Vec<u8>,
    /// Nest cell (x, y) and radius.
    nest: (i32, i32, i32),
}

impl Builder<'_> {
    /// Noise plus an optional north-to-south slope (high at the top).
    fn terrain(&mut self) {
        let (w, h, t) = (self.w, self.h, &self.cfg.terrain);
        let n1 = value_noise(&mut self.rng, w, h, 16.0);
        let n2 = value_noise(&mut self.rng, w, h, 6.0);
        // Broad hills, drawn only when asked for, so existing worlds stay exactly as they were.
        let n3 = if t.hills > 0.0 { value_noise(&mut self.rng, w, h, 56.0) } else { vec![0.0; w * h] };
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                self.world.elevation[i] = ((n1[i] * 0.75 + n2[i] * 0.25) * t.roughness
                    + n3[i] * t.hills
                    + t.slope * (1.0 - y as f64 / (h - 1) as f64)) as f32;
            }
        }
    }

    /// A carved, meandering channel; source along the top row, drain along the bottom.
    pub(super) fn stream(&mut self) {
        let (w, h, s) = (self.w, self.h, &self.cfg.stream);
        if !s.enabled {
            return;
        }
        let phase = self.rng.range(0.0, core::f64::consts::TAU);
        let half = s.width / 2.0;
        let world = &mut self.world;
        for y in 0..h {
            let cx = s.x * w as f64 + libm::sin(y as f64 * 0.07 + phase) * s.meander;
            for x in 0..w {
                let dist = (x as f64 + 0.5 - cx).abs();
                let i = y * w + x;
                if dist <= half {
                    self.channel[i] = 1;
                    world.elevation[i] -= s.depth as f32;
                    if y == 0 {
                        world.water_sources.push(i as u32);
                    }
                    if y == h - 1 {
                        world.water_drain[i] = 1;
                    }
                } else if dist <= half + 3.0 {
                    // Banks rise a little so water stays in the channel until blocked.
                    world.elevation[i] += (0.3 * (1.0 - (dist - half) / 3.0)) as f32;
                }
            }
        }
        world.water_source_rate = s.flow as f32;
    }

    /// The pond: a hollow pre-filled with still water.
    fn still_water(&mut self) {
        let (w, h, p) = (self.w, self.h, &self.cfg.pond);
        if !p.enabled {
            return;
        }
        let (px, py, r) = (p.x * w as f64, p.y * h as f64, p.radius);
        for y in 0..h {
            for x in 0..w {
                let d = libm::hypot(x as f64 + 0.5 - px, y as f64 + 0.5 - py);
                if d < r {
                    let i = y * w + x;
                    let depth = 0.5 * (1.0 - d / r);
                    self.world.elevation[i] -= depth as f32;
                    self.world.water[i] = (depth * 0.9) as f32;
                    self.pond[i] = 1;
                }
            }
        }
    }

    /// A wall or a water-filled trench from top to bottom, with gaps.
    fn barrier(&mut self) {
        let (w, h, b) = (self.w, self.h, &self.cfg.barrier);
        if b.kind == BarrierKind::None {
            return;
        }
        let x0 = b.x * w as f64;
        // One gap somewhere in each equal part of the height.
        let part = h as f64 / f64::from(b.gaps.max(1));
        let rng = &mut self.rng;
        let gaps: Vec<f64> = (0..b.gaps).map(|g| part * f64::from(g) + rng.range(b.gap_width / 2.0 + 1.0, part - b.gap_width / 2.0 - 1.0)).collect();
        for y in 0..h {
            if gaps.iter().any(|g| (y as f64 + 0.5 - g).abs() < b.gap_width / 2.0) {
                continue;
            }
            for x in (x0 as usize)..((x0 + b.thickness) as usize).min(w) {
                let i = y * w + x;
                if b.kind == BarrierKind::Wall {
                    self.world.wall[i] = 1;
                } else {
                    self.world.elevation[i] = -1.2;
                    self.world.water[i] = 1.0;
                    self.pond[i] = 1;
                }
            }
        }
        self.world.food_from_x = (x0 + b.thickness + 6.0) as f32;
    }

    fn nest(&mut self) {
        let (w, h, n) = (self.w, self.h, &self.cfg.nest);
        let nx = (n.x * w as f64) as i32;
        let ny = (n.y * h as f64) as i32;
        let nr = n.radius.max(1);
        self.nest = (nx, ny, nr);
        self.world.nests.push(NestSite { id: 1, x: nx as f32 + 0.5, y: ny as f32 + 0.5, radius: nr as f32 });
        for y in (ny - nr)..=(ny + nr) {
            for x in (nx - nr)..=(nx + nr) {
                if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                    continue;
                }
                if libm::hypot(f64::from(x - nx), f64::from(y - ny)) <= f64::from(nr) {
                    self.world.nest[y as usize * w + x as usize] = 1;
                }
            }
        }
    }

    fn near_nest(&self, x: i32, y: i32, extra: f64) -> bool {
        let (nx, ny, nr) = self.nest;
        libm::hypot(f64::from(x - nx), f64::from(y - ny)) < f64::from(nr) + extra
    }

    /// Short straight walls, kept away from nest and water.
    fn walls(&mut self) {
        let (w, h) = (self.w, self.h);
        for _ in 0..self.cfg.walls {
            let horizontal = self.rng.chance(0.5);
            let len = 6 + self.rng.int(10);
            let (sx, sy) = (self.rng.int(w), self.rng.int(h));
            for t in 0..len {
                let (x, y) = if horizontal { (sx + t, sy) } else { (sx, sy + t) };
                if x >= w || y >= h {
                    break;
                }
                let i = y * w + x;
                if self.channel[i] != 0 || self.pond[i] != 0 || self.near_nest(x as i32, y as i32, 6.0) {
                    continue;
                }
                self.world.wall[i] = 1;
            }
        }
    }

    /// Whether cell `i` is water, wall or nest.
    fn blocked(&self, i: usize) -> bool {
        self.channel[i] != 0 || self.pond[i] != 0 || self.world.wall[i] != 0 || self.world.nest[i] != 0
    }

    /// Food clusters, away from the nest.
    fn food(&mut self) {
        let (w, h, f) = (self.w, self.h, &self.cfg.food);
        let (nx, ny, _) = self.nest;
        self.world.food_moves = f.moves;
        self.world.food_min_distance = f.min_nest_distance as f32;
        self.world.food_regrow = (f.regrow_per_minute / (60.0 * f64::from(TICKS_PER_SECOND))) as f32;
        for _ in 0..f.clusters {
            let (mut cx, mut cy) = (0.0, 0.0);
            for _ in 0..50 {
                cx = self.rng.range(f64::from(self.world.food_from_x).max(4.0), w as f64 - 4.0);
                cy = self.rng.range(4.0, h as f64 - 4.0);
                let far = libm::hypot(cx - f64::from(nx), cy - f64::from(ny)) >= f.min_nest_distance;
                if far && !self.blocked(cy as usize * w + cx as usize) {
                    break;
                }
            }
            self.world.food_patches.push(FoodPatch { x: cx as f32, y: cy as f32, spread: f.spread as f32, capacity: f.per_cluster });
            for _ in 0..f.per_cluster {
                let x = libm::floor(cx + self.rng.normal() * f.spread);
                let y = libm::floor(cy + self.rng.normal() * f.spread);
                if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                    continue;
                }
                let i = y as usize * w + x as usize;
                if self.blocked(i) || self.world.food[i] >= MAX_FOOD_PER_CELL {
                    continue;
                }
                self.world.food[i] += 1;
            }
        }
    }

    /// Loose building material scattered on dry, open ground.
    fn material(&mut self) {
        for (kind, count) in [(material::TWIG, self.cfg.twigs), (material::PEBBLE, self.cfg.pebbles)] {
            let mut placed = 0;
            let mut tries = 0;
            while placed < count && tries < count * 20 {
                tries += 1;
                let i = self.rng.int(self.w * self.h);
                if self.blocked(i) || self.world.food[i] != 0 || self.world.material_count[i] != 0 {
                    continue;
                }
                self.world.material_type[i] = kind;
                self.world.material_count[i] = 1;
                placed += 1;
            }
        }
    }
}
