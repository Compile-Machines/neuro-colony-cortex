//! Builds a world from plain data. Lessons (later stages) change these fields;
//! nothing here knows about a particular task such as dam building.
//! Positions are fractions of the map (0..1).

use serde::{Deserialize, Serialize};

use crate::common::constants::{MAX_FOOD_PER_CELL, material};
use crate::common::rng::Rng;
use crate::environment::world::{FoodPatch, NestSite, World};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Terrain {
    pub roughness: f64,
    pub slope: f64,
    /// Height of broad hills and valleys (0 = none). Rain runs off them into the low ground.
    #[serde(default)]
    pub hills: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NestConfig {
    pub x: f64,
    pub y: f64,
    pub radius: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FoodConfig {
    pub clusters: u32,
    pub per_cluster: u32,
    pub spread: f64,
    pub min_nest_distance: f64,
    /// New food units per simulated minute, appearing around the food patches (0 = never).
    /// A patch never grows back past its starting amount.
    #[serde(default)]
    pub regrow_per_minute: f64,
    /// A patch that is eaten bare is gone, and a new one appears somewhere else.
    #[serde(default)]
    pub moves: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BarrierKind {
    #[default]
    None,
    Wall,
    Water,
}

/// A line right across the map between the nest and all the food, with a few gaps to get through.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Barrier {
    pub kind: BarrierKind,
    pub x: f64,
    pub thickness: f64,
    pub gaps: u32,
    pub gap_width: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamConfig {
    pub enabled: bool,
    pub x: f64,
    pub width: f64,
    pub depth: f64,
    /// Water added per source cell per tick.
    pub flow: f64,
    pub meander: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PondConfig {
    pub enabled: bool,
    pub x: f64,
    pub y: f64,
    pub radius: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldConfig {
    pub width: usize,
    pub height: usize,
    pub terrain: Terrain,
    pub nest: NestConfig,
    pub food: FoodConfig,
    pub twigs: u32,
    pub pebbles: u32,
    pub walls: u32,
    pub stream: StreamConfig,
    pub pond: PondConfig,
    #[serde(default)]
    pub barrier: Barrier,
}

impl WorldConfig {
    /// Open field with food clusters, scattered material, a few walls and a pond.
    pub fn foraging() -> Self {
        Self {
            width: 128,
            height: 96,
            terrain: Terrain { roughness: 0.25, slope: 0.0, hills: 0.0 },
            nest: NestConfig { x: 0.3, y: 0.5, radius: 3 },
            food: FoodConfig { clusters: 5, per_cluster: 40, spread: 3.0, min_nest_distance: 18.0, regrow_per_minute: 90.0, moves: false },
            twigs: 60,
            pebbles: 60,
            walls: 6,
            stream: StreamConfig { enabled: false, x: 0.65, width: 5.0, depth: 0.6, flow: 0.012, meander: 4.0 },
            pond: PondConfig { enabled: true, x: 0.75, y: 0.25, radius: 7.0 },
            barrier: Barrier::default(),
        }
    }

    /// All the food lies behind a long wall with two gaps, in different places every time.
    pub fn walled() -> Self {
        let mut w = Self::foraging();
        w.pond.enabled = false;
        w.barrier = Barrier { kind: BarrierKind::Wall, x: 0.48, thickness: 2.0, gaps: 2, gap_width: 9.0 };
        w
    }

    /// All the food lies across deep water, with two dry crossings.
    pub fn river() -> Self {
        let mut w = Self::foraging();
        w.pond.enabled = false;
        w.terrain.roughness = 0.05;
        w.barrier = Barrier { kind: BarrierKind::Water, x: 0.48, thickness: 6.0, gaps: 2, gap_width: 9.0 };
        w
    }

    /// Few patches; each is eaten bare once, then food is somewhere else.
    pub fn scarce() -> Self {
        let mut w = Self::foraging();
        w.food = FoodConfig { clusters: 3, per_cluster: 80, spread: 3.0, min_nest_distance: 18.0, regrow_per_minute: 0.0, moves: true };
        w
    }

    /// Steep valley with a stream running top to bottom and plenty of loose material.
    /// The water model moves water in proportion to height difference, so the
    /// valley must be steep enough for the channel to carry the inflow.
    pub fn stream() -> Self {
        Self {
            width: 128,
            height: 96,
            terrain: Terrain { roughness: 0.2, slope: 4.0, hills: 0.0 },
            nest: NestConfig { x: 0.22, y: 0.5, radius: 3 },
            food: FoodConfig { clusters: 3, per_cluster: 30, spread: 3.0, min_nest_distance: 16.0, regrow_per_minute: 15.0, moves: false },
            twigs: 220,
            pebbles: 220,
            walls: 0,
            stream: StreamConfig { enabled: true, x: 0.62, width: 5.0, depth: 0.6, flow: 0.012, meander: 4.0 },
            pond: PondConfig { enabled: false, x: 0.5, y: 0.5, radius: 6.0 },
            barrier: Barrier::default(),
        }
    }
}

impl WorldConfig {
    /// Large wild landscape: broad hills and valleys, a stream, a pond, many food patches and
    /// plenty of loose material. Four times the area of the other presets.
    pub fn wild() -> Self {
        Self {
            width: 256,
            height: 192,
            terrain: Terrain { roughness: 0.3, slope: 1.5, hills: 2.2 },
            nest: NestConfig { x: 0.32, y: 0.48, radius: 3 },
            food: FoodConfig { clusters: 14, per_cluster: 40, spread: 3.5, min_nest_distance: 20.0, regrow_per_minute: 160.0, moves: false },
            twigs: 300,
            pebbles: 260,
            walls: 0,
            stream: StreamConfig { enabled: true, x: 0.7, width: 5.0, depth: 0.7, flow: 0.012, meander: 9.0 },
            pond: PondConfig { enabled: true, x: 0.5, y: 0.8, radius: 10.0 },
            barrier: Barrier::default(),
        }
    }
}

#[derive(Serialize)]
pub struct Preset {
    pub id: &'static str,
    pub label: &'static str,
    pub config: WorldConfig,
}

pub fn presets() -> Vec<Preset> {
    vec![
        Preset { id: "wild", label: "Wild valley (large, hills, stream, pond)", config: WorldConfig::wild() },
        Preset { id: "foraging", label: "Open field (food, pond)", config: WorldConfig::foraging() },
        Preset { id: "walled", label: "Behind the wall (food past two gaps)", config: WorldConfig::walled() },
        Preset { id: "river", label: "Across the water (two crossings)", config: WorldConfig::river() },
        Preset { id: "scarce", label: "Food runs out (and turns up elsewhere)", config: WorldConfig::scarce() },
        Preset { id: "stream", label: "Stream valley (water, material)", config: WorldConfig::stream() },
    ]
}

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

/// Put food patch `i` somewhere new, with a full load of food.
pub fn place_patch(w: &mut World, rng: &mut Rng, i: usize) {
    let (nx, ny) = (w.nests[0].x, w.nests[0].y);
    let open = |w: &World, x: f32, y: f32| w.cell_at(x, y).filter(|&c| w.wall[c] == 0 && w.nest[c] == 0 && w.water[c] <= crate::common::constants::WADE_DEPTH);
    for _ in 0..50 {
        let x = rng.range(f64::from(w.food_from_x).max(4.0), w.width as f64 - 4.0) as f32;
        let y = rng.range(4.0, w.height as f64 - 4.0) as f32;
        w.food_patches[i].x = x;
        w.food_patches[i].y = y;
        if libm::hypotf(x - nx, y - ny) >= w.food_min_distance && open(w, x, y).is_some() {
            break;
        }
    }
    let p = w.food_patches[i];
    for _ in 0..p.capacity {
        let (x, y) = (p.x + rng.normal() as f32 * p.spread, p.y + rng.normal() as f32 * p.spread);
        if let Some(c) = open(w, x, y).filter(|&c| w.food[c] < MAX_FOOD_PER_CELL) {
            w.food[c] += 1;
        }
    }
}

pub fn generate_world(cfg: &WorldConfig, seed: u32) -> World {
    let mut rng = Rng::new(seed);
    let (w, h) = (cfg.width.clamp(16, 512), cfg.height.clamp(16, 512));
    let mut world = World::new(w, h);

    // Terrain: noise plus an optional north-to-south slope (high at the top).
    let n1 = value_noise(&mut rng, w, h, 16.0);
    let n2 = value_noise(&mut rng, w, h, 6.0);
    // Broad hills, drawn only when asked for, so existing worlds stay exactly as they were.
    let n3 = if cfg.terrain.hills > 0.0 { value_noise(&mut rng, w, h, 56.0) } else { vec![0.0; w * h] };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            world.elevation[i] = ((n1[i] * 0.75 + n2[i] * 0.25) * cfg.terrain.roughness
                + n3[i] * cfg.terrain.hills
                + cfg.terrain.slope * (1.0 - y as f64 / (h - 1) as f64)) as f32;
        }
    }

    // Stream: a carved, meandering channel; source along the top row, drain along the bottom.
    let mut channel = vec![0u8; w * h];
    if cfg.stream.enabled {
        let phase = rng.range(0.0, core::f64::consts::TAU);
        let half = cfg.stream.width / 2.0;
        for y in 0..h {
            let cx = cfg.stream.x * w as f64 + libm::sin(y as f64 * 0.07 + phase) * cfg.stream.meander;
            for x in 0..w {
                let dist = (x as f64 + 0.5 - cx).abs();
                let i = y * w + x;
                if dist <= half {
                    channel[i] = 1;
                    world.elevation[i] -= cfg.stream.depth as f32;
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
        world.water_source_rate = cfg.stream.flow as f32;
    }

    // Pond: a hollow pre-filled with still water.
    let mut pond = vec![0u8; w * h];
    if cfg.pond.enabled {
        let (px, py, r) = (cfg.pond.x * w as f64, cfg.pond.y * h as f64, cfg.pond.radius);
        for y in 0..h {
            for x in 0..w {
                let d = libm::hypot(x as f64 + 0.5 - px, y as f64 + 0.5 - py);
                if d < r {
                    let i = y * w + x;
                    let depth = 0.5 * (1.0 - d / r);
                    world.elevation[i] -= depth as f32;
                    world.water[i] = (depth * 0.9) as f32;
                    pond[i] = 1;
                }
            }
        }
    }

    // Barrier: a wall or a water-filled trench from top to bottom, with gaps.
    let b = &cfg.barrier;
    if b.kind != BarrierKind::None {
        let x0 = b.x * w as f64;
        // One gap somewhere in each equal part of the height.
        let part = h as f64 / f64::from(b.gaps.max(1));
        let gaps: Vec<f64> = (0..b.gaps).map(|g| part * f64::from(g) + rng.range(b.gap_width / 2.0 + 1.0, part - b.gap_width / 2.0 - 1.0)).collect();
        for y in 0..h {
            if gaps.iter().any(|g| (y as f64 + 0.5 - g).abs() < b.gap_width / 2.0) {
                continue;
            }
            for x in (x0 as usize)..((x0 + b.thickness) as usize).min(w) {
                let i = y * w + x;
                if b.kind == BarrierKind::Wall {
                    world.wall[i] = 1;
                } else {
                    world.elevation[i] = -1.2;
                    world.water[i] = 1.0;
                    pond[i] = 1;
                }
            }
        }
        world.food_from_x = (x0 + b.thickness + 6.0) as f32;
    }
    world.food_moves = cfg.food.moves;
    world.food_min_distance = cfg.food.min_nest_distance as f32;

    // Nest.
    let nx = (cfg.nest.x * w as f64) as i32;
    let ny = (cfg.nest.y * h as f64) as i32;
    let nr = cfg.nest.radius.max(1);
    world.nests.push(NestSite { id: 1, x: nx as f32 + 0.5, y: ny as f32 + 0.5, radius: nr as f32 });
    for y in (ny - nr)..=(ny + nr) {
        for x in (nx - nr)..=(nx + nr) {
            if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                continue;
            }
            if libm::hypot(f64::from(x - nx), f64::from(y - ny)) <= f64::from(nr) {
                world.nest[y as usize * w + x as usize] = 1;
            }
        }
    }
    let near_nest = |x: i32, y: i32, extra: f64| libm::hypot(f64::from(x - nx), f64::from(y - ny)) < f64::from(nr) + extra;

    // Walls: short straight segments, kept away from nest and water.
    for _ in 0..cfg.walls {
        let horizontal = rng.chance(0.5);
        let len = 6 + rng.int(10);
        let (sx, sy) = (rng.int(w), rng.int(h));
        for t in 0..len {
            let (x, y) = if horizontal { (sx + t, sy) } else { (sx, sy + t) };
            if x >= w || y >= h {
                break;
            }
            let i = y * w + x;
            if channel[i] != 0 || pond[i] != 0 || near_nest(x as i32, y as i32, 6.0) {
                continue;
            }
            world.wall[i] = 1;
        }
    }

    let blocked = |world: &World, i: usize| channel[i] != 0 || pond[i] != 0 || world.wall[i] != 0 || world.nest[i] != 0;

    // Food clusters, away from the nest.
    world.food_regrow = (cfg.food.regrow_per_minute / (60.0 * f64::from(crate::common::constants::TICKS_PER_SECOND))) as f32;
    for _ in 0..cfg.food.clusters {
        let (mut cx, mut cy) = (0.0, 0.0);
        for _ in 0..50 {
            cx = rng.range(f64::from(world.food_from_x).max(4.0), w as f64 - 4.0);
            cy = rng.range(4.0, h as f64 - 4.0);
            let far = libm::hypot(cx - f64::from(nx), cy - f64::from(ny)) >= cfg.food.min_nest_distance;
            if far && !blocked(&world, cy as usize * w + cx as usize) {
                break;
            }
        }
        world.food_patches.push(FoodPatch { x: cx as f32, y: cy as f32, spread: cfg.food.spread as f32, capacity: cfg.food.per_cluster });
        for _ in 0..cfg.food.per_cluster {
            let x = libm::floor(cx + rng.normal() * cfg.food.spread);
            let y = libm::floor(cy + rng.normal() * cfg.food.spread);
            if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                continue;
            }
            let i = y as usize * w + x as usize;
            if blocked(&world, i) || world.food[i] >= MAX_FOOD_PER_CELL {
                continue;
            }
            world.food[i] += 1;
        }
    }

    // Loose building material scattered on dry, open ground.
    for (kind, count) in [(material::TWIG, cfg.twigs), (material::PEBBLE, cfg.pebbles)] {
        let mut placed = 0;
        let mut tries = 0;
        while placed < count && tries < count * 20 {
            tries += 1;
            let i = rng.int(w * h);
            if blocked(&world, i) || world.food[i] != 0 || world.material_count[i] != 0 {
                continue;
            }
            world.material_type[i] = kind;
            world.material_count[i] = 1;
            placed += 1;
        }
    }

    world
}
