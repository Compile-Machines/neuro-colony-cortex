use crate::common::constants::PERMEABILITY;

#[derive(Clone, Debug)]
pub struct NestSite {
    /// 1-based, matches values in `World::nest`.
    pub id: u8,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
}

/// The world grid, stored as flat arrays (index = y * width + x).
#[derive(Clone)]
pub struct World {
    pub width: usize,
    pub height: usize,
    pub size: usize,
    /// Ground height. Water flows from high to low surface level.
    pub elevation: Vec<f32>,
    /// 1 = permanent wall.
    pub wall: Vec<u8>,
    /// 0 = no nest, otherwise the nest id.
    pub nest: Vec<u8>,
    pub nests: Vec<NestSite>,
    /// Food units per cell.
    pub food: Vec<u8>,
    /// Movable building material and how many units are stacked.
    pub material_type: Vec<u8>,
    pub material_count: Vec<u8>,
    /// Water depth.
    pub water: Vec<f32>,
    /// Trail pheromone laid by ants.
    pub pheromone: Vec<f32>,
    /// Smell spreading from food.
    pub scent: Vec<f32>,
    /// Cells that add water each tick (top of a stream).
    pub water_sources: Vec<u32>,
    pub water_source_rate: f32,
    /// Cells where water leaves the map (bottom of a stream).
    pub water_drain: Vec<u8>,
    /// Bumped whenever walls change (sandbox edits), so views know to redraw them.
    pub static_version: u32,
    /// Where food grows back, and how fast (units per tick, fractional).
    pub food_patches: Vec<FoodPatch>,
    pub food_regrow: f32,
    /// Patches eaten bare turn up somewhere else; new ones keep this far from the nest, and to
    /// the right of `food_from_x` (past a barrier).
    pub food_moves: bool,
    pub food_min_distance: f32,
    pub food_from_x: f32,
    pub food_regrow_acc: f32,
    // Scratch buffers reused every tick.
    pub scratch_water: Vec<f32>,
    pub scratch_flux: Vec<f32>,
    pub scratch_field: Vec<f32>,
}

/// A place food grows. `capacity` is how much food it holds when full.
#[derive(Clone, Copy, Debug)]
pub struct FoodPatch {
    pub x: f32,
    pub y: f32,
    pub spread: f32,
    pub capacity: u32,
}

impl World {
    pub fn new(width: usize, height: usize) -> Self {
        let size = width * height;
        Self {
            width,
            height,
            size,
            elevation: vec![0.0; size],
            wall: vec![0; size],
            nest: vec![0; size],
            nests: Vec::new(),
            food: vec![0; size],
            material_type: vec![0; size],
            material_count: vec![0; size],
            water: vec![0.0; size],
            pheromone: vec![0.0; size],
            scent: vec![0.0; size],
            water_sources: Vec::new(),
            water_source_rate: 0.0,
            water_drain: vec![0; size],
            static_version: 0,
            food_patches: Vec::new(),
            food_regrow: 0.0,
            food_moves: false,
            food_min_distance: 0.0,
            food_from_x: 0.0,
            food_regrow_acc: 0.0,
            scratch_water: vec![0.0; size],
            scratch_flux: vec![0.0; size * 4],
            scratch_field: vec![0.0; size],
        }
    }

    /// Cell index for a continuous position, or None outside the map.
    #[inline]
    pub fn cell_at(&self, x: f32, y: f32) -> Option<usize> {
        if !(x >= 0.0 && y >= 0.0) {
            return None;
        }
        let (cx, cy) = (x as usize, y as usize);
        if cx >= self.width || cy >= self.height { None } else { Some(cy * self.width + cx) }
    }
}

/// How easily water passes cell i (0 = sealed, 1 = open).
#[inline]
pub fn permeability(wall: &[u8], material_type: &[u8], material_count: &[u8], i: usize) -> f32 {
    if wall[i] != 0 {
        return 0.0;
    }
    let c = material_count[i] as usize;
    if c == 0 { 1.0 } else { PERMEABILITY[material_type[i] as usize][c.min(3)] }
}

/// Let soil just dropped on cell `c` slide downhill while it stands more than SOIL_REPOSE
/// pellets above a neighbouring cell (physics: loose soil cannot hold a steeper slope).
/// It never slides into walls, the nest, or onto other materials. Deterministic.
pub fn settle_soil(w: &mut World, mut c: usize) {
    use crate::common::constants::{SOIL_REPOSE, material, max_stack};
    for _ in 0..16 {
        let (x, y) = ((c % w.width) as i32, (c / w.width) as i32);
        let here = w.material_count[c];
        let mut best: Option<(usize, u8)> = None;
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w.width as i32 || ny >= w.height as i32 {
                continue;
            }
            let n = ny as usize * w.width + nx as usize;
            let k = w.material_count[n];
            if w.wall[n] != 0 || w.nest[n] != 0 || (k != 0 && w.material_type[n] != material::SOIL) || k >= max_stack(material::SOIL) {
                continue;
            }
            if here > k + SOIL_REPOSE && best.is_none_or(|(_, b)| k < b) {
                best = Some((n, k));
            }
        }
        let Some((n, _)) = best else { return };
        w.material_count[c] -= 1;
        if w.material_count[c] == 0 {
            w.material_type[c] = material::NONE;
        }
        w.material_type[n] = material::SOIL;
        w.material_count[n] += 1;
        c = n;
    }
}

pub fn sum(a: &[f32]) -> f64 {
    a.iter().map(|&v| f64::from(v)).sum()
}
