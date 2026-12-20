//! Food patches that move when eaten bare.

use crate::common::constants::{MAX_FOOD_PER_CELL, WADE_DEPTH};
use crate::common::rng::Rng;
use crate::environment::world::World;

/// Put food patch `i` somewhere new, with a full load of food.
pub fn place_patch(w: &mut World, rng: &mut Rng, i: usize) {
    let (nx, ny) = (w.nests[0].x, w.nests[0].y);
    let open = |w: &World, x: f32, y: f32| w.cell_at(x, y).filter(|&c| w.wall[c] == 0 && w.nest[c] == 0 && w.water[c] <= WADE_DEPTH);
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
