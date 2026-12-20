//! Food growing back, and patches that move.

use crate::common::rng::{Rng, derive_seed};

use super::Simulation;

impl Simulation {
    /// Food grows back around its patches, never past a patch's starting amount.
    pub(super) fn regrow_food(&mut self) {
        if self.world.food_moves && self.tick % 50 == 0 {
            self.move_empty_patches();
        }
        let w = &mut self.world;
        if w.food_regrow <= 0.0 || w.food_patches.is_empty() {
            return;
        }
        w.food_regrow_acc += w.food_regrow;
        while w.food_regrow_acc >= 1.0 {
            w.food_regrow_acc -= 1.0;
            let p = w.food_patches[self.rng.int(w.food_patches.len())];
            let r = (p.spread * 3.0).ceil() as i32;
            let (cx, cy) = (p.x as i32, p.y as i32);
            let mut have = 0u32;
            for y in (cy - r).max(0)..=(cy + r).min(w.height as i32 - 1) {
                for x in (cx - r).max(0)..=(cx + r).min(w.width as i32 - 1) {
                    have += u32::from(w.food[y as usize * w.width + x as usize]);
                }
            }
            if have >= p.capacity {
                continue;
            }
            let x = p.x + self.rng.normal() as f32 * p.spread;
            let y = p.y + self.rng.normal() as f32 * p.spread;
            if let Some(c) = w.cell_at(x, y) {
                if w.wall[c] == 0 && w.nest[c] == 0 && w.water[c] <= crate::common::constants::WADE_DEPTH && w.food[c] < crate::common::constants::MAX_FOOD_PER_CELL {
                    w.food[c] += 1;
                }
            }
        }
    }

    /// A patch eaten bare is gone for good; another appears somewhere else.
    fn move_empty_patches(&mut self) {
        let w = &mut self.world;
        for i in 0..w.food_patches.len() {
            let p = w.food_patches[i];
            let r = (p.spread * 4.0).ceil() as i32;
            let (cx, cy) = (p.x as i32, p.y as i32);
            let left = ((cy - r).max(0)..=(cy + r).min(w.height as i32 - 1))
                .any(|y| ((cx - r).max(0)..=(cx + r).min(w.width as i32 - 1)).any(|x| w.food[y as usize * w.width + x as usize] != 0));
            if !left {
                self.patch_moves += 1;
                let mut rng = Rng::new(derive_seed(self.seed, &[80, self.patch_moves]));
                crate::environment::worldgen::place_patch(w, &mut rng, i);
            }
        }
    }
}
