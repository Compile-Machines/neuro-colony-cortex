//! Fill each ant's senses from what is around it.

use crate::common::constants::{MAX_STACK, WADE_DEPTH, carry};
use crate::environment::world::World;

use super::{ANT_SIDES, Ants, BUMPED, FEELER_ANGLE, FOOD_SIDES, MATERIAL_SIDES, N_INPUTS, OBSTACLE, RECENT_FOOD, event, wrap_angle};

/// "Recent food" left after one tick (it halves in about 14 simulated seconds).
const RECENT_FOOD_DECAY: f32 = 0.995;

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
