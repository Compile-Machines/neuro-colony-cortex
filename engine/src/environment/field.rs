//! Spreading, fading fields: trail pheromone and food scent.

use crate::environment::world::World;

#[derive(Clone, Copy, Debug)]
pub struct FieldParams {
    /// Fraction of a cell's value that spreads to its neighbours each tick (0..1).
    pub diffusion: f32,
    /// Fraction lost each tick.
    pub evaporation: f32,
}

pub const DEFAULT_PHEROMONE: FieldParams = FieldParams { diffusion: 0.08, evaporation: 0.012 };
pub const DEFAULT_SCENT: FieldParams = FieldParams { diffusion: 0.5, evaporation: 0.06 };
/// Scent released per food unit per tick.
pub const SCENT_EMIT: f32 = 0.08;
/// Values below this are cleared (keeps fields sparse and fast).
const CUTOFF: f32 = 1e-4;

/// Each cell hands diffusion/4 of its value to each open neighbour. Walls and the
/// map edge take nothing, so with evaporation = 0 the total is conserved.
pub fn diffuse(field: &mut [f32], next: &mut [f32], wall: &[u8], width: usize, height: usize, p: &FieldParams) {
    let share = p.diffusion / 4.0;
    let keep = 1.0 - p.evaporation;
    next.fill(0.0);
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let v = field[i];
            if v == 0.0 || wall[i] != 0 {
                continue;
            }
            let s = v * share;
            let mut given = 0.0;
            if x > 0 && wall[i - 1] == 0 { next[i - 1] += s; given += s; }
            if x + 1 < width && wall[i + 1] == 0 { next[i + 1] += s; given += s; }
            if y > 0 && wall[i - width] == 0 { next[i - width] += s; given += s; }
            if y + 1 < height && wall[i + width] == 0 { next[i + width] += s; given += s; }
            next[i] += v - given;
        }
    }
    for (f, &n) in field.iter_mut().zip(next.iter()) {
        let v = n * keep;
        *f = if v < CUTOFF { 0.0 } else { v };
    }
}

pub fn step_pheromone(w: &mut World, p: &FieldParams) {
    diffuse(&mut w.pheromone, &mut w.scratch_field, &w.wall, w.width, w.height, p);
}

/// Food releases scent, which then spreads and fades.
pub fn step_scent(w: &mut World, p: &FieldParams) {
    for (s, &f) in w.scent.iter_mut().zip(&w.food) {
        if f != 0 {
            *s += f32::from(f) * SCENT_EMIT;
        }
    }
    diffuse(&mut w.scent, &mut w.scratch_field, &w.wall, w.width, w.height, p);
}
