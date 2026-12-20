//! Height-field water.
//!
//! Each cell compares its surface level (ground + water) with its 4 neighbours
//! and sends water downhill in proportion to the difference. Flow through a pair
//! of cells is multiplied by the lower permeability of the two: walls stop
//! water, stacked material mostly stops it, open gaps let it through. All flows
//! are computed first and applied together, so visiting order doesn't matter
//! and total water is conserved.

use crate::environment::world::{World, permeability};

#[derive(Clone, Copy, Debug)]
pub struct WaterParams {
    /// Fraction of the surface difference moved to a neighbour per tick. Keep <= 0.24.
    pub flow_rate: f32,
    /// Fraction of water removed from drain cells per tick.
    pub drain_rate: f32,
    /// Depth lost by every wet cell per tick (soaking into the ground).
    pub evaporation: f32,
}

pub const DEFAULT_WATER: WaterParams = WaterParams { flow_rate: 0.2, drain_rate: 0.6, evaporation: 0.00002 };

#[derive(Clone, Copy, Debug, Default)]
pub struct WaterStats {
    pub sourced: f64,
    pub drained: f64,
    pub evaporated: f64,
}

const EPS: f32 = 1e-6;

pub fn step_water(w: &mut World, p: &WaterParams) -> WaterStats {
    let (width, height) = (w.width, w.height);
    let mut stats = WaterStats::default();

    for &s in &w.water_sources {
        let s = s as usize;
        if w.wall[s] == 0 {
            w.water[s] += w.water_source_rate;
            stats.sourced += f64::from(w.water_source_rate);
        }
    }

    let World { elevation, water, wall, material_type, material_count, scratch_flux: flux, scratch_water: next, water_drain, .. } = w;

    // Pass 1: outflow from every cell in 4 directions (left, right, up, down).
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let f = i * 4;
            flux[f..f + 4].fill(0.0);
            let wi = water[i];
            if wi <= EPS {
                continue;
            }
            let pi = permeability(wall, material_type, material_count, i);
            if pi <= 0.0 {
                continue;
            }
            let si = elevation[i] + wi;
            let mut total = 0.0f32;
            let neighbours = [
                (x > 0).then(|| i - 1),
                (x + 1 < width).then(|| i + 1),
                (y > 0).then(|| i - width),
                (y + 1 < height).then(|| i + width),
            ];
            for (d, j) in neighbours.into_iter().enumerate() {
                let Some(j) = j else { continue };
                let pj = permeability(wall, material_type, material_count, j);
                let k = pi.min(pj);
                if k <= 0.0 {
                    continue;
                }
                let diff = si - (elevation[j] + water[j]);
                if diff <= 0.0 {
                    continue;
                }
                let out = diff * p.flow_rate * k;
                flux[f + d] = out;
                total += out;
            }
            if total > wi {
                let scale = wi / total;
                for v in &mut flux[f..f + 4] {
                    *v *= scale;
                }
            }
        }
    }

    // Pass 2: apply all flows at once.
    next.copy_from_slice(water);
    for i in 0..w.size {
        let f = i * 4;
        let (a, b, c, d) = (flux[f], flux[f + 1], flux[f + 2], flux[f + 3]);
        if a + b + c + d == 0.0 {
            continue;
        }
        next[i] -= a + b + c + d;
        if a != 0.0 { next[i - 1] += a; }
        if b != 0.0 { next[i + 1] += b; }
        if c != 0.0 { next[i - width] += c; }
        if d != 0.0 { next[i + width] += d; }
    }

    // Drains and evaporation.
    for i in 0..w.size {
        let mut v = next[i];
        if v <= 0.0 {
            water[i] = 0.0;
            continue;
        }
        if water_drain[i] != 0 {
            let out = v * p.drain_rate;
            v -= out;
            stats.drained += f64::from(out);
        }
        if p.evaporation > 0.0 {
            let e = v.min(p.evaporation);
            v -= e;
            stats.evaporated += f64::from(e);
        }
        water[i] = v;
    }
    stats
}
