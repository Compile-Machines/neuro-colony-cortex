//! Fill the underground ants' senses.

use crate::colony::ants::{ANT_SIDES, Ants, FEELER_ANGLE, FOOD_SIDES, MATERIAL_SIDES, N_INPUTS, OBSTACLE};
use crate::colony::queen::Queen;
use crate::common::constants::carry;

use super::{D, L, SENSE_ANGLE, SENSE_DIST, Underground, V3, W, add, dot, idx};
use super::vectors::{cross, norm, rotate};

impl Underground {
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
}
