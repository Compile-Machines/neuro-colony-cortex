//! Ways through the tunnels: to the exit, and to whoever is hungry.

use crate::colony::queen::Queen;

use super::{D, EXIT_RADIUS, L, Underground, V3, W, add, dot, idx};
use super::vectors::{cross, norm};

/// Breadth-first distances through open cells from `seeds` into `dist` (u16::MAX: unreachable).
/// `cells` lists what the last flood reached, so only that is cleared.
fn flood(soil: &[u8], dist: &mut [u16], cells: &mut Vec<u32>, seeds: &[usize]) {
    for &c in cells.iter() {
        dist[c as usize] = u16::MAX;
    }
    cells.clear();
    for &c in seeds {
        if soil[c] == 0 {
            dist[c] = 0;
            cells.push(c as u32);
        }
    }
    let mut head = 0;
    while head < cells.len() {
        let c = cells[head] as usize;
        head += 1;
        let (x, z, y) = ((c % W) as i32, ((c / W) % L) as i32, (c / (W * L)) as i32);
        let d = dist[c] + 1;
        for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
            if nx < 0 || ny < 0 || nz < 0 || nx >= W as i32 || ny >= D as i32 || nz >= L as i32 {
                continue;
            }
            let n = idx(nx as usize, ny as usize, nz as usize);
            if soil[n] == 0 && dist[n] == u16::MAX {
                dist[n] = d;
                cells.push(n as u32);
            }
        }
    }
}

impl Underground {
    /// Breadth-first distances through open cells from the top of the shaft.
    pub(super) fn update_home(&mut self) {
        if self.home_for == self.opened {
            return;
        }
        self.home_for = self.opened;
        let (ex, ez) = (self.entrance_x, self.entrance_z);
        let top = [(ex - 1, ez - 1), (ex, ez - 1), (ex - 1, ez), (ex, ez)].map(|(x, z)| idx(x, 0, z));
        flood(&self.soil, &mut self.home, &mut self.home_cells, &top);
    }

    /// Let the smell of everyone hungry spread through the open tunnels.
    pub(super) fn update_hunger(&mut self, q: Option<&Queen>) {
        let mut from: Vec<usize> = Vec::new();
        if let Some(q) = q {
            from.extend(Self::cell(q.pos).filter(|_| q.hungry()));
            from.extend(q.brood.iter().filter(|b| b.hungry()).filter_map(|b| Self::cell(b.pos)));
        }
        if !from.is_empty() || !self.hunger_cells.is_empty() {
            flood(&self.soil, &mut self.hunger, &mut self.hunger_cells, &from);
        }
    }

    /// In the very cell of someone hungry: the smell is all around.
    pub(super) fn at_hunger(&self, p: V3) -> Option<(V3, u16)> {
        (self.hunger[Self::cell(p)?] == 0).then_some(([0.0; 3], 0))
    }

    /// Where `t` lies for an ant with head `h` standing on `up`: (side, ahead) on its surface.
    /// Straight ahead when `t` points off that surface (it then walks until it can climb).
    pub(super) fn bearing(t: V3, h: V3, up: V3) -> (f32, f32) {
        let flat = add(t, up, -dot(up, t));
        if dot(flat, flat) < 0.35 * 0.35 {
            return (0.0, 1.0);
        }
        let rel = libm::atan2f(dot(up, cross(h, flat)), dot(h, flat));
        (libm::sinf(rel), libm::cosf(rel))
    }

    /// Lying food the ant at `p` can take in its jaws: the piece's place in `food`.
    pub(super) fn food_in_reach(&self, p: V3) -> Option<usize> {
        self.food.iter().position(|&c| {
            let t = add(Self::centre(c as usize), p, -1.0);
            dot(t, t) < 1.5 * 1.5
        })
    }

    /// Whether the store at the entrance is within reach and holds food.
    pub(super) fn store_in_reach(&self, p: V3) -> bool {
        let t = add(self.exit(), p, -1.0);
        self.store > 0 && dot(t, t) < EXIT_RADIUS * EXIT_RADIUS
    }

    /// Direction of the next step on the way out along the tunnels, with the remaining steps.
    pub(crate) fn way_out(&self, p: V3) -> Option<(V3, u16)> {
        let c = Self::cell(p)?;
        let here = self.home[c];
        if here == u16::MAX {
            return None;
        }
        if here == 0 {
            let t = add(self.exit(), p, -1.0);
            return Some((norm(t).unwrap_or([0.0, -1.0, 0.0]), 0));
        }
        Self::next_step(&self.home, p)
    }

    /// Downhill on a distance field: direction of the next cell and the steps left.
    pub(super) fn next_step(dist: &[u16], p: V3) -> Option<(V3, u16)> {
        let here = dist[Self::cell(p)?];
        if here == u16::MAX {
            return None;
        }
        let (x, y, z) = (p[0] as i32, p[1] as i32, p[2] as i32);
        let mut best: Option<(u16, i32, V3)> = None;
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                    if nx < 0 || ny < 0 || nz < 0 || nx >= W as i32 || ny >= D as i32 || nz >= L as i32 {
                        continue;
                    }
                    let d = dist[idx(nx as usize, ny as usize, nz as usize)];
                    if d >= here {
                        continue;
                    }
                    let k = dx * dx + dy * dy + dz * dz;
                    if best.is_none_or(|(bd, bk, _)| d < bd || (d == bd && k < bk)) {
                        // Toward the centre of that cell.
                        let t = [nx as f32 + 0.5 - p[0], ny as f32 + 0.5 - p[1], nz as f32 + 0.5 - p[2]];
                        best = Some((d, k, t));
                    }
                }
            }
        }
        best.and_then(|(_, _, t)| norm(t)).map(|t| (t, here))
    }
}
