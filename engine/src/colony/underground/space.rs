//! The block of soil: what is solid, what is open, and what falls.

use super::{CELLS, D, HEAD_TILT, L, MAX_LOOSE, ROCK, Underground, V3, W, add};
use super::vectors::norm;

#[inline]
pub fn idx(x: usize, y: usize, z: usize) -> usize {
    (y * L + z) * W + x
}

impl Underground {
    #[inline]
    pub(super) fn cell(p: V3) -> Option<usize> {
        if p[0] < 0.0 || p[1] < 0.0 || p[2] < 0.0 {
            return None;
        }
        let (x, y, z) = (p[0] as usize, p[1] as usize, p[2] as usize);
        (x < W && y < D && z < L).then(|| idx(x, y, z))
    }

    /// Soil (or the block's sides and bottom) at integer cell coordinates. The air above the
    /// surface is not soil.
    #[inline]
    fn solid_at(&self, x: i32, y: i32, z: i32) -> bool {
        if y < 0 {
            return false;
        }
        if x < 0 || z < 0 || x >= W as i32 || y >= D as i32 || z >= L as i32 {
            return true;
        }
        self.soil[idx(x as usize, y as usize, z as usize)] != 0
    }

    #[inline]
    pub(super) fn passable(&self, p: V3) -> bool {
        Self::cell(p).is_some_and(|c| self.soil[c] == 0)
    }

    /// Normal of the soil around `p` (pointing away from it), or None with nothing to hold on to.
    pub(super) fn substrate(&self, p: V3) -> Option<V3> {
        let (cx, cy, cz) = (p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32);
        let mut n = [0.0f32; 3];
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if (dx, dy, dz) == (0, 0, 0) || !self.solid_at(cx + dx, cy + dy, cz + dz) {
                        continue;
                    }
                    // Nearer soil (faces before edges before corners) counts more.
                    let w = 1.0 / ((dx * dx + dy * dy + dz * dz) as f32);
                    n = add(n, [-dx as f32, -dy as f32, -dz as f32], w);
                }
            }
        }
        norm(n)
    }

    /// First cell just ahead of the head (looking slightly down at the surface walked on) that
    /// holds a loose pellet or diggable soil.
    pub(super) fn face_ahead(&self, p: V3, h: V3, up: V3) -> Option<usize> {
        let dir = norm(add(h, up, -HEAD_TILT)).unwrap_or(h);
        for d in [1.0f32, 1.7] {
            let c = Self::cell(add(p, dir, d))?;
            if self.loose[c] > 0 {
                return Some(c);
            }
            match self.soil[c] {
                0 => {}
                ROCK => return None,
                _ => return Some(c),
            }
        }
        None
    }

    pub(crate) fn body(&self, a: usize) -> (V3, V3, V3) {
        let g = |v: &Vec<f32>| [v[a * 3], v[a * 3 + 1], v[a * 3 + 2]];
        (g(&self.pos), g(&self.head), g(&self.up))
    }

    pub(super) fn set_body(&mut self, a: usize, p: V3, h: V3, up: V3) {
        self.pos[a * 3..a * 3 + 3].copy_from_slice(&p);
        self.head[a * 3..a * 3 + 3].copy_from_slice(&h);
        self.up[a * 3..a * 3 + 3].copy_from_slice(&up);
    }

    /// Centre of cell `c`.
    pub(crate) fn centre(c: usize) -> V3 {
        [(c % W) as f32 + 0.5, (c / (W * L)) as f32 + 0.5, ((c / W) % L) as f32 + 0.5]
    }

    /// Loose pellets in cell `c` fall to the floor below (as far as there is room).
    pub(super) fn settle(&mut self, mut c: usize) {
        while self.settling && self.loose[c] > 0 && c + W * L < CELLS && self.soil[c + W * L] == 0 {
            let n = self.loose[c].min(MAX_LOOSE.saturating_sub(self.loose[c + W * L]));
            if n == 0 {
                return;
            }
            self.loose[c] -= n;
            self.loose[c + W * L] += n;
            c += W * L;
        }
    }

    /// Room appeared in cell `c`: whatever is stacked above it comes down.
    pub(super) fn settle_above(&mut self, mut c: usize) {
        while self.settling && c >= W * L && self.loose[c - W * L] > 0 {
            c -= W * L;
            self.settle(c);
        }
    }
}
