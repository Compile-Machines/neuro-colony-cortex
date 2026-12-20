//! Ants passing through the entrance hole, both ways.

use crate::colony::ants::Ants;
use crate::colony::queen::Queen;
use crate::common::constants::{carry, material};
use crate::environment::world::World;

use super::{CELL, EXIT_RADIUS, HOLE_RADIUS, Underground, W, activity, add, dot, log};

impl Underground {
    /// Ants pass through the entrance hole: a surface ant at the centre of the nest that is not
    /// carrying food walks in (while there is room), and an underground ant at the top of the
    /// shaft climbs out, holding whatever it holds. Coming through the hole puts an ant just
    /// past it; it can pass again once it has moved away.
    pub fn exchange(&mut self, w: &World, ants: &mut Ants, queen: &mut Option<Queen>) {
        let Some(nest) = w.nests.first() else { return };
        let hole = (nest.x, nest.y);
        let mut down = (0..ants.count).filter(|&a| ants.underground[a] != 0 && ants.alive[a] != 0).count();
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            if ants.underground[a] != 0 {
                if self.may_leave(ants, a) {
                    self.climb_out(ants, a, hole, queen);
                    down -= 1;
                }
            } else if self.may_enter(ants, a, hole, down) {
                self.walk_in(ants, a);
                down += 1;
            }
        }
        self.stats.underground_now = down as u32;
        self.read_mound(w, hole);
    }

    /// Whether underground ant `a` is at the top of the shaft and free to pass.
    fn may_leave(&mut self, ants: &Ants, a: usize) -> bool {
        let t = add(self.body(a).0, self.exit(), -1.0);
        let d = dot(t, t).sqrt();
        // An ant that picked up soil right at the entrance may leave with it at once.
        if self.settling && ants.carrying[a] == carry::SOIL {
            self.lock[a] = 0;
        }
        if self.lock[a] != 0 {
            if d > EXIT_RADIUS * 1.5 {
                self.lock[a] = 0;
            }
            return false;
        }
        d < EXIT_RADIUS
    }

    /// Whether surface ant `a` is at the hole, free to pass, and there is room below.
    fn may_enter(&mut self, ants: &Ants, a: usize, hole: (f32, f32), down: usize) -> bool {
        let d = ((ants.x[a] - hole.0).powi(2) + (ants.y[a] - hole.1).powi(2)).sqrt();
        if self.lock[a] != 0 {
            if d > HOLE_RADIUS * 2.0 {
                self.lock[a] = 0;
            }
            return false;
        }
        let can_carry = matches!(ants.carrying[a], carry::NONE | carry::SOIL);
        d < HOLE_RADIUS && can_carry && down < self.capacity
    }

    fn climb_out(&mut self, ants: &mut Ants, a: usize, hole: (f32, f32), queen: &mut Option<Queen>) {
        // Food stays at the store as it climbs out past it.
        if ants.carrying[a] == carry::FOOD {
            if let Some(q) = queen {
                q.put_back();
            }
            ants.carrying[a] = carry::NONE;
        }
        let th = self.rng.range(-core::f64::consts::PI, core::f64::consts::PI) as f32;
        ants.underground[a] = 0;
        ants.x[a] = hole.0 + libm::cosf(th) * 0.3;
        ants.y[a] = hole.1 + libm::sinf(th) * 0.3;
        ants.heading[a] = th;
        self.lock[a] = 1;
        let c = Self::cell(self.body(a).0).unwrap_or(0);
        if ants.carrying[a] == carry::SOIL {
            self.stats.pellets_carried_up += 1;
            self.log(a, log::CARRIED_UP, c);
        } else {
            self.log(a, log::CAME_UP, c);
        }
        self.stats.came_up += 1;
    }

    fn walk_in(&mut self, ants: &mut Ants, a: usize) {
        let exit = self.exit();
        ants.underground[a] = 1;
        let p = [exit[0] + (self.rng.next_f32() - 0.5) * 0.8, 0.6, exit[2] + (self.rng.next_f32() - 0.5) * 0.8];
        let th = self.rng.range(-core::f64::consts::PI, core::f64::consts::PI) as f32;
        // Head first down the shaft, feet on its wall.
        self.set_body(a, p, [0.0, 1.0, 0.0], [libm::cosf(th), 0.0, libm::sinf(th)]);
        self.activity[a] = activity::EXPLORING;
        self.hold[a] = 0;
        self.lock[a] = 1;
        self.stats.went_down += 1;
        let c = Self::cell(p).unwrap_or(0);
        self.log(a, log::WENT_DOWN, c);
    }

    /// The surface along the line through the entrance, for the side view.
    fn read_mound(&mut self, w: &World, hole: (f32, f32)) {
        for c in 0..W {
            let wx = hole.0 + (c as f32 + 0.5 - self.entrance_x as f32) * CELL;
            self.mound[c] = match w.cell_at(wx, hole.1) {
                Some(i) if w.material_type[i] == material::SOIL => f32::from(w.material_count[i]),
                _ => 0.0,
            };
        }
    }
}
