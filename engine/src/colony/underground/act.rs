//! Turn the underground ants' decisions into digging, carrying and walking.

use crate::colony::ants::{Ants, N_INPUTS, N_OUTPUTS, event, out};
use crate::colony::queen::Queen;
use crate::common::constants::{ANT_MAX_SPEED, ANT_MAX_TURN, carry, job};

use super::{CELLS, DIG_CHANCE, FALL, L, MAX_LOOSE, PHER_EVERY, PHER_KEEP, PHER_MAX, Underground, V3, W, activity, add, log};
use super::vectors::{cross, norm, rotate, tangent};

/// Where ant `a` stands this tick: its cell, position, heading and the normal of its surface.
#[derive(Clone, Copy)]
struct Stance {
    a: usize,
    here: usize,
    p: V3,
    h: V3,
    up: V3,
}

/// What an ant did this tick: an activity worth showing, and event flags for rewards.
struct Done {
    activity: Option<u8>,
    events: u16,
}

impl Underground {
    /// Apply the outputs of every underground ant: dig, carry, drop, walk. Sets its events
    /// (digging counts as picking up material, a pellet put down as dropping it) so rewards see
    /// what it did down here too.
    pub fn act(&mut self, ants: &mut Ants, mut q: Option<&mut Queen>) {
        self.settle_food(&mut q);
        for a in 0..ants.count {
            if ants.underground[a] == 0 {
                continue;
            }
            let (p, h0, up0) = self.body(a);
            let here = Self::cell(p).unwrap_or(0);
            if ants.alive[a] == 0 {
                self.release_load(ants, a, here);
                continue;
            }
            let o: [f32; N_OUTPUTS] = ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS].try_into().unwrap();
            let (turn, speed) = (o[out::TURN].clamp(-1.0, 1.0), o[out::SPEED].clamp(0.0, 1.0));

            // Stand on the soil that touches the body; with none, fall.
            let support = self.substrate(p);
            let up = match support {
                Some(n) => norm(add(up0, n, 1.0)).unwrap_or(n),
                None => [0.0, -1.0, 0.0],
            };
            let h = tangent(rotate(tangent(h0, up), up, turn * ANT_MAX_TURN), up);
            let s = Stance { a, here, p, h, up };
            let mut done = Done { activity: None, events: 0 };

            if o[out::PHEROMONE] > 0.5 {
                self.pheromone[here] = (self.pheromone[here] + 1.0).min(PHER_MAX);
            }
            let holding = ants.carrying[a];
            if holding == carry::NONE && o[out::PICK_UP] > 0.5 {
                self.pick_up(ants, s, &mut q, &mut done);
            } else if holding != carry::NONE && o[out::DROP] > 0.5 {
                self.put_down(ants, s, &mut q, &mut done);
            }
            self.walk(s, support.is_some(), speed, &mut done);
            ants.events[a] = done.events;
            self.show_activity(ants, a, speed, done.activity);
        }
        self.tick += 1;
        self.evaporate();
    }

    /// Food lying in the tunnels falls to the floor, and whoever is hungry near it eats it.
    fn settle_food(&mut self, q: &mut Option<&mut Queen>) {
        for i in (0..self.food.len()).rev() {
            let mut c = self.food[i] as usize;
            while c + W * L < CELLS && self.soil[c + W * L] == 0 {
                c += W * L;
            }
            self.food[i] = c as u32;
            if q.as_mut().is_some_and(|q| q.eat(Self::centre(c)).is_some()) {
                self.food.swap_remove(i);
            }
        }
    }

    /// What a dead ant held falls where it was: soil is never lost.
    fn release_load(&mut self, ants: &mut Ants, a: usize, here: usize) {
        if ants.carrying[a] == carry::SOIL {
            self.loose[here] = self.loose[here].saturating_add(1);
            self.settle(here);
            ants.carrying[a] = carry::NONE;
            self.version += 1;
        } else if ants.carrying[a] == carry::FOOD {
            self.food.push(here as u32);
            ants.carrying[a] = carry::NONE;
        }
    }

    /// Take food within reach, else a loose pellet, else dig at the soil ahead.
    fn pick_up(&mut self, ants: &mut Ants, s: Stance, q: &mut Option<&mut Queen>, done: &mut Done) {
        let Stance { a, here, p, h, up } = s;
        if let Some(i) = self.food_in_reach(p).filter(|_| q.is_some()) {
            self.food.swap_remove(i);
            ants.carrying[a] = carry::FOOD;
        } else if self.store_in_reach(p) && q.as_mut().is_some_and(|q| q.take_food()) {
            self.store -= 1;
            ants.carrying[a] = carry::FOOD;
            self.log(a, log::TOOK_FOOD, here);
        } else if self.loose[here] > 0 {
            self.take_loose(ants, a, here, done);
        } else if let Some(c) = self.face_ahead(p, h, up) {
            done.activity = Some(activity::DIGGING);
            if self.loose[c] > 0 {
                self.take_loose(ants, a, c, done);
            } else if self.rng.next_f32() < DIG_CHANCE {
                self.dig(ants, a, c, done);
            }
        }
    }

    /// Pick up one loose pellet from cell `c`.
    fn take_loose(&mut self, ants: &mut Ants, a: usize, c: usize, done: &mut Done) {
        self.loose[c] -= 1;
        self.settle_above(c);
        ants.carrying[a] = carry::SOIL;
        self.version += 1;
        self.log(a, log::TOOK_LOOSE, c);
        done.activity = Some(activity::DIGGING);
        done.events |= event::MATERIAL_PICKED;
    }

    /// Loosen one pellet from the soil in cell `c` and hold it.
    fn dig(&mut self, ants: &mut Ants, a: usize, c: usize, done: &mut Done) {
        self.soil[c] -= 1;
        ants.carrying[a] = carry::SOIL;
        self.stats.pellets_dug += 1;
        if self.soil[c] == 0 {
            self.opened += 1;
            // Pellets lying on it fall in.
            self.settle_above(c);
            self.stats.open_cells += 1;
            self.stats.max_depth = self.stats.max_depth.max((c / (W * L)) as u32 + 1);
        }
        self.version += 1;
        self.log(a, log::DUG, c);
        done.events |= event::MATERIAL_PICKED;
    }

    /// Leave a pellet here, or food for whoever is hungry within reach (else it lies there).
    fn put_down(&mut self, ants: &mut Ants, s: Stance, q: &mut Option<&mut Queen>, done: &mut Done) {
        let Stance { a, here, p, .. } = s;
        // A full spot keeps the pellet in the ant's jaws.
        if ants.carrying[a] == carry::SOIL && self.loose[here] < MAX_LOOSE {
            ants.carrying[a] = carry::NONE;
            self.loose[here] += 1;
            self.settle(here);
            self.version += 1;
            self.stats.pellets_left_loose += 1;
            self.log(a, log::LEFT_LOOSE, here);
            done.activity = Some(activity::DROPPING);
            done.events |= event::MATERIAL_DROPPED;
        } else if ants.carrying[a] == carry::FOOD {
            ants.carrying[a] = carry::NONE;
            match q.as_mut().and_then(|q| q.eat(p)) {
                Some(kind) => {
                    done.events |= event::FED_NESTMATE;
                    self.log(a, kind, here);
                }
                None => {
                    self.food.push(here as u32);
                    self.log(a, log::LEFT_FOOD, here);
                }
            }
        }
    }

    /// Walk on the surface; walking into soil means climbing onto it. With nothing to hold on
    /// to, fall.
    fn walk(&mut self, s: Stance, held: bool, speed: f32, done: &mut Done) {
        let Stance { a, p, h, up, .. } = s;
        let (mut np, mut nh, mut nup) = (p, h, up);
        let step = speed * ANT_MAX_SPEED;
        if !held {
            let fall = add(p, [0.0, 1.0, 0.0], FALL);
            if self.passable(fall) {
                np = fall;
            }
        } else if step > 0.0 {
            let ahead = add(p, h, step);
            // The soil ahead becomes the floor: head turns to where "up" was.
            let climb = add(p, up, step);
            if self.passable(ahead) {
                np = ahead;
            } else if self.passable(climb) {
                np = climb;
                nh = up;
                nup = [-h[0], -h[1], -h[2]];
            } else {
                done.events |= event::BLOCKED;
                let side = cross(up, h);
                nh = if self.passable(add(p, side, 1.0)) { side } else if self.passable(add(p, side, -1.0)) { [-side[0], -side[1], -side[2]] } else { [-h[0], -h[1], -h[2]] };
            }
        }
        self.set_body(a, np, nh, nup);
    }

    /// Activity shown for this ant (actions are held briefly so they can be seen), and its job.
    fn show_activity(&mut self, ants: &mut Ants, a: usize, speed: f32, did: Option<u8>) {
        if let Some(d) = did {
            self.activity[a] = d;
            self.hold[a] = 6;
        } else if self.hold[a] > 0 {
            self.hold[a] -= 1;
        } else {
            let inp = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            self.activity[a] = if ants.carrying[a] == carry::SOIL {
                activity::HAULING
            } else if ants.carrying[a] == carry::FOOD {
                activity::NURSING
            } else if speed < 0.15 {
                activity::RESTING
            } else if inp[1] > 0.05 {
                activity::FOLLOWING
            } else {
                activity::EXPLORING
            };
        }
        ants.job[a] = match self.activity[a] {
            activity::DIGGING | activity::HAULING | activity::DROPPING => job::BUILDING,
            activity::RESTING => job::RESTING,
            activity::NURSING => job::CARRYING,
            _ => job::SEARCHING,
        };
    }

    fn evaporate(&mut self) {
        if self.tick % PHER_EVERY == 0 {
            let k = PHER_KEEP.powi(PHER_EVERY as i32);
            for v in &mut self.pheromone {
                if *v != 0.0 {
                    *v = if *v < 0.01 { 0.0 } else { *v * k };
                }
            }
        }
    }
}
