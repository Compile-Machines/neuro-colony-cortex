//! Opening the nest, and the queen and brood in it.

use crate::brain::controller::Controller;

use super::Simulation;

impl Simulation {
    /// Switch on (or off) a colony that lives only by its own work: the queen and larvae eat what
    /// ants bring them, and workers hunger, age and die.
    pub fn set_care(&mut self, on: bool) {
        self.care = on;
        if on && self.life.is_none() {
            self.life = Some(crate::colony::life::Life::new(self.seed, &mut self.ants));
        } else if !on {
            self.life = None;
        }
    }

    /// Switch the underground nest on (fresh, with `workers` nest workers) or off (0).
    /// Open the nest underground (a fresh one) with room for `capacity` ants at once, or close
    /// it (0). Closing brings everyone up: ants below climb out at the entrance with what they
    /// hold, and loose pellets left in the tunnels stay counted in the old nest.
    pub fn set_underground(&mut self, seed: u32, capacity: usize) {
        if let (Some(_), Some(nest)) = (&self.underground, self.world.nests.first()) {
            let (hx, hy) = (nest.x, nest.y);
            for a in 0..self.ants.count {
                if self.ants.underground[a] != 0 {
                    self.ants.underground[a] = 0;
                    if self.ants.carrying[a] == crate::common::constants::carry::FOOD {
                        self.ants.carrying[a] = crate::common::constants::carry::NONE; // already counted as delivered
                    }
                    self.ants.x[a] = hx;
                    self.ants.y[a] = hy;
                }
            }
        }
        self.underground = (capacity > 0).then(|| crate::colony::underground::Underground::new(crate::common::rng::derive_seed(seed, &[40]), capacity, self.ants.count));
        if let Some(u) = &mut self.underground {
            u.tick = self.tick;
        }
        self.queen = self.underground.as_ref().map(|u| {
            let f = u.chamber_floor();
            crate::colony::queen::Queen::new(f[0], f[1], f[2], self.tick, u64::from(self.metrics.food_delivered))
        });
    }

    /// The queen lays and the brood grows; workers that hatch join the colony underground.
    pub(super) fn queen_step(&mut self, ctrl: &mut dyn Controller) {
        let (Some(q), Some(u)) = (&mut self.queen, &mut self.underground) else { return };
        let laid = q.stats.eggs_laid;
        let below = (0..self.ants.count).filter(|&a| self.ants.underground[a] != 0 && self.ants.alive[a] != 0).count();
        // Places left by dead workers are free for newborns.
        let empty = if self.life.is_some() { crate::colony::life::empty_places(&self.ants, self.tick) } else { 0 };
        let born = q.step(self.tick, u64::from(self.metrics.food_delivered), self.ants.count - empty, u.capacity.saturating_sub(below), self.care);
        self.metrics.workers_born = q.stats.workers_born as u32;
        self.metrics.meals_eaten = (q.stats.queen_meals + q.stats.larva_meals) as u32;
        if q.stats.eggs_laid > laid {
            let p = q.brood.last().map_or([0.0; 3], |b| b.pos);
            u.events.push(crate::colony::underground::Event {
                tick: self.tick,
                ant: self.ants.count as u32,
                kind: crate::colony::underground::log::EGG_LAID,
                x: p[0] as u16,
                y: p[1] as u16,
                z: p[2] as u16,
            });
        }
        let Some(nest) = self.world.nests.first() else { return };
        let (hx, hy) = (nest.x, nest.y);
        for p in born {
            // On the surface it would stand at the nest; it starts underground in the chamber.
            let heading = libm::atan2f(p[2] - q.pos[2], p[0] - q.pos[0]);
            let place = self.life.as_ref().and_then(|_| crate::colony::life::empty_place(&self.ants, self.tick));
            let a = match place {
                Some(a) => {
                    self.ants.replace(a, hx, hy, heading);
                    a
                }
                None => self.ants.push(hx, hy, heading),
            };
            if let Some(l) = &mut self.life {
                let birth = l.born(&mut self.ants, a);
                if let (Some(_), Some(nc)) = (place, ctrl.as_neural()) {
                    nc.reborn(a, birth);
                }
            }
            u.add_newborn(&mut self.ants, a, p, heading);
            self.colony.ensure(self.ants.count);
        }
    }
}
