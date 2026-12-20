//! Turn each ant's decisions into changes in the world.

use core::f32::consts::{FRAC_PI_2, PI};

use crate::common::constants::{ANT_MAX_SPEED, ANT_MAX_TURN, MAX_FOOD_PER_CELL, PHEROMONE_DEPOSIT, PHEROMONE_MAX, WADE_DEPTH, carry, job, material, max_stack};
use crate::environment::world::World;

use super::{Ants, Metrics, N_OUTPUTS, event, out, wrap_angle};

/// Where a surface ant stands and what lies in front of it.
#[derive(Clone, Copy)]
struct Place {
    x: f32,
    y: f32,
    /// Heading, and its cosine and sine.
    h: f32,
    ch: f32,
    sh: f32,
    here: usize,
    ahead: Option<usize>,
}

/// Apply each ant's outputs: turn, lay pheromone, pick up / drop / push, move.
/// Ants are processed in index order, so results are deterministic.
pub fn act_all(w: &mut World, ants: &mut Ants, m: &mut Metrics) {
    for a in 0..ants.count {
        ants.events[a] = 0;
        if !ants.on_surface(a) {
            continue;
        }
        let o = &ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
        let (turn, speed) = (o[out::TURN].clamp(-1.0, 1.0), o[out::SPEED].clamp(0.0, 1.0));
        let (ph, pick, drop, push) = (o[out::PHEROMONE], o[out::PICK_UP], o[out::DROP], o[out::PUSH]);

        let h = wrap_angle(ants.heading[a] + turn * ANT_MAX_TURN);
        ants.heading[a] = h;
        let (x, y) = (ants.x[a], ants.y[a]);
        let Some(here) = w.cell_at(x, y) else { continue };
        let (ch, sh) = (libm::cosf(h), libm::sinf(h));
        let at = Place { x, y, h, ch, sh, here, ahead: w.cell_at(x + ch, y + sh) };

        if ph > 0.5 {
            w.pheromone[here] = (w.pheromone[here] + PHEROMONE_DEPOSIT * ph).min(PHEROMONE_MAX);
        }
        let mut ev = if ants.carrying[a] != carry::NONE {
            if drop > 0.5 { put_down(w, &mut ants.carrying[a], at, m) } else { 0 }
        } else if pick > 0.5 && pick >= push {
            pick_up(w, &mut ants.carrying[a], at, m)
        } else if push > 0.5 {
            shove(w, at, m)
        } else {
            0
        };
        let built = ev & (event::MATERIAL_DROPPED | event::MATERIAL_PICKED | event::MATERIAL_PUSHED) != 0;
        if speed > 0.0 {
            ev |= walk(w, ants, a, at, speed, m);
        }
        if let Some(c) = w.cell_at(ants.x[a], ants.y[a]) {
            if w.water[c] > 0.05 {
                ev |= event::IN_WATER;
                m.wading += 1;
            }
        }
        ants.events[a] = ev;

        let now = ants.carrying[a];
        ants.job[a] = if now == carry::FOOD {
            job::CARRYING
        } else if now != carry::NONE || built {
            job::BUILDING
        } else if speed < 0.15 {
            job::RESTING
        } else {
            job::SEARCHING
        };
    }
}

/// Put down what the ant holds: food in the nest or on the ground, material in front of it.
/// Returns its events.
fn put_down(w: &mut World, holding: &mut u8, at: Place, m: &mut Metrics) -> u16 {
    let here = at.here;
    if *holding == carry::FOOD {
        if w.nest[here] != 0 {
            m.food_delivered += 1;
            *holding = carry::NONE;
            return event::FOOD_DELIVERED;
        }
        if w.food[here] < MAX_FOOD_PER_CELL {
            w.food[here] += 1;
            *holding = carry::NONE;
            m.food_dropped += 1;
            return event::FOOD_DROPPED;
        }
        return 0;
    }
    let kind = match *holding {
        carry::TWIG => material::TWIG,
        carry::SOIL => material::SOIL,
        _ => material::PEBBLE,
    };
    // Drop in front if possible, else where the ant stands.
    for c in [at.ahead, Some(here)].into_iter().flatten() {
        if w.wall[c] != 0 || w.nest[c] != 0 || !stack(w, c, kind) {
            continue;
        }
        *holding = carry::NONE;
        m.material_dropped += 1;
        if kind == material::SOIL {
            crate::environment::world::settle_soil(w, c);
        }
        return event::MATERIAL_DROPPED;
    }
    0
}

/// Put one unit of `kind` on cell `c`, if it is empty or holds the same material with room left.
fn stack(w: &mut World, c: usize, kind: u8) -> bool {
    let n = w.material_count[c];
    let fits = n == 0 || (w.material_type[c] == kind && n < max_stack(kind));
    if fits {
        w.material_type[c] = kind;
        w.material_count[c] = n + 1;
    }
    fits
}

/// Take one unit of material off cell `c`.
fn unstack(w: &mut World, c: usize) {
    w.material_count[c] -= 1;
    if w.material_count[c] == 0 {
        w.material_type[c] = material::NONE;
    }
}

/// Pick up food or material here or just ahead. Returns the ant's events.
fn pick_up(w: &mut World, holding: &mut u8, at: Place, m: &mut Metrics) -> u16 {
    for c in [Some(at.here), at.ahead].into_iter().flatten() {
        if w.food[c] != 0 {
            w.food[c] -= 1;
            *holding = carry::FOOD;
            m.food_picked_up += 1;
            return event::FOOD_PICKED;
        }
        if w.material_count[c] != 0 {
            *holding = match w.material_type[c] {
                material::TWIG => carry::TWIG,
                material::SOIL => carry::SOIL,
                _ => carry::PEBBLE,
            };
            unstack(w, c);
            m.material_picked_up += 1;
            return event::MATERIAL_PICKED;
        }
    }
    0
}

/// Shove one unit from the cell ahead one more cell forward. Returns the ant's events.
fn shove(w: &mut World, at: Place, m: &mut Metrics) -> u16 {
    if let (Some(src), Some(dest)) = (at.ahead, w.cell_at(at.x + at.ch * 2.0, at.y + at.sh * 2.0)) {
        if w.material_count[src] != 0 && dest != src && w.wall[dest] == 0 && w.nest[dest] == 0 && stack(w, dest, w.material_type[src]) {
            unstack(w, src);
            m.material_pushed += 1;
            return event::MATERIAL_PUSHED;
        }
    }
    0
}

/// Move. Walls, the map edge and deep water block movement. Returns the ant's events.
fn walk(w: &World, ants: &mut Ants, a: usize, at: Place, speed: f32, m: &mut Metrics) -> u16 {
    let Place { x, y, h, ch, sh, here, .. } = at;
    let passable = |px: f32, py: f32| match w.cell_at(px, py) {
        Some(c) => w.wall[c] == 0 && (c == here || w.water[c] <= WADE_DEPTH),
        None => false,
    };
    let (dx, dy) = (ch * speed * ANT_MAX_SPEED, sh * speed * ANT_MAX_SPEED);
    if passable(x + dx, y + dy) {
        ants.x[a] = x + dx;
        ants.y[a] = y + dy;
        return 0;
    }
    // Body contact (physics, not a decision): the body slides along the obstacle and lines up
    // with it, the way a real ant is deflected, instead of pushing in place.
    m.blocked_moves += 1;
    let slide_x = dx.abs() >= 1e-4 && passable(x + dx, y);
    let slide_y = dy.abs() >= 1e-4 && passable(x, y + dy);
    if slide_x && (!slide_y || dx.abs() >= dy.abs()) {
        ants.x[a] = x + dx;
        ants.heading[a] = if dx > 0.0 { 0.0 } else { PI };
    } else if slide_y {
        ants.y[a] = y + dy;
        ants.heading[a] = if dy > 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 };
    } else {
        // Dead end: the body turns toward whichever side is open (right if both or neither).
        let side = |s: f32| passable(x + libm::cosf(h + s), y + libm::sinf(h + s));
        let turn = if side(FRAC_PI_2) {
            FRAC_PI_2
        } else if side(-FRAC_PI_2) {
            -FRAC_PI_2
        } else {
            PI
        };
        ants.heading[a] = wrap_angle(h + turn);
    }
    event::BLOCKED
}
