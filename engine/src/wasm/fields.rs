//! Pointers to the world and ant arrays, for reading without copying.

use crate::sim::Simulation;

/// Field ids, mirrored in TypeScript (src/engine/engine.ts).
pub mod field {
    pub const WATER: u32 = 0;
    pub const PHEROMONE: u32 = 1;
    pub const SCENT: u32 = 2;
    pub const FOOD: u32 = 3;
    pub const MATERIAL_TYPE: u32 = 4;
    pub const MATERIAL_COUNT: u32 = 5;
    pub const ELEVATION: u32 = 6;
    pub const WALL: u32 = 7;
    pub const NEST: u32 = 8;
    pub const WATER_DRAIN: u32 = 9;
    pub const ANT_X: u32 = 10;
    pub const ANT_Y: u32 = 11;
    pub const ANT_HEADING: u32 = 12;
    pub const ANT_CARRYING: u32 = 13;
    pub const ANT_JOB: u32 = 14;
    pub const ANT_ALIVE: u32 = 15;
    /// count * 13 f32
    pub const ANT_INPUTS: u32 = 16;
    /// count * 12 f32
    pub const ANT_HIDDEN: u32 = 17;
    /// count * 6 f32
    pub const ANT_OUTPUTS: u32 = 18;
    /// count f32: colony-neuron charge
    pub const COLONY_POTENTIAL: u32 = 19;
    /// count u8: 1 if the colony neuron fired this tick
    pub const COLONY_FIRED: u32 = 20;
    /// u16 per ant: this tick's events (see ants::event), what rewards are computed from.
    pub const ANT_EVENTS: u32 = 21;
}

/// Pointer to one of the state arrays, for zero-copy reads from JavaScript.
/// Length is width*height for grid fields and ant count for ant fields.
///
/// # Safety
/// `h` must be a live handle. The pointer stays valid until `sim_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_field_ptr(h: *mut Simulation, id: u32) -> *const u8 {
    let s = sim!(h);
    let (w, a) = (&s.world, &s.ants);
    match id {
        field::WATER => w.water.as_ptr().cast(),
        field::PHEROMONE => w.pheromone.as_ptr().cast(),
        field::SCENT => w.scent.as_ptr().cast(),
        field::FOOD => w.food.as_ptr(),
        field::MATERIAL_TYPE => w.material_type.as_ptr(),
        field::MATERIAL_COUNT => w.material_count.as_ptr(),
        field::ELEVATION => w.elevation.as_ptr().cast(),
        field::WALL => w.wall.as_ptr(),
        field::NEST => w.nest.as_ptr(),
        field::WATER_DRAIN => w.water_drain.as_ptr(),
        field::ANT_X => a.x.as_ptr().cast(),
        field::ANT_Y => a.y.as_ptr().cast(),
        field::ANT_HEADING => a.heading.as_ptr().cast(),
        field::ANT_CARRYING => a.carrying.as_ptr(),
        field::ANT_JOB => a.job.as_ptr(),
        field::ANT_ALIVE => a.alive.as_ptr(),
        field::ANT_INPUTS => a.inputs.as_ptr().cast(),
        field::ANT_HIDDEN => a.hidden.as_ptr().cast(),
        field::ANT_OUTPUTS => a.outputs.as_ptr().cast(),
        field::COLONY_POTENTIAL => s.colony.potential.as_ptr().cast(),
        field::COLONY_FIRED => s.colony.fired.as_ptr(),
        field::ANT_EVENTS => a.events.as_ptr().cast(),
        _ => core::ptr::null(),
    }
}

/// Refresh the link export and return how many links there are.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_links_export(h: *mut Simulation) -> u32 {
    let s = sim!(h);
    s.colony.export();
    s.colony.links.len() as u32
}

/// u32 pairs (a, b) per link, valid after `sim_links_export`.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_links_pairs(h: *mut Simulation) -> *const u32 {
    sim!(h).colony.export_pairs.as_ptr()
}

/// f32 (strength, uses, signal a->b, signal b->a) per link, valid after `sim_links_export`.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_links_data(h: *mut Simulation) -> *const f32 {
    sim!(h).colony.export_data.as_ptr()
}
