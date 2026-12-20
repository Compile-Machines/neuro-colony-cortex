//! Create, run, edit and query a simulation.

use crate::environment::worldgen::presets;
use crate::sim::{STAT_FIELDS, SimSetup, Simulation};

use super::memory::set_out;

/// World presets and engine constants as JSON (into OUT).
#[unsafe(no_mangle)]
pub extern "C" fn engine_info() {
    let info = serde_json::json!({
        "presets": presets(),
        "statFields": STAT_FIELDS,
        "inputNames": crate::colony::ants::INPUT_NAMES,
        "outputNames": crate::colony::ants::OUTPUT_NAMES,
        "memoryCount": crate::colony::ants::N_MEMORY,
        "assocCount": crate::colony::ants::N_ASSOC,
        "genomeLength": crate::brain::network::GENOME_LEN,
        "ticksPerSecond": crate::common::constants::TICKS_PER_SECOND,
        "minAnts": crate::sim::MIN_ANTS,
        "maxAnts": crate::sim::MAX_ANTS,
        "eventNames": crate::colony::ants::event::NAMES,
    });
    set_out(info.to_string());
}

/// Create a simulation from a JSON SimSetup. Returns null on error (message in OUT).
///
/// # Safety
/// `ptr`/`len` must point to readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_new(ptr: *const u8, len: usize) -> *mut Simulation {
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    match serde_json::from_slice::<SimSetup>(bytes) {
        Ok(setup) => Box::into_raw(Box::new(Simulation::new(&setup))),
        Err(e) => {
            set_out(format!("invalid simulation setup: {e}"));
            core::ptr::null_mut()
        }
    }
}

/// # Safety
/// `h` must be a live handle from `sim_new`; it is invalid afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_free(h: *mut Simulation) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_step(h: *mut Simulation, ticks: u32) {
    sim!(h).run(ticks);
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_hash(h: *mut Simulation) -> u32 {
    sim!(h).state_hash()
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_pheromones(h: *mut Simulation, enabled: u32) {
    sim!(h).pheromones_enabled = enabled != 0;
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_width(h: *mut Simulation) -> u32 {
    sim!(h).world.width as u32
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_height(h: *mut Simulation) -> u32 {
    sim!(h).world.height as u32
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ant_count(h: *mut Simulation) -> u32 {
    sim!(h).ants.count as u32
}

/// Refresh and return the live stats array (STAT_FIELDS layout, f64).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_stats(h: *mut Simulation) -> *const f64 {
    sim!(h).update_stats().as_ptr()
}

/// Turn colony signals on or off: pheromones, ant-to-ant signals, colony signal.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_signals(h: *mut Simulation, pheromones: u32, ant_signals: u32, colony_signal: u32) {
    let s = sim!(h);
    s.pheromones_enabled = pheromones != 0;
    s.colony.ant_signals = ant_signals != 0;
    s.colony.colony_signal = colony_signal != 0;
}

/// Sandbox edit (see edit::tool). Returns cells or ants changed.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_edit(h: *mut Simulation, tool: u32, x: f32, y: f32, radius: f32) -> u32 {
    crate::environment::edit::apply(sim!(h), tool, x, y, radius)
}

/// Remove a fraction (0..1) of living ants at random (seeded). Returns how many.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_remove_fraction(h: *mut Simulation, fraction: f32) -> u32 {
    crate::environment::edit::remove_fraction(sim!(h), fraction)
}

/// Changes whenever walls change, so views know to rebuild them.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_static_version(h: *mut Simulation) -> u32 {
    sim!(h).world.static_version
}

/// Controller name (into OUT).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_controller_name(h: *mut Simulation) {
    let name = sim!(h).controller.name().to_string();
    set_out(name);
}

/// Whether the colony lives only by its own work (see `Simulation::set_care`).
///
/// # Safety
/// `h` must be a live simulation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_care(h: *mut Simulation, on: u32) {
    unsafe { &mut *h }.set_care(on != 0);
}
