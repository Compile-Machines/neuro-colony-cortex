//! The WebAssembly interface. Plain C-style exports, no generated glue:
//! JavaScript reads world arrays straight out of WebAssembly memory (no copying)
//! via the pointers returned by `sim_field_ptr`.
//!
//! Handles are raw pointers to boxed simulations; JavaScript must call
//! `sim_free` exactly once per `sim_new`.

use std::cell::RefCell;

use crate::sim::{STAT_FIELDS, SimSetup, Simulation};
use crate::worldgen::presets;

thread_local! {
    /// Last string result (JSON or error text), read with out_ptr/out_len.
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_out(s: String) {
    OUT.with(|o| *o.borrow_mut() = s.into_bytes());
}

#[unsafe(no_mangle)]
pub extern "C" fn out_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn out_len() -> usize {
    OUT.with(|o| o.borrow().len())
}

/// Reserve `len` bytes for JavaScript to write into (e.g. a JSON config).
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len);
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

/// # Safety
/// `ptr` and `len` must come from one `alloc` call, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    unsafe { drop(Vec::from_raw_parts(ptr, 0, len)) };
}

/// World presets and engine constants as JSON (into OUT).
#[unsafe(no_mangle)]
pub extern "C" fn engine_info() {
    let info = serde_json::json!({
        "presets": presets(),
        "statFields": STAT_FIELDS,
        "inputNames": crate::ants::INPUT_NAMES,
        "outputNames": crate::ants::OUTPUT_NAMES,
        "ticksPerSecond": crate::constants::TICKS_PER_SECOND,
        "minAnts": crate::sim::MIN_ANTS,
        "maxAnts": crate::sim::MAX_ANTS,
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

macro_rules! sim {
    ($h:expr) => {
        unsafe { &mut *$h }
    };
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
        _ => core::ptr::null(),
    }
}
