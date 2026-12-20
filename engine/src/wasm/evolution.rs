//! Evolution: one evaluation per worker, and the coordinator.

use std::cell::RefCell;

use crate::brain::network::Brain;
use crate::common::rng::{Rng, derive_seed};
use crate::learning::evolve::{EvalResult, Evolution, EvolveConfig, Snapshot, evaluate, validation_seed};

use super::memory::{bytes, genome_at, set_out};

thread_local! {
    static LEARNED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Run one colony life. JSON EvolveConfig, genome, world seed. Result JSON into OUT.
///
/// # Safety
/// Pointers readable with the given lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evaluate_life(cfg_ptr: *const u8, cfg_len: usize, g_ptr: *const f32, g_len: usize, seed: u32) -> u32 {
    let cfg: EvolveConfig = match serde_json::from_slice(unsafe { bytes(cfg_ptr, cfg_len) }) {
        Ok(c) => c,
        Err(e) => {
            set_out(format!("invalid evolution config: {e}"));
            return 0;
        }
    };
    let Some(g) = (unsafe { genome_at(g_ptr, g_len) }) else {
        set_out("genome has the wrong length".into());
        return 0;
    };
    set_out(serde_json::to_string(&evaluate(&cfg, &g, seed)).unwrap_or_default());
    1
}

/// Seed of the k-th world never used in training.
#[unsafe(no_mangle)]
pub extern "C" fn validation_world_seed(seed: u32, k: u32) -> u32 {
    validation_seed(seed, k)
}

/// The untrained brain for a seed (as the sandbox makes it), into a buffer read with `learned_ptr`.
#[unsafe(no_mangle)]
pub extern "C" fn untrained_genome(seed: u32) -> *const f32 {
    let g = Brain::random(&mut Rng::new(derive_seed(seed, &[3]))).genome().to_vec();
    LEARNED.with(|b| {
        *b.borrow_mut() = g;
        b.borrow().as_ptr()
    })
}

/// New evolution from JSON EvolveConfig, optionally starting from a base genome (len 0 = random).
///
/// # Safety
/// Pointers readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_new(cfg_ptr: *const u8, cfg_len: usize, base: *const f32, base_len: usize) -> *mut Evolution {
    match serde_json::from_slice::<EvolveConfig>(unsafe { bytes(cfg_ptr, cfg_len) }) {
        Ok(cfg) => Box::into_raw(Box::new(Evolution::new(cfg, unsafe { genome_at(base, base_len) }))),
        Err(e) => {
            set_out(format!("invalid evolution config: {e}"));
            core::ptr::null_mut()
        }
    }
}

/// Resume from a JSON Snapshot (autosave). Null if it is invalid.
///
/// # Safety
/// Pointers readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_restore(ptr: *const u8, len: usize) -> *mut Evolution {
    match serde_json::from_slice::<Snapshot>(unsafe { bytes(ptr, len) }).ok().and_then(Evolution::restore) {
        Some(e) => Box::into_raw(Box::new(e)),
        None => {
            set_out("saved evolution could not be read".into());
            core::ptr::null_mut()
        }
    }
}

/// This generation's evaluations as JSON [[individual, worldSeed], ...] (into OUT).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_tasks(h: *mut Evolution) {
    set_out(serde_json::to_string(&unsafe { &*h }.tasks()).unwrap_or_default());
}

/// Genes of individual `i` (GENOME_LEN f32).
///
/// # Safety
/// `h` must be a live handle; `i` < population.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_individual(h: *mut Evolution, i: u32) -> *const f32 {
    unsafe { &*h }.population.get(i as usize).map_or(core::ptr::null(), |g| g.as_ptr())
}

/// Breed the next generation from a JSON array of results in task order. Report JSON into OUT.
///
/// # Safety
/// `h` live; pointers readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_advance(h: *mut Evolution, ptr: *const u8, len: usize) -> u32 {
    let e = unsafe { &mut *h };
    match serde_json::from_slice::<Vec<EvalResult>>(unsafe { bytes(ptr, len) }) {
        Ok(r) if r.len() == e.tasks().len() => {
            let report = e.advance(&r);
            set_out(serde_json::to_string(&report).unwrap_or_default());
            1
        }
        Ok(_) => {
            set_out("wrong number of results".into());
            0
        }
        Err(err) => {
            set_out(format!("invalid results: {err}"));
            0
        }
    }
}

/// Best genome found so far.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_best(h: *mut Evolution) -> *const f32 {
    unsafe { &*h }.best.as_ptr()
}

/// Full state as JSON (into OUT), for autosave and resume.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_snapshot(h: *mut Evolution) {
    set_out(serde_json::to_string(&unsafe { &*h }.snapshot()).unwrap_or_default());
}

/// # Safety
/// `h` from `evo_new`/`evo_restore`, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evo_free(h: *mut Evolution) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}
