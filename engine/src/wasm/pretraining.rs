//! Supervised pretraining runs.

use crate::brain::network::Brain;
use crate::common::rng::{Rng, derive_seed};
use crate::learning::supervised::{PretrainConfig, Pretrainer};

use super::memory::{bytes, set_out};

/// New pretraining run from a JSON PretrainConfig. Starts from the untrained brain for `seed`
/// (the same one the sandbox shows), so before/after are directly comparable.
///
/// # Safety
/// `ptr`/`len` readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pretrain_new(ptr: *const u8, len: usize) -> *mut Pretrainer {
    match serde_json::from_slice::<PretrainConfig>(unsafe { bytes(ptr, len) }) {
        Ok(cfg) => {
            let brain = Brain::random(&mut Rng::new(derive_seed(cfg.seed, &[3])));
            Box::into_raw(Box::new(Pretrainer::new(cfg, brain)))
        }
        Err(e) => {
            set_out(format!("invalid pretraining config: {e}"));
            core::ptr::null_mut()
        }
    }
}

/// One unit of work (record a round of data, or train one epoch). Returns 1 when finished.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pretrain_step(h: *mut Pretrainer) -> u32 {
    u32::from(unsafe { &mut *h }.step())
}

/// Progress and history as JSON (into OUT).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pretrain_report(h: *mut Pretrainer) {
    let p = unsafe { &*h };
    let (done, total) = p.progress();
    let (train, held) = p.dataset_samples();
    set_out(
        serde_json::json!({
            "done": done, "total": total, "finished": p.done(),
            "trainSamples": train, "heldOutSamples": held,
            "history": p.history,
        })
        .to_string(),
    );
}

/// Current genes of the network being trained.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pretrain_genome(h: *mut Pretrainer) -> *const f32 {
    unsafe { &*h }.brain.genome().as_ptr()
}

/// # Safety
/// `h` from `pretrain_new`, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pretrain_free(h: *mut Pretrainer) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}
