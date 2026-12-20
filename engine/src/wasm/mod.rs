//! The WebAssembly interface. Plain C-style exports, no generated glue:
//! JavaScript reads world arrays straight out of WebAssembly memory (no copying)
//! via the pointers returned by `sim_field_ptr`.
//!
//! Handles are raw pointers to boxed simulations; JavaScript must call
//! `sim_free` exactly once per `sim_new`.

macro_rules! sim {
    ($h:expr) => {
        unsafe { &mut *$h }
    };
}

pub mod evolution;
pub mod fields;
pub mod learning;
pub mod memory;
pub mod nest;
pub mod pretraining;
pub mod simulation;
