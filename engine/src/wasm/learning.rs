//! Learning during life, and a look inside one ant's brain.

use std::cell::RefCell;

use crate::learning::lifetime::{OnlineLearner, RlParams};
use crate::sim::Simulation;

use super::memory::bytes;

thread_local! {
    static LEARN_STATS: RefCell<[f64; 7]> = const { RefCell::new([0.0; 7]) };
}

/// Turn learning during life on or off. On: rewards from JSON (empty = foraging), learning
/// rate `rate`. Returns 1 if the colony has a neural brain to learn with. Turning it off
/// keeps whatever was learned.
///
/// # Safety
/// `h` must be a live simulation; `ptr`/`len` readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_learning(h: *mut Simulation, on: u32, rate: f32, ptr: *const u8, len: usize) -> u32 {
    let s = unsafe { &mut *h };
    let n = s.ants.count;
    let rewards = serde_json::from_slice(unsafe { bytes(ptr, len) }).unwrap_or_default();
    let Some(nc) = s.controller.as_neural() else { return 0 };
    if on == 0 {
        nc.learner = None;
    } else if let Some(l) = &mut nc.learner {
        l.params.rate = rate;
        l.set_rewards(rewards);
    } else {
        nc.learner = Some(OnlineLearner::new(n, rewards, RlParams { rate, ..RlParams::default() }));
    }
    1
}

/// [on, total reward, reward last tick, updates, last step size, total weight movement, neurons grown].
///
/// # Safety
/// `h` must be a live simulation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_learning_stats(h: *mut Simulation) -> *const f64 {
    let s = unsafe { &mut *h };
    let v = match s.controller.as_neural().and_then(|nc| nc.learner.as_ref()) {
        Some(l) => [1.0, l.stats.total_reward, f64::from(l.stats.tick_reward), l.stats.updates as f64, f64::from(l.stats.last_step), l.stats.travelled, l.stats.grown as f64],
        None => [0.0; 7],
    };
    LEARN_STATS.with(|b| {
        *b.borrow_mut() = v;
        b.borrow().as_ptr()
    })
}

/// Genes (GENOME_LEN f32) of the sandbox's best ant: the one that earned the most reward with
/// learning on, else the founding brain. Null without neural brains.
///
/// # Safety
/// `h` must be a live simulation. Valid until the next step.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_genome(h: *mut Simulation) -> *const f32 {
    let s = unsafe { &mut *h };
    let Some(nc) = s.controller.as_neural() else { return core::ptr::null() };
    match nc.best_ant() {
        Some(a) if nc.learner.is_some() => nc.ant_brains[a].genome().as_ptr(),
        _ => nc.brain.genome().as_ptr(),
    }
}

/// Ant `ant`'s own brain: its expanded weights (EXPANDED_LEN f32, the layout in brain/network/layout.rs), or null.
///
/// # Safety
/// `h` must be a live simulation. Valid until the next step.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ant_weights(h: *mut Simulation, ant: u32) -> *const f32 {
    unsafe { &*h }.controller.ant_brain(ant as usize).map_or(core::ptr::null(), |b| b.weights().as_ptr())
}

/// [how far ant `ant`'s genes are from the founding brain (root mean square), its reward since
/// learning started, neurons it grew in its life]. Zeros without neural brains.
///
/// # Safety
/// `h` must be a live simulation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ant_brain_stats(h: *mut Simulation, ant: u32) -> *const f64 {
    let s = unsafe { &mut *h };
    let a = ant as usize;
    let v = match s.controller.as_neural() {
        Some(nc) if a < nc.ant_brains.len() => {
            let (g, f) = (nc.ant_brains[a].genome(), nc.brain.genome());
            let n = crate::brain::network::LEARNABLE;
            let d = (g[..n].iter().zip(&f[..n]).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>() / n as f64).sqrt();
            let r = nc.learner.as_ref().and_then(|l| l.ant_total.get(a).copied()).unwrap_or(0.0);
            [d, r, nc.learner.as_ref().map_or(0.0, |l| f64::from(l.grown_by(a)))]
        }
        _ => [0.0; 3],
    };
    ANT_STATS.with(|b| {
        *b.borrow_mut() = v;
        b.borrow().as_ptr()
    })
}

thread_local! {
    static ANT_STATS: RefCell<[f64; 3]> = const { RefCell::new([0.0; 3]) };
}
