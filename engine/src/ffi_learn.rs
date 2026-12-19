//! WebAssembly interface for learning: live reinforcement learning in the sandbox,
//! supervised pretraining, and evolution (coordinator + per-worker evaluation).
//! Same conventions as ffi.rs: JSON in through `alloc`ed bytes, JSON out through OUT.

use std::cell::RefCell;

use crate::brain::{Brain, GENOME_LEN};
use crate::evolve::{EvalResult, EvolveConfig, Evolution, Snapshot, evaluate, validation_seed};
use crate::ffi::set_out;
use crate::learning::{OnlineLearner, RlParams};
use crate::rng::{Rng, derive_seed};
use crate::sim::Simulation;
use crate::supervised::{PretrainConfig, Pretrainer};

thread_local! {
    static LEARN_STATS: RefCell<[f64; 6]> = const { RefCell::new([0.0; 6]) };
    static LEARNED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 { &[] } else { unsafe { core::slice::from_raw_parts(ptr, len) } }
}

unsafe fn genome_at(ptr: *const f32, len: usize) -> Option<Vec<f32>> {
    (len == GENOME_LEN && !ptr.is_null()).then(|| unsafe { core::slice::from_raw_parts(ptr, len) }.to_vec())
}

// ---------- live learning in the sandbox ----------

/// Switch every ant's own mind (mind.rs: memory, goals, decisions) on (fresh) or off.
/// Returns 1 if this colony can have minds (only neural networks can).
///
/// # Safety
/// `h` must be a live simulation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_minds(h: *mut Simulation, on: u32, seed: u32) -> u32 {
    let s = unsafe { &mut *h };
    if s.controller.as_neural().is_none() {
        return 0;
    }
    if on == 0 {
        s.minds = None;
    } else if s.minds.is_none() {
        s.minds = Some(crate::mind::Minds::new(seed, crate::learning::Rewards::foraging()));
    }
    1
}

/// Ant `ant`'s mind as JSON (into OUT). Returns 0 if it has none.
///
/// # Safety
/// `h` must be a live simulation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ant_mind(h: *mut Simulation, ant: u32) -> u32 {
    let s = unsafe { &mut *h };
    let Some(m) = s.minds.as_ref().and_then(|m| m.ants.get(ant as usize)) else { return 0 };
    let value: [f32; crate::mind::N_GOALS] = core::array::from_fn(|g| m.expects(m.situation, g));
    // Its decisions inside the nest (null until it has been down there).
    let nest = s.minds.as_ref().and_then(|m| m.nest.ants.get(ant as usize)).filter(|n| n.decisions > 0).map(|n| {
        serde_json::json!({ "goal": n.goal, "situation": n.situation, "value": n.value[n.situation], "tried": n.tried[n.situation],
            "possible": crate::care::NestMind::possible(n.situation), "surprise": n.surprise, "decisions": n.decisions })
    });
    set_out(serde_json::json!({ "ant": ant, "goal": m.goal, "situation": m.situation, "value": value,
        "tried": m.tried[m.situation], "possible": crate::mind::Mind::possible(m.situation),
        "places": m.places, "surprise": m.surprise, "decisions": m.decisions, "nest": nest }).to_string());
    1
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

/// [on, total reward, reward last tick, updates, last step size, total weight movement].
///
/// # Safety
/// `h` must be a live simulation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_learning_stats(h: *mut Simulation) -> *const f64 {
    let s = unsafe { &mut *h };
    let v = match s.controller.as_neural().and_then(|nc| nc.learner.as_ref()) {
        Some(l) => [1.0, l.stats.total_reward, f64::from(l.stats.tick_reward), l.stats.updates as f64, f64::from(l.stats.last_step), l.stats.travelled],
        None => [0.0; 6],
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

/// Ant `ant`'s own brain: its expanded weights (EXPANDED_LEN f32, the layout in brain.rs), or null.
///
/// # Safety
/// `h` must be a live simulation. Valid until the next step.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ant_weights(h: *mut Simulation, ant: u32) -> *const f32 {
    unsafe { &*h }.controller.ant_brain(ant as usize).map_or(core::ptr::null(), |b| b.weights().as_ptr())
}

/// [how far ant `ant`'s genes are from the founding brain (root mean square), its reward since
/// learning started]. Zeros without neural brains.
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
            let n = crate::brain::LEARNABLE;
            let d = (g[..n].iter().zip(&f[..n]).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>() / n as f64).sqrt();
            let r = nc.learner.as_ref().and_then(|l| l.ant_total.get(a).copied()).unwrap_or(0.0);
            [d, r]
        }
        _ => [0.0, 0.0],
    };
    ANT_STATS.with(|b| {
        *b.borrow_mut() = v;
        b.borrow().as_ptr()
    })
}

thread_local! {
    static ANT_STATS: RefCell<[f64; 2]> = const { RefCell::new([0.0; 2]) };
}

// ---------- supervised pretraining ----------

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

// ---------- evolution: one evaluation (runs in each worker) ----------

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

// ---------- evolution: the coordinator ----------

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

// ---- Underground nest ----

/// Open a fresh underground nest with room for `workers` ants at once, or close it with 0.
/// The ants themselves come from the colony, through the entrance.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_underground(h: *mut Simulation, seed: u32, workers: u32) {
    unsafe { &mut *h }.set_underground(seed, workers.min(400) as usize);
}

/// Underground array ids, mirrored in TypeScript.
pub mod ug_field {
    /// u8 per cell (index (depth * L + z) * W + x): pellets of soil left (0 open, 255 rock)
    pub const SOIL: u32 = 0;
    /// u8 per cell: loose pellets lying there
    pub const LOOSE: u32 = 1;
    /// f32 per cell
    pub const PHEROMONE: u32 = 2;
    /// f32 per column: soil pellets on the surface above the column
    pub const MOUND: u32 = 3;
    /// f32 * 3 per ant: x, depth, z (cells)
    pub const ANT_POS: u32 = 4;
    /// f32 * 3 per ant: heading (unit vector, depth axis down)
    pub const ANT_HEAD: u32 = 5;
    /// f32 * 3 per ant: normal of the surface it stands on
    pub const ANT_UP: u32 = 6;
    /// u8 per ant: what it carries (constants::carry; SOIL while holding a pellet)
    pub const ANT_CARRYING: u32 = 7;
    /// u8 per ant (underground::activity)
    pub const ANT_ACTIVITY: u32 = 8;
    /// f32 per ant * 6: this tick's outputs (what its brain decided)
    pub const ANT_OUTPUTS: u32 = 9;
    /// u8 per ant: 1 while it is underground (ant arrays are indexed like the colony's)
    pub const ANT_PRESENT: u32 = 10;
}

/// Pointer to an underground array, or null when the underground is off.
///
/// # Safety
/// `h` must be a live handle. Valid until the underground is switched off or rebuilt.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ug_ptr(h: *mut Simulation, id: u32) -> *const u8 {
    let s = unsafe { &*h };
    let Some(u) = &s.underground else { return core::ptr::null() };
    match id {
        ug_field::SOIL => u.soil.as_ptr(),
        ug_field::LOOSE => u.loose.as_ptr(),
        ug_field::PHEROMONE => u.pheromone.as_ptr().cast(),
        ug_field::MOUND => u.mound.as_ptr().cast(),
        ug_field::ANT_POS => u.pos.as_ptr().cast(),
        ug_field::ANT_HEAD => u.head.as_ptr().cast(),
        ug_field::ANT_UP => u.up.as_ptr().cast(),
        ug_field::ANT_CARRYING => s.ants.carrying.as_ptr(),
        ug_field::ANT_ACTIVITY => u.activity.as_ptr(),
        ug_field::ANT_OUTPUTS => s.ants.outputs.as_ptr().cast(),
        ug_field::ANT_PRESENT => s.ants.underground.as_ptr(),
        _ => core::ptr::null(),
    }
}

/// Underground layout, stats, activity counts and the events since the last call (drained),
/// as JSON in OUT. Returns 0 when the underground is off.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ug_report(h: *mut Simulation) -> u32 {
    let s = unsafe { &mut *h };
    let Some(u) = &mut s.underground else { return 0 };
    let events = std::mem::take(&mut u.events);
    let (loose, held, surface) = u.soil_accounted(&s.world, &s.ants);
    let j = serde_json::json!({
        "width": crate::underground::W,
        "depth": crate::underground::D,
        "length": crate::underground::L,
        "entranceX": u.entrance_x,
        "entranceZ": u.entrance_z,
        "version": u.version,
        "capacity": u.capacity,
        "colony": s.ants.count,
        "stats": u.stats,
        "soil": { "loose": loose, "held": held, "surface": surface },
        "activity": u.activity_counts(&s.ants),
        "activityNames": crate::underground::activity::NAMES,
        "events": events,
        "hash": u.hash(),
        "queen": s.queen.as_ref().map(|q| serde_json::json!({
            "pos": q.pos,
            "heading": q.heading,
            "stats": q.stats,
            // Flat: x, depth, z, stage (0 egg, 1 larva, 2 pupa) per brood item.
            "brood": q.brood.iter().flat_map(|b| [b.pos[0], b.pos[1], b.pos[2], f32::from(b.stage())]).collect::<Vec<f32>>(),
            "stageNames": crate::queen::STAGE_NAMES,
            "needsCare": s.minds.is_some(),
            "rules": {
                "layEvery": crate::queen::LAY_EVERY,
                "eggCost": crate::queen::EGG_COST,
                "stages": crate::queen::STAGES,
                "larvaMeals": crate::queen::LARVA_MEALS,
            },
        })),
    });
    set_out(j.to_string());
    1
}

/// The nest's soil version (bumped when soil or loose pellets change), or -1 without a nest.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ug_version(h: *mut Simulation) -> i32 {
    unsafe { &*h }.underground.as_ref().map_or(-1, |u| u.version as i32)
}
