//! The colony simulation on its own thread, so drawing never waits for it.
//!
//! The thread owns the simulation and publishes small snapshots of what the view needs. It uses
//! the engine directly (same crate as the web app), set up in the same order as the web app's
//! worker, so the same seed gives the same run.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use cortex_engine::constants::TICKS_PER_SECOND;
use cortex_engine::learning::Rewards;
use cortex_engine::mind::Minds;
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::worldgen::WorldConfig;

/// Room for ants underground, as in the web app.
const NEST_ROOM: usize = 40;
/// Shortest time between snapshots.
const PUBLISH_EVERY: Duration = Duration::from_millis(16);
/// Longest stretch of real time caught up in one go; a slow computer runs slower instead of
/// falling ever further behind.
const MAX_CATCH_UP: f64 = 0.25;

#[derive(Clone)]
pub struct Run {
    pub world: WorldConfig,
    pub ants: usize,
    pub seed: u32,
}

/// Parts of the world that do not change while ants live in it.
pub struct Ground {
    pub width: usize,
    pub height: usize,
    pub elevation: Vec<f32>,
}

/// What the view needs to know about one moment.
pub struct Snapshot {
    pub tick: u64,
    pub taken: Instant,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub heading: Vec<f32>,
    /// Alive and above ground.
    pub visible: Vec<bool>,
}

pub struct SimThread {
    latest: Arc<Mutex<Option<Arc<Snapshot>>>>,
    stop: Arc<AtomicBool>,
    /// Simulated ticks per real second.
    rate: Arc<AtomicU32>,
    handle: Option<std::thread::JoinHandle<()>>,
}

pub fn new_simulation(run: &Run) -> Simulation {
    let mut sim = Simulation::new(&SimSetup {
        world: run.world.clone(),
        ant_count: run.ants,
        seed: run.seed,
        pheromones_enabled: true,
        controller: ControllerKind::Neural,
        genome: None,
        brain_label: None,
    });
    sim.minds = Some(Minds::new(run.seed, Rewards::foraging()));
    sim.set_underground(run.seed, NEST_ROOM);
    sim
}

fn snapshot(sim: &Simulation) -> Snapshot {
    let a = &sim.ants;
    Snapshot {
        tick: sim.tick,
        taken: Instant::now(),
        x: a.x.clone(),
        y: a.y.clone(),
        heading: a.heading.clone(),
        visible: (0..a.count).map(|i| a.on_surface(i)).collect(),
    }
}

impl SimThread {
    /// Starts the colony; returns once its world exists. `speed` 1 = real time, 0 = paused.
    pub fn start(run: Run, speed: u32) -> (Self, Ground) {
        let latest = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let rate = Arc::new(AtomicU32::new(speed * TICKS_PER_SECOND));
        let (tx, rx) = mpsc::channel();
        let shared = (latest.clone(), stop.clone(), rate.clone());
        let handle = std::thread::Builder::new()
            .name("colony".into())
            .spawn(move || {
                let (latest, stop, rate) = shared;
                // Built here: a simulation stays on the thread that made it.
                let mut sim = new_simulation(&run);
                let w = &sim.world;
                let ground = Ground { width: w.width, height: w.height, elevation: w.elevation.clone() };
                let publish = |sim: &Simulation| *latest.lock().unwrap() = Some(Arc::new(snapshot(sim)));
                publish(&sim);
                let _ = tx.send(ground);
                let mut last = Instant::now();
                let mut owed = 0.0f64;
                while !stop.load(Ordering::Relaxed) {
                    let per_second = f64::from(rate.load(Ordering::Relaxed));
                    let now = Instant::now();
                    owed = (owed + (now - last).as_secs_f64() * per_second).min((per_second * MAX_CATCH_UP).max(1.0));
                    last = now;
                    let mut stepped = false;
                    while owed >= 1.0 && now.elapsed() < PUBLISH_EVERY {
                        sim.step();
                        owed -= 1.0;
                        stepped = true;
                    }
                    if stepped {
                        publish(&sim);
                    }
                    if owed < 1.0 {
                        let next = if per_second > 0.0 { Duration::from_secs_f64((1.0 - owed) / per_second) } else { Duration::from_millis(50) };
                        let wait = if stepped { next.max(PUBLISH_EVERY.saturating_sub(now.elapsed())) } else { next };
                        std::thread::sleep(wait.min(Duration::from_millis(50)));
                    }
                }
            })
            .expect("start the simulation thread");
        let ground = rx.recv().expect("the simulation builds its world");
        (Self { latest, stop, rate, handle: Some(handle) }, ground)
    }

    pub fn latest(&self) -> Option<Arc<Snapshot>> {
        self.latest.lock().unwrap().clone()
    }

    pub fn set_speed(&self, speed: u32) {
        self.rate.store(speed * TICKS_PER_SECOND, Ordering::Relaxed);
    }
}

impl Drop for SimThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same fingerprint the engine's own test and the web app's test check.
    #[test]
    fn engine_gives_the_same_run_here_as_in_the_web_app() {
        let mut s = Simulation::new(&SimSetup {
            world: WorldConfig::stream(),
            ant_count: 200,
            seed: 12345,
            pheromones_enabled: true,
            controller: ControllerKind::Neural,
            genome: None,
            brain_label: None,
        });
        s.run(500);
        assert_eq!(format!("{:08x}", s.state_hash()), include_str!("../../engine/tests/golden_hash.txt").trim());
    }

    #[test]
    fn thread_gives_the_same_ants_as_running_directly() {
        let run = Run { world: WorldConfig::foraging(), ants: 60, seed: 7 };
        let (t, ground) = SimThread::start(run.clone(), 20);
        assert_eq!(ground.elevation.len(), ground.width * ground.height);
        let deadline = Instant::now() + Duration::from_secs(30);
        let shot = loop {
            let s = t.latest().unwrap();
            if s.tick >= 40 {
                break s;
            }
            assert!(Instant::now() < deadline, "the thread advances");
            std::thread::sleep(Duration::from_millis(5));
        };
        let mut direct = new_simulation(&run);
        direct.run(shot.tick as u32);
        assert_eq!(direct.ants.x, shot.x);
        assert_eq!(direct.ants.heading, shot.heading);
    }
}
