use cortex_engine::common::constants::material;
use cortex_engine::common::rng::Rng;
use cortex_engine::environment::water::{WaterParams, step_water};
use cortex_engine::environment::world::{World, sum};

const CLOSED: WaterParams = WaterParams { flow_rate: 0.2, drain_rate: 0.0, evaporation: 0.0 };

fn run(w: &mut World, ticks: u32) {
    for _ in 0..ticks {
        step_water(w, &CLOSED);
    }
}

/// Water on the left half of a flat 20x10 box, a barrier column at x = 10.
fn barrier_box(fill: impl Fn(&mut World, usize, usize)) -> World {
    let mut w = World::new(20, 10);
    for y in 0..10 {
        for x in 0..20 {
            let i = y * 20 + x;
            if x < 10 { w.water[i] = 1.0; }
            if x == 10 { fill(&mut w, y, i); }
        }
    }
    w
}

fn right_side(w: &World) -> f64 {
    let mut s = 0.0;
    for y in 0..w.height {
        for x in 11..w.width {
            s += f64::from(w.water[y * w.width + x]);
        }
    }
    s
}

fn put(w: &mut World, i: usize, kind: u8, n: u8) {
    w.material_type[i] = kind;
    w.material_count[i] = n;
}

#[test]
fn conserves_water_without_sources_drains_or_evaporation() {
    let mut rng = Rng::new(7);
    let mut w = World::new(40, 30);
    for i in 0..w.size {
        w.elevation[i] = rng.next_f32() * 2.0;
        w.water[i] = if rng.chance(0.3) { rng.next_f32() } else { 0.0 };
        if rng.chance(0.05) { w.wall[i] = 1; w.water[i] = 0.0; }
        if rng.chance(0.1) { put(&mut w, i, material::TWIG, 1 + rng.int(3) as u8); }
    }
    let before = sum(&w.water);
    run(&mut w, 500);
    assert!((sum(&w.water) - before).abs() < 1e-2, "{} vs {}", sum(&w.water), before);
    assert!(w.water.iter().all(|&v| v >= 0.0));
}

#[test]
fn flows_downhill() {
    let mut w = World::new(10, 40);
    for y in 0..40 {
        for x in 0..10 {
            w.elevation[y * 10 + x] = (40 - y) as f32 * 0.1;
        }
    }
    for x in 0..10 { w.water[x] = 1.0; }
    run(&mut w, 400);
    let top: f64 = w.water[..200].iter().map(|&v| f64::from(v)).sum();
    let bottom: f64 = w.water[200..].iter().map(|&v| f64::from(v)).sum();
    assert!(bottom > top * 5.0, "top {top} bottom {bottom}");
}

#[test]
fn level_water_stays_still() {
    let mut w = World::new(12, 12);
    w.water.fill(0.5);
    run(&mut w, 50);
    assert!(w.water.iter().all(|&v| (v - 0.5).abs() < 1e-6));
}

#[test]
fn wall_blocks_completely() {
    let mut w = barrier_box(|w, _, i| w.wall[i] = 1);
    run(&mut w, 1000);
    assert_eq!(right_side(&w), 0.0);
}

#[test]
fn material_leaks_open_gt_twig_gt_pebble_gt_stacked() {
    let mut open = barrier_box(|_, _, _| {});
    let mut twig = barrier_box(|w, _, i| put(w, i, material::TWIG, 1));
    let mut pebble = barrier_box(|w, _, i| put(w, i, material::PEBBLE, 1));
    let mut stacked = barrier_box(|w, _, i| put(w, i, material::PEBBLE, 3));
    for w in [&mut open, &mut twig, &mut pebble, &mut stacked] {
        run(w, 60);
    }
    let (o, t, p, s) = (right_side(&open), right_side(&twig), right_side(&pebble), right_side(&stacked));
    assert!(o > t && t > p && p > s && s > 0.0, "open {o} twig {t} pebble {p} stacked {s}");
}

#[test]
fn gap_in_barrier_leaks_much_faster() {
    let mut full = barrier_box(|w, _, i| put(w, i, material::PEBBLE, 3));
    let mut gapped = barrier_box(|w, y, i| if y != 5 { put(w, i, material::PEBBLE, 3) });
    run(&mut full, 100);
    run(&mut gapped, 100);
    assert!(right_side(&gapped) > right_side(&full) * 20.0);
}

#[test]
fn sources_add_and_drains_remove_with_mass_balance() {
    let mut w = World::new(5, 20);
    for y in 0..20 {
        for x in 0..5 {
            w.elevation[y * 5 + x] = (20 - y) as f32 * 0.05;
        }
    }
    w.water_sources = vec![2];
    w.water_source_rate = 0.1;
    for x in 0..5 { w.water_drain[19 * 5 + x] = 1; }
    let p = WaterParams { flow_rate: 0.2, drain_rate: 0.5, evaporation: 0.0 };
    let (mut sourced, mut drained) = (0.0, 0.0);
    for _ in 0..2000 {
        let s = step_water(&mut w, &p);
        sourced += s.sourced;
        drained += s.drained;
    }
    assert!((sourced - 200.0).abs() < 1e-3);
    assert!((sum(&w.water) + drained - sourced).abs() < 0.1, "balance off");
    assert!(drained > sourced * 0.7);
}
