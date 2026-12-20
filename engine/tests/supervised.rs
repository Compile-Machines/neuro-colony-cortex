use cortex_engine::colony::ants::{N_INPUTS, N_OUTPUTS};
use cortex_engine::brain::network::{Brain, EXPANDED_LEN, GENOME_LEN, fold};
use cortex_engine::common::rng::Rng;
use cortex_engine::learning::supervised::bptt_window;

/// Hand-written backpropagation through time must match numerical derivatives of the loss
/// with respect to the genes (through the left/right mirror).
#[test]
fn bptt_gradient_matches_finite_differences() {
    let mut rng = Rng::new(11);
    let brain = Brain::random(&mut rng);
    let t = 12;
    let x: Vec<f32> = (0..t * N_INPUTS).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let y: Vec<f32> = (0..t * N_OUTPUTS)
        .map(|i| if i % N_OUTPUTS == 0 { rng.next_f32() * 1.8 - 0.9 } else if rng.chance(0.3) { 1.0 } else { 0.0 })
        .collect();
    let pw = [1.0, 1.0, 2.0, 3.0, 3.0, 1.0, 1.0];
    let loss = |g: &[f32]| -> f64 {
        let b = Brain::from_genome(g.to_vec()).unwrap();
        f64::from(bptt_window(b.weights(), &x, &y, t, 3, &pw, None).0)
    };
    let mut ge = vec![0.0f32; EXPANDED_LEN];
    bptt_window(brain.weights(), &x, &y, t, 3, &pw, Some(&mut ge));
    let mut gg = vec![0.0f32; GENOME_LEN];
    fold(&ge, &mut gg);

    let base = brain.genome().to_vec();
    let mut checked = 0;
    let mut worst = 0.0f64;
    for i in (0..cortex_engine::brain::network::COLONY).step_by(3) {
        // Large enough that rounding in 32-bit numbers does not drown small gradients.
        let eps = 3e-2f32;
        let mut p = base.clone();
        p[i] += eps;
        let mut m = base.clone();
        m[i] -= eps;
        let num = (loss(&p) - loss(&m)) / (2.0 * f64::from(eps));
        let ana = f64::from(gg[i]);
        let err = (num - ana).abs() / (num.abs() + ana.abs()).max(1e-2);
        worst = worst.max(err);
        assert!(err < 0.03, "gene {i}: numeric {num:.5} vs backprop {ana:.5}");
        checked += 1;
    }
    assert!(checked > 50);
    println!("checked {checked} genes, worst relative error {worst:.4}");
}
