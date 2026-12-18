use cortex_engine::ants::{N_HIDDEN, N_INPUTS, N_OUTPUTS};
use cortex_engine::brain::{Brain, GENOME_LEN};
use cortex_engine::rng::Rng;

#[test]
fn zero_weights_give_neutral_outputs() {
    let b = Brain::from_genome(vec![0.0; GENOME_LEN]).unwrap();
    let mut h = [0.0; N_HIDDEN];
    let mut o = [0.0; N_OUTPUTS];
    b.forward(&[1.0; N_INPUTS], &mut h, &mut o);
    assert!(h.iter().all(|&v| v == 0.0));
    assert_eq!(o[0], 0.0, "turn = tanh(0)");
    assert!(o[1..].iter().all(|&v| (v - 0.5).abs() < 1e-6), "others = sigmoid(0)");
}

#[test]
fn hidden_layer_remembers_past_inputs() {
    let mut rng = Rng::new(4);
    let b = Brain::random(&mut rng);
    let mut h = [0.0; N_HIDDEN];
    let mut o = [0.0; N_OUTPUTS];
    b.forward(&[1.0; N_INPUTS], &mut h, &mut o);
    let after_signal = h;
    // Same (zero) input now, but different history -> different state.
    let mut h_fresh = [0.0; N_HIDDEN];
    b.forward(&[0.0; N_INPUTS], &mut h, &mut o);
    let mut o2 = [0.0; N_OUTPUTS];
    b.forward(&[0.0; N_INPUTS], &mut h_fresh, &mut o2);
    assert_ne!(h, h_fresh, "memory of the earlier input persists");
    assert_ne!(after_signal, [0.0; N_HIDDEN]);
    assert!(h.iter().all(|v| v.abs() <= 1.0));
}

#[test]
fn rejects_wrong_length_or_non_finite_genomes() {
    assert!(Brain::from_genome(vec![0.0; GENOME_LEN - 1]).is_none());
    let mut g = vec![0.0; GENOME_LEN];
    g[3] = f32::NAN;
    assert!(Brain::from_genome(g).is_none());
}
