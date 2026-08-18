use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::{prelude::*, ThreadPoolBuilder};

#[cfg(target_os = "macos")]
mod metal_backend;

const DISTANCE: usize = 3;
const DATA_QUBITS: usize = DISTANCE * DISTANCE;
const PATCH_QUBITS: usize = DATA_QUBITS + 1;
const TOTAL_QUBITS: usize = PATCH_QUBITS * 2;
const PATCH_STATE_SIZE: usize = 1 << PATCH_QUBITS;
const TOTAL_STATE_SIZE: usize = 1 << TOTAL_QUBITS;
const ANCILLA_LOCAL: usize = DATA_QUBITS;
const AS_POSITIONS: [&[usize]; 4] = [&[1, 2, 4, 5], &[0, 3], &[3, 4, 6, 7], &[5, 8]];
const BP_POSITIONS: [&[usize]; 4] = [&[0, 1, 3, 4], &[4, 5, 7, 8], &[6, 7], &[1, 2]];
// One topological serialization of the d=3 parallel syndrome circuit in
// Katsuda et al.  X checks run clockwise from the bottom-right corner, and Z
// checks run clockwise from the top-right corner.  Boundary checks retain
// their positions in the four CNOT slots; omitted slots are noiseless waits in
// the projection model used by this repository.
const KATSUDA_BP_POSITIONS: [&[usize]; 4] = [&[2, 1], &[4, 3, 0, 1], &[8, 7, 4, 5], &[6, 7]];
const KATSUDA_AS_POSITIONS: [&[usize]; 4] = [&[0, 3], &[4, 7, 6, 3], &[2, 5, 4, 1], &[8, 5]];

#[derive(Clone, Copy)]
pub(crate) enum ProjectionSchedule {
    Legacy,
    KatsudaHookSafe,
}

#[derive(Clone, Copy, Default)]
struct Counts {
    projection_accepted: u64,
    target_postselected: u64,
    x_minus: u64,
}

struct TrialConfig<'a> {
    prepared_patch: &'a [Complex64],
    alpha: f64,
    resource_error_rate: f64,
    projection_error_rate: f64,
    operation_error_rate: f64,
    readout_error_rate: f64,
    x_recovery_table: &'a [Vec<usize>],
    z_recovery_table: &'a [Vec<usize>],
    projection_schedule: ProjectionSchedule,
    projection_rounds: usize,
}

impl Counts {
    fn add(self, other: Self) -> Self {
        Self {
            projection_accepted: self.projection_accepted + other.projection_accepted,
            target_postselected: self.target_postselected + other.target_postselected,
            x_minus: self.x_minus + other.x_minus,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RepeatedBellCounts {
    projection_accepted: u64,
    bell_measurement_accepted: u64,
    singlet_count: u64,
}

#[derive(Clone, Copy, Default)]
struct DestructiveBellCounts {
    projection_accepted: u64,
    singlet_count: u64,
}

#[derive(Clone, Default)]
pub(crate) struct PauliFrame {
    x: [[u8; DATA_QUBITS]; 2],
    z: [[u8; DATA_QUBITS]; 2],
}

impl PauliFrame {
    fn support_parity(component: &[u8; DATA_QUBITS], support: &[usize]) -> u8 {
        support
            .iter()
            .fold(0u8, |parity, &local_qubit| parity ^ component[local_qubit])
    }

    pub(crate) fn syndrome(
        &self,
        patch_index: usize,
        x_component: bool,
        positions: &[&[usize]],
    ) -> Vec<u8> {
        let component = if x_component {
            &self.x[patch_index]
        } else {
            &self.z[patch_index]
        };
        positions
            .iter()
            .map(|support| Self::support_parity(component, support))
            .collect()
    }

    pub(crate) fn compose_recovery(
        &mut self,
        patch_index: usize,
        x_component: bool,
        recovery: &[usize],
    ) {
        let component = if x_component {
            &mut self.x[patch_index]
        } else {
            &mut self.z[patch_index]
        };
        for &local_qubit in recovery {
            component[local_qubit] ^= 1;
        }
    }

    pub(crate) fn two_patch_parity_flip(&self, x_basis: bool) -> u8 {
        let support: &[usize] = if x_basis { &[0, 3, 6] } else { &[0, 1, 2] };
        let component = if x_basis { &self.z } else { &self.x };
        Self::support_parity(&component[0], support) ^ Self::support_parity(&component[1], support)
    }
}

impl RepeatedBellCounts {
    fn add(self, other: Self) -> Self {
        Self {
            projection_accepted: self.projection_accepted + other.projection_accepted,
            bell_measurement_accepted: self.bell_measurement_accepted
                + other.bell_measurement_accepted,
            singlet_count: self.singlet_count + other.singlet_count,
        }
    }
}

impl DestructiveBellCounts {
    fn add(self, other: Self) -> Self {
        Self {
            projection_accepted: self.projection_accepted + other.projection_accepted,
            singlet_count: self.singlet_count + other.singlet_count,
        }
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn apply_x(state: &mut [Complex64], qubit: usize) {
    let mask = 1usize << qubit;
    let block = mask << 1;
    for base in (0..state.len()).step_by(block) {
        for offset in 0..mask {
            state.swap(base + offset, base + offset + mask);
        }
    }
}

fn apply_y(state: &mut [Complex64], qubit: usize) {
    let mask = 1usize << qubit;
    let block = mask << 1;
    let imaginary = Complex64::new(0.0, 1.0);
    for base in (0..state.len()).step_by(block) {
        for offset in 0..mask {
            let zero_idx = base + offset;
            let one_idx = zero_idx + mask;
            let zero = state[zero_idx];
            let one = state[one_idx];
            state[zero_idx] = -imaginary * one;
            state[one_idx] = imaginary * zero;
        }
    }
}

fn apply_z(state: &mut [Complex64], qubit: usize) {
    let mask = 1usize << qubit;
    for (index, amplitude) in state.iter_mut().enumerate() {
        if index & mask != 0 {
            *amplitude = -*amplitude;
        }
    }
}

fn apply_sdag(state: &mut [Complex64], qubit: usize) {
    let mask = 1usize << qubit;
    let neg_i = Complex64::new(0.0, -1.0);
    for (index, amplitude) in state.iter_mut().enumerate() {
        if index & mask != 0 {
            *amplitude *= neg_i;
        }
    }
}

fn apply_h(state: &mut [Complex64], qubit: usize) {
    let mask = 1usize << qubit;
    let block = mask << 1;
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    for base in (0..state.len()).step_by(block) {
        for offset in 0..mask {
            let zero_idx = base + offset;
            let one_idx = zero_idx + mask;
            let zero = state[zero_idx];
            let one = state[one_idx];
            state[zero_idx] = (zero + one) * scale;
            state[one_idx] = (zero - one) * scale;
        }
    }
}

fn apply_rz_qulacs(state: &mut [Complex64], qubit: usize, angle: f64) {
    let mask = 1usize << qubit;
    let zero_phase = Complex64::from_polar(1.0, angle / 2.0);
    let one_phase = Complex64::from_polar(1.0, -angle / 2.0);
    for (index, amplitude) in state.iter_mut().enumerate() {
        *amplitude *= if index & mask == 0 {
            zero_phase
        } else {
            one_phase
        };
    }
}

fn apply_native_local_z(state: &mut [Complex64], qubit: usize, theta: f64) {
    let mask = 1usize << qubit;
    let zero_phase = Complex64::from_polar(1.0, -theta / 2.0);
    let one_phase = Complex64::from_polar(1.0, theta / 2.0);
    for (index, amplitude) in state.iter_mut().enumerate() {
        *amplitude *= if index & mask == 0 {
            zero_phase
        } else {
            one_phase
        };
    }
}

fn apply_native_xy(state: &mut [Complex64], qubit: usize, theta: f64, phi: f64) {
    let mask = 1usize << qubit;
    let block = mask << 1;
    let c = (theta / 2.0).cos();
    let s = (theta / 2.0).sin();
    let neg_i_s = Complex64::new(0.0, -s);
    let exp_neg_phi = Complex64::from_polar(1.0, -phi);
    let exp_pos_phi = Complex64::from_polar(1.0, phi);
    for base in (0..state.len()).step_by(block) {
        for offset in 0..mask {
            let zero_idx = base + offset;
            let one_idx = zero_idx + mask;
            let zero = state[zero_idx];
            let one = state[one_idx];
            state[zero_idx] = zero * c + one * neg_i_s * exp_neg_phi;
            state[one_idx] = zero * neg_i_s * exp_pos_phi + one * c;
        }
    }
}

fn apply_native_global_xy(state: &mut [Complex64], n_qubits: usize, theta: f64, phi: f64) {
    for qubit in 0..n_qubits {
        apply_native_xy(state, qubit, theta, phi);
    }
}

fn apply_native_local_h_layer(state: &mut [Complex64], qubits: &[usize]) {
    if qubits.is_empty() {
        return;
    }
    apply_native_global_xy(
        state,
        PATCH_QUBITS,
        -std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
    );
    for &qubit in qubits {
        apply_native_local_z(state, qubit, std::f64::consts::PI);
    }
    apply_native_global_xy(
        state,
        PATCH_QUBITS,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
    );
}

fn apply_native_cz(state: &mut [Complex64], qubit0: usize, qubit1: usize) {
    let mask0 = 1usize << qubit0;
    let mask1 = 1usize << qubit1;
    for (index, amplitude) in state.iter_mut().enumerate() {
        if index & mask0 != 0 && index & mask1 != 0 {
            *amplitude = -*amplitude;
        }
    }
}

fn apply_native_global_h(state: &mut [Complex64]) {
    apply_native_global_xy(
        state,
        PATCH_QUBITS,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::FRAC_PI_2,
    );
    apply_native_global_xy(state, PATCH_QUBITS, std::f64::consts::PI, 0.0);
}

fn apply_native_ver2_logical_zero_d3(state: &mut [Complex64]) {
    apply_native_global_h(state);

    for (control, target) in [(0usize, 3usize), (5, 8)] {
        apply_native_cz(state, control, target);
    }
    apply_native_local_h_layer(state, &[3, 8]);

    for (control, target) in [(2usize, 1usize), (3, 4), (8, 7), (0, 1), (5, 4), (6, 7)] {
        apply_native_cz(state, control, target);
    }
    apply_native_local_h_layer(state, &[1, 4, 7]);
}

fn apply_native_local_h_layer_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubits: &[usize],
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    rng: &mut R,
) {
    if qubits.is_empty() {
        return;
    }
    apply_native_global_xy_noisy(
        state,
        PATCH_QUBITS,
        -std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        global_xy_error_rate,
        rng,
    );
    for &qubit in qubits {
        apply_native_local_z_noisy(state, qubit, std::f64::consts::PI, local_z_error_rate, rng);
    }
    apply_native_global_xy_noisy(
        state,
        PATCH_QUBITS,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        global_xy_error_rate,
        rng,
    );
}

fn apply_native_global_h_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    global_xy_error_rate: f64,
    rng: &mut R,
) {
    apply_native_global_xy_noisy(
        state,
        PATCH_QUBITS,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::FRAC_PI_2,
        global_xy_error_rate,
        rng,
    );
    apply_native_global_xy_noisy(
        state,
        PATCH_QUBITS,
        std::f64::consts::PI,
        0.0,
        global_xy_error_rate,
        rng,
    );
}

fn apply_native_cnot_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    control: usize,
    target: usize,
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    local_cz_error_rate: f64,
    rng: &mut R,
) {
    apply_native_local_h_layer_noisy(
        state,
        &[target],
        global_xy_error_rate,
        local_z_error_rate,
        rng,
    );
    apply_native_cz_noisy(state, control, target, local_cz_error_rate, rng);
    apply_native_local_h_layer_noisy(
        state,
        &[target],
        global_xy_error_rate,
        local_z_error_rate,
        rng,
    );
}

fn apply_native_ver2_logical_zero_d3_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    local_cz_error_rate: f64,
    rng: &mut R,
) {
    apply_native_global_h_noisy(state, global_xy_error_rate, rng);

    for (control, target) in [(0usize, 3usize), (5, 8)] {
        apply_native_cz_noisy(state, control, target, local_cz_error_rate, rng);
    }
    apply_native_local_h_layer_noisy(
        state,
        &[3, 8],
        global_xy_error_rate,
        local_z_error_rate,
        rng,
    );

    for (control, target) in [(2usize, 1usize), (3, 4), (8, 7), (0, 1), (5, 4), (6, 7)] {
        apply_native_cz_noisy(state, control, target, local_cz_error_rate, rng);
    }
    apply_native_local_h_layer_noisy(
        state,
        &[1, 4, 7],
        global_xy_error_rate,
        local_z_error_rate,
        rng,
    );
}

fn apply_native_ver2_logical_x_rotation_d3_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    theta: f64,
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    rng: &mut R,
) {
    for qubit in [0usize, 3, 6] {
        apply_native_local_xy_noisy(
            state,
            qubit,
            theta,
            0.0,
            global_xy_error_rate,
            local_z_error_rate,
            rng,
        );
    }
}

fn measure_stabilizers_native_ver2_d3<R: Rng + ?Sized>(
    state: &mut [Complex64],
    positions: &[&[usize]],
    x_type: bool,
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    local_cz_error_rate: f64,
    rng: &mut R,
) -> Vec<u8> {
    let mut syndrome = Vec::with_capacity(positions.len());
    for stabilizer in positions {
        if x_type {
            apply_native_local_h_layer_noisy(
                state,
                &[ANCILLA_LOCAL],
                global_xy_error_rate,
                local_z_error_rate,
                rng,
            );
        }
        for &data_qubit in *stabilizer {
            if x_type {
                apply_native_cnot_noisy(
                    state,
                    ANCILLA_LOCAL,
                    data_qubit,
                    global_xy_error_rate,
                    local_z_error_rate,
                    local_cz_error_rate,
                    rng,
                );
            } else {
                apply_native_cnot_noisy(
                    state,
                    data_qubit,
                    ANCILLA_LOCAL,
                    global_xy_error_rate,
                    local_z_error_rate,
                    local_cz_error_rate,
                    rng,
                );
            }
        }
        if x_type {
            apply_native_local_h_layer_noisy(
                state,
                &[ANCILLA_LOCAL],
                global_xy_error_rate,
                local_z_error_rate,
                rng,
            );
        }
        let outcome = measure(state, ANCILLA_LOCAL, rng);
        reset_measured_qubit_native(
            state,
            ANCILLA_LOCAL,
            outcome,
            global_xy_error_rate,
            local_z_error_rate,
            rng,
        );
        syndrome.push(outcome);
    }
    syndrome
}

fn sample_logical_z_d3<R: Rng + ?Sized>(state: &[Complex64], rng: &mut R) -> u8 {
    let threshold = rng.gen::<f64>();
    let mut cumulative = 0.0;
    for (index, amplitude) in state.iter().enumerate() {
        cumulative += amplitude.norm_sqr();
        if cumulative >= threshold {
            return ((index & 0b111).count_ones() as u8) & 1;
        }
    }
    0
}

fn recovery_logical_z_flip(recovery: &[usize]) -> u8 {
    recovery
        .iter()
        .fold(0u8, |parity, &qubit| parity ^ u8::from(qubit < DISTANCE))
}

fn run_native_ver2_d3_trial<R: Rng + ?Sized>(
    theta: f64,
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    local_cz_error_rate: f64,
    corrected: bool,
    x_recovery_table: &[Vec<usize>],
    rng: &mut R,
) -> (bool, bool) {
    let mut state = vec![Complex64::new(0.0, 0.0); PATCH_STATE_SIZE];
    state[0] = Complex64::new(1.0, 0.0);
    apply_native_ver2_logical_zero_d3_noisy(
        &mut state,
        global_xy_error_rate,
        local_z_error_rate,
        local_cz_error_rate,
        rng,
    );
    apply_native_ver2_logical_x_rotation_d3_noisy(
        &mut state,
        theta,
        global_xy_error_rate,
        local_z_error_rate,
        rng,
    );
    let final_bp = measure_stabilizers_native_ver2_d3(
        &mut state,
        &BP_POSITIONS,
        true,
        global_xy_error_rate,
        local_z_error_rate,
        local_cz_error_rate,
        rng,
    );
    let final_as = measure_stabilizers_native_ver2_d3(
        &mut state,
        &AS_POSITIONS,
        false,
        global_xy_error_rate,
        local_z_error_rate,
        local_cz_error_rate,
        rng,
    );
    let actual_flip = sample_logical_z_d3(&state, rng);
    if corrected {
        let recovery = &x_recovery_table[syndrome_index(&final_as)];
        let predicted_flip = recovery_logical_z_flip(recovery);
        (true, (actual_flip ^ predicted_flip) == 1)
    } else if final_bp.iter().all(|&bit| bit == 0) && final_as.iter().all(|&bit| bit == 0) {
        (true, actual_flip == 1)
    } else {
        (false, false)
    }
}

fn apply_cnot(state: &mut [Complex64], control: usize, target: usize) {
    let control_mask = 1usize << control;
    let target_mask = 1usize << target;
    for index in 0..state.len() {
        if index & control_mask != 0 && index & target_mask == 0 {
            state.swap(index, index | target_mask);
        }
    }
}

fn measurement_probability_one(state: &[Complex64], qubit: usize) -> f64 {
    let mask = 1usize << qubit;
    state
        .iter()
        .enumerate()
        .filter(|(index, _)| index & mask != 0)
        .map(|(_, amplitude)| amplitude.norm_sqr())
        .sum::<f64>()
        .clamp(0.0, 1.0)
}

fn collapse_measurement(state: &mut [Complex64], qubit: usize, outcome: u8) -> f64 {
    let probability_one = measurement_probability_one(state, qubit);
    let probability = if outcome == 1 {
        probability_one
    } else {
        1.0 - probability_one
    };
    if probability <= 1.0e-15 {
        return 0.0;
    }

    let mask = 1usize << qubit;
    let scale = probability.sqrt().recip();
    for (index, amplitude) in state.iter_mut().enumerate() {
        let bit = u8::from(index & mask != 0);
        if bit == outcome {
            *amplitude *= scale;
        } else {
            *amplitude = Complex64::new(0.0, 0.0);
        }
    }
    probability
}

fn measure<R: Rng + ?Sized>(state: &mut [Complex64], qubit: usize, rng: &mut R) -> u8 {
    let probability_one = measurement_probability_one(state, qubit);
    let outcome = u8::from(rng.gen::<f64>() < probability_one);
    collapse_measurement(state, qubit, outcome);
    outcome
}

fn reset_measured_qubit(state: &mut [Complex64], qubit: usize, outcome: u8) {
    if outcome == 1 {
        apply_x(state, qubit);
    }
}

fn apply_pauli(state: &mut [Complex64], qubit: usize, pauli: usize) {
    match pauli {
        0 => {}
        1 => apply_x(state, qubit),
        2 => apply_y(state, qubit),
        3 => apply_z(state, qubit),
        _ => unreachable!("Pauli index must be in 0..=3"),
    }
}

fn apply_two_qubit_depolarizing<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit0: usize,
    qubit1: usize,
    error_rate: f64,
    rng: &mut R,
) {
    if error_rate <= 0.0 || rng.gen::<f64>() >= error_rate {
        return;
    }
    let error_index = rng.gen_range(1usize..16usize);
    apply_pauli(state, qubit0, error_index & 0b11);
    apply_pauli(state, qubit1, (error_index >> 2) & 0b11);
}

fn apply_single_qubit_depolarizing<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit: usize,
    error_rate: f64,
    rng: &mut R,
) {
    if error_rate <= 0.0 || rng.gen::<f64>() >= error_rate {
        return;
    }
    let error_index = rng.gen_range(1usize..4usize);
    apply_pauli(state, qubit, error_index);
}

fn apply_native_global_xy_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    n_qubits: usize,
    theta: f64,
    phi: f64,
    error_rate: f64,
    rng: &mut R,
) {
    apply_native_global_xy(state, n_qubits, theta, phi);
    for qubit in 0..n_qubits {
        apply_single_qubit_depolarizing(state, qubit, error_rate, rng);
    }
}

fn apply_native_local_z_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit: usize,
    theta: f64,
    error_rate: f64,
    rng: &mut R,
) {
    apply_native_local_z(state, qubit, theta);
    apply_single_qubit_depolarizing(state, qubit, error_rate, rng);
}

fn apply_native_cz_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit0: usize,
    qubit1: usize,
    error_rate: f64,
    rng: &mut R,
) {
    apply_native_cz(state, qubit0, qubit1);
    apply_two_qubit_depolarizing(state, qubit0, qubit1, error_rate, rng);
}

fn apply_native_local_xy_noisy<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit: usize,
    theta: f64,
    phi: f64,
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    rng: &mut R,
) {
    apply_native_global_xy_noisy(
        state,
        PATCH_QUBITS,
        -std::f64::consts::FRAC_PI_2,
        phi + std::f64::consts::FRAC_PI_2,
        global_xy_error_rate,
        rng,
    );
    apply_native_local_z_noisy(state, qubit, theta, local_z_error_rate, rng);
    apply_native_global_xy_noisy(
        state,
        PATCH_QUBITS,
        std::f64::consts::FRAC_PI_2,
        phi + std::f64::consts::FRAC_PI_2,
        global_xy_error_rate,
        rng,
    );
}

fn reset_measured_qubit_native<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit: usize,
    outcome: u8,
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    rng: &mut R,
) {
    if outcome == 1 {
        apply_native_local_xy_noisy(
            state,
            qubit,
            std::f64::consts::PI,
            0.0,
            global_xy_error_rate,
            local_z_error_rate,
            rng,
        );
    }
}

fn rotate_resource_patch<R: Rng + ?Sized>(
    state: &mut [Complex64],
    alpha: f64,
    resource_error_rate: f64,
    rng: &mut R,
) {
    for qubit in 0..DISTANCE {
        apply_rz_qulacs(state, qubit, -2.0 * alpha);
    }
    let z_error_rate = resource_error_rate / 3.0;
    for qubit in 0..DISTANCE {
        if rng.gen::<f64>() < z_error_rate {
            apply_z(state, qubit);
        }
    }
}

fn measure_stabilizers<R: Rng + ?Sized>(
    state: &mut [Complex64],
    positions: &[&[usize]],
    x_type: bool,
    qubit_offset: usize,
    ancilla: usize,
    operation_error_rate: f64,
    rng: &mut R,
) -> Vec<u8> {
    let mut syndrome = Vec::with_capacity(positions.len());
    for stabilizer in positions {
        if x_type {
            apply_h(state, ancilla);
        }
        for &local_qubit in *stabilizer {
            let data_qubit = qubit_offset + local_qubit;
            if x_type {
                apply_cnot(state, ancilla, data_qubit);
            } else {
                apply_cnot(state, data_qubit, ancilla);
            }
            apply_two_qubit_depolarizing(state, ancilla, data_qubit, operation_error_rate, rng);
        }
        if x_type {
            apply_h(state, ancilla);
        }
        let outcome = measure(state, ancilla, rng);
        reset_measured_qubit(state, ancilla, outcome);
        syndrome.push(outcome);
    }
    syndrome
}

pub(crate) fn project_patch<R: Rng + ?Sized>(
    state: &mut [Complex64],
    operation_error_rate: f64,
    rng: &mut R,
    schedule: ProjectionSchedule,
    rounds: usize,
) -> bool {
    let (bp_positions, as_positions) = match schedule {
        ProjectionSchedule::Legacy => (&BP_POSITIONS, &AS_POSITIONS),
        ProjectionSchedule::KatsudaHookSafe => (&KATSUDA_BP_POSITIONS, &KATSUDA_AS_POSITIONS),
    };
    let mut accepted = true;
    for _ in 0..rounds {
        let bp = measure_stabilizers(
            state,
            bp_positions,
            true,
            0,
            ANCILLA_LOCAL,
            operation_error_rate,
            rng,
        );
        if matches!(schedule, ProjectionSchedule::Legacy) && bp.iter().any(|&bit| bit != 0) {
            return false;
        }
        let as_syndrome = measure_stabilizers(
            state,
            as_positions,
            false,
            0,
            ANCILLA_LOCAL,
            operation_error_rate,
            rng,
        );
        accepted &= bp.iter().all(|&bit| bit == 0) && as_syndrome.iter().all(|&bit| bit == 0);
    }
    accepted
}

fn postselect_stabilizers_zero(
    state: &mut [Complex64],
    positions: &[&[usize]],
    x_type: bool,
) -> f64 {
    let mut branch_probability = 1.0;
    for stabilizer in positions {
        if x_type {
            apply_h(state, ANCILLA_LOCAL);
        }
        for &data_qubit in *stabilizer {
            if x_type {
                apply_cnot(state, ANCILLA_LOCAL, data_qubit);
            } else {
                apply_cnot(state, data_qubit, ANCILLA_LOCAL);
            }
        }
        if x_type {
            apply_h(state, ANCILLA_LOCAL);
        }
        let probability_zero = collapse_measurement(state, ANCILLA_LOCAL, 0);
        branch_probability *= probability_zero;
        if probability_zero == 0.0 {
            return 0.0;
        }
    }
    branch_probability
}

fn syndrome_index(syndrome: &[u8]) -> usize {
    syndrome
        .iter()
        .enumerate()
        .fold(0usize, |index, (bit_index, &bit)| {
            index | ((bit as usize) << bit_index)
        })
}

pub(crate) fn detection_event_index(syndrome_history: &[Vec<u8>]) -> usize {
    let mut previous = vec![0u8; syndrome_history[0].len()];
    let mut event_index = 0usize;
    for (round_index, syndrome) in syndrome_history.iter().enumerate() {
        for (stabilizer_index, &bit) in syndrome.iter().enumerate() {
            let event = bit ^ previous[stabilizer_index];
            let bit_index = (round_index * syndrome.len()) + stabilizer_index;
            event_index |= (event as usize) << bit_index;
        }
        previous.copy_from_slice(syndrome);
    }
    event_index
}

fn update_pauli_frame_from_spacetime_qec<R: Rng + ?Sized>(
    state: &mut [Complex64],
    frame: &mut PauliFrame,
    qec_cycles: usize,
    x_recovery_table: &[Vec<usize>],
    z_recovery_table: &[Vec<usize>],
    operation_error_rate: f64,
    rng: &mut R,
) {
    let mut as_histories = [
        Vec::with_capacity(qec_cycles),
        Vec::with_capacity(qec_cycles),
    ];
    let mut bp_histories = [
        Vec::with_capacity(qec_cycles),
        Vec::with_capacity(qec_cycles),
    ];
    let frame_as = [
        frame.syndrome(0, true, &AS_POSITIONS),
        frame.syndrome(1, true, &AS_POSITIONS),
    ];
    let frame_bp = [
        frame.syndrome(0, false, &BP_POSITIONS),
        frame.syndrome(1, false, &BP_POSITIONS),
    ];

    for _ in 0..qec_cycles {
        for patch_index in 0..2 {
            let qubit_offset = patch_index * PATCH_QUBITS;
            let ancilla = qubit_offset + ANCILLA_LOCAL;
            let mut measured_as = measure_stabilizers(
                state,
                &AS_POSITIONS,
                false,
                qubit_offset,
                ancilla,
                operation_error_rate,
                rng,
            );
            for (bit, &tracked) in measured_as.iter_mut().zip(&frame_as[patch_index]) {
                *bit = noisy_readout_bit(*bit, operation_error_rate, rng) ^ tracked;
            }
            as_histories[patch_index].push(measured_as);

            let mut measured_bp = measure_stabilizers(
                state,
                &BP_POSITIONS,
                true,
                qubit_offset,
                ancilla,
                operation_error_rate,
                rng,
            );
            for (bit, &tracked) in measured_bp.iter_mut().zip(&frame_bp[patch_index]) {
                *bit = noisy_readout_bit(*bit, operation_error_rate, rng) ^ tracked;
            }
            bp_histories[patch_index].push(measured_bp);
        }
    }

    for patch_index in 0..2 {
        let x_index = detection_event_index(&as_histories[patch_index]);
        let z_index = detection_event_index(&bp_histories[patch_index]);
        frame.compose_recovery(patch_index, true, &x_recovery_table[x_index]);
        frame.compose_recovery(patch_index, false, &z_recovery_table[z_index]);
    }
}

fn tensor_patches(control: &[Complex64], target: &[Complex64]) -> Vec<Complex64> {
    let mut combined = vec![Complex64::new(0.0, 0.0); TOTAL_STATE_SIZE];
    for (target_index, &target_amplitude) in target.iter().enumerate() {
        let base = target_index << PATCH_QUBITS;
        for (control_index, &control_amplitude) in control.iter().enumerate() {
            combined[base | control_index] = control_amplitude * target_amplitude;
        }
    }
    combined
}

fn apply_transversal_cnot<R: Rng + ?Sized>(
    state: &mut [Complex64],
    operation_error_rate: f64,
    rng: &mut R,
) {
    for local_qubit in 0..DATA_QUBITS {
        let control = local_qubit;
        let target = PATCH_QUBITS + local_qubit;
        apply_cnot(state, control, target);
        apply_two_qubit_depolarizing(state, control, target, operation_error_rate, rng);
    }
}

fn noisy_readout_bit<R: Rng + ?Sized>(outcome: u8, readout_error_rate: f64, rng: &mut R) -> u8 {
    if readout_error_rate > 0.0 && rng.gen::<f64>() < readout_error_rate {
        outcome ^ 1
    } else {
        outcome
    }
}

fn measure_two_patch_xx_parity<R: Rng + ?Sized>(
    state: &mut [Complex64],
    operation_error_rate: f64,
    rng: &mut R,
) -> u8 {
    let ancilla = ANCILLA_LOCAL;
    apply_h(state, ancilla);
    for patch_offset in [0usize, PATCH_QUBITS] {
        for local_qubit in [0usize, 3, 6] {
            let data_qubit = patch_offset + local_qubit;
            apply_cnot(state, ancilla, data_qubit);
            apply_two_qubit_depolarizing(state, ancilla, data_qubit, operation_error_rate, rng);
        }
    }
    apply_h(state, ancilla);
    let outcome = measure(state, ancilla, rng);
    reset_measured_qubit(state, ancilla, outcome);
    noisy_readout_bit(outcome, operation_error_rate, rng)
}

fn measure_two_patch_zz_parity<R: Rng + ?Sized>(
    state: &mut [Complex64],
    operation_error_rate: f64,
    rng: &mut R,
) -> u8 {
    let ancilla = ANCILLA_LOCAL;
    for patch_offset in [0usize, PATCH_QUBITS] {
        for local_qubit in [0usize, 1, 2] {
            let data_qubit = patch_offset + local_qubit;
            apply_cnot(state, data_qubit, ancilla);
            apply_two_qubit_depolarizing(state, data_qubit, ancilla, operation_error_rate, rng);
        }
    }
    let outcome = measure(state, ancilla, rng);
    reset_measured_qubit(state, ancilla, outcome);
    noisy_readout_bit(outcome, operation_error_rate, rng)
}

fn measure_logical_x_destructive_decoded<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit_offset: usize,
    readout_error_rate: f64,
    z_recovery_table: &[Vec<usize>],
    rng: &mut R,
) -> u8 {
    let mut outcomes = [0u8; DATA_QUBITS];
    for (local_qubit, outcome) in outcomes.iter_mut().enumerate() {
        let qubit = qubit_offset + local_qubit;
        apply_h(state, qubit);
        *outcome = measure(state, qubit, rng);
    }
    for outcome in &mut outcomes {
        *outcome = noisy_readout_bit(*outcome, readout_error_rate, rng);
    }

    let syndrome: Vec<u8> = BP_POSITIONS
        .iter()
        .map(|support| {
            support
                .iter()
                .fold(0u8, |parity, &local_qubit| parity ^ outcomes[local_qubit])
        })
        .collect();
    let raw_parity = [0usize, 3, 6]
        .into_iter()
        .fold(0u8, |parity, local_qubit| parity ^ outcomes[local_qubit]);
    let recovery_parity = z_recovery_table[syndrome_index(&syndrome)]
        .iter()
        .fold(0u8, |parity, &local_qubit| {
            parity ^ u8::from([0usize, 3, 6].contains(&local_qubit))
        });
    raw_parity ^ recovery_parity
}

fn measure_logical_z_destructive_decoded<R: Rng + ?Sized>(
    state: &mut [Complex64],
    qubit_offset: usize,
    readout_error_rate: f64,
    x_recovery_table: &[Vec<usize>],
    rng: &mut R,
) -> u8 {
    let mut outcomes = [0u8; DATA_QUBITS];
    for (local_qubit, outcome) in outcomes.iter_mut().enumerate() {
        *outcome = measure(state, qubit_offset + local_qubit, rng);
    }
    for outcome in &mut outcomes {
        *outcome = noisy_readout_bit(*outcome, readout_error_rate, rng);
    }

    let syndrome: Vec<u8> = AS_POSITIONS
        .iter()
        .map(|support| {
            support
                .iter()
                .fold(0u8, |parity, &local_qubit| parity ^ outcomes[local_qubit])
        })
        .collect();
    let raw_parity = [0usize, 1, 2]
        .into_iter()
        .fold(0u8, |parity, local_qubit| parity ^ outcomes[local_qubit]);
    let recovery_parity = x_recovery_table[syndrome_index(&syndrome)]
        .iter()
        .fold(0u8, |parity, &local_qubit| {
            parity ^ u8::from([0usize, 1, 2].contains(&local_qubit))
        });
    raw_parity ^ recovery_parity
}

fn consistent_repeated_bit(bits: &[u8]) -> Option<u8> {
    let (&first, rest) = bits.split_first()?;
    rest.iter().all(|&bit| bit == first).then_some(first)
}

fn measure_repeated_bell_parities<R: Rng + ?Sized>(
    state: &mut [Complex64],
    operation_error_rate: f64,
    parity_rounds: usize,
    qec_cycles_per_parity: usize,
    x_recovery_table: &[Vec<usize>],
    z_recovery_table: &[Vec<usize>],
    rng: &mut R,
) -> Option<(u8, u8)> {
    let mut frame = PauliFrame::default();
    let mut xx_history = Vec::with_capacity(parity_rounds);
    for _ in 0..parity_rounds {
        if qec_cycles_per_parity > 0 {
            update_pauli_frame_from_spacetime_qec(
                state,
                &mut frame,
                qec_cycles_per_parity,
                x_recovery_table,
                z_recovery_table,
                operation_error_rate,
                rng,
            );
        }
        let measured = measure_two_patch_xx_parity(state, operation_error_rate, rng);
        xx_history.push(measured ^ frame.two_patch_parity_flip(true));
    }
    let xx_bit = consistent_repeated_bit(&xx_history)?;

    let mut zz_history = Vec::with_capacity(parity_rounds);
    for _ in 0..parity_rounds {
        if qec_cycles_per_parity > 0 {
            update_pauli_frame_from_spacetime_qec(
                state,
                &mut frame,
                qec_cycles_per_parity,
                x_recovery_table,
                z_recovery_table,
                operation_error_rate,
                rng,
            );
        }
        let measured = measure_two_patch_zz_parity(state, operation_error_rate, rng);
        zz_history.push(measured ^ frame.two_patch_parity_flip(false));
    }
    let zz_bit = consistent_repeated_bit(&zz_history)?;

    Some((xx_bit, zz_bit))
}

fn run_trial(config: &TrialConfig<'_>, seed: u64) -> Counts {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut control_patch = config.prepared_patch.to_vec();
    let mut target_patch = config.prepared_patch.to_vec();

    rotate_resource_patch(
        &mut control_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    rotate_resource_patch(
        &mut target_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut control_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) || !project_patch(
        &mut target_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return Counts::default();
    }

    let mut counts = Counts {
        projection_accepted: 1,
        ..Counts::default()
    };
    let mut state = tensor_patches(&control_patch, &target_patch);
    apply_transversal_cnot(&mut state, config.operation_error_rate, &mut rng);

    let target_z = measure_logical_z_destructive_decoded(
        &mut state,
        PATCH_QUBITS,
        config.readout_error_rate,
        config.x_recovery_table,
        &mut rng,
    );
    if target_z != 1 {
        return counts;
    }
    counts.target_postselected = 1;
    if measure_logical_x_destructive_decoded(
        &mut state,
        0,
        config.readout_error_rate,
        config.z_recovery_table,
        &mut rng,
    ) == 1
    {
        counts.x_minus = 1;
    }
    counts
}

fn run_trial_repeated_bell(
    config: &TrialConfig<'_>,
    seed: u64,
    parity_rounds: usize,
    qec_cycles_per_parity: usize,
) -> RepeatedBellCounts {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut control_patch = config.prepared_patch.to_vec();
    let mut target_patch = config.prepared_patch.to_vec();

    rotate_resource_patch(
        &mut control_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    rotate_resource_patch(
        &mut target_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut control_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) || !project_patch(
        &mut target_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return RepeatedBellCounts::default();
    }

    let mut counts = RepeatedBellCounts {
        projection_accepted: 1,
        ..RepeatedBellCounts::default()
    };
    let mut state = tensor_patches(&control_patch, &target_patch);
    let Some((xx_bit, zz_bit)) = measure_repeated_bell_parities(
        &mut state,
        config.operation_error_rate,
        parity_rounds,
        qec_cycles_per_parity,
        config.x_recovery_table,
        config.z_recovery_table,
        &mut rng,
    ) else {
        return counts;
    };
    counts.bell_measurement_accepted = 1;
    if xx_bit == 1 && zz_bit == 1 {
        counts.singlet_count = 1;
    }
    counts
}

fn run_trial_destructive_bell(config: &TrialConfig<'_>, seed: u64) -> DestructiveBellCounts {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut control_patch = config.prepared_patch.to_vec();
    let mut target_patch = config.prepared_patch.to_vec();

    rotate_resource_patch(
        &mut control_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    rotate_resource_patch(
        &mut target_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut control_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) || !project_patch(
        &mut target_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return DestructiveBellCounts::default();
    }

    let mut state = tensor_patches(&control_patch, &target_patch);
    let zz_bit = measure_two_patch_zz_parity(&mut state, config.operation_error_rate, &mut rng);
    if zz_bit == 0 {
        return DestructiveBellCounts {
            projection_accepted: 1,
            singlet_count: 0,
        };
    }
    let xx_bit = measure_logical_x_destructive_decoded(
        &mut state,
        0,
        config.operation_error_rate,
        config.z_recovery_table,
        &mut rng,
    ) ^ measure_logical_x_destructive_decoded(
        &mut state,
        PATCH_QUBITS,
        config.operation_error_rate,
        config.z_recovery_table,
        &mut rng,
    );

    DestructiveBellCounts {
        projection_accepted: 1,
        singlet_count: u64::from(zz_bit == 1 && xx_bit == 1),
    }
}

// Logical Pauli-support tables mirror `logical_pauli_support(distance=3, basis)` in
// src/simulations/logical/logical_coherence.py. Pauli codes reuse the apply_pauli
// convention: 1 = X, 2 = Y, 3 = Z. They denote the measurement basis for each qubit,
// not an error to inject.
#[derive(Clone, Copy)]
pub(crate) enum PauliBasis {
    X,
    Y,
    Z,
}

impl PauliBasis {
    fn from_str(basis: &str) -> PyResult<Self> {
        match basis {
            "X" => Ok(PauliBasis::X),
            "Y" => Ok(PauliBasis::Y),
            "Z" => Ok(PauliBasis::Z),
            _ => Err(PyValueError::new_err("basis must be one of 'X', 'Y', 'Z'")),
        }
    }
}

const X_SUPPORT: [(usize, u8); 3] = [(0, 1), (3, 1), (6, 1)];
const Z_SUPPORT: [(usize, u8); 3] = [(0, 3), (1, 3), (2, 3)];
const Y_SUPPORT: [(usize, u8); 5] = [(0, 2), (3, 1), (6, 1), (1, 3), (2, 3)];

pub(crate) fn logical_pauli_support(basis: PauliBasis) -> &'static [(usize, u8)] {
    match basis {
        PauliBasis::X => &X_SUPPORT,
        PauliBasis::Y => &Y_SUPPORT,
        PauliBasis::Z => &Z_SUPPORT,
    }
}

fn rotate_to_measurement_basis(state: &mut [Complex64], qubit: usize, pauli: u8) {
    match pauli {
        1 => apply_h(state, qubit),
        2 => {
            apply_sdag(state, qubit);
            apply_h(state, qubit);
        }
        3 => {}
        _ => unreachable!("pauli code must be 1 (X), 2 (Y), or 3 (Z)"),
    }
}

fn measure_logical_pauli_parity<R: Rng + ?Sized>(
    state: &mut [Complex64],
    basis: PauliBasis,
    readout_error_rate: f64,
    rng: &mut R,
) -> u8 {
    logical_pauli_support(basis)
        .iter()
        .fold(0u8, |parity, &(qubit, pauli)| {
            rotate_to_measurement_basis(state, qubit, pauli);
            let outcome = measure(state, qubit, rng);
            parity ^ noisy_readout_bit(outcome, readout_error_rate, rng)
        })
}

#[derive(Clone, Copy, Default)]
pub(crate) struct PauliCounts {
    pub(crate) projection_accepted: u64,
    pub(crate) minus_count: u64,
}

impl PauliCounts {
    fn add(self, other: Self) -> Self {
        Self {
            projection_accepted: self.projection_accepted + other.projection_accepted,
            minus_count: self.minus_count + other.minus_count,
        }
    }
}

pub(crate) struct PauliTrialConfig<'a> {
    pub(crate) prepared_patch: &'a [Complex64],
    pub(crate) alpha: f64,
    pub(crate) resource_error_rate: f64,
    pub(crate) projection_error_rate: f64,
    pub(crate) readout_error_rate: f64,
    pub(crate) x_recovery_table: &'a [Vec<usize>],
    pub(crate) z_recovery_table: &'a [Vec<usize>],
    pub(crate) projection_schedule: ProjectionSchedule,
    pub(crate) projection_rounds: usize,
}

fn run_trial_pauli(config: &PauliTrialConfig<'_>, seed: u64, basis: PauliBasis) -> PauliCounts {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut patch = config.prepared_patch.to_vec();
    rotate_resource_patch(
        &mut patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return PauliCounts::default();
    }
    let minus_bit = match basis {
        PauliBasis::X => measure_logical_x_destructive_decoded(
            &mut patch,
            0,
            config.readout_error_rate,
            config.z_recovery_table,
            &mut rng,
        ),
        PauliBasis::Z => measure_logical_z_destructive_decoded(
            &mut patch,
            0,
            config.readout_error_rate,
            config.x_recovery_table,
            &mut rng,
        ),
        PauliBasis::Y => {
            measure_logical_pauli_parity(&mut patch, basis, config.readout_error_rate, &mut rng)
        }
    };
    PauliCounts {
        projection_accepted: 1,
        minus_count: minus_bit as u64,
    }
}

fn validate_probability(name: &str, value: f64) -> PyResult<()> {
    if !(0.0..=1.0).contains(&value) {
        return Err(PyValueError::new_err(format!(
            "{name} must satisfy 0 <= value <= 1"
        )));
    }
    Ok(())
}

fn validate_recovery_table(name: &str, table: &[Vec<usize>]) -> PyResult<()> {
    if table.len() != 1 << AS_POSITIONS.len() {
        return Err(PyValueError::new_err(format!(
            "{name} must contain 16 syndrome entries"
        )));
    }
    if table.iter().flatten().any(|&qubit| qubit >= DATA_QUBITS) {
        return Err(PyValueError::new_err(format!(
            "{name} contains an invalid data-qubit index"
        )));
    }
    Ok(())
}

fn validate_spacetime_recovery_table(
    name: &str,
    table: &[Vec<usize>],
    qec_cycles: usize,
) -> PyResult<()> {
    if qec_cycles == 0 {
        return Ok(());
    }
    let expected_entries = 1usize << (AS_POSITIONS.len() * qec_cycles);
    if table.len() != expected_entries {
        return Err(PyValueError::new_err(format!(
            "{name} must contain {expected_entries} syndrome-history entries"
        )));
    }
    if table.iter().flatten().any(|&qubit| qubit >= DATA_QUBITS) {
        return Err(PyValueError::new_err(format!(
            "{name} contains an invalid data-qubit index"
        )));
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    projection_error_rate,
    operation_error_rate,
    readout_error_rate,
    shots,
    seed,
    qec_cycle_period,
    threads,
    x_recovery_table,
    z_recovery_table,
    hook_safe_projection = false,
    projection_rounds = 1
))]
fn run_chunk(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    projection_error_rate: f64,
    operation_error_rate: f64,
    readout_error_rate: f64,
    shots: usize,
    seed: u64,
    qec_cycle_period: i64,
    threads: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
    hook_safe_projection: bool,
    projection_rounds: usize,
) -> PyResult<(u64, u64, u64)> {
    let _ = qec_cycle_period;
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("projection_error_rate", projection_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    validate_probability("readout_error_rate", readout_error_rate)?;
    validate_recovery_table("x_recovery_table", &x_recovery_table)?;
    validate_recovery_table("z_recovery_table", &z_recovery_table)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if projection_rounds == 0 {
        return Err(PyValueError::new_err("projection_rounds must be positive"));
    }
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let prepared = prepared.to_vec();

    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let config = TrialConfig {
        prepared_patch: &prepared,
        alpha,
        resource_error_rate,
        projection_error_rate,
        operation_error_rate,
        readout_error_rate,
        x_recovery_table: &x_recovery_table,
        z_recovery_table: &z_recovery_table,
        projection_schedule: if hook_safe_projection {
            ProjectionSchedule::KatsudaHookSafe
        } else {
            ProjectionSchedule::Legacy
        },
        projection_rounds,
    };
    let counts = py.allow_threads(|| {
        pool.install(|| {
            (0..shots)
                .into_par_iter()
                .map(|shot| run_trial(&config, splitmix64(seed ^ shot as u64)))
                .reduce(Counts::default, Counts::add)
        })
    });
    Ok((
        counts.projection_accepted,
        counts.target_postselected,
        counts.x_minus,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    projection_error_rate,
    operation_error_rate,
    readout_error_rate,
    basis,
    shots,
    seed,
    threads,
    x_recovery_table,
    z_recovery_table,
    hook_safe_projection = false,
    projection_rounds = 1
))]
fn run_chunk_pauli(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    projection_error_rate: f64,
    operation_error_rate: f64,
    readout_error_rate: f64,
    basis: &str,
    shots: usize,
    seed: u64,
    threads: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
    hook_safe_projection: bool,
    projection_rounds: usize,
) -> PyResult<(u64, u64)> {
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("projection_error_rate", projection_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    validate_probability("readout_error_rate", readout_error_rate)?;
    let pauli_basis = PauliBasis::from_str(basis)?;
    validate_recovery_table("x_recovery_table", &x_recovery_table)?;
    validate_recovery_table("z_recovery_table", &z_recovery_table)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if projection_rounds == 0 {
        return Err(PyValueError::new_err("projection_rounds must be positive"));
    }
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let prepared = prepared.to_vec();

    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let config = PauliTrialConfig {
        prepared_patch: &prepared,
        alpha,
        resource_error_rate,
        projection_error_rate,
        readout_error_rate,
        x_recovery_table: &x_recovery_table,
        z_recovery_table: &z_recovery_table,
        projection_schedule: if hook_safe_projection {
            ProjectionSchedule::KatsudaHookSafe
        } else {
            ProjectionSchedule::Legacy
        },
        projection_rounds,
    };
    let counts = py.allow_threads(|| {
        pool.install(|| {
            (0..shots)
                .into_par_iter()
                .map(|shot| run_trial_pauli(&config, splitmix64(seed ^ shot as u64), pauli_basis))
                .reduce(PauliCounts::default, PauliCounts::add)
        })
    });
    Ok((counts.projection_accepted, counts.minus_count))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    operation_error_rate,
    readout_error_rate,
    shots,
    seed,
    threads,
    parity_rounds,
    qec_cycles_per_parity,
    x_recovery_table,
    z_recovery_table
))]
fn run_chunk_repeated_bell(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    operation_error_rate: f64,
    readout_error_rate: f64,
    shots: usize,
    seed: u64,
    threads: usize,
    parity_rounds: usize,
    qec_cycles_per_parity: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
) -> PyResult<(u64, u64, u64)> {
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    validate_probability("readout_error_rate", readout_error_rate)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if parity_rounds == 0 {
        return Err(PyValueError::new_err("parity_rounds must be positive"));
    }
    validate_spacetime_recovery_table(
        "x_recovery_table",
        &x_recovery_table,
        qec_cycles_per_parity,
    )?;
    validate_spacetime_recovery_table(
        "z_recovery_table",
        &z_recovery_table,
        qec_cycles_per_parity,
    )?;
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let prepared = prepared.to_vec();

    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let config = TrialConfig {
        prepared_patch: &prepared,
        alpha,
        resource_error_rate,
        projection_error_rate: operation_error_rate,
        operation_error_rate,
        readout_error_rate: operation_error_rate,
        x_recovery_table: &x_recovery_table,
        z_recovery_table: &z_recovery_table,
        projection_schedule: ProjectionSchedule::Legacy,
        projection_rounds: 1,
    };
    let counts = py.allow_threads(|| {
        pool.install(|| {
            (0..shots)
                .into_par_iter()
                .map(|shot| {
                    run_trial_repeated_bell(
                        &config,
                        splitmix64(seed ^ shot as u64),
                        parity_rounds,
                        qec_cycles_per_parity,
                    )
                })
                .reduce(RepeatedBellCounts::default, RepeatedBellCounts::add)
        })
    });
    Ok((
        counts.projection_accepted,
        counts.bell_measurement_accepted,
        counts.singlet_count,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    operation_error_rate,
    readout_error_rate,
    shots,
    seed,
    threads,
    x_recovery_table,
    z_recovery_table
))]
fn run_chunk_destructive_bell(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    operation_error_rate: f64,
    readout_error_rate: f64,
    shots: usize,
    seed: u64,
    threads: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
) -> PyResult<(u64, u64)> {
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    validate_probability("readout_error_rate", readout_error_rate)?;
    validate_recovery_table("x_recovery_table", &x_recovery_table)?;
    validate_recovery_table("z_recovery_table", &z_recovery_table)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let prepared = prepared.to_vec();

    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let config = TrialConfig {
        prepared_patch: &prepared,
        alpha,
        resource_error_rate,
        projection_error_rate: operation_error_rate,
        operation_error_rate,
        readout_error_rate: operation_error_rate,
        x_recovery_table: &x_recovery_table,
        z_recovery_table: &z_recovery_table,
        projection_schedule: ProjectionSchedule::Legacy,
        projection_rounds: 1,
    };
    let counts = py.allow_threads(|| {
        pool.install(|| {
            (0..shots)
                .into_par_iter()
                .map(|shot| run_trial_destructive_bell(&config, splitmix64(seed ^ shot as u64)))
                .reduce(DestructiveBellCounts::default, DestructiveBellCounts::add)
        })
    });
    Ok((counts.projection_accepted, counts.singlet_count))
}

#[pyfunction]
fn debug_pauli_measurement_branch<'py>(
    py: Python<'py>,
    prepared_patch: PyReadonlyArray1<'py, Complex64>,
    alpha: f64,
    z_error_mask: u8,
    basis: &str,
    forced_bits: Vec<u8>,
) -> PyResult<(f64, Bound<'py, PyArray1<Complex64>>, u8)> {
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let pauli_basis = PauliBasis::from_str(basis)?;
    let support = logical_pauli_support(pauli_basis);
    if forced_bits.len() != support.len() {
        return Err(PyValueError::new_err(format!(
            "forced_bits must contain {} entries for basis {basis}",
            support.len()
        )));
    }

    let mut state = prepared.to_vec();
    for qubit in 0..DISTANCE {
        apply_rz_qulacs(&mut state, qubit, -2.0 * alpha);
        if z_error_mask & (1 << qubit) != 0 {
            apply_z(&mut state, qubit);
        }
    }

    let bp_probability = postselect_stabilizers_zero(&mut state, &BP_POSITIONS, true);
    let as_probability = if bp_probability > 0.0 {
        postselect_stabilizers_zero(&mut state, &AS_POSITIONS, false)
    } else {
        0.0
    };
    let mut branch_probability = bp_probability * as_probability;

    let mut parity = 0u8;
    if branch_probability > 0.0 {
        for (&(qubit, pauli), &forced_outcome) in support.iter().zip(forced_bits.iter()) {
            rotate_to_measurement_basis(&mut state, qubit, pauli);
            let step_probability = collapse_measurement(&mut state, qubit, forced_outcome);
            branch_probability *= step_probability;
            parity ^= forced_outcome;
            if step_probability == 0.0 {
                break;
            }
        }
    }

    Ok((branch_probability, state.into_pyarray(py), parity))
}

#[pyfunction]
fn debug_rotate_patch<'py>(
    py: Python<'py>,
    prepared_patch: PyReadonlyArray1<'py, Complex64>,
    alpha: f64,
    z_error_mask: u8,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let mut state = prepared.to_vec();
    for qubit in 0..DISTANCE {
        apply_rz_qulacs(&mut state, qubit, -2.0 * alpha);
        if z_error_mask & (1 << qubit) != 0 {
            apply_z(&mut state, qubit);
        }
    }
    Ok(state.into_pyarray(py))
}

#[pyfunction]
fn debug_apply_gates<'py>(
    py: Python<'py>,
    state: PyReadonlyArray1<'py, Complex64>,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let input = state.as_slice()?;
    if input.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "state must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let mut output = input.to_vec();
    apply_h(&mut output, 0);
    apply_cnot(&mut output, 0, 4);
    apply_x(&mut output, 2);
    apply_y(&mut output, 6);
    apply_z(&mut output, 8);
    apply_rz_qulacs(&mut output, 1, 0.37);
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn debug_native_ver2_prepare_zero_d3<'py>(
    py: Python<'py>,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let mut state = vec![Complex64::new(0.0, 0.0); PATCH_STATE_SIZE];
    state[0] = Complex64::new(1.0, 0.0);
    apply_native_ver2_logical_zero_d3(&mut state);
    Ok(state.into_pyarray(py))
}

#[pyfunction]
fn benchmark_native_ver2_prepare_zero_d3(iterations: usize) -> PyResult<f64> {
    let start = std::time::Instant::now();
    let mut state = vec![Complex64::new(0.0, 0.0); PATCH_STATE_SIZE];
    for _ in 0..iterations {
        state.fill(Complex64::new(0.0, 0.0));
        state[0] = Complex64::new(1.0, 0.0);
        apply_native_ver2_logical_zero_d3(&mut state);
        std::hint::black_box(&state);
    }
    Ok(start.elapsed().as_secs_f64())
}

#[pyfunction]
fn run_native_ver2_d3_chunk(
    theta: f64,
    global_xy_error_rate: f64,
    local_z_error_rate: f64,
    local_cz_error_rate: f64,
    shots: usize,
    seed: u64,
    corrected: bool,
    x_recovery_table: Vec<Vec<usize>>,
) -> PyResult<(u64, u64)> {
    let counts = (0..shots)
        .into_par_iter()
        .map(|shot_index| {
            let shot_seed = splitmix64(seed ^ shot_index as u64);
            let mut rng = ChaCha8Rng::seed_from_u64(shot_seed);
            let (valid, error) = run_native_ver2_d3_trial(
                theta,
                global_xy_error_rate,
                local_z_error_rate,
                local_cz_error_rate,
                corrected,
                &x_recovery_table,
                &mut rng,
            );
            (u64::from(valid), u64::from(valid && error))
        })
        .reduce(
            || (0u64, 0u64),
            |left, right| (left.0 + right.0, left.1 + right.1),
        );
    Ok(counts)
}

#[pyfunction]
fn debug_measurement_probability_one(
    state: PyReadonlyArray1<'_, Complex64>,
    qubit: usize,
) -> PyResult<f64> {
    let input = state.as_slice()?;
    if input.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "state must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    if qubit >= PATCH_QUBITS {
        return Err(PyValueError::new_err("qubit is out of range"));
    }
    Ok(measurement_probability_one(input, qubit))
}

#[pyfunction]
fn debug_projection_zero_branch<'py>(
    py: Python<'py>,
    prepared_patch: PyReadonlyArray1<'py, Complex64>,
    alpha: f64,
    z_error_mask: u8,
) -> PyResult<(f64, Bound<'py, PyArray1<Complex64>>)> {
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    let mut state = prepared.to_vec();
    for qubit in 0..DISTANCE {
        apply_rz_qulacs(&mut state, qubit, -2.0 * alpha);
        if z_error_mask & (1 << qubit) != 0 {
            apply_z(&mut state, qubit);
        }
    }
    let bp_probability = postselect_stabilizers_zero(&mut state, &BP_POSITIONS, true);
    let as_probability = if bp_probability > 0.0 {
        postselect_stabilizers_zero(&mut state, &AS_POSITIONS, false)
    } else {
        0.0
    };
    Ok((bp_probability * as_probability, state.into_pyarray(py)))
}

#[pyfunction]
fn metal_backend_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        metal_backend::is_available()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[pyfunction]
fn metal_device_name() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        metal_backend::device_name()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    projection_error_rate,
    operation_error_rate,
    readout_error_rate,
    shots,
    seed,
    qec_cycle_period,
    threads,
    legacy_measurements,
    batch_size,
    x_recovery_table,
    z_recovery_table,
    hook_safe_projection = false,
    projection_rounds = 1
))]
fn run_metal_chunk(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    projection_error_rate: f64,
    operation_error_rate: f64,
    readout_error_rate: f64,
    shots: usize,
    seed: u64,
    qec_cycle_period: i64,
    threads: usize,
    legacy_measurements: bool,
    batch_size: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
    hook_safe_projection: bool,
    projection_rounds: usize,
) -> PyResult<(u64, u64, u64)> {
    let _ = qec_cycle_period;
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("projection_error_rate", projection_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    validate_probability("readout_error_rate", readout_error_rate)?;
    validate_recovery_table("x_recovery_table", &x_recovery_table)?;
    validate_recovery_table("z_recovery_table", &z_recovery_table)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if projection_rounds == 0 {
        return Err(PyValueError::new_err("projection_rounds must be positive"));
    }
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }

    #[cfg(target_os = "macos")]
    {
        let prepared = prepared.to_vec();
        let config = TrialConfig {
            prepared_patch: &prepared,
            alpha,
            resource_error_rate,
            projection_error_rate,
            operation_error_rate,
            readout_error_rate,
            x_recovery_table: &x_recovery_table,
            z_recovery_table: &z_recovery_table,
            projection_schedule: if hook_safe_projection {
                ProjectionSchedule::KatsudaHookSafe
            } else {
                ProjectionSchedule::Legacy
            },
            projection_rounds,
        };
        let counts = py
            .allow_threads(|| {
                if legacy_measurements {
                    metal_backend::run_chunk_legacy(&config, shots, seed, threads)
                } else if batch_size > 0 {
                    metal_backend::run_chunk_batched(&config, shots, seed, threads, batch_size)
                } else {
                    metal_backend::run_chunk(&config, shots, seed, threads)
                }
            })
            .map_err(PyValueError::new_err)?;
        Ok((
            counts.projection_accepted,
            counts.target_postselected,
            counts.x_minus,
        ))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            py,
            alpha,
            resource_error_rate,
            projection_error_rate,
            operation_error_rate,
            shots,
            seed,
            qec_cycle_period,
            legacy_measurements,
            batch_size,
            x_recovery_table,
            z_recovery_table,
            hook_safe_projection,
            projection_rounds,
        );
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    projection_error_rate,
    operation_error_rate,
    readout_error_rate,
    basis,
    shots,
    seed,
    threads,
    x_recovery_table,
    z_recovery_table,
    hook_safe_projection = false,
    projection_rounds = 1
))]
fn run_metal_chunk_pauli(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    projection_error_rate: f64,
    operation_error_rate: f64,
    readout_error_rate: f64,
    basis: &str,
    shots: usize,
    seed: u64,
    threads: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
    hook_safe_projection: bool,
    projection_rounds: usize,
) -> PyResult<(u64, u64)> {
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("projection_error_rate", projection_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    validate_probability("readout_error_rate", readout_error_rate)?;
    let pauli_basis = PauliBasis::from_str(basis)?;
    validate_recovery_table("x_recovery_table", &x_recovery_table)?;
    validate_recovery_table("z_recovery_table", &z_recovery_table)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if projection_rounds == 0 {
        return Err(PyValueError::new_err("projection_rounds must be positive"));
    }
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }

    #[cfg(target_os = "macos")]
    {
        let prepared = prepared.to_vec();
        let config = PauliTrialConfig {
            prepared_patch: &prepared,
            alpha,
            resource_error_rate,
            projection_error_rate,
            readout_error_rate,
            x_recovery_table: &x_recovery_table,
            z_recovery_table: &z_recovery_table,
            projection_schedule: if hook_safe_projection {
                ProjectionSchedule::KatsudaHookSafe
            } else {
                ProjectionSchedule::Legacy
            },
            projection_rounds,
        };
        let counts = py
            .allow_threads(|| {
                metal_backend::run_chunk_pauli(&config, shots, seed, threads, pauli_basis)
            })
            .map_err(PyValueError::new_err)?;
        Ok((counts.projection_accepted, counts.minus_count))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            py,
            alpha,
            resource_error_rate,
            projection_error_rate,
            operation_error_rate,
            shots,
            seed,
            hook_safe_projection,
            projection_rounds,
        );
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[pyfunction]
fn debug_metal_apply_gates<'py>(
    py: Python<'py>,
    state: PyReadonlyArray1<'py, Complex64>,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let input = state.as_slice()?;
    if input.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "state must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    #[cfg(target_os = "macos")]
    {
        Ok(metal_backend::debug_apply_gates(input)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = py;
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[pyfunction]
fn debug_metal_measurement_probability_one(
    state: PyReadonlyArray1<'_, Complex64>,
    qubit: usize,
) -> PyResult<f64> {
    let input = state.as_slice()?;
    if input.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "state must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    if qubit >= PATCH_QUBITS {
        return Err(PyValueError::new_err("qubit is out of range"));
    }
    #[cfg(target_os = "macos")]
    {
        metal_backend::debug_probability_one(input, qubit).map_err(PyValueError::new_err)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[pyfunction]
fn debug_metal_tensor_patches<'py>(
    py: Python<'py>,
    control: PyReadonlyArray1<'py, Complex64>,
    target: PyReadonlyArray1<'py, Complex64>,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let control = control.as_slice()?;
    let target = target.as_slice()?;
    if control.len() != PATCH_STATE_SIZE || target.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "patches must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    #[cfg(target_os = "macos")]
    {
        Ok(metal_backend::debug_tensor_patches(control, target)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = py;
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    operation_error_rate,
    shots,
    seed,
    threads,
    parity_rounds,
    qec_cycles_per_parity,
    batch_size,
    x_recovery_table,
    z_recovery_table
))]
fn run_metal_chunk_repeated_bell(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    operation_error_rate: f64,
    shots: usize,
    seed: u64,
    threads: usize,
    parity_rounds: usize,
    qec_cycles_per_parity: usize,
    batch_size: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
) -> PyResult<(u64, u64, u64)> {
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if parity_rounds == 0 {
        return Err(PyValueError::new_err("parity_rounds must be positive"));
    }
    if batch_size == 0 {
        return Err(PyValueError::new_err("batch_size must be positive"));
    }
    validate_spacetime_recovery_table(
        "x_recovery_table",
        &x_recovery_table,
        qec_cycles_per_parity,
    )?;
    validate_spacetime_recovery_table(
        "z_recovery_table",
        &z_recovery_table,
        qec_cycles_per_parity,
    )?;
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }

    #[cfg(target_os = "macos")]
    {
        let prepared = prepared.to_vec();
        let config = TrialConfig {
            prepared_patch: &prepared,
            alpha,
            resource_error_rate,
            projection_error_rate: operation_error_rate,
            operation_error_rate,
            readout_error_rate: operation_error_rate,
            x_recovery_table: &x_recovery_table,
            z_recovery_table: &z_recovery_table,
            projection_schedule: ProjectionSchedule::Legacy,
            projection_rounds: 1,
        };
        let counts = py
            .allow_threads(|| {
                metal_backend::run_chunk_repeated_bell_batched(
                    &config,
                    shots,
                    seed,
                    threads,
                    parity_rounds,
                    qec_cycles_per_parity,
                    batch_size,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok((
            counts.projection_accepted,
            counts.bell_measurement_accepted,
            counts.singlet_count,
        ))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            py,
            alpha,
            resource_error_rate,
            operation_error_rate,
            shots,
            seed,
            threads,
            parity_rounds,
            qec_cycles_per_parity,
            batch_size,
            x_recovery_table,
            z_recovery_table,
        );
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prepared_patch,
    alpha,
    resource_error_rate,
    operation_error_rate,
    shots,
    seed,
    threads,
    batch_size,
    x_recovery_table,
    z_recovery_table
))]
fn run_metal_chunk_destructive_bell(
    py: Python<'_>,
    prepared_patch: PyReadonlyArray1<'_, Complex64>,
    alpha: f64,
    resource_error_rate: f64,
    operation_error_rate: f64,
    shots: usize,
    seed: u64,
    threads: usize,
    batch_size: usize,
    x_recovery_table: Vec<Vec<usize>>,
    z_recovery_table: Vec<Vec<usize>>,
) -> PyResult<(u64, u64)> {
    validate_probability("resource_error_rate", resource_error_rate)?;
    validate_probability("operation_error_rate", operation_error_rate)?;
    validate_recovery_table("x_recovery_table", &x_recovery_table)?;
    validate_recovery_table("z_recovery_table", &z_recovery_table)?;
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if batch_size == 0 {
        return Err(PyValueError::new_err("batch_size must be positive"));
    }
    let prepared = prepared_patch.as_slice()?;
    if prepared.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "prepared_patch must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }

    #[cfg(target_os = "macos")]
    {
        let prepared = prepared.to_vec();
        let config = TrialConfig {
            prepared_patch: &prepared,
            alpha,
            resource_error_rate,
            projection_error_rate: operation_error_rate,
            operation_error_rate,
            readout_error_rate: operation_error_rate,
            x_recovery_table: &x_recovery_table,
            z_recovery_table: &z_recovery_table,
            projection_schedule: ProjectionSchedule::Legacy,
            projection_rounds: 1,
        };
        let counts = py
            .allow_threads(|| {
                metal_backend::run_chunk_destructive_bell_batched(
                    &config, shots, seed, threads, batch_size,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok((counts.projection_accepted, counts.singlet_count))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            py,
            alpha,
            resource_error_rate,
            operation_error_rate,
            shots,
            seed,
            threads,
            batch_size,
            x_recovery_table,
            z_recovery_table,
        );
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[pyfunction]
fn debug_metal_apply_stabilizer<'py>(
    py: Python<'py>,
    state: PyReadonlyArray1<'py, Complex64>,
    x_type: bool,
    stabilizer_index: usize,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let input = state.as_slice()?;
    if input.len() != PATCH_STATE_SIZE {
        return Err(PyValueError::new_err(format!(
            "state must contain {PATCH_STATE_SIZE} amplitudes"
        )));
    }
    if stabilizer_index >= AS_POSITIONS.len() {
        return Err(PyValueError::new_err("stabilizer_index is out of range"));
    }
    #[cfg(target_os = "macos")]
    {
        Ok(
            metal_backend::debug_apply_stabilizer(input, x_type, stabilizer_index)
                .map_err(PyValueError::new_err)?
                .into_pyarray(py),
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (py, x_type);
        Err(PyValueError::new_err(
            "The Metal backend is available only on macOS",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flatten syndrome changes with time as the outer index.
    #[test]
    fn detection_event_index_uses_adjacent_syndrome_differences() {
        let history = vec![vec![0, 0], vec![1, 0], vec![0, 0]];

        assert_eq!(detection_event_index(&history), (1 << 2) | (1 << 4));
    }

    /// Track the parity sign from X and Z recovery chains without applying them.
    #[test]
    fn pauli_frame_reports_the_expected_two_patch_parity_flips() {
        let mut frame = PauliFrame::default();

        frame.compose_recovery(0, true, &[0]);
        assert_eq!(frame.two_patch_parity_flip(false), 1);
        assert_eq!(frame.two_patch_parity_flip(true), 0);

        frame.compose_recovery(1, false, &[3]);
        assert_eq!(frame.two_patch_parity_flip(false), 1);
        assert_eq!(frame.two_patch_parity_flip(true), 1);
    }

    /// Confirm that syndrome extraction noise can change a physical trajectory.
    #[test]
    fn syndrome_extraction_operation_noise_changes_a_physical_trajectory() {
        let stabilizer = [0usize];
        let positions: [&[usize]; 1] = [&stabilizer];

        let mut ideal_state = vec![Complex64::new(0.0, 0.0); PATCH_STATE_SIZE];
        ideal_state[0] = Complex64::new(1.0, 0.0);
        let mut ideal_rng = ChaCha8Rng::seed_from_u64(0);
        let ideal_syndrome = measure_stabilizers(
            &mut ideal_state,
            &positions,
            false,
            0,
            ANCILLA_LOCAL,
            0.0,
            &mut ideal_rng,
        );
        assert_eq!(ideal_syndrome, vec![0]);
        assert_eq!(ideal_state[0], Complex64::new(1.0, 0.0));

        let changed = (0..64).any(|seed| {
            let mut state = vec![Complex64::new(0.0, 0.0); PATCH_STATE_SIZE];
            state[0] = Complex64::new(1.0, 0.0);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let syndrome = measure_stabilizers(
                &mut state,
                &positions,
                false,
                0,
                ANCILLA_LOCAL,
                1.0,
                &mut rng,
            );
            syndrome != vec![0] || state != ideal_state
        });
        assert!(
            changed,
            "operation noise must affect at least one seeded trajectory"
        );
    }

    /// Decode plus logical X parity from a deterministic all-X destructive readout.
    #[test]
    fn destructive_logical_x_readout_returns_plus_without_noise() {
        let mut state = vec![Complex64::new(0.0, 0.0); TOTAL_STATE_SIZE];
        state[0] = Complex64::new(1.0, 0.0);
        for patch_offset in [0usize, PATCH_QUBITS] {
            for local_qubit in 0..DATA_QUBITS {
                apply_h(&mut state, patch_offset + local_qubit);
            }
        }
        let recovery_table = vec![Vec::new(); 1 << BP_POSITIONS.len()];
        let mut rng = ChaCha8Rng::seed_from_u64(4);

        let control =
            measure_logical_x_destructive_decoded(&mut state, 0, 0.0, &recovery_table, &mut rng);
        let target = measure_logical_x_destructive_decoded(
            &mut state,
            PATCH_QUBITS,
            0.0,
            &recovery_table,
            &mut rng,
        );

        assert_eq!(control, 0);
        assert_eq!(target, 0);
    }

    /// Correct one deterministic physical Z error in destructive logical X readout.
    #[test]
    fn destructive_logical_x_readout_corrects_one_physical_flip() {
        let mut state = vec![Complex64::new(0.0, 0.0); TOTAL_STATE_SIZE];
        state[0] = Complex64::new(1.0, 0.0);
        for local_qubit in 0..DATA_QUBITS {
            apply_h(&mut state, local_qubit);
        }
        apply_z(&mut state, 0);
        let mut recovery_table = vec![Vec::new(); 1 << BP_POSITIONS.len()];
        recovery_table[1] = vec![0];
        let mut rng = ChaCha8Rng::seed_from_u64(5);

        let decoded =
            measure_logical_x_destructive_decoded(&mut state, 0, 0.0, &recovery_table, &mut rng);

        assert_eq!(decoded, 0);
    }

    /// Correct one deterministic physical X error in destructive logical Z readout.
    #[test]
    fn destructive_logical_z_readout_corrects_one_physical_flip() {
        let mut state = vec![Complex64::new(0.0, 0.0); TOTAL_STATE_SIZE];
        state[0] = Complex64::new(1.0, 0.0);
        apply_x(&mut state, 0);
        let mut recovery_table = vec![Vec::new(); 1 << AS_POSITIONS.len()];
        recovery_table[2] = vec![0];
        let mut rng = ChaCha8Rng::seed_from_u64(6);

        let decoded =
            measure_logical_z_destructive_decoded(&mut state, 0, 0.0, &recovery_table, &mut rng);

        assert_eq!(decoded, 0);
    }

    /// Keep the native projection order synchronized with the Python Katsuda schedule.
    #[test]
    fn katsuda_projection_uses_the_expected_distance_three_cnot_order() {
        let expected_bp: [&[usize]; 4] = [&[2, 1], &[4, 3, 0, 1], &[8, 7, 4, 5], &[6, 7]];
        let expected_as: [&[usize]; 4] = [&[0, 3], &[4, 7, 6, 3], &[2, 5, 4, 1], &[8, 5]];
        assert_eq!(KATSUDA_BP_POSITIONS, expected_bp);
        assert_eq!(KATSUDA_AS_POSITIONS, expected_as);
    }
}

#[pymodule]
fn _logical_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(run_chunk, module)?)?;
    module.add_function(wrap_pyfunction!(run_chunk_pauli, module)?)?;
    module.add_function(wrap_pyfunction!(run_chunk_repeated_bell, module)?)?;
    module.add_function(wrap_pyfunction!(run_chunk_destructive_bell, module)?)?;
    module.add_function(wrap_pyfunction!(debug_pauli_measurement_branch, module)?)?;
    module.add_function(wrap_pyfunction!(debug_rotate_patch, module)?)?;
    module.add_function(wrap_pyfunction!(debug_apply_gates, module)?)?;
    module.add_function(wrap_pyfunction!(debug_native_ver2_prepare_zero_d3, module)?)?;
    module.add_function(wrap_pyfunction!(
        benchmark_native_ver2_prepare_zero_d3,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(run_native_ver2_d3_chunk, module)?)?;
    module.add_function(wrap_pyfunction!(debug_measurement_probability_one, module)?)?;
    module.add_function(wrap_pyfunction!(debug_projection_zero_branch, module)?)?;
    module.add_function(wrap_pyfunction!(metal_backend_available, module)?)?;
    module.add_function(wrap_pyfunction!(metal_device_name, module)?)?;
    module.add_function(wrap_pyfunction!(run_metal_chunk, module)?)?;
    module.add_function(wrap_pyfunction!(run_metal_chunk_pauli, module)?)?;
    module.add_function(wrap_pyfunction!(run_metal_chunk_repeated_bell, module)?)?;
    module.add_function(wrap_pyfunction!(run_metal_chunk_destructive_bell, module)?)?;
    module.add_function(wrap_pyfunction!(debug_metal_apply_gates, module)?)?;
    module.add_function(wrap_pyfunction!(
        debug_metal_measurement_probability_one,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(debug_metal_tensor_patches, module)?)?;
    module.add_function(wrap_pyfunction!(debug_metal_apply_stabilizer, module)?)?;
    Ok(())
}
