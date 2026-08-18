# Rotation Magic-State Benchmarking

This repository contains simulation code for studying rotation-based verification and error behavior at both physical and logical levels, with a focus on surface-code modeling.

## Project layout

Physical- and logical-level simulations are kept in separate packages. The test tree mirrors
the source tree.

```text
src/
├── models/
│   ├── surface_code.py
│   └── surface_code_native.py
├── rust/
│   └── logical_poc/               # Optional d=3 CPU Rust and Apple Metal extension
└── simulations/
    ├── physical/
    │   ├── physical.py              # Configuration and combined fidelity estimator
    │   ├── physical_bell.py         # Two-copy Bell singlet estimator
    │   ├── physical_coherence.py    # X/Y/Z coherence estimator
    │   ├── physical_depolarizing.py # Depolarizing-channel simulation
    │   ├── physical_depolarizing_ver2.py # Depolarizing-channel comparison with Flammia-Liu DFE
    │   ├── physical_plot.py         # Shared theta-sweep plotting
    │   ├── physical_state_tomography.py # X/Y/Z linear-inversion tomography comparison
    │   ├── physical_ver2.py         # General-state comparison with Flammia-Liu DFE
    │   ├── physical_ver3.py         # Arbitrary pure target with freely configured noise
    │   └── physical_state.py        # Resource-state construction and validation
    ├── logical/
    │   ├── logical.py               # Logical protocol and QEC scheduling
    │   ├── logical_bell.py          # Projected logical Bell statistics
    │   ├── logical_coherence.py     # Logical X/Y/Z measurements and estimators
    │   ├── logical_destructive_bell.py # One ZZ measurement followed by destructive XX
    │   ├── logical_flammia_liu.py   # Shared logical Flammia-Liu DFE estimator
    │   ├── logical_pauli_frame.py   # Reusable physical-Pauli frame tracking
    │   ├── logical_repeated_bell.py # Repeated logical Bell-parity protocol
    │   ├── logical_repeated_bell_ver2.py # Repeated Bell comparison with DFE
    │   ├── logical_rust.py          # Rust and Metal backend adapters
    │   ├── logical_spacetime_decoder.py # Space-time matching for syndrome histories
    │   ├── logical_state_tomography.py # One-patch logical X/Y/Z tomography
    │   ├── logical_ver2.py          # Logical comparison with Flammia-Liu DFE
    │   ├── noisy_d3.py              # Noisy logical-state simulation
    │   └── surface_code_demo.py     # Two-patch surface-code demonstration
    ├── multi-qubit/
    │   ├── multi_qubit.py           # Three-qubit configuration and combined estimator
    │   ├── multi_qubit_bell.py      # Ideal two-copy antisymmetric measurement
    │   ├── multi_qubit_classical_shadow.py # Optional Global Clifford estimator
    │   ├── multi_qubit_flammia_liu.py # Equal-copy Flammia-Liu DFE estimator
    │   ├── multi_qubit_pauli.py     # Shared three-qubit Pauli basis
    │   ├── multi_qubit_plot.py      # Component and combined plots
    │   ├── multi_qubit_squared_distance.py # Main Pauli squared-distance estimator
    │   └── multi_qubit_state.py     # Noisy three-qubit resource preparation
    └── outputs/                     # Generated plots and reports

scripts/
├── benchmark_logical_rust.py
├── benchmark_logical_metal.py
├── benchmark_logical_pauli_rust.py
└── benchmark_logical_pauli_metal.py

tests/
├── models/                           # Tests for src/models
└── simulations/
    ├── physical/                    # Tests for src/simulations/physical
    ├── logical/                     # Tests for src/simulations/logical
    └── multi-qubit/                 # Tests for src/simulations/multi-qubit
```

Core capabilities include:

- Surface-code patch modeling (`SurfaceCode`)
- Multi-patch operations (`MultiPatchSurfaceCode`) including transversal logical CNOT
- Logical-state preparation by circuit or syndrome measurement
- Destructive logical measurement helpers (`measure_logical_z_destructive`,
  `measure_logical_x_destructive`)
- MWPM-based decoding utilities for logical error analysis
- Physical- and logical-level Bell/coherence fidelity estimators
- Physical and one-patch logical X/Y/Z state-tomography comparisons
- Physical and logical fixed-budget comparisons with Flammia-Liu direct fidelity estimation
- Three-qubit Bell and squared-distance fidelity estimation

## Environment Setup

Use Python 3.11. Dependencies are managed with `uv` and locked in `uv.lock`.

Install `uv` if needed:

```bash
python -m pip install uv
```

Create or update the local environment from the lock file:

```bash
uv sync --dev --locked
```

## Running Simulations

Run from repository root.

### 1) Projected/corrected surface-code demonstration

```bash
uv run python -m src.simulations.logical.noisy_d3
```

This compares postselected projection with MWPM correction over a theta sweep. Its current
defaults are distance 5, 10 attempts per theta value, logical-path perturbations, and circuit
state preparation. These settings are controlled by `DISTANCE`, `ITERATION`,
`PERTURBED_POSITION`, and `STATE_PREPARATION_TYPE` at the top of `noisy_d3.py`. Despite the
historical module name, the distance is not fixed to 3.

The plot is saved as:

```text
src/simulations/outputs/noisy_d{distance}_pos-{position}_prep-{preparation}_iter-{iterations}.png
```

The script also calls `matplotlib.pyplot.show()` after saving the file.

### 2) Logical fidelity estimation with the transversal-CNOT Bell readout

```bash
uv run python -m src.simulations.logical.logical
```

This runs the original logical Bell, coherence, fidelity, and state-tomography simulations for
every value in `OPERATION_ERROR_RATES`. The Bell estimator uses two surface-code patches and a
transversal logical CNOT. The coherence estimator and conventional state tomography each use one
patch. Every resource state is projected into the code space before its terminal logical
measurement.

Each run creates a fresh timestamped directory:

```text
src/simulations/outputs/logical_<YYYYMMDD_HHMMSS>/
```

The default configuration has five operation error rates and therefore produces fifteen PDFs
inside that directory, three for each rate:

```text
logical_bell_d_d{distance}_pos-{position}_bell-{bell}_pauli-{pauli}_projection-{p_proj}_readout-{p_ro}_operation-{p_op}.pdf
logical_coherence_c2_d{distance}_pos-{position}_bell-{bell}_pauli-{pauli}_projection-{p_proj}_readout-{p_ro}_operation-{p_op}.pdf
logical_fidelity_flammia_liu_d{distance}_pos-{position}_bell-{bell}_pauli-{pauli}_projection-{p_proj}_readout-{p_ro}_operation-{p_op}.pdf
```

The Bell and coherence figures show their individual estimates. The fidelity figure compares
the combined protocol with conventional logical X/Y/Z state tomography. All error bars show
one standard error.

The complete logical fidelity API is integrated in `logical.py` as
`estimate_logical_fidelity`. It combines the existing two-patch Bell protocol with terminal
logical X/Y/Z measurements from `logical_coherence.py`. The default high-throughput setup uses
Metal for the two-patch Bell part and CPU Rust for the single-patch coherence and tomography
parts. These defaults are intentional: the Bell state vector has 20 qubits and benefits from
Metal, while the single-patch Pauli/tomography kernel has only 10 qubits and is faster on CPU
Rust in the current implementation. The Bell and coherence parts can independently select the
`"python"`, `"rust"`, or `"metal"` backend through
`bell_backend`/`coherence_backend` on `estimate_logical_fidelity`. Module-level sweeps use
`SIMULATION_BACKEND` for Bell and `COHERENCE_SIMULATION_BACKEND` for coherence. See "Native
logical backend (Rust and Metal)" below for build details.

The logical fidelity plot also compares the proposed protocol with conventional logical
state tomography using the same total number of attempted resource-state preparations. State
tomography uses one surface-code patch and destructive logical X/Y/Z measurements. Its default
backend is CPU Rust; on an Apple M2 Pro this single-patch kernel is substantially faster than
both Python and Metal because the GPU dispatch overhead dominates the 10-qubit workload.

For one value of theta, the proposed protocol attempts

```text
2 * BELL_SHOTS + 3 * PAULI_SHOTS_PER_BASIS
```

resource-state preparations. The factor of two is required because every Bell shot consumes
two copies. State tomography receives exactly the same total number of attempted preparations.
The allocator distributes any integer total across X, Y, and Z, assigning the remainder one
shot at a time,
so it does not silently discard copies. At the logical level these are pre-projection attempts,
not accepted shots: postselection can give the two methods different accepted sample counts.

The main logical settings are centralized near the top of
`src/simulations/logical/logical.py` and in the two estimator modules:

- `DISTANCE`: surface-code distance. The Rust and Metal implementations currently require 3.
- `BELL_SHOTS`: raw two-patch Bell attempts per theta value.
- `PAULI_SHOTS_PER_BASIS`: raw one-patch attempts for each of X, Y, and Z.
- `PERTURBED_POSITION`: `"logical_path"` or `"entire_system"`; Rust and Metal currently support
  only `"logical_path"`.
- `QEC_CYCLE_PERIOD`: number of coarse circuit steps between scheduled QEC rounds. A nonpositive
  value disables scheduled rounds.
- `IDLE_ERROR_RATE_FACTOR`: idle-data error rate relative to `operation_error_rate` in the
  entire-system model.
- `RESOURCE_ERROR_RATE`: resource-preparation noise parameter.
- `OPERATION_ERROR_RATES`: circuit error rates outside code-space projection, simulated and
  plotted separately.
- `PROJECTION_ERROR_RATE`: two-qubit depolarizing error probability for the syndrome-extraction
  CNOTs used by code-space projection.
- `READOUT_ERROR_RATE`: independent bit-flip probability for each terminal physical readout.
- `SIMULATION_BACKEND`: Bell backend, with `"metal"` as the default.
- `COHERENCE_SIMULATION_BACKEND`: coherence backend, with `"rust"` as the default.
- `STATE_TOMOGRAPHY_BACKEND`: state-tomography backend, with `"rust"` as the default.
- `RUST_RANDOM_SEED`: fixed seed or `None` for a fresh random seed.
- `RUST_WORKER_THREADS` and `METAL_WORKER_THREADS`: worker counts passed to the native backends.

The checked-in defaults are:

```text
DISTANCE = 3
BELL_SHOTS = 40_000
PAULI_SHOTS_PER_BASIS = 10_000
PERTURBED_POSITION = "logical_path"
QEC_CYCLE_PERIOD = 1
IDLE_ERROR_RATE_FACTOR = 1.0
RESOURCE_ERROR_RATE = 0.005
OPERATION_ERROR_RATES = [0.0, 0.002, 0.003, 0.004, 0.005]
PROJECTION_ERROR_RATE = 0.0
READOUT_ERROR_RATE = 0.0
SIMULATION_BACKEND = "metal"
COHERENCE_SIMULATION_BACKEND = "rust"
STATE_TOMOGRAPHY_BACKEND = "rust"
RUST_RANDOM_SEED = None
RUST_WORKER_THREADS = 12
METAL_WORKER_THREADS = 12
```

The default logical theta/pi sweep is `[0.01, 0.05, 0.1]`. Pass another
one-dimensional sequence to `run_logical_fidelity_sweep_demo` or the lower-level sweep APIs to
change it. With the checked-in shot counts, each method attempts 27,500 resource-state
preparations per theta value. Tomography assigns 9,167 to X, 9,167 to Y, and 9,166 to Z.

`estimate_logical_fidelity` exposes independent `bell_backend` and `coherence_backend`
arguments. `estimate_logical_state_tomography` exposes `backend`, and the sweep functions
expose `tomography_backend` and `tomography_total_raw_copies`. Supported backend names are
`"python"`, `"rust"`, and `"metal"`.

The default command therefore requires the extension built in "Native logical backend"
below. The Metal backend additionally requires macOS on Apple Silicon with a working Metal
device. On other systems, set the Bell, coherence, and tomography backend constants to
`"python"` or `"rust"` as appropriate.

### 3) Logical fidelity estimation compared with Flammia-Liu DFE

```bash
uv run python -m src.simulations.logical.logical_ver2
```

This entry point leaves the transversal-CNOT protocol in `logical.py` unchanged and replaces
the state-tomography comparison with Flammia-Liu direct fidelity estimation (DFE). It runs the
same logical resource-state preparation, code-space projection, Bell estimator, and coherence
estimator as `logical.py`. The reusable logical DFE implementation is in
`logical_flammia_liu.py`; both `logical_ver2.py` and the repeated-Bell comparison described
below call that module.

At each value of theta, both methods receive the same raw resource-state budget,

```text
2 * BELL_SHOTS + 3 * PAULI_SHOTS_PER_BASIS
```

because each Bell attempt consumes two logical resource states. Changing either shot-count
constant changes the DFE budget automatically.

For the ideal logical rotation resource state, the target Pauli means are
`mu_X = cos(2 * theta)`, `mu_Y = -sin(2 * theta)`, and `mu_Z = 0`. DFE selects logical X and Y
with probabilities `mu_X ** 2` and `mu_Y ** 2`; logical Z is never selected. If an accepted
copy measured in basis `P_j` produces `A_j` in `{+1, -1}`, its contribution is
`A_j / (2 * mu_P_j)`. The estimator is

```text
F_hat = 1/2 + mean(A_j / (2 * mu_P_j)).
```

Every DFE attempt prepares one logical resource state and projects it into the code space before
the basis-dependent destructive Pauli measurement. Projection is therefore independent of the
selected Pauli basis. Rejected preparations still consume the raw-copy budget, while the sample
mean is taken over accepted copies. The DFE error bar is the sample standard deviation of the
accepted contributions divided by the square root of the accepted-copy count.

Both methods use the same `projection_error_rate`, `operation_error_rate`, and
`readout_error_rate`. The first controls the syndrome-extraction CNOTs in code-space projection.
The second controls the remaining noisy circuit operations. The third flips each recorded
physical readout bit independently before the logical Pauli parity is calculated. Resource-state
noise is set independently by `RESOURCE_ERROR_RATE`.

The default backend combination is:

- Metal for the two-patch Bell estimator;
- CPU Rust for the one-patch coherence estimator; and
- CPU Rust for the one-patch Flammia-Liu measurements.

The one-patch state vector has only 10 qubits, so CPU Rust avoids the Metal dispatch overhead
that dominates this kernel. `BELL_BACKEND` and `COHERENCE_BACKEND` are set in
`logical_ver2.py`; the shared DFE default `FLAMMIA_LIU_BACKEND` is set in
`logical_flammia_liu.py`.

The sweep values and sample counts are controlled by `THETA_OVER_PI_VALUES`,
`OPERATION_ERROR_RATES`, `BELL_SHOTS`, and `PAULI_SHOTS_PER_BASIS` in the same file.
`RESOURCE_ERROR_RATE` and the default shot counts are initialized from `logical.py`. Set
`RANDOM_SEED` to an integer for repeatable allocation and sampling, or leave it as `None` for a
fresh run.

Each run creates:

```text
src/simulations/outputs/logical_<YYYYMMDD_HHMMSS>/
```

For each value in `OPERATION_ERROR_RATES`, the directory contains the following PDFs:

```text
logical_bell_d_d{distance}_pos-{position}_bell-{bell}_pauli-{pauli}_dfe-backend-{backend}_operation-{p}.pdf
logical_coherence_c2_d{distance}_pos-{position}_bell-{bell}_pauli-{pauli}_dfe-backend-{backend}_operation-{p}.pdf
logical_fidelity_flammia_liu_d{distance}_pos-{position}_bell-{bell}_pauli-{pauli}_dfe-backend-{backend}_operation-{p}.pdf
```

The first two figures show the Bell and coherence estimates used by the proposed protocol. The
third compares its infidelity estimate with logical DFE. `logical_flammia_liu_run_log.txt` is
saved beside the figures and records the backend choices, Pauli allocation, accepted-copy count,
estimates, standard errors, and elapsed time.

### 4) Logical fidelity estimation with repeated Bell-parity readout

```bash
uv run python -m src.simulations.logical.logical_repeated_bell
```

This entry point tests the error-detected Bell readout used in the current circuit-level-noise
study. It keeps the same resource-state preparation and coherence estimator as `logical.py`,
but replaces the transversal-CNOT Bell readout by repeated logical parity measurements.

For one Bell attempt it does the following.

1. Prepare two identical logical analogue rotation resource states. Each patch starts from
   logical `|+>`, receives the logical-path rotation, and is projected into the surface-code
   code space.
2. Before each parity observation, measure both stabilizer types on both patches, decode the
   syndrome, and compose the recovery into a Pauli frame. No physical recovery gate is applied.
3. Measure the two-patch logical parity `X_L X_L`. The recorded bit is corrected when the
   tracked Pauli frame anticommutes with the measured logical operator.
4. Repeat steps 2--3 and accept the `X_L X_L` result only if all corrected bits agree.
5. Repeat the same QEC--measurement sequence for `Z_L Z_L`.
6. Count the singlet branch only when the accepted outcomes are `X_L X_L = -1` and
   `Z_L Z_L = -1`.

The default number of repeated parity rounds is
`REPEATED_BELL_PARITY_ROUNDS = 3`, and the default number of QEC cycles immediately before each
parity observation is `REPEATED_BELL_QEC_CYCLES_PER_PARITY = DISTANCE`. With zero resource noise and
zero operation noise, identical rotation-resource copies never produce the singlet branch; this
is covered by
`test_noiseless_rotation_resource_never_reports_the_singlet_branch`.

The decoder keeps the complete syndrome block measured before one parity observation. It takes
the XOR of adjacent syndrome rounds, then matches the resulting detection events on a graph with
data-error edges in space and syndrome-readout-error edges in time. The decoded recovery is
composed into the Pauli frame. The frame remains active across the full XX and ZZ history.

The state evolution still uses circuit-level two-qubit depolarizing faults, whereas the matching
graph assigns independent space and time edges. Correlations produced by a faulty syndrome CNOT
are therefore sampled by the circuit but are not assigned correlated edges in the decoder. The
parity circuit also reuses one ancilla without a flag or verified cat state. These remaining
limitations prevent the present implementation from establishing an `O(p^2)` logical error rate.

The repeated-Bell script saves the same three kinds of plots as `logical.py`, again under a fresh
timestamped directory:

```text
src/simulations/outputs/logical_<YYYYMMDD_HHMMSS>/
```

The filenames begin with:

```text
logical_repeated_bell_d_...
logical_repeated_coherence_c2_...
logical_repeated_fidelity_...
```

The fidelity plot overlays state tomography using the same total number of attempted
resource-state preparations:

```text
2 * REPEATED_BELL_SHOTS + 3 * REPEATED_PAULI_SHOTS_PER_BASIS
```

The checked-in repeated-Bell defaults mirror `logical.py` unless explicitly overridden:

```text
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
REPEATED_RESOURCE_ERROR_RATE = RESOURCE_ERROR_RATE
REPEATED_OPERATION_ERROR_RATES = OPERATION_ERROR_RATES
REPEATED_BELL_SHOTS = BELL_SHOTS
REPEATED_PAULI_SHOTS_PER_BASIS = PAULI_SHOTS_PER_BASIS
REPEATED_BELL_PARITY_ROUNDS = 3
REPEATED_BELL_QEC_CYCLES_PER_PARITY = DISTANCE
REPEATED_BELL_BACKEND = "metal"
REPEATED_COHERENCE_BACKEND = "rust"
REPEATED_TOMOGRAPHY_BACKEND = "rust"
REPEATED_METAL_BATCH_SIZE = 4
```

`REPEATED_BELL_BACKEND = "metal"` means that Python launches the sweep and draws the plots, but
the repeated Bell sampling loop and the two-patch state-vector updates are handled by the
Rust/Metal extension. Coherence and tomography remain CPU Rust by default because they are
single-patch workloads. Metal processes independent Bell shots in batches. Within each parity
round, all QEC measurements and the parity measurement for one shot are encoded in one command
buffer. The command buffers for the batch are submitted together before Rust waits for their
completion. Measurement probabilities, measurement and readout random numbers, outcome
selection, collapse, and ancilla reset remain on the GPU. Rust then decodes each syndrome history
and updates each shot's Pauli frame independently. This grouping does not remove or reorder any
QEC cycle, gate, noise channel, measurement, collapse, or postselection condition.

Command-line overrides are available for the parameters that are usually changed during runs:

```bash
uv run python -m src.simulations.logical.logical_repeated_bell \
  --theta-over-pi 0.01 0.02 0.03 0.04 0.05 \
  --operation-p 0.0 0.005 \
  --bell-shots 10000 \
  --pauli-shots 2500 \
  --parity-rounds 3 \
  --qec-cycles-per-parity 3 \
  --metal-batch-size 4 \
  --bell-backend metal \
  --coherence-backend rust \
  --tomography-backend rust
```

#### Comparison with Flammia-Liu DFE

Run the repeated-Bell protocol against the shared logical DFE implementation with:

```bash
uv run python -m src.simulations.logical.logical_repeated_bell_ver2
```

Direct execution is also supported:

```bash
uv run python src/simulations/logical/logical_repeated_bell_ver2.py
```

This comparison uses the same repeated Bell and coherence estimators as
`logical_repeated_bell.py`, but replaces state tomography with DFE. Tomography is not run by
this entry point. Unless `--dfe-copies` is specified, DFE receives exactly

```text
2 * BELL_SHOTS + 3 * PAULI_SHOTS_PER_BASIS
```

attempted logical resource states at every angle. Repeating the Bell parity measurement adds
gates and ancilla measurements but does not consume additional resource states. Each DFE copy
undergoes the same logical resource-state preparation and code-space projection. The selected
logical Pauli measurement then uses the same circuit-level operation and physical-readout error
rate as the proposed protocol.

The defaults use Metal for the two-patch repeated Bell circuit and CPU Rust for the one-patch
coherence and DFE circuits. A typical command with explicit sample counts is:

```bash
uv run python -m src.simulations.logical.logical_repeated_bell_ver2 \
  --theta-over-pi 0.01 0.02 0.03 0.04 0.05 \
  --operation-p 0.0 0.005 \
  --bell-shots 10000 \
  --pauli-shots 2500 \
  --parity-rounds 3 \
  --qec-cycles-per-parity 3 \
  --metal-batch-size 4 \
  --bell-backend metal \
  --coherence-backend rust \
  --dfe-backend rust
```

The run creates `src/simulations/outputs/logical_<YYYYMMDD_HHMMSS>/`. Its log is
`logical_repeated_bell_flammia_liu_run_log.txt`. For each operation-error rate, the same
directory contains three PDFs whose names begin with:

```text
logical_repeated_bell_d_...
logical_repeated_coherence_c2_...
logical_repeated_fidelity_flammia_liu_...
```

The first two figures retain the Bell-only and coherence-only diagnostics. The third compares
the complete repeated-Bell fidelity estimator with Flammia--Liu DFE. When more than one
operation-error rate is simulated, the same directory also contains
`logical_repeated_operation_noise_bias_scaling_...pdf`. This figure averages
`estimated infidelity - true infidelity` over the simulated angles, propagates the independent
standard errors to that mean, and compares weighted linear fits through the origin.

#### Single-ZZ / destructive-XX Bell analyzer

The flag-free, reduced-CNOT Bell analyzer is a separate executable:

```bash
uv run python src/simulations/logical/logical_destructive_bell.py
```

It measures \(Z_L^{(1)}Z_L^{(2)}\) once with one shared ancilla. Both patches are then measured
destructively in the X basis. All nine data outcomes from each patch are decoded with the
existing distance-3 matching table before the two logical X bits are combined. The Bell
analyzer therefore uses six data--ancilla CNOTs, compared with 36 CNOTs for three XX and three
ZZ rounds in `logical_repeated_bell.py`. No flag ancilla or parity-history postselection is
included.

The default backends are Metal for the two-patch Bell circuit and CPU Rust for coherence and
DFE. The command accepts the same angle, error-rate, Bell-shot, Pauli-shot, backend, thread,
seed, and output-directory overrides used by the other logical comparisons. For example:

```bash
uv run python src/simulations/logical/logical_destructive_bell.py \
  --theta-over-pi 0.01 0.02 0.03 0.04 0.05 \
  --operation-p 0.0 0.003 0.005 \
  --bell-shots 400000 \
  --pauli-shots 100000 \
  --bell-backend metal \
  --coherence-backend rust \
  --dfe-backend rust
```

Each run creates `src/simulations/outputs/logical_<YYYYMMDD_HHMMSS>/` and saves
`logical_destructive_bell_run_log.txt` together with Bell, coherence, and combined
Flammia--Liu comparison PDFs.

#### Logical Pauli readout used by coherence and tomography

Both the proposed protocol's coherence part and the tomography comparison measure physical
Pauli strings representing logical operators on one projected patch.

- `X_L` is read from a length-3 logical X string.
- `Z_L` is read from a length-3 logical Z string.
- `Y_L` is read as the mixed Pauli string proportional to `X_L Z_L`; for distance 3 this uses
  one physical `Y`, two physical `Z`s, and two physical `X`s on the union of the X and Z logical
  supports.

This is not a logical transversal `S` or logical transversal `H`. The implementation measures a
terminal physical Pauli string. In the state-vector code, a physical `Y` readout is represented
by the usual local `S†` then `H` basis change followed by computational-basis measurement. That
is a circuit-model representation of physical Y-basis readout, not a claim that the surface code
has a low-overhead logical `S` gate.

For the current circuit-level comparison, physical readout is noisy: each measured physical
bit is flipped with probability `operation_error_rate` before the logical parity is reported.
This rule is applied to the original Bell circuit's final length-3 `Z_L` and `X_L` readouts,
the coherence and tomography Pauli-string readouts, and the repeated-Bell ancilla readouts.
The state collapse and ancilla reset use the raw measurement outcome; only the recorded
classical bit is flipped. A weight-`w` Pauli-string result is therefore flipped with probability
`[1 - (1 - 2p)^w] / 2`, where `p = operation_error_rate`.

The remaining modeling choice is the real hardware implementation of physical Y-basis readout.
If the device supports direct physical Y measurement, the current physical-readout model is a
reasonable abstraction. If not, the Y readout should be expanded into its actual single-qubit
basis-change gates and their noise. That issue is intentionally separate from the repeated-Bell
parity measurement, which uses ancilla CNOT circuits.

#### Logical noise model and QEC sequence

With `PERTURBED_POSITION = "logical_path"`, the resource model applies an independent Z error
with probability `RESOURCE_ERROR_RATE / 3` to each rotated logical-path data qubit. Code-space
projection measures the stabilizers and accepts only the all-`+1` outcome. In `logical.py`,
`projection_error_rate` controls the syndrome-extraction CNOTs used by projection,
`operation_error_rate` controls the transversal logical CNOT and other circuit operations, and
`readout_error_rate` controls terminal physical readout flips. The repeated-Bell entry points
retain their own documented noise settings.

The analytic curves describe resource noise only. They are therefore plotted only for the
`operation_error_rate = 0.0` result and should not be interpreted as predictions for nonzero
circuit-level operation noise.

### 5) Physical-level fidelity estimation

```bash
uv run python -m src.simulations.physical.physical
```

This runs a small Qulacs demonstration combining a two-copy Bell singlet estimate with
independent physical X/Y/Z measurements of the coherent contribution. The fidelity plot also
overlays conventional X/Y/Z linear-inversion state tomography using the same total number of
resource copies. The proposed method uses `2 * BELL_SHOTS + 3 * PAULI_SHOTS_PER_BASIS` copies
per theta value. Tomography distributes that exact integer total across X, Y, and Z; it does
not round the total down to a multiple of three. Both methods use independent Qulacs samples.

The physical simulation parameters are centralized at the top of
`src/simulations/physical/physical.py`:

- `THETA_OVER_PI_VALUES`: list of target angles, expressed as theta/pi.
- `RESOURCE_INFIDELITY`: diagonal state-preparation error, with
  `fidelity = 1 - RESOURCE_INFIDELITY`.
- `RESOURCE_COHERENCE_FRACTION` and `RESOURCE_COHERENCE_PHASE`: magnitude and phase of the
  off-diagonal term. The fraction scales the positivity limit
  `sqrt(fidelity * (1 - fidelity))`.
- `BELL_SHOTS` and `PAULI_SHOTS_PER_BASIS`: Bell and X/Y/Z sample counts.
- `PAULI_READOUT_ERROR_RATE`: optional classical bit-flip probability applied after each
  terminal physical Pauli measurement in the coherence and tomography samples.
- `RANDOM_SEED` and `BIAS_CORRECT_COHERENCE`: sampling and estimator settings.

The checked-in defaults are:

```text
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
RESOURCE_INFIDELITY = 0.001
RESOURCE_COHERENCE_FRACTION = 0.20
RESOURCE_COHERENCE_PHASE = 0.35 * pi
BELL_SHOTS = 400_000
PAULI_SHOTS_PER_BASIS = 400_000
PAULI_READOUT_ERROR_RATE = 0.0
RANDOM_SEED = 24680
BIAS_CORRECT_COHERENCE = True
```

These settings use exactly 2,000,000 copies per theta value for each method. State tomography
assigns 666,667 copies to X, 666,667 to Y, and 666,666 to Z.

Tomography reconstructs `rho = (I + xX + yY + zZ) / 2` by linear inversion. The target-state
fidelity is computed from the measured Pauli means and clipped to `[0, 1]` only for the reported
physical estimate. Its error bar propagates the independent X/Y sampling variances; Z is needed
for the reconstructed density matrix but does not enter this equatorial target fidelity.

#### Physical comparison with Flammia-Liu direct fidelity estimation

```bash
uv run python -m src.simulations.physical.physical_ver2
```

This leaves the state-tomography comparison above unchanged and produces a separate comparison
between the proposed protocol and the direct fidelity estimator of Flammia and Liu
([arXiv:1104.4695](https://arxiv.org/abs/1104.4695)). Both methods use exactly

```text
N = 2 * BELL_SHOTS + 3 * PAULI_SHOTS_PER_BASIS
```

prepared resource states per target angle. Changing either shot-count constant therefore changes
the Flammia-Liu budget automatically.

For the pure equatorial target, the identity contribution to fidelity is known exactly as `1/2`
and consumes no resource state. Each of the `N` physical copies is instead assigned to a
nonidentity Pauli using the Flammia-Liu relevance distribution conditioned on a nonidentity
selection: `Pr(X) = cos(2 theta)^2`, `Pr(Y) = sin(2 theta)^2`, and `Pr(Z) = 0`. If copy `j`
produces outcome `a_j` for selected Pauli `P_j`, the fixed-budget estimator is
`F_hat = 1/2 + mean[a_j / (2 <P_j>_target)]`. This is an unbiased form of the Flammia-Liu
estimator and consumes exactly `N` physical copies. Its error bar is the sample standard deviation
of these weighted outcomes divided by `sqrt(N)`. `PAULI_READOUT_ERROR_RATE` is applied to every
measured outcome.

The sweep API uses the same expression when `physical_copy_budget` is omitted, so direct execution
and programmatic use follow changes to the two shot-count constants consistently. An explicit
`physical_copy_budget` overrides this default. Direct execution creates
`src/simulations/outputs/physical_YYYYMMDD_HHMMSS/` and writes:

- `physical_bell_d.pdf`
- `physical_coherence_c2.pdf`
- `physical_fidelity_flammia_liu.pdf`
- `physical_ver2_run_log.txt`

The first two plots show the estimates of `d` and `|c|^2`, respectively. The third combines them
into the proposed fidelity estimate and compares it with Flammia-Liu DFE.

#### Arbitrary single-qubit pure target

```bash
uv run python -m src.simulations.physical.physical_ver3
```

`physical_ver3.py` removes the restriction to analog rotation targets. Set the complex constants
`TARGET_ALPHA` and `TARGET_BETA` at the top of the file to define
`|psi> = TARGET_ALPHA |0> + TARGET_BETA |1>`. The program checks
`|TARGET_ALPHA|^2 + |TARGET_BETA|^2 = 1` before constructing the state.

The noisy density matrix is specified in the basis formed by the target and its orthogonal state.
`RESOURCE_INFIDELITY` sets its lower diagonal population.
`RESOURCE_COHERENCE_FRACTION` scales the off-diagonal magnitude relative to the positivity limit,
and `RESOURCE_COHERENCE_PHASE` sets its complex phase. These three parameters span every valid
one-qubit density matrix on the high-fidelity branch for the chosen target.

The Bell part is unchanged. The coherence part independently measures X, Y, and Z and combines
the three sample means classically to estimate `|c|^2` for the selected target. The fidelity plot
compares the result with fixed-budget Flammia-Liu DFE using the same
`2 * BELL_SHOTS + 3 * PAULI_SHOTS_PER_BASIS` resource states.

`RANDOM_SEEDS` lists the independent repetitions executed in one invocation. Each seed receives
its own `seed-<value>/` directory containing:

- `physical_general_state_bell_d.pdf`
- `physical_general_state_coherence_c2.pdf`
- `physical_general_state_fidelity_flammia_liu.pdf`

The parent timestamped physical output directory contains `physical_ver3_run_log.txt`. For two or
more seeds, the log also reports the mean and empirical standard deviation of each estimator.

### 6) Physical fidelity with a depolarizing channel

```bash
uv run python -m src.simulations.physical.physical_depolarizing
```

This variant starts from an ideal resource state and applies Qulacs `DepolarizingNoise`
before running the same Bell and coherence estimators. `DEPOLARIZING_ERROR_PROBABILITY` is
the total probability of a non-identity Pauli error; Qulacs assigns probability `p / 3` to
each of X, Y, and Z. In the Bell experiment, the two resource qubits pass through separate
channel instances, so their errors are independent. The paper's isotropic convention uses
the per-Pauli rate `epsilon = p / 3`.

The depolarizing simulation settings are centralized at the top of
`src/simulations/physical/physical_depolarizing.py`. The checked-in defaults are:

```text
THETA_OVER_PI_VALUES = [0.01, 0.02, 0.03, 0.04, 0.05]
DEPOLARIZING_ERROR_PROBABILITY = 0.0015
BELL_SHOTS = 100_000
PAULI_SHOTS_PER_BASIS = 100_000
PAULI_READOUT_ERROR_RATE = 0.0
RANDOM_SEED = 24680
BIAS_CORRECT_COHERENCE = True
```

To compare the same depolarizing channel with Flammia-Liu direct fidelity estimation, run:

```bash
uv run python -m src.simulations.physical.physical_depolarizing_ver2
```

The proposed protocol uses two independently depolarized resource states in each Bell shot.
Flammia-Liu DFE measures one depolarized resource state per nonidentity Pauli measurement. Thus,
both estimators receive states produced by the same single-copy depolarizing channel; only the
estimation protocol differs. Both methods use exactly
`2 * BELL_SHOTS + 3 * PAULI_SHOTS_PER_BASIS` resource states per angle. The Flammia-Liu budget
therefore changes automatically whenever either proposed-protocol shot count is edited.

Direct execution creates `src/simulations/outputs/physical_YYYYMMDD_HHMMSS/` and writes:

- `physical_depolarizing_bell_d.pdf`
- `physical_depolarizing_coherence_c2.pdf`
- `physical_depolarizing_fidelity_flammia_liu.pdf`
- `physical_depolarizing_ver2_run_log.txt`

Each physical entry point sweeps over its editable `THETA_OVER_PI_VALUES` list. By default this
is `[0.01, 0.02, 0.03, 0.04, 0.05]`. Error bars show one standard error. For the proposed protocol,
the independent Bell and X/Y/Z sampling variances are propagated through the final infidelity
estimator with the delta method. For Flammia-Liu DFE, the standard error is calculated from the
weighted outcome contributed by each of the `N` measured resource states.

- `src/simulations/outputs/physical_fidelity_sweep.pdf`
- `src/simulations/outputs/physical_YYYYMMDD_HHMMSS/physical_bell_d.pdf`
- `src/simulations/outputs/physical_YYYYMMDD_HHMMSS/physical_coherence_c2.pdf`
- `src/simulations/outputs/physical_YYYYMMDD_HHMMSS/physical_fidelity_flammia_liu.pdf`
- `src/simulations/outputs/physical_depolarizing_fidelity_sweep.pdf`
- `src/simulations/outputs/physical_YYYYMMDD_HHMMSS/physical_depolarizing_bell_d.pdf`
- `src/simulations/outputs/physical_YYYYMMDD_HHMMSS/physical_depolarizing_coherence_c2.pdf`
- `src/simulations/outputs/physical_YYYYMMDD_HHMMSS/physical_depolarizing_fidelity_flammia_liu.pdf`

### 7) Three-qubit physical fidelity estimation

```bash
uv run python src/simulations/multi-qubit/multi_qubit.py
```

The target is a three-qubit chain state. Each qubit first receives `H` and a local rotation
`RZ(2 * multiplier * theta)`, followed by `CZ(0, 1)` and `CZ(1, 2)`. The base values of
`theta/pi` and the three multipliers are set by `THETA_OVER_PI_VALUES` and
`ROTATION_ANGLE_MULTIPLIERS` near the top of `multi_qubit.py`.

The preparation model applies a single-qubit depolarizing channel after every `H` and `RZ`, and
a two-qubit depolarizing channel after each `CZ`. Every entry in `ERROR_RATES` is applied to both
channels in one simulation sweep. `RANDOM_SEEDS` lists the independent repetitions performed at
each error rate. The subsequent two-copy Bell circuit and its readout are ideal. Thus the Bell
samples measure the purity of the noisy prepared state without adding measurement-stage noise.

The main estimator uses the exact multi-qubit identity

```text
epsilon = d_minus + tr[(rho - |psi><psi|)^2] / 2.
```

`multi_qubit_squared_distance.py` measures each of the 63 nonidentity three-qubit Pauli strings.
For a Pauli string `R`, the known target mean is subtracted from every `+1/-1` outcome. A
degree-two U-statistic estimates the square of the resulting expectation without the positive
finite-sample bias produced by squaring a sample mean. `PAULI_SHOTS_PER_STRING` sets the number of
measurements assigned to each string in one block. `INDEPENDENT_ESTIMATION_BLOCKS` must be odd.

The Bell frequency and half of the squared-distance estimate are added separately inside every
block. The median is taken only after this addition, as required by the protocol. No square-root
inversion is used. Error bars combine the observed Bell variance with the variance of the Pauli
statistics and include the normal-theory standard error of the block median.

The combined fidelity plot also shows Flammia-Liu DFE. For a pure three-qubit target, DFE samples
each nonidentity Pauli string with probability proportional to the square of its target-state
expectation value. The identity contribution `1 / 8` is inserted exactly. At every angle, DFE
receives exactly the total number of resource states consumed by the Bell and Pauli
squared-distance estimators. Its error bar is the sample standard deviation of the weighted
single-copy contributions divided by the square root of this copy count.

The Pauli estimator is always the main protocol. Set `RUN_GLOBAL_CLIFFORD = True` near the top of
`multi_qubit.py` to run the optional Global Clifford estimator as well.
`GLOBAL_CLIFFORD_SNAPSHOTS_PER_BATCH` sets the size of each of its two independent shadow batches.
For three qubits, `multi_qubit_classical_shadow.py` enumerates the 1080 stabilizer states and
samples their exact outcome probabilities. This is the same snapshot distribution produced by a
uniform Clifford on the full three-qubit register followed by computational-basis measurement; it
is not a finite-depth random-circuit approximation. The two batch averages form an unbiased
estimate of `tr[(rho - |psi><psi|)^2]`.

When enabled, the Global Clifford result receives its own Flammia-Liu run with the same copy count.
It is never compared with the DFE data generated for the generally different Pauli budget.

Qulacs constructs the complete noisy density matrix and samples the six-qubit Bell circuit. The
Pauli measurements are sampled in vectorized NumPy batches from the Qulacs density matrix. This
three-qubit workload is too small to recover the transfer and dispatch costs of the logical Metal
backend, so it does not use that backend.

Each run creates `src/simulations/outputs/multi-qubit_<YYYYMMDD_HHMMSS>/`. The PDFs for one
error rate and seed are kept under `error-<rate>/seed-<seed>/`, while the parent directory holds
the complete log:

```text
multi_qubit_run_log.txt
error-0.001/
└── seed-271828/
    ├── multi_qubit_bell_d_minus.pdf
    ├── multi_qubit_squared_distance.pdf
    └── multi_qubit_fidelity.pdf
```

With `RUN_GLOBAL_CLIFFORD = True`, each seed directory also contains:

```text
multi_qubit_global_clifford_squared_distance.pdf
multi_qubit_global_clifford_fidelity.pdf
```

## Running Tests (pytest)

Run all tests:

```bash
uv run pytest -q
```

Run only surface-code tests:

```bash
uv run pytest -q tests/models/test_surface_code.py
```

Run one simulation test group:

```bash
uv run pytest -q tests/simulations/physical
uv run pytest -q tests/simulations/logical
uv run pytest -q tests/simulations/multi-qubit
```

Run a specific test:

```bash
uv run pytest -q tests/models/test_surface_code.py -k "prepare_logical_plus_by_circuit"
```

Run lint checks:

```bash
uv run ruff check src tests
```

## Continuous integration

`.github/workflows/python-ci.yaml` runs on every pull request and must pass before merging. It
checks out the repository, installs `uv`, sets up Python from `.python-version`, installs the
project with `uv sync --locked --all-extras --dev`, and then runs the four checks below in order.
Run the same four commands locally before pushing to reproduce the CI result exactly:

```bash
uv run ruff check --output-format=github .
uv run ruff format --check --diff .
uv run mypy .
uv run pytest
```

- **`ruff check`** — lint. Fix reported issues, or run `uv run ruff check --fix .` for the
  auto-fixable ones.
- **`ruff format --check --diff`** — formatting. Run `uv run ruff format .` to apply the shown
  diff.
- **`mypy`** — static type checking over the whole repository (`mypy_path = "."` and
  `explicit_package_bases = true` in `pyproject.toml`, matching the `src.*`/`tests.*` import style
  used throughout). Third-party packages without type stubs (`qulacs`, `pymatching`, ...) are
  covered by `ignore_missing_imports = true`; do not add per-file ignores for those. A test that
  deliberately passes a wrong-typed value (invalid-input tests, lightweight fakes narrower than
  the production interface) may use a targeted `# type: ignore[<code>]` with the specific error
  code, not a bare `# type: ignore`.
- **`pytest`** — the full suite (`|| [ $? -eq 5 ]` in the workflow tolerates pytest's "no tests
  collected" exit code, which cannot happen here but keeps the job from failing if the tree is
  ever filtered down to nothing). CI does not build the optional Rust/Metal extension (see below),
  so those backend-specific tests are skipped there via `pytest.mark.skipif`; this is expected and
  not a CI failure. Build the extension locally first if you want them to actually run instead of
  skip — see "Native logical backend (Rust and Metal)".

mypy is a `dev` dependency group member (`pyproject.toml` / `uv.lock`), so `uv sync --dev` already
installs it; there is nothing extra to set up.

## Native logical backend (Rust and Metal)

Build the optional d=3 logical-path Rust backend:

```bash
uv run maturin develop --release --manifest-path src/rust/logical_poc/Cargo.toml
```

Run its Rust tests directly with:

```bash
cargo test --manifest-path src/rust/logical_poc/Cargo.toml
```

Compare the Python and Rust implementations with the same simulation parameters:

```bash
uv run python -m scripts.benchmark_logical_rust --shots 100
```

The benchmark also accepts `--theta`, `--resource-p`, `--operation-p`, `--seed`, and
`--threads`. Run it with `--help` for the current defaults.

The benchmark checks projection, target-Z postselection, and conditional X=-1 rates with
conservative binomial confidence intervals. Set `SIMULATION_BACKEND = "rust"` in
`src/simulations/logical/logical.py` to use the Rust backend for the parameter sweep.

On Apple Silicon, the extension also includes an optional Metal backend. Rust controls the
random stream, postselection, QEC flow, and aggregation while Metal keeps the 20-qubit state
vector on the GPU. Select it with `SIMULATION_BACKEND = "metal"`.

Compare fixed-seed CPU Rust and Metal execution:

```bash
uv run python -m scripts.benchmark_logical_metal --shots 100
```

This benchmark also accepts `--theta`, `--resource-p`, `--operation-p`, `--seed`,
`--rust-threads`, `--metal-threads`, and `--batch-size`.

The Metal implementation uses single-precision amplitudes. Its primitive operations and
fixed-seed end-to-end counts are covered by
`tests/simulations/logical/test_logical_metal.py`; the CPU Rust backend
remains the reference implementation.

### Logical Pauli, tomography, and repeated-Bell native backends

The single-patch logical Pauli protocol behind `estimate_logical_coherence` (rotate the
logical path, apply path-only dephasing, postselect the code-space projection, then measure
one of X/Y/Z on the logical support qubits) has the same Rust and Metal backends as the Bell
protocol, reusing the same path-rotation and code-space-projection primitives
(`rotate_resource_patch`, `project_patch`). Select it with `estimate_logical_pauli_basis(...,
backend="rust")` or `backend="metal"`, or set `COHERENCE_SIMULATION_BACKEND` for the
module-level sweep. `PROJECTION_ERROR_RATE` controls noise after each syndrome-extraction CNOT
in code-space projection. Terminal physical readout bits are flipped with probability
`READOUT_ERROR_RATE` before forming the logical Pauli parity. The same Pauli backend is used by
logical state tomography; `STATE_TOMOGRAPHY_BACKEND = "rust"` is the default because CPU Rust is
faster than Metal for this small single-patch workload.

Compare the Python and Rust implementations:

```bash
uv run python -m scripts.benchmark_logical_pauli_rust --shots 100
```

The Pauli Rust benchmark also accepts `--theta`, `--resource-p`, `--operation-p`, `--seed`,
and `--threads`.

Compare fixed-seed CPU Rust and Metal execution:

```bash
uv run python -m scripts.benchmark_logical_pauli_metal --shots 100
```

The Pauli Metal benchmark also accepts `--theta`, `--resource-p`, `--operation-p`, `--seed`,
`--rust-threads`, and `--metal-threads`.

Correctness is checked at three levels in `tests/simulations/logical/test_logical_pauli_rust.py`
and `test_logical_pauli_metal.py`: a deterministic forced-outcome branch comparison against an
explicit Qulacs circuit (bit-exact, no randomness), an exact fixed-seed count match between the
CPU Rust and Metal backends, and a Wilson-interval statistical compatibility check between
Python and Rust over many shots. Because the single-patch state is much smaller than the
two-patch Bell state, per-shot GPU dispatch overhead dominates and the Metal backend is
currently slower than CPU Rust for this protocol; CPU Rust is the recommended backend for the
Pauli/coherence part.

The repeated Bell protocol has CPU Rust and Rust-controlled Metal backends. Use
`REPEATED_BELL_BACKEND = "metal"` or pass `--bell-backend metal` to
`logical_repeated_bell.py`. The Metal path keeps the 20-qubit two-patch state on the GPU while
Rust controls resource preparation, gate-fault sampling, code-space projection,
parity-history rejection, and count aggregation. Metal generates the random numbers used for
quantum measurements and physical readout flips, and performs the corresponding collapse. Both
native backends run the stabilizer measurements, recovery lookup, Pauli-frame update, and
corrected parity history without returning individual shots to Python. The repeated-Bell ancilla
readout uses the same recorded-bit flip model described above. The default Metal batch size is
four shots and can be changed with `--metal-batch-size`; increasing it raises GPU memory use
because each 20-qubit trajectory retains an independent state vector.

Format code:

```bash
uv run ruff format .
```

## Notes

- Simulation parameters (distance, iterations, noise, etc.) are defined as module-level constants in each script under `src/simulations/`.
- Some scripts use multiprocessing (`ProcessPoolExecutor`), so runtime depends on CPU core count and current parameter settings.
