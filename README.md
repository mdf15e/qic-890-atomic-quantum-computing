# Atomic Quantum Computing

Simulations for PHYS 768 / QIC 890. The final project compares two ways to encode a qubit
in a calcium-43 ion. With the metastable encoding, fluorescence can reveal which gates
experienced leakage. The decoder uses those locations to correct errors. We compare this
encoding with ground-state qubits at the same probability of a scattering error per two-ion
gate.

The model follows [Quantum Error Correction with Metastable States of Trapped Ions Using Erasure Conversion](https://doi.org/10.1103/PRXQuantum.4.020358).
The simulations cover rotated surface codes, bivariate bicycle (BB) codes, and mitten codes.
A separate distance-three calculation tests the Pauli approximation for an interrupted
Mølmer–Sørensen gate.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and run the commands from the repository root.
The project uses Python 3.11. The lock file includes NumPy, SciPy, Matplotlib, Stim,
PyMatching, LDPC, and Qulacs.

```bash
uv sync --dev --locked
uv run python src/main.py --distance 3 5 --gate-rate 0.01 --shots 1000 --seed 768
```

This example runs both encodings for 1,000 shots per distance and encoding. Stim simulates
the stabilizer circuit, and PyMatching decodes the syndrome by minimum-weight perfect
matching. The program prints the number of logical errors and the path to a timestamped CSV
under `src/outputs/ion_erasure/`. In each row, `failures / shots` estimates the logical
error probability. The example tests one gate error probability (1%). Estimating a threshold
requires a sweep over several gate error probabilities and code distances.

## Final project simulations

### Compare codes

Use `--code` to select a code family. The following runs use belief propagation with
ordered statistics decoding (BP-OSD). An instance name lists the number of data qubits,
the number of logical qubits, and the code distance, in that order.

```bash
uv run python src/main.py --code bb --instance 72_12_6 --rounds 12 --gate-rate 0.01 --shots 1000
uv run python src/main.py --code mitten --instance 150_30_10 --rounds 12 --gate-rate 0.01 --shots 1000
```

The CSV column `block` estimates the probability that at least one logical bit is wrong
after decoding. The column `marginal` estimates the error probability of a uniformly
chosen logical bit. These probabilities coincide for the surface code, which encodes one
logical qubit.

For a longer comparison across all seven code instances, run the following command.
It uses 12 rounds and eight gate error probabilities by default and saves separate plots
for each code family.

```bash
uv run python src/main.py --code all --shots 1000 --seed 768
```

### Estimate a decoder-independent lower bound

Some error patterns produce identical leakage flags and stabilizer outcomes but different
logical outcomes. The following command samples flag patterns to estimate the resulting
lower bound on the logical error probability.

```bash
uv run python src/main.py --code surface --analysis bound --encoding metastable --distance 3 5 7 --gate-rate 0.070936 --shots 1000
```

### Test the gate model at distance three

The Qulacs state-vector simulation compares a completed gate followed by Pauli errors
with a gate interrupted by leakage. It uses paired samples for the two models and runs
an independent Stim simulation. A small test run is shown below.

```bash
uv run python src/full-simulation-d3/main.py --encoding ground metastable --gate-rate 0.018064 --shots 10 --stim-shots 1000
```

The CSV and figures go to `src/outputs/full-simulation-d3/`. Both entry points accept
`--help` for the full list of options.

## Rabi transitions

```bash
uv run python src/plot_rabi_transitions.py
```

This program saves a PDF under `src/outputs/` with the transition probability as a
function of detuning and the resonant transition probability as a function of time.

## Directory structure

- `src/main.py` runs the Stim simulations.
- `src/ion_erasure/` contains the scattering model, code definitions, circuits, decoders,
  and analysis tools. The [mitten code data](src/ion_erasure/codes/data/mitten/SOURCE.txt)
  include the upstream source and license.
- `src/full-simulation-d3/` contains the Qulacs comparison.
- `src/outputs/` contains simulation data and figures.
- `tests/` mirrors the Python source tree.

## Development

Declare runtime dependencies in `[project].dependencies` in `pyproject.toml` and development
tools in `[dependency-groups].dev`. The project includes pytest, mypy, and Ruff as
development tools; add other libraries when the project needs them.

```bash
uv add <package-name>        # Add a runtime dependency.
uv add --dev <package-name>  # Add a development dependency.
```

These commands update both `pyproject.toml` and `uv.lock`. Let uv manage the lock file rather
than editing it by hand.

## Editing Rules

1. **Programs and tests:** Keep all program code, including simulations, in `src/`. For every
   Python program file, create a corresponding pytest file in `tests/`, reproducing its full
   directory path relative to `src/`. Name the test file `test_<source_file_stem>.py`.
   For example, `src/simulations/example.py` must have a corresponding test file at
   `tests/simulations/test_example.py`.
   Save all artifacts generated by simulations, including data, plots, logs, and reports,
   under `src/outputs/`. Each project may freely choose its subdirectory structure within
   `src/outputs/`. Generated artifacts do not require corresponding pytest files; the test
   tree mirrors program code.
   Every function in `src/` and `tests/` must have a concise docstring explaining its purpose.
   This includes methods, test functions, fixtures, and helper functions. Write docstrings in
   natural, clear English that a reader can readily understand. Use technical terms where
   they clarify the meaning, and avoid jargon-heavy wording or literal, machine-translated
   phrasing. For test functions, briefly state the behavior or condition being verified.
2. **References to ignored material:** Do not identify or pinpoint material in directories
   excluded by `.gitignore` in docstrings, comments, README content, other documentation,
   messages, or any other written output. This includes document titles or filenames,
   assignment and problem numbers, and source-specific equation, page, or section references
   such as "Equation 5 in this document" or "Problem 2 in Assignment 3."
   Mathematical formulas and explanations needed to implement or understand a simulation
   are allowed. Present them as self-contained descriptions of the computation, without
   identifying the ignored source or using its numbering. A broad description of the
   project's subject and purpose is also allowed when needed to guide simulations.
3. **Validation and code style:** Run the entire pytest suite first. Once all tests pass, run
   mypy on `src/` and `tests/` and resolve any type errors. Then use Ruff's `check` and `format`
   commands to enforce consistent formatting and strict adherence to the project's lint rules.
   Resolve all reported issues before considering the work complete.

```bash
uv run pytest
# Continue only after the entire test suite passes.
uv run mypy src tests
# Resolve any type errors before continuing.
uv run ruff check src tests
uv run ruff format src tests
```

After resolving type and lint issues and applying formatting, verify that the code passes all checks:

```bash
uv run pytest
uv run mypy src tests
uv run ruff check src tests
uv run ruff format --check src tests
```
