# Rotation Magic-State Benchmarking

This repository contains simulation code for studying rotation-based verification and error behavior at both physical and logical levels, with a focus on surface-code modeling.

## Overview

The project is organized around:

- `src/models/surface_code.py`
- `src/simulations/noisy_d3.py`
- `src/simulations/logical.py`
- `src/simulations/physical.py`
- `tests/test_surface_code.py`

Core capabilities include:

- Surface-code patch modeling (`SurfaceCode`)
- Multi-patch operations (`MultiPatchSurfaceCode`) including transversal logical CNOT
- Logical-state preparation by circuit or syndrome measurement
- Destructive logical measurement helpers (`measure_logical_z_destructive`, `measure_logical_x_destructive`)
- MWPM-based decoding utilities for logical error analysis

## Environment Setup

Use Python 3.11+ (or a compatible version used in your local setup).

Install required packages:

```bash
python -m pip install numpy matplotlib qulacs pymatching pytest
```

## Running Simulations

Run from repository root.

### 1) Noisy surface-code simulation

```bash
python -m src.simulations.noisy_d3
```

This runs projected/corrected logical error simulations and saves output plots under:

- `src/simulations/outputs/`

### 2) Logical-level simplified protocol simulation

```bash
python -m src.simulations.logical
```

This runs the two-patch logical protocol with postselection and saves a plot under:

- `src/simulations/outputs/`

### 3) Physical-level protocol vs tomography benchmark

```bash
python -m src.simulations.physical
```

This generates the protocol-vs-tomography comparison plot in:

- `src/simulations/outputs/`

## Running Tests (pytest)

Run all tests:

```bash
python -m pytest -q
```

Run only surface-code tests:

```bash
python -m pytest -q tests/test_surface_code.py
```

Run a specific test:

```bash
python -m pytest -q tests/test_surface_code.py -k "prepare_logical_plus_by_circuit"
```

## Notes

- Simulation parameters (distance, iterations, noise, etc.) are defined as module-level constants in each script under `src/simulations/`.
- Some scripts use multiprocessing (`ProcessPoolExecutor`), so runtime depends on CPU core count and current parameter settings.
