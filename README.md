# Barren Plateaus Simulation

Python 3.11 simulation of barren plateaus in variational quantum circuits. It uses Qiskit's exact `StatevectorEstimator`.

## Setup

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
pytest && python scripts/run_all.py && python scripts/plot_results.py
```

`pytest` checks gradient accuracy, sampling, and the saved full-run results. `scripts/run_all.py` repeats the `S = 200` sweeps and writes:

- `data/exp1_qubit_scaling.csv`
- `data/exp2_depth_sweep.csv`
- `data/exp3_mitigation.csv`
- `data/exp4_raw_grads.npz`

`scripts/plot_results.py` writes the four 300 DPI figures in `figures/`. Fitted decay rates and summary tables are in `RESULTS.md`.

A reduced run is available with `python scripts/run_all.py --smoke`. The full command above is the submission run.
