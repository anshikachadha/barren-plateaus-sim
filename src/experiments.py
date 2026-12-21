"""Section 7 barren-plateau experiment sweeps."""

from pathlib import Path
import time

import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp

from src.circuits import build_ansatz, sample_parameters
from src.gradients import compute_parameter_shift_gradients
from src.observables import make_global_observable, make_local_observable

FULL_QUBITS = (4, 6, 8, 10, 12)
SMOKE_QUBITS = (4, 6, 8)
DEPTHS = (1, 2, 4, 8, 12, 16, 20)
N_BOOTSTRAP = 1000
SEED = 42
RAW_QUBITS = (4, 12)

BASE_COLUMNS = [
    "num_qubits",
    "depth",
    "observable",
    "mode",
    "num_samples",
    "mean_grad",
    "var_grad",
    "ci_low",
    "ci_high",
    "elapsed_sec",
]
SUMMARY_FIELDS = ("mean_grad", "var_grad", "ci_low", "ci_high")


def summarize_gradients(
    gradients: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict[str, float]:
    """Return the mean, unbiased variance, and 95% variance interval."""
    values = np.asarray(gradients, dtype=np.float64).reshape(-1)
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError("Gradient summary requires at least two finite values")

    mean_grad = float(np.mean(values))
    var_grad = float(np.var(values, ddof=1))
    indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    bootstrap_variances = np.var(values[indices], axis=1, ddof=1)
    ci_low, ci_high = np.percentile(bootstrap_variances, [2.5, 97.5])
    summary = {
        "mean_grad": mean_grad,
        "var_grad": var_grad,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }
    if not np.isfinite(list(summary.values())).all():
        raise ValueError("Gradient summary contains a non-finite value")
    return summary


def _observable(name: str, num_qubits: int) -> SparsePauliOp:
    if name == "global":
        return make_global_observable(num_qubits)
    if name == "local":
        return make_local_observable(num_qubits)
    raise ValueError(f"Unknown observable: {name}")


def _evaluate_configuration(
    num_qubits: int,
    depth: int,
    observable_name: str,
    mode: str,
    num_samples: int,
    rng: np.random.Generator,
) -> tuple[dict[str, object], np.ndarray]:
    circuit = build_ansatz(num_qubits, depth)
    parameters = sample_parameters(
        num_params=circuit.num_parameters,
        num_samples=num_samples,
        mode=mode,
        seed=SEED,
    )
    started = time.perf_counter()
    gradients = compute_parameter_shift_gradients(
        circuit,
        _observable(observable_name, num_qubits),
        parameters,
    )
    elapsed_sec = time.perf_counter() - started
    summary = summarize_gradients(gradients, rng)
    if not np.isfinite(elapsed_sec):
        raise ValueError("Gradient evaluation time is non-finite")

    row: dict[str, object] = {
        "num_qubits": num_qubits,
        "depth": depth,
        "observable": observable_name,
        "mode": mode,
        "num_samples": num_samples,
        "elapsed_sec": elapsed_sec,
    }
    row.update(summary)
    return row, np.asarray(gradients, dtype=np.float64).reshape(-1)


def run_qubit_scaling(
    num_qubits_list: tuple[int, ...],
    num_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Compare global and local gradients at shallow and deep circuits."""
    rows: list[dict[str, object]] = []
    for num_qubits in num_qubits_list:
        regimes = (("shallow", 4), ("deep", 2 * num_qubits))
        for regime, depth in regimes:
            for observable_name in ("global", "local"):
                row, _gradients = _evaluate_configuration(
                    num_qubits,
                    depth,
                    observable_name,
                    "uniform",
                    num_samples,
                    rng,
                )
                row["regime"] = regime
                rows.append(row)
    columns = [
        "num_qubits",
        "depth",
        "regime",
        "observable",
        "mode",
        "num_samples",
        *SUMMARY_FIELDS,
        "elapsed_sec",
    ]
    return pd.DataFrame(rows, columns=columns)


def run_depth_sweep(
    num_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sweep circuit depth at eight qubits for both observables."""
    rows: list[dict[str, object]] = []
    for depth in DEPTHS:
        for observable_name in ("global", "local"):
            row, _gradients = _evaluate_configuration(
                8,
                depth,
                observable_name,
                "uniform",
                num_samples,
                rng,
            )
            rows.append(row)
    return pd.DataFrame(rows, columns=BASE_COLUMNS)


def run_mitigation(
    num_qubits_list: tuple[int, ...],
    num_samples: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compare uniform and near-identity initialization on the global cost."""
    rows: list[dict[str, object]] = []
    raw_gradients: dict[str, np.ndarray] = {}
    for num_qubits in num_qubits_list:
        for mode in ("uniform", "identity_init"):
            row, gradients = _evaluate_configuration(
                num_qubits,
                8,
                "global",
                mode,
                num_samples,
                rng,
            )
            rows.append(row)
            if mode == "uniform" and num_qubits in RAW_QUBITS:
                raw_gradients[f"grads_n{num_qubits}"] = gradients
    return pd.DataFrame(rows, columns=BASE_COLUMNS), raw_gradients


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    numeric = frame.select_dtypes(include="number")
    if numeric.empty or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"Refusing to write non-finite rows to {path.name}")
    frame.to_csv(path, index=False)
    print(f"Wrote {path}", flush=True)


def run_experiments(smoke: bool, output_dir: Path) -> None:
    """Run all three sweeps and write their CSV and raw-gradient outputs."""
    num_qubits_list = SMOKE_QUBITS if smoke else FULL_QUBITS
    num_samples = 20 if smoke else 200
    rng = np.random.default_rng(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Running experiment 1: qubit scaling", flush=True)
    experiment_1 = run_qubit_scaling(num_qubits_list, num_samples, rng)
    print("Running experiment 2: depth sweep", flush=True)
    experiment_2 = run_depth_sweep(num_samples, rng)
    print("Running experiment 3: mitigation", flush=True)
    experiment_3, raw_gradients = run_mitigation(
        num_qubits_list,
        num_samples,
        rng,
    )
    if "grads_n4" not in raw_gradients:
        raise ValueError("Missing raw gradients for N=4")
    if not smoke and "grads_n12" not in raw_gradients:
        raise ValueError("Missing raw gradients for N=12")

    _write_csv(experiment_1, output_dir / "exp1_qubit_scaling.csv")
    _write_csv(experiment_2, output_dir / "exp2_depth_sweep.csv")
    _write_csv(experiment_3, output_dir / "exp3_mitigation.csv")
    raw_path = output_dir / "exp4_raw_grads.npz"
    np.savez(raw_path, **raw_gradients)
    print(f"Wrote {raw_path}", flush=True)
