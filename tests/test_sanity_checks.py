"""Analytical gradient, indexing, and saved-result sanity checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

from src.circuits import build_ansatz, sample_parameters
from src.gradients import compute_parameter_shift_gradients
from src.observables import make_global_observable, make_local_observable

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
QUBIT_COUNTS = (4, 6, 8, 10, 12)
SAMPLE_COUNT = 200


def _finite_difference_gradients(
    circuit,
    observable,
    param_samples: np.ndarray,
    epsilon: float = 1e-6,
    target_param_idx: int = 0,
) -> np.ndarray:
    """Evaluate central finite differences for one parameter column."""
    params_plus = np.array(param_samples, dtype=np.float64, copy=True)
    params_minus = np.array(param_samples, dtype=np.float64, copy=True)
    params_plus[:, target_param_idx] += epsilon
    params_minus[:, target_param_idx] -= epsilon
    result = StatevectorEstimator().run(
        [
            (circuit, observable, params_plus),
            (circuit, observable, params_minus),
        ]
    ).result()
    evs_plus = np.asarray(result[0].data.evs, dtype=np.float64).reshape(-1)
    evs_minus = np.asarray(result[1].data.evs, dtype=np.float64).reshape(-1)
    return (evs_plus - evs_minus) / (2.0 * epsilon)


def _bound_operation(circuit, parameter_index: int) -> tuple[str, int]:
    """Return the gate name and qubit bound to one ansatz parameter."""
    matches: list[tuple[str, int]] = []
    for instruction in circuit.data:
        for parameter in instruction.operation.params:
            if getattr(parameter, "index", None) != parameter_index:
                continue
            qubit = circuit.find_bit(instruction.qubits[0]).index
            matches.append((instruction.operation.name, qubit))
    if len(matches) != 1:
        raise AssertionError(
            f"Parameter {parameter_index} is bound to {matches}, expected one gate"
        )
    return matches[0]


def _within_two_standard_errors(
    sample_variance: float,
    expected: float,
    num_samples: int,
) -> bool:
    half_width = 2.0 * expected * np.sqrt(2.0 / (num_samples - 1))
    return abs(sample_variance - expected) <= half_width


def _load_full_results(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.is_file():
        pytest.fail(
            f"Full-run output is missing: {path}. Run python scripts/run_all.py."
        )
    frame = pd.read_csv(path)
    if frame.empty or not bool((frame["num_samples"] == SAMPLE_COUNT).all()):
        pytest.fail(
            f"{filename} is not the full S={SAMPLE_COUNT} sweep. "
            "Run python scripts/run_all.py without --smoke."
        )
    return frame


def _require_qubit_counts(frame: pd.DataFrame, filename: str) -> None:
    present = set(frame["num_qubits"].astype(int))
    missing = set(QUBIT_COUNTS) - present
    if missing:
        pytest.fail(f"{filename} is missing qubit counts {sorted(missing)}")


def test_parameter_shift_matches_finite_difference_tightly() -> None:
    """One N=4, L=2 circuit matches finite differences to 1e-10."""
    circuit = build_ansatz(4, 2)
    samples = sample_parameters(
        num_params=circuit.num_parameters,
        num_samples=1,
        mode="uniform",
        seed=42,
    )
    observables = (
        make_global_observable(4),
        make_local_observable(4),
    )

    for observable in observables:
        parameter_shift = compute_parameter_shift_gradients(
            circuit,
            observable,
            samples,
            target_param_idx=0,
        )
        finite_difference = _finite_difference_gradients(
            circuit,
            observable,
            samples,
            target_param_idx=0,
        )
        assert np.allclose(parameter_shift, finite_difference, atol=1e-10)


def test_parameter_indexes_select_ry_and_final_rz() -> None:
    """Index 0 is the first RY, and the final RZ has zero gradient."""
    num_qubits = 4
    depth = 2
    circuit = build_ansatz(num_qubits, depth)
    final_rz_index = 2 * ((depth - 1) * num_qubits) + 1
    assert _bound_operation(circuit, 0) == ("ry", 0)
    assert _bound_operation(circuit, final_rz_index) == ("rz", 0)

    samples = sample_parameters(
        num_params=circuit.num_parameters,
        num_samples=1,
        mode="uniform",
        seed=42,
    )
    for observable in (make_global_observable(4), make_local_observable(4)):
        gradients = compute_parameter_shift_gradients(
            circuit,
            observable,
            samples,
            target_param_idx=final_rz_index,
        )
        assert np.allclose(gradients, 0.0, atol=1e-10)


@pytest.mark.parametrize("num_qubits", QUBIT_COUNTS)
def test_single_layer_gradients_match_closed_form(num_qubits: int) -> None:
    """Depth-one gradients match the exact product formulas."""
    circuit = build_ansatz(num_qubits, 1)
    samples = sample_parameters(
        num_params=circuit.num_parameters,
        num_samples=SAMPLE_COUNT,
        mode="uniform",
        seed=42,
    )
    ry_angles = samples[:, 0::2]
    local_expected = -np.sin(ry_angles[:, 0])
    later_cosines = np.prod(np.cos(ry_angles[:, 1:]), axis=1)
    global_expected = local_expected * later_cosines

    local_gradients = compute_parameter_shift_gradients(
        circuit,
        make_local_observable(num_qubits),
        samples,
    )
    global_gradients = compute_parameter_shift_gradients(
        circuit,
        make_global_observable(num_qubits),
        samples,
    )
    assert np.allclose(local_gradients, local_expected, atol=1e-10)
    assert np.allclose(global_gradients, global_expected, atol=1e-12)

    local_variance = float(np.var(local_gradients, ddof=1))
    global_variance = float(np.var(global_gradients, ddof=1))
    global_target = 2.0 ** (-num_qubits)
    assert _within_two_standard_errors(local_variance, 0.5, SAMPLE_COUNT), (
        f"N={num_qubits} local variance {local_variance} is outside "
        "two standard errors of 0.5"
    )
    true_se = global_target * np.sqrt(
        (1.5 ** num_qubits - 1.0) / SAMPLE_COUNT
    )
    assert abs(global_variance - global_target) <= 3.0 * true_se, (
        f"N={num_qubits} global variance {global_variance} is outside "
        f"three product-of-cosines standard errors of {global_target}"
    )


def test_saved_gradients_are_zero_mean() -> None:
    """Every full-run mean lies within three standard errors of zero."""
    for filename in (
        "exp1_qubit_scaling.csv",
        "exp2_depth_sweep.csv",
        "exp3_mitigation.csv",
    ):
        frame = _load_full_results(filename)
        if filename != "exp2_depth_sweep.csv":
            _require_qubit_counts(frame, filename)
        standard_error = 3.0 * np.sqrt(
            frame["var_grad"].to_numpy(dtype=float)
            / frame["num_samples"].to_numpy(dtype=float)
        )
        means = np.abs(frame["mean_grad"].to_numpy(dtype=float))
        if not np.all(means <= standard_error):
            offending = frame.loc[means > standard_error]
            pytest.fail(
                f"{filename} has means outside ±3 sqrt(Var/S):\n{offending}"
            )


def test_identity_initialization_variance_stays_flat() -> None:
    """Near-identity global variance stays near 0.02 and above uniform."""
    frame = _load_full_results("exp3_mitigation.csv")
    _require_qubit_counts(frame, "exp3_mitigation.csv")
    identity = frame[frame["mode"] == "identity_init"].sort_values("num_qubits")
    uniform = frame[frame["mode"] == "uniform"].sort_values("num_qubits")
    if len(identity) != len(QUBIT_COUNTS) or len(uniform) != len(QUBIT_COUNTS):
        pytest.fail("Experiment 3 is missing a uniform or identity_init row")

    identity_variance = identity["var_grad"].to_numpy(dtype=float)
    assert np.all((identity_variance >= 0.015) & (identity_variance <= 0.020))

    uniform_by_qubits = dict(
        zip(
            uniform["num_qubits"].astype(int),
            uniform["var_grad"].astype(float),
            strict=True,
        )
    )
    identity_by_qubits = dict(
        zip(
            identity["num_qubits"].astype(int),
            identity["var_grad"].astype(float),
            strict=True,
        )
    )
    assert identity_by_qubits[10] > 10.0 * uniform_by_qubits[10]
    assert identity_by_qubits[12] > 100.0 * uniform_by_qubits[12]


@pytest.mark.parametrize("num_qubits", QUBIT_COUNTS)
def test_observables_match_sparse_qubit_lists(num_qubits: int) -> None:
    """String observables match explicit little-endian qubit lists."""
    local = SparsePauliOp.from_sparse_list(
        [("Z", [0], 1.0)],
        num_qubits=num_qubits,
    )
    global_qubits = list(range(num_qubits))
    global_observable = SparsePauliOp.from_sparse_list(
        [("Z" * num_qubits, global_qubits, 1.0)],
        num_qubits=num_qubits,
    )
    assert make_local_observable(num_qubits).equiv(local)
    assert make_global_observable(num_qubits).equiv(global_observable)
