"""Gradient accuracy, sampling determinism, and symmetry checks."""

import numpy as np
import pytest
from qiskit.primitives import StatevectorEstimator

from src.circuits import build_ansatz, sample_parameters
from src.gradients import compute_parameter_shift_gradients
from src.observables import make_global_observable, make_local_observable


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


def test_parameter_shift_matches_finite_difference() -> None:
    """Parameter-shift gradients match central finite differences."""
    num_qubits = 4
    depth = 2
    circuit = build_ansatz(num_qubits, depth)
    samples = sample_parameters(
        num_params=2 * num_qubits * depth,
        num_samples=5,
        mode="uniform",
        seed=42,
    )
    observables = (
        make_global_observable(num_qubits),
        make_local_observable(num_qubits),
    )

    for observable in observables:
        parameter_shift = compute_parameter_shift_gradients(
            circuit, observable, samples
        )
        finite_difference = _finite_difference_gradients(
            circuit, observable, samples
        )
        assert np.allclose(parameter_shift, finite_difference, atol=1e-6)


def test_sampling_determinism_and_shapes() -> None:
    """Sampling is seed-deterministic and matches the ansatz parameter count."""
    num_qubits = 4
    depth = 2
    num_samples = 5
    num_params = 2 * num_qubits * depth
    circuit = build_ansatz(num_qubits, depth)

    assert circuit.num_parameters == num_params
    assert "measure" not in circuit.count_ops()

    for mode in ("uniform", "identity_init"):
        first = sample_parameters(
            num_params, num_samples, mode=mode, seed=42
        )
        second = sample_parameters(
            num_params, num_samples, mode=mode, seed=42
        )
        assert first.shape == (num_samples, num_params)
        assert np.array_equal(first, second)

    with pytest.raises(ValueError):
        sample_parameters(num_params, num_samples, mode="invalid", seed=42)


def test_zero_mean_gradient_symmetry() -> None:
    """Uniform-initialization gradients are centered near zero."""
    num_qubits = 6
    depth = 4
    num_samples = 200
    circuit = build_ansatz(num_qubits, depth)
    samples = sample_parameters(
        num_params=2 * num_qubits * depth,
        num_samples=num_samples,
        mode="uniform",
        seed=42,
    )
    gradients = compute_parameter_shift_gradients(
        circuit,
        make_global_observable(num_qubits),
        samples,
    )

    assert gradients.shape == (num_samples,)
    assert abs(np.mean(gradients)) < 0.05
