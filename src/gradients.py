"""Vectorized parameter-shift gradients."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp


def compute_parameter_shift_gradients(
    circuit: QuantumCircuit,
    observable: SparsePauliOp,
    param_samples: np.ndarray,
    target_param_idx: int = 0,
) -> np.ndarray:
    """Return exact partial derivatives for a batch of parameter samples."""
    params_plus = np.array(param_samples, dtype=np.float64, copy=True)
    params_minus = np.array(param_samples, dtype=np.float64, copy=True)
    params_plus[:, target_param_idx] += np.pi / 2.0
    params_minus[:, target_param_idx] -= np.pi / 2.0

    estimator = StatevectorEstimator()
    job = estimator.run(
        [
            (circuit, observable, params_plus),
            (circuit, observable, params_minus),
        ]
    )
    result = job.result()
    evs_plus = np.asarray(result[0].data.evs, dtype=np.float64).reshape(-1)
    evs_minus = np.asarray(result[1].data.evs, dtype=np.float64).reshape(-1)
    return 0.5 * (evs_plus - evs_minus)
