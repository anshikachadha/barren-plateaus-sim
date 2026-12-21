"""Hardware-efficient ansatz construction and parameter sampling."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def build_ansatz(num_qubits: int, depth: int) -> QuantumCircuit:
    """Build an unmeasured RY-RZ ansatz with a linear CZ ladder."""
    theta = ParameterVector("theta", 2 * num_qubits * depth)
    circuit = QuantumCircuit(num_qubits)
    for layer in range(depth):
        for qubit in range(num_qubits):
            index = 2 * (layer * num_qubits + qubit)
            circuit.ry(theta[index], qubit)
            circuit.rz(theta[index + 1], qubit)
        for qubit in range(num_qubits - 1):
            circuit.cz(qubit, qubit + 1)
    return circuit


def sample_parameters(
    num_params: int,
    num_samples: int,
    mode: str = "uniform",
    seed: int = 42,
) -> np.ndarray:
    """Draw a deterministic parameter matrix of shape (num_samples, num_params)."""
    rng = np.random.default_rng(seed)
    if mode == "uniform":
        return rng.uniform(0.0, 2.0 * np.pi, size=(num_samples, num_params))
    if mode == "identity_init":
        return rng.normal(loc=0.0, scale=0.05, size=(num_samples, num_params))
    raise ValueError(f"Unknown parameter sampling mode: {mode}")
