"""Global and local cost-function observables."""

from qiskit.quantum_info import SparsePauliOp


def make_global_observable(num_qubits: int) -> SparsePauliOp:
    """Return the full-parity observable Z on every qubit."""
    return SparsePauliOp("Z" * num_qubits)


def make_local_observable(num_qubits: int) -> SparsePauliOp:
    """Return Z on qubit 0 and identity on every other qubit."""
    return SparsePauliOp("I" * (num_qubits - 1) + "Z")
