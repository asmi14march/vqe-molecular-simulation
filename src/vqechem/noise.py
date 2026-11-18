"""Noise, error mitigation and measurement cost.

* Depolarising gate noise simulated exactly with Qiskit Aer's density-matrix method.
* Zero-noise extrapolation (Temme et al. 2017; Giurgica-Tiron et al. 2020) by CX folding:
  each CX -> CX (CX CX)^m amplifies two-qubit noise by lambda = 2m + 1 while leaving the
  ideal circuit unchanged; energies at lambda = 1, 3, 5 are extrapolated to lambda = 0.
* Shot budget: the Hamiltonian is split into qubit-wise-commuting groups (one measurement
  basis each). With sigma_g^2 the variance of group g in the state, the number of shots to
  reach standard error eps with optimal allocation is (sum_g sigma_g)^2 / eps^2.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import DensityMatrix, SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from .circuits import BASIS


def depolarizing_model(p2: float, p1: float | None = None, readout: float = 0.0) -> NoiseModel | None:
    if p2 == 0 and not readout:
        return None
    p1 = p2 / 10 if p1 is None else p1
    nm = NoiseModel(basis_gates=BASIS)
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    if p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    if readout:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - readout, readout], [readout, 1 - readout]]))
    return nm


def compile_native(circuit: QuantumCircuit, seed: int = 7) -> QuantumCircuit:
    return transpile(circuit, basis_gates=BASIS, optimization_level=3, seed_transpiler=seed)


def fold_cx(circuit: QuantumCircuit, scale: int) -> QuantumCircuit:
    """Replace every CX by `scale` CXs (scale odd): identical ideal unitary, scale-times the CX noise."""
    if scale % 2 != 1:
        raise ValueError("scale must be an odd integer")
    out = QuantumCircuit(*circuit.qregs, *circuit.cregs)
    for inst in circuit.data:
        reps = scale if inst.operation.name == "cx" else 1
        for _ in range(reps):
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


_SIM = {}


def noisy_energy(native_circuit: QuantumCircuit, hamiltonian: SparsePauliOp, noise_model) -> float:
    """Exact <H> under the noise model (density-matrix simulation, no shot noise)."""
    key = id(noise_model)
    if key not in _SIM:
        _SIM[key] = AerSimulator(method="density_matrix", noise_model=noise_model)
    qc = native_circuit.copy()
    qc.save_density_matrix()
    rho = _SIM[key].run(qc, optimization_level=0).result().data()["density_matrix"]
    return float(np.real(DensityMatrix(rho).expectation_value(hamiltonian)))


def zero_noise_extrapolate(scales, energies, order: str = "linear") -> float:
    s, e = np.asarray(scales, float), np.asarray(energies, float)
    deg = 1 if order == "linear" else len(s) - 1     # "richardson": exact polynomial through all points
    return float(np.polyval(np.polyfit(s, e, deg), 0.0))


# ------------------------------------------------------------------ measurement cost
def measurement_groups(hamiltonian: SparsePauliOp) -> list[SparsePauliOp]:
    """Qubit-wise commuting groups, identity term removed (it costs no measurements)."""
    ident = np.array([not (p.x.any() or p.z.any()) for p in hamiltonian.paulis])
    H = SparsePauliOp(hamiltonian.paulis[~ident], hamiltonian.coeffs[~ident])
    return H.group_commuting(qubit_wise=True)


def group_std(groups, psi) -> np.ndarray:
    out = []
    for g in groups:
        M = g.to_matrix(sparse=True)
        v = M @ psi
        mean = np.real(np.vdot(psi, v))
        out.append(np.sqrt(max(np.real(np.vdot(v, v)) - mean**2, 0.0)))
    return np.array(out)


def shot_budget(hamiltonian: SparsePauliOp, psi: np.ndarray, eps: float = 1.6e-3) -> dict:
    """Shots to reach standard error eps on <H>, for three measurement strategies."""
    groups = measurement_groups(hamiltonian)
    sig = group_std(groups, psi)
    ident = np.array([not (p.x.any() or p.z.any()) for p in hamiltonian.paulis])
    terms = SparsePauliOp(hamiltonian.paulis[~ident], hamiltonian.coeffs[~ident])
    term_sig = group_std([SparsePauliOp(p, c) for p, c in zip(terms.paulis, terms.coeffs)], psi)
    return {
        "n_terms": len(terms), "n_groups": len(groups),
        "shots_ungrouped_optimal": float(term_sig.sum() ** 2 / eps**2),
        "shots_grouped_uniform": float(len(groups) * np.sum(sig**2) / eps**2),
        "shots_grouped_optimal": float(sig.sum() ** 2 / eps**2),
    }


def _basis_rotate(psi, n, basis):
    """Rotate each qubit so that measuring Z gives the requested Pauli basis ('X','Y','Z' or 'I')."""
    Hm = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Sdg = np.diag([1, -1j])
    a = psi.reshape([2] * n)
    for q, b in enumerate(basis):
        if b in ("Z", "I"):
            continue
        U = Hm if b == "X" else Hm @ Sdg
        ax = n - 1 - q
        a = np.moveaxis(np.tensordot(U, a, axes=([1], [ax])), 0, ax)
    return a.reshape(-1)


def sampled_energy(hamiltonian: SparsePauliOp, psi: np.ndarray, shots_per_group: int,
                   rng: np.random.Generator) -> float:
    """Simulate a shot-based energy estimate with one measurement setting per QWC group."""
    n = hamiltonian.num_qubits
    groups = measurement_groups(hamiltonian)
    ident = np.array([not (p.x.any() or p.z.any()) for p in hamiltonian.paulis])
    E = float(np.real(hamiltonian.coeffs[ident].sum()))
    idx = np.arange(2**n)
    for g in groups:
        basis = ["I"] * n
        for p in g.paulis:
            for q in range(n):
                if p.x[q] or p.z[q]:
                    basis[q] = "X" if (p.x[q] and not p.z[q]) else ("Y" if p.x[q] else "Z")
        prob = np.abs(_basis_rotate(psi, n, basis)) ** 2
        outcomes = rng.choice(idx, size=shots_per_group, p=prob / prob.sum())
        for p, c in zip(g.paulis, g.coeffs):
            mask = sum(1 << q for q in range(n) if p.x[q] or p.z[q])
            par = np.array([bin(o & mask).count("1") & 1 for o in outcomes])
            E += float(np.real(c)) * np.mean(1 - 2 * par)
    return E
