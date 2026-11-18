"""Variational ansaetze as ordered products of exponentials acting on a reference state.

    |psi(theta)> = U_K(theta_K) ... U_1(theta_1) |ref>,      U_k = exp(theta_k A_k)

Element kinds
-------------
"exc"    fermionic excitation generator A = T - T^dagger mapped to qubits. Because
         A^3 = -A, exp(theta A) = 1 + sin(theta) A + (1 - cos(theta)) A^2 exactly.
"rot"    single-Pauli rotation exp(-i theta/2 P), i.e. A = -i P / 2.
"fixed"  a parameter-free gate (e.g. a CNOT), stored as a sparse unitary.

The qubit form of every generator is kept as a SparsePauliOp so the same object can be
compiled to a Qiskit circuit (circuits.py) and simulated exactly (simulator.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from .fermion import excitation_generator, uccsd_excitations


@dataclass
class Element:
    kind: str                       # "exc" | "rot" | "fixed"
    generator: SparsePauliOp | None  # exc: anti-Hermitian A; rot: Pauli P
    label: str = ""
    gate: tuple | None = None       # fixed: ("cx", control, target) / ("x", q)


@dataclass
class Ansatz:
    name: str
    n_qubits: int
    reference_index: int            # computational-basis index of the reference state
    elements: list = field(default_factory=list)

    @property
    def n_params(self) -> int:
        return sum(e.kind != "fixed" for e in self.elements)

    def copy_with(self, new_elements):
        return Ansatz(self.name, self.n_qubits, self.reference_index, list(new_elements))


def excitation_pool(problem, mapping):
    """Qubit generators of all spin-conserving singles and doubles (the UCCSD / ADAPT pool)."""
    pool = []
    for occ, vir in uccsd_excitations(problem.n_orbitals, problem.n_alpha, problem.n_beta):
        A = mapping.map(excitation_generator(occ, vir), problem)
        if len(A) and np.abs(A.coeffs).max() > 1e-12:
            pool.append(Element("exc", A, f"{occ}->{vir}"))
    return pool


def uccsd(problem, mapping) -> Ansatz:
    """Single-step (disentangled) Trotterised UCCSD on the Hartree-Fock reference."""
    return Ansatz("UCCSD", mapping.n_qubits(problem), mapping.hf_index(problem),
                  excitation_pool(problem, mapping))


def hardware_efficient(n_qubits: int, reps: int = 2, reference_index: int = 0,
                       entanglement: str = "linear") -> Ansatz:
    """EfficientSU2-style: [RY, RZ on every qubit] -> CNOT ladder, repeated, plus a final rotation layer."""
    def pauli(ch, q):
        return SparsePauliOp.from_sparse_list([(ch, [q], 1.0)], n_qubits)

    els = []
    for layer in range(reps + 1):
        for q in range(n_qubits):
            els.append(Element("rot", pauli("Y", q), f"RY q{q} L{layer}"))
        for q in range(n_qubits):
            els.append(Element("rot", pauli("Z", q), f"RZ q{q} L{layer}"))
        if layer < reps:
            pairs = [(q, q + 1) for q in range(n_qubits - 1)]
            if entanglement == "circular" and n_qubits > 2:
                pairs.append((n_qubits - 1, 0))
            for c, t in pairs:
                els.append(Element("fixed", None, f"CX {c}->{t}", ("cx", c, t)))
    return Ansatz(f"HEA(reps={reps})", n_qubits, reference_index, els)
