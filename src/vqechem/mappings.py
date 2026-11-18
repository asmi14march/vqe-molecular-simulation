"""Fermion-to-qubit mappings from binary encoding matrices (Seeley, Richard & Love 2012).

Every encoding stores qubit values b = beta . n (mod 2) for occupation numbers n.
Three index sets follow from beta:

    U(j)  update set    qubits other than j whose value depends on n_j
    P(j)  parity set    qubits whose XOR is the parity n_0 + ... + n_{j-1}
    F(j)  flip set      qubits other than j that, with qubit j, give n_j
    R(j)  remainder     P(j) xor F(j)

and the creation operator is

    a+_j = 1/2 ( X_U X_j Z_P  -  i X_U Y_j Z_R ).

beta = identity gives Jordan-Wigner, beta = lower-triangular ones gives the parity encoding
and the Fenwick-tree matrix gives Bravyi-Kitaev. ``tests/`` checks the resulting qubit
Hamiltonians against Qiskit Nature's mappers term by term.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from qiskit.quantum_info import SparsePauliOp


def encoding_matrix(kind: str, n: int) -> np.ndarray:
    if kind == "jordan_wigner":
        return np.eye(n, dtype=int)
    if kind == "parity":
        return np.tril(np.ones((n, n), dtype=int))
    if kind == "bravyi_kitaev":
        size = 1
        B = np.ones((1, 1), dtype=int)
        while size < n:
            A = np.zeros((size, size), dtype=int)
            A[-1, :] = 1
            B = np.block([[B, np.zeros((size, size), dtype=int)], [A, B]])
            size *= 2
        return B[:n, :n]
    raise ValueError(kind)


def _gf2_inv(M):
    n = len(M)
    A = np.concatenate([M % 2, np.eye(n, dtype=int)], axis=1)
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r, c])
        A[[c, piv]] = A[[piv, c]]
        for r in range(n):
            if r != c and A[r, c]:
                A[r] ^= A[c]
    return A[:, n:]


@lru_cache(maxsize=None)
def _ladder_ops(kind: str, n: int):
    beta = encoding_matrix(kind, n)
    binv = _gf2_inv(beta)
    ops = []
    for j in range(n):
        U = [i for i in range(n) if i != j and beta[i, j]]
        par = binv[:j].sum(axis=0) % 2
        P = [i for i in range(n) if par[i]]
        F = [i for i in range(n) if i != j and binv[j, i]]
        R = sorted(set(P) ^ set(F))
        c = SparsePauliOp.from_sparse_list(
            [("X" * len(U) + "X" + "Z" * len(P), U + [j] + P, 0.5),
             ("X" * len(U) + "Y" + "Z" * len(R), U + [j] + R, -0.5j)], num_qubits=n)
        ops.append((c, c.adjoint()))  # (a+_j, a_j)
    return ops


MAPPINGS = ["jordan_wigner", "parity", "bravyi_kitaev"]


def map_fermionic(op: dict, n_qubits: int, kind: str = "jordan_wigner", tol: float = 1e-10) -> SparsePauliOp:
    lad = _ladder_ops(kind, n_qubits)
    ident = SparsePauliOp("I" * n_qubits)
    out = []
    for term, coeff in op.items():
        if abs(coeff) < tol:
            continue
        P = ident
        for idx, dag in term:
            P = P @ (lad[idx][0] if dag else lad[idx][1])  # operator product, left to right
        out.append(coeff * P)
    return SparsePauliOp.sum(out).simplify(atol=tol)


def encode_occupation(occ, kind: str) -> int:
    """Computational-basis index (Qiskit little-endian) of an occupation-number vector."""
    b = encoding_matrix(kind, len(occ)) @ np.asarray(occ) % 2
    return int(sum(int(v) << i for i, v in enumerate(b)))


# ------------------------------------------------------------------ parity Z2 reduction
def two_qubit_reduction(op: SparsePauliOp, n_orbitals: int, n_alpha: int, n_beta: int) -> SparsePauliOp:
    """Remove the two qubits fixed by spin-parity symmetry in the parity encoding.

    With block spin ordering, qubit n-1 stores the parity of N_alpha and qubit 2n-1 the parity
    of N_alpha + N_beta. Both are conserved, so on the relevant symmetry sector the Z operators
    on these qubits are replaced by their eigenvalues and the qubits are dropped.
    """
    n = 2 * n_orbitals
    q1, q2 = n_orbitals - 1, n - 1
    z1 = (-1) ** (n_alpha % 2)
    z2 = (-1) ** ((n_alpha + n_beta) % 2)
    keep = [i for i in range(n) if i not in (q1, q2)]
    labels, coeffs = [], []
    for pauli, c in zip(op.paulis, op.coeffs):
        z, x = pauli.z, pauli.x
        if x[q1] or x[q2]:
            raise ValueError("operator does not commute with the spin-parity symmetries")
        sign = (z1 if z[q1] else 1) * (z2 if z[q2] else 1)
        labels.append(pauli[keep])
        coeffs.append(c * sign)
    return SparsePauliOp(labels, coeffs).simplify()


def reduce_basis_index(index: int, n_orbitals: int) -> int:
    n = 2 * n_orbitals
    keep = [i for i in range(n) if i not in (n_orbitals - 1, n - 1)]
    return int(sum(((index >> q) & 1) << k for k, q in enumerate(keep)))


class QubitMapping:
    """A mapping, optionally followed by the parity two-qubit reduction."""

    def __init__(self, kind: str = "jordan_wigner", reduce: bool = False):
        if reduce and kind != "parity":
            raise ValueError("two-qubit reduction is defined here for the parity mapping")
        self.kind, self.reduce = kind, reduce

    @property
    def name(self):
        return "parity+2q-reduction" if self.reduce else self.kind

    def n_qubits(self, problem):
        return problem.n_spin_orbitals - (2 if self.reduce else 0)

    def map(self, fermionic_op: dict, problem) -> SparsePauliOp:
        op = map_fermionic(fermionic_op, problem.n_spin_orbitals, self.kind)
        if self.reduce:
            op = two_qubit_reduction(op, problem.n_orbitals, problem.n_alpha, problem.n_beta)
        return op

    def hf_index(self, problem) -> int:
        from .fermion import hf_occupation
        idx = encode_occupation(hf_occupation(problem.n_orbitals, problem.n_alpha, problem.n_beta), self.kind)
        return reduce_basis_index(idx, problem.n_orbitals) if self.reduce else idx
