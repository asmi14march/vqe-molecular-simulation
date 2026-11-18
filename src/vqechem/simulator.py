"""Exact statevector simulation of an Ansatz with adjoint-mode analytic gradients.

For E(theta) = <psi|H|psi>, |psi> = U_K ... U_1 |ref>, U_k = exp(theta_k A_k):

    dE/dtheta_k = 2 Re <lambda_k| A_k |psi_k>,
    |psi_k> = U_k ... U_1 |ref>,   <lambda_k| = <psi| H U_K ... U_{k+1}

so the full gradient costs about three passes over the circuit, independent of the number of
parameters (instead of 2K evaluations for finite differences / parameter shift).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .ansatz import Ansatz


def _cx_matrix(n, c, t):
    idx = np.arange(2**n)
    perm = np.where((idx >> c) & 1, idx ^ (1 << t), idx)
    return sp.csr_matrix((np.ones(2**n), (perm, idx)), shape=(2**n, 2**n))


class StatevectorEngine:
    def __init__(self, ansatz: Ansatz, hamiltonian):
        self.ansatz = ansatz
        self.n = ansatz.n_qubits
        self.H = hamiltonian.to_matrix(sparse=True).tocsr()
        self.ops = []
        for e in ansatz.elements:
            if e.kind == "exc":
                A = e.generator.to_matrix(sparse=True).tocsr()
                self.ops.append(("exc", A, A @ A))
            elif e.kind == "rot":
                self.ops.append(("rot", (-0.5j) * e.generator.to_matrix(sparse=True).tocsr(), None))
            else:
                _, c, t = e.gate
                self.ops.append(("fixed", _cx_matrix(self.n, c, t), None))
        self.n_evals = 0

    def reference(self):
        psi = np.zeros(2**self.n, dtype=complex)
        psi[self.ansatz.reference_index] = 1.0
        return psi

    @staticmethod
    def _apply(op, theta, psi, inverse=False):
        kind, A, A2 = op
        if kind == "fixed":
            return (A.T if inverse else A) @ psi          # CX is real and self-inverse
        th = -theta if inverse else theta
        if kind == "exc":                               # A^3 = -A
            Ap = A @ psi
            return psi + np.sin(th) * Ap + (1 - np.cos(th)) * (A @ Ap)
        return np.cos(th / 2) * psi + 2 * np.sin(th / 2) * (A @ psi)  # A = -iP/2

    def state(self, theta):
        psi, k = self.reference(), 0
        for op in self.ops:
            if op[0] == "fixed":
                psi = self._apply(op, None, psi)
            else:
                psi = self._apply(op, theta[k], psi)
                k += 1
        return psi

    def energy(self, theta):
        self.n_evals += 1
        psi = self.state(theta)
        return float(np.real(np.vdot(psi, self.H @ psi)))

    def energy_and_gradient(self, theta):
        self.n_evals += 1
        theta = np.asarray(theta, float)
        psi = self.state(theta)
        lam = self.H @ psi
        E = float(np.real(np.vdot(psi, lam)))
        grad = np.zeros(len(theta))
        k = len(theta)
        for op in reversed(self.ops):
            if op[0] == "fixed":
                psi = self._apply(op, None, psi, inverse=True)
                lam = self._apply(op, None, lam, inverse=True)
                continue
            k -= 1
            grad[k] = 2 * np.real(np.vdot(lam, op[1] @ psi))
            psi = self._apply(op, theta[k], psi, inverse=True)
            lam = self._apply(op, theta[k], lam, inverse=True)
        return E, grad


def exact_ground_energy(hamiltonian, n_particles_index=None):
    """Lowest eigenvalue of the full qubit Hamiltonian (all particle-number sectors)."""
    from scipy.sparse.linalg import eigsh
    H = hamiltonian.to_matrix(sparse=True)
    if H.shape[0] <= 1024:
        return float(np.linalg.eigvalsh(H.toarray())[0])
    return float(eigsh(H, k=1, which="SA")[0][0])
