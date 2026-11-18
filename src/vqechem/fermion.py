"""Second quantisation.

Spin-orbitals use Qiskit Nature's *block* ordering: index p for spin-up (alpha) orbital p and
p + n for spin-down (beta) orbital p, with n spatial orbitals.

    H = E_core + sum_{pq,s} h_pq a+_{ps} a_{qs}
               + 1/2 sum_{pqrs,s,t} (pq|rs) a+_{ps} a+_{rt} a_{st} a_{qs}

A fermionic operator is a dict mapping a tuple of ladder operators ((index, is_creation), ...)
to a complex coefficient. Products are kept in the order written; the qubit mapping takes care
of the anticommutation signs.
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np

Term = tuple  # ((idx, dagger), ...)


def electronic_hamiltonian(h1, h2, e_core=0.0, tol=1e-12) -> dict:
    n = h1.shape[0]
    H: dict[Term, complex] = {(): complex(e_core)}

    def add(key, val):
        H[key] = H.get(key, 0.0) + val

    for s in (0, 1):
        for p, q in product(range(n), repeat=2):
            if abs(h1[p, q]) > tol:
                add(((p + s * n, 1), (q + s * n, 0)), h1[p, q])
    for s, t in product((0, 1), repeat=2):
        for p, q, r, u in product(range(n), repeat=4):
            v = h2[p, q, r, u]
            if abs(v) < tol:
                continue
            P, Q, R, U = p + s * n, q + s * n, r + t * n, u + t * n
            if P == R or Q == U:  # a+_P a+_P = 0 and a_Q a_Q = 0
                continue
            add(((P, 1), (R, 1), (U, 0), (Q, 0)), 0.5 * v)
    return H


def excitation_generator(occ, virt) -> dict:
    """Anti-Hermitian generator T - T^dagger for T = a+_{virt...} a_{occ...}."""
    T = tuple((v, 1) for v in virt) + tuple((o, 0) for o in reversed(occ))
    Td = tuple((o, 1) for o in occ) + tuple((v, 0) for v in reversed(virt))
    return {T: 1.0, Td: -1.0}


def uccsd_excitations(n_orbitals: int, n_alpha: int, n_beta: int, generalized: bool = False):
    """Spin-conserving single and double excitations from the Hartree-Fock reference.

    Returns a list of (occupied_spin_orbitals, virtual_spin_orbitals) tuples, ordered like
    Qiskit Nature's UCCSD (singles alpha, singles beta, doubles).
    """
    n = n_orbitals
    occ_a, vir_a = list(range(n_alpha)), list(range(n_alpha, n))
    occ_b = [n + i for i in range(n_beta)]
    vir_b = [n + i for i in range(n_beta, n)]
    singles = [((i,), (a,)) for i in occ_a for a in vir_a] + [((i,), (a,)) for i in occ_b for a in vir_b]
    doubles = []
    for (i, j) in combinations(occ_a, 2):                      # alpha-alpha
        for (a, b) in combinations(vir_a, 2):
            doubles.append(((i, j), (a, b)))
    for (i, j) in combinations(occ_b, 2):                      # beta-beta
        for (a, b) in combinations(vir_b, 2):
            doubles.append(((i, j), (a, b)))
    for i in occ_a:                                            # alpha-beta
        for j in occ_b:
            for a in vir_a:
                for b in vir_b:
                    doubles.append(((i, j), (a, b)))
    return singles + doubles


def hf_occupation(n_orbitals: int, n_alpha: int, n_beta: int) -> np.ndarray:
    occ = np.zeros(2 * n_orbitals, dtype=int)
    occ[:n_alpha] = 1
    occ[n_orbitals:n_orbitals + n_beta] = 1
    return occ
