"""Convenience glue: molecule name + geometry -> qubit Hamiltonian ready for VQE."""
from __future__ import annotations

from pathlib import Path

from .fermion import electronic_hamiltonian
from .mappings import QubitMapping
from .molecule import SYSTEMS, build_problem

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"


def prepare(name: str, r: float | None = None, mapping: QubitMapping | None = None,
            references: bool = True):
    cfg = SYSTEMS[name]
    r = cfg["r_eq"] if r is None else r
    mapping = mapping or QubitMapping("jordan_wigner")
    problem = build_problem(name, cfg["geom"](r), n_frozen=cfg["n_frozen"], references=references)
    fop = electronic_hamiltonian(problem.h1, problem.h2, problem.e_core)
    return problem, mapping.map(fop, problem), fop


def number_operator(problem, mapping):
    n = problem.n_spin_orbitals
    return mapping.map({((p, 1), (p, 0)): 1.0 for p in range(n)}, problem)
