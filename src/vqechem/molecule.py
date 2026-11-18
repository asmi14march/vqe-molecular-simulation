"""Molecular electronic structure with PySCF: integrals for the quantum pipeline and the
classical reference energies it is benchmarked against."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pyscf import ao2mo, cc, fci, gto, mcscf, mp, scf


# ------------------------------------------------------------------ geometries (Angstrom)
def h2(r: float = 0.735) -> str:
    return f"H 0 0 0; H 0 0 {r}"


def lih(r: float = 1.595) -> str:
    return f"Li 0 0 0; H 0 0 {r}"


def h4_chain(r: float = 1.0) -> str:
    """Linear, equally spaced H4 — a standard model of strong (static) correlation on stretching."""
    return "; ".join(f"H 0 0 {i * r}" for i in range(4))


def h2o(r: float = 0.958, angle: float = 104.5) -> str:
    a = np.deg2rad(angle / 2)
    return f"O 0 0 0; H {r*np.sin(a)} {r*np.cos(a)} 0; H {-r*np.sin(a)} {r*np.cos(a)} 0"


GEOMETRIES = {"H2": h2, "LiH": lih, "H4": h4_chain, "H2O": h2o}

# name -> geometry builder, equilibrium parameter (A), frozen core orbitals, scan grid
SYSTEMS = {
    "H2":  dict(geom=h2, r_eq=0.735, n_frozen=0, scan=np.round(np.linspace(0.30, 2.80, 26), 3)),
    "LiH": dict(geom=lih, r_eq=1.595, n_frozen=0, scan=np.round(np.linspace(0.90, 4.10, 17), 3)),
    "H4":  dict(geom=h4_chain, r_eq=1.00, n_frozen=0, scan=np.round(np.linspace(0.50, 2.50, 17), 3)),
}


@dataclass
class MolecularProblem:
    """Everything the quantum side needs, in an orthonormal MO active space."""

    name: str
    atom: str
    basis: str
    n_orbitals: int                 # spatial orbitals in the active space
    n_alpha: int
    n_beta: int
    h1: np.ndarray                  # (n, n) one-electron integrals (incl. frozen-core mean field)
    h2: np.ndarray                  # (n, n, n, n) two-electron integrals, chemists' (pq|rs)
    e_core: float                   # nuclear repulsion + frozen-core energy
    e_hf: float
    references: dict = field(default_factory=dict)

    @property
    def n_spin_orbitals(self) -> int:
        return 2 * self.n_orbitals

    @property
    def n_electrons(self) -> int:
        return self.n_alpha + self.n_beta


def build_problem(name: str, atom: str, basis: str = "sto-3g", n_frozen: int = 0,
                  n_active: int | None = None, references: bool = True) -> MolecularProblem:
    """RHF + active-space integrals.

    n_frozen  doubly occupied core orbitals removed (folded into h1 and e_core)
    n_active  active spatial orbitals (default: all remaining orbitals)
    """
    mol = gto.M(atom=atom, basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    nmo = mf.mo_coeff.shape[1]
    n_active = nmo - n_frozen if n_active is None else n_active
    n_el_act = mol.nelectron - 2 * n_frozen
    mc = mcscf.CASCI(mf, n_active, n_el_act)
    mc.ncore = n_frozen
    h1, e_core = mc.get_h1eff()
    h2 = ao2mo.restore(1, mc.get_h2eff(), n_active)
    prob = MolecularProblem(name, atom, basis, n_active, n_el_act // 2, n_el_act // 2,
                            np.asarray(h1), np.asarray(h2), float(e_core), float(mf.e_tot))
    if references:
        prob.references = classical_references(mf, mc, n_frozen, n_active, nmo)
    return prob


def classical_references(mf, mc, n_frozen, n_active, nmo) -> dict:
    """HF, MP2, CCSD, CCSD(T) and exact diagonalisation (FCI in the active space)."""
    out = {"HF": mf.e_tot}
    frozen = n_frozen if n_frozen else None
    if n_frozen + n_active == nmo:  # active space = all non-core orbitals -> comparable
        out["MP2"] = mp.MP2(mf, frozen=frozen).run(verbose=0).e_tot
        ccsd = cc.CCSD(mf, frozen=frozen)
        ccsd.conv_tol = 1e-10
        ccsd.max_cycle = 500
        ccsd.run(verbose=0)
        if ccsd.converged:
            out["CCSD"] = ccsd.e_tot
            out["CCSD(T)"] = ccsd.e_tot + ccsd.ccsd_t()
    mc.fcisolver = fci.direct_spin1.FCI()
    mc.fcisolver.conv_tol = 1e-12
    out["FCI"] = float(mc.kernel()[0])
    return out
