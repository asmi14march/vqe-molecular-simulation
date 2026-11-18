"""Experiment 0 — what the qubit Hamiltonians look like under each fermion-to-qubit mapping.

Outputs: results/tables/hamiltonians.csv, h2_qubit_hamiltonian.csv, fig1_hamiltonians.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vqechem.mappings import QubitMapping
from vqechem.noise import measurement_groups
from vqechem.pipeline import FIG, TAB, prepare
from vqechem.plotting import INK2, PALETTE, savefig, setup

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

MAPS = [QubitMapping("jordan_wigner"), QubitMapping("parity"), QubitMapping("bravyi_kitaev"),
        QubitMapping("parity", reduce=True)]
rows, weights = [], {}
for name, r, label in [("H2", None, "H2"), ("LiH", None, "LiH"), ("H4", 1.0, "H4 (1.0 Å)")]:
    prob, _, fop = prepare(name, r)
    for mp in MAPS:
        H = mp.map(fop, prob)
        w = np.array([int(np.sum(p.x | p.z)) for p in H.paulis])
        weights[(label, mp.name)] = w
        rows.append({"system": label, "mapping": mp.name, "qubits": H.num_qubits,
                     "electrons": prob.n_electrons, "spatial_orbitals": prob.n_orbitals,
                     "pauli_terms": len(H), "max_weight": int(w.max()), "mean_weight": float(w[w > 0].mean()),
                     "qwc_groups": len(measurement_groups(H)),
                     "one_norm_Ha": float(np.abs(H.coeffs[w > 0]).sum())})
tab = pd.DataFrame(rows)
tab.to_csv(TAB / "hamiltonians.csv", index=False)
print(tab.round(3).to_string(index=False))

prob, H2, _ = prepare("H2")
h2tab = pd.DataFrame({"pauli": H2.paulis.to_labels(), "coefficient_Ha": np.real(H2.coeffs)})
h2tab = h2tab.reindex(h2tab.coefficient_Ha.abs().sort_values(ascending=False).index)
h2tab.to_csv(TAB / "h2_qubit_hamiltonian.csv", index=False)
print(h2tab.round(6).to_string(index=False))

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes[0]
d = h2tab[h2tab.pauli != "IIII"]
cols = [PALETTE[0] if c > 0 else PALETTE[1] for c in d.coefficient_Ha]
ax.bar(range(len(d)), d.coefficient_Ha, color=cols, width=0.7)
ax.set_xticks(range(len(d)), d.pauli, rotation=60, fontfamily="monospace", fontsize=8.5)
ax.axhline(0, color=INK2, lw=0.8)
ax.set(ylabel="coefficient (Hartree)",
       title=f"(a) H$_2$ at 0.735 Å, Jordan–Wigner: {len(H2)} Pauli terms "
             f"(identity {np.real(H2.coeffs[H2.paulis.to_labels().index('IIII')]):.4f} Ha not shown)")
ax.grid(axis="x", visible=False)
ax.text(0.99, 0.95, "qubit 0 is the rightmost letter", transform=ax.transAxes, ha="right",
        fontsize=8, color=INK2)

ax = axes[1]
label = "LiH"
bins = np.arange(0.5, 13.5, 1)
for i, mp in enumerate(MAPS[:3]):
    w = weights[(label, mp.name)]
    w = w[w > 0]
    h, _ = np.histogram(w, bins=bins)
    ax.bar(np.arange(1, 13) + (i - 1) * 0.27, h, 0.25, color=PALETTE[[0, 1, 2][i]],
           label=f"{mp.name.replace('_', '-')}: mean weight {w.mean():.1f}, max {w.max()}")
ax.set(xlabel="Pauli weight (number of non-identity qubits)", ylabel="number of terms",
       title=f"(b) LiH (12 qubits, {len(weights[(label, 'jordan_wigner')])} terms): Pauli-weight distribution")
ax.set_xticks(range(1, 13))
ax.legend(fontsize=8)
ax.grid(axis="x", visible=False)
fig.tight_layout()
savefig(fig, FIG / "fig1_hamiltonians.png")
print("saved fig1")
