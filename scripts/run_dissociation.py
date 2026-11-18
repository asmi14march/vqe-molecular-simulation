"""Experiment 1 — potential-energy curves of H2, LiH and linear H4.

Methods: HF, MP2, CCSD, CCSD(T), exact FCI (classical, PySCF) and VQE with UCCSD,
ADAPT-VQE and a hardware-efficient ansatz (quantum, exact statevector, Jordan-Wigner).
Also extracts spectroscopic constants (r_e, harmonic frequency) for H2 and LiH.

Outputs: results/tables/dissociation_*.csv, spectroscopic_constants.csv, fig2_dissociation.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vqechem import CHEMICAL_ACCURACY
from vqechem.ansatz import hardware_efficient, uccsd
from vqechem.mappings import QubitMapping
from vqechem.molecule import SYSTEMS
from vqechem.pipeline import FIG, TAB, number_operator, prepare
from vqechem.plotting import CHEM_ACC_COLOR, METHOD_COLORS, savefig, setup
from vqechem.simulator import StatevectorEngine
from vqechem.vqe import adapt_vqe, run_vqe

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--plot-only", action="store_true", help="redraw Figure 2 from saved tables")
args = ap.parse_args()
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
JW = QubitMapping("jordan_wigner")
HEA_REPS = {"H2": 2, "LiH": 2, "H4": 2}
CLASSICAL = ["HF", "MP2", "CCSD", "CCSD(T)", "FCI"]


def scan(name, grid, with_hea=True, restarts=3):
    rows, x_ucc, x_hea = [], None, None
    for r in grid:
        prob, H, _ = prepare(name, r)
        row = {"molecule": name, "r": r, **prob.references}
        ucc = uccsd(prob, JW)
        res = run_vqe(ucc, H, x0=x_ucc)                      # warm start along the curve
        cold = run_vqe(ucc, H)                               # and from HF, keep the better
        res = min(res, cold, key=lambda z: z.energy)
        x_ucc = res.params
        row["VQE-UCCSD"] = res.energy
        ad = adapt_vqe(prob, JW, H, grad_tol=1e-3)
        row["ADAPT-VQE"], row["ADAPT_n_ops"] = ad.energy, ad.n_params
        if with_hea:
            hea = hardware_efficient(H.num_qubits, HEA_REPS[name], JW.hf_index(prob))
            starts = [x_hea] if x_hea is not None else []
            starts += [None] * restarts
            best = min((run_vqe(hea, H, x0=x0, seed=s) for s, x0 in enumerate(starts)),
                       key=lambda z: z.energy)
            x_hea = best.params
            eng = StatevectorEngine(hea, H)
            psi = eng.state(best.params)
            N = number_operator(prob, JW).to_matrix(sparse=True)
            row["VQE-HEA"] = best.energy
            row["HEA_<N>"] = float(np.real(np.vdot(psi, N @ psi)))
        row["n_qubits"], row["uccsd_params"] = H.num_qubits, ucc.n_params
        rows.append(row)
        print(f"{name} r={r:.3f}  FCI={row['FCI']:.6f}  " + "  ".join(
            f"{m}:{row[m]-row['FCI']:+.1e}" for m in ["HF", "CCSD", "VQE-UCCSD", "ADAPT-VQE", "VQE-HEA"]
            if m in row and not pd.isna(row.get(m))) + f"  ADAPT ops={row['ADAPT_n_ops']}", flush=True)
    return pd.DataFrame(rows)


if args.plot_only:
    frames = {name: pd.read_csv(TAB / f"dissociation_{name}.csv") for name in SYSTEMS}
else:
    # --------------------------------------------------------------------------- curves
    frames = {}
    for name, cfg in SYSTEMS.items():
        grid = cfg["scan"][::3] if args.quick else cfg["scan"]
        frames[name] = scan(name, grid, with_hea=True, restarts=1 if args.quick else 3)
        frames[name].to_csv(TAB / f"dissociation_{name}.csv", index=False)

    # --------------------------------------------------------------------------- spectroscopic constants
    AMU = 1822.888486      # electron masses per Dalton
    BOHR = 0.529177210903  # Angstrom
    masses = {"H2": (1.007825, 1.007825), "LiH": (7.016004, 1.007825)}
    rows = []
    for name in ["H2", "LiH"]:
        r0 = frames[name].loc[frames[name].FCI.idxmin(), "r"]
        local = np.linspace(r0 - 0.15, r0 + 0.15, 7 if args.quick else 11)
        E = {m: [] for m in ["HF", "CCSD", "FCI", "VQE-UCCSD", "ADAPT-VQE"]}
        for r in local:
            prob, H, _ = prepare(name, r)
            for m in ["HF", "CCSD", "FCI"]:
                E[m].append(prob.references[m])
            E["VQE-UCCSD"].append(run_vqe(uccsd(prob, JW), H).energy)
            E["ADAPT-VQE"].append(adapt_vqe(prob, JW, H, grad_tol=1e-3).energy)
        m1, m2 = masses[name]
        mu = m1 * m2 / (m1 + m2) * AMU
        for m, e in E.items():
            c = np.polyfit(local, e, 4)
            roots = np.roots(np.polyder(c))
            re = float(np.real(roots[np.argmin(np.abs(roots - r0))]))
            k = np.polyval(np.polyder(c, 2), re) * BOHR**2              # Hartree / bohr^2
            rows.append({"molecule": name, "method": m, "r_e_A": re, "E_min_Ha": np.polyval(c, re),
                         "omega_e_cm-1": np.sqrt(k / mu) * 219474.6313632})
    spec = pd.DataFrame(rows)
    spec.to_csv(TAB / "spectroscopic_constants.csv", index=False)
    print(spec.round(5).to_string(index=False))

# --------------------------------------------------------------------------- figure
setup()
fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex="col", gridspec_kw={"height_ratios": [1.15, 1]})
methods = ["HF", "CCSD", "CCSD(T)", "FCI", "VQE-UCCSD", "ADAPT-VQE", "VQE-HEA"]
style = {"HF": ("-", None), "CCSD": ("-", "s"), "CCSD(T)": (":", None), "FCI": ("-", None),
         "VQE-UCCSD": ("none", "o"), "ADAPT-VQE": ("none", "D"), "VQE-HEA": ("--", "^")}
titles = {"H2": "H$_2$ (4 qubits)", "LiH": "LiH (12 qubits)", "H4": "linear H$_4$ (8 qubits)"}
for j, (name, df) in enumerate(frames.items()):
    ax = axes[0, j]
    for m in methods:
        if m not in df:
            continue
        ls, mk = style[m]
        ax.plot(df.r, df[m], ls if ls != "none" else "", marker=mk, ms=4.5 if mk else 0,
                color=METHOD_COLORS[m], lw=1.2 if m == "FCI" else 1.6, label=m, mfc="white" if m == "ADAPT-VQE" else None,
                zorder=3 if m.startswith(("VQE", "ADAPT")) else 2)
    ax.set(ylabel="energy (Hartree)", title=f"{titles[name]}, STO-3G")
    lo = df.FCI.min()
    ax.set_ylim(lo - 0.05, max(df.FCI.max(), df.HF.iloc[-1] if name != "H4" else df.FCI.max()) + 0.12)
    ax = axes[1, j]
    FLOOR = 1e-10
    ax.axhspan(FLOOR / 2, CHEMICAL_ACCURACY, color=CHEM_ACC_COLOR, alpha=0.7, lw=0)
    ax.text(df.r.iloc[0], CHEMICAL_ACCURACY * 0.55, " chemical accuracy (1.6 mHa)", fontsize=8, color="#52514e", va="top")
    for m in ["HF", "CCSD", "CCSD(T)", "VQE-UCCSD", "ADAPT-VQE", "VQE-HEA"]:
        if m not in df:
            continue
        err = (df[m] - df.FCI).to_numpy()
        ok = ~np.isnan(err)
        mk = style[m][1] or "o"
        a = np.maximum(np.abs(err), FLOOR)                  # exact to machine precision -> floor
        ax.plot(df.r[ok], a[ok], "-", color=METHOD_COLORS[m], lw=1.3, label=m)
        pos, neg = ok & ((err >= 0) | (np.abs(err) < FLOOR)), ok & (err < 0) & (np.abs(err) >= FLOOR)
        ax.plot(df.r[pos], a[pos], mk, color=METHOD_COLORS[m], ms=4.5, lw=0)
        ax.plot(df.r[neg], a[neg], mk, color=METHOD_COLORS[m], ms=6, mfc="white", mew=1.5, lw=0)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 2, 1)
    ax.text(df.r.iloc[-1], FLOOR * 1.4, "≤ 1e-10: exact to machine precision ", fontsize=7.5,
            color="#52514e", ha="right", va="bottom")
    ax.set(xlabel="bond length / H–H spacing (Å)", ylabel="|E − E$_{FCI}$| (Hartree)")
axes[0, 0].legend(fontsize=8, ncol=2)
axes[1, 0].legend(fontsize=7.5, ncol=2, loc="upper right")
axes[1, 2].text(0.02, 0.03, "open markers: energy BELOW FCI\n(non-variational)", transform=axes[1, 2].transAxes,
                ha="left", fontsize=8, color="#52514e")
fig.tight_layout()
savefig(fig, FIG / "fig2_dissociation.png")
print("saved fig2")
