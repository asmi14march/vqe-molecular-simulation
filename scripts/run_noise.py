"""Experiment 3 — VQE under hardware noise, error mitigation and shot budgets.

(a) Depolarising gate noise (two-qubit error p, single-qubit p/10), exact density-matrix
    simulation at the noiseless optimum: energy error vs p for circuits of different CX count.
(b) Zero-noise extrapolation by CX folding (scale factors 1, 3, 5; linear and Richardson).
(c) Statistical (shot) noise: sampled energies vs shots, and the number of shots needed to
    reach chemical accuracy for each molecule and mapping with qubit-wise-commuting grouping.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vqechem import CHEMICAL_ACCURACY
from vqechem.ansatz import Ansatz, excitation_pool, uccsd
from vqechem.circuits import ansatz_circuit
from vqechem.mappings import QubitMapping
from vqechem.noise import (compile_native, depolarizing_model, fold_cx, group_std, measurement_groups,
                           noisy_energy, sampled_energy, shot_budget, zero_noise_extrapolate)
from vqechem.pipeline import FIG, TAB, prepare
from vqechem.plotting import CHEM_ACC_COLOR, INK2, MUTED, PALETTE, savefig, setup
from vqechem.simulator import StatevectorEngine
from vqechem.vqe import adapt_vqe, run_vqe

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--plot-only", action="store_true", help="redraw Figure 4 from saved tables")
args = ap.parse_args()
P2 = [1e-4, 1e-3, 1e-2] if args.quick else [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
JW, PR = QubitMapping("jordan_wigner"), QubitMapping("parity", reduce=True)


def circuit_case(name, r, mapping, kind):
    prob, _, fop = prepare(name, r)
    H = mapping.map(fop, prob)
    if kind == "UCCSD":
        ans = uccsd(prob, mapping)
        params = run_vqe(ans, H).params
    else:
        ad = adapt_vqe(prob, mapping, H, grad_tol=1e-3)
        ans, params = ad.extra["ansatz"], ad.params
    native = compile_native(ansatz_circuit(ans, params))
    e_ideal = StatevectorEngine(ans, H).energy(params)
    return dict(H=H, circ=native, fci=prob.references["FCI"], e_ideal=e_ideal,
                cx=native.count_ops().get("cx", 0), qubits=H.num_qubits)


if args.plot_only:
    noise = pd.read_csv(TAB / "noise_zne.csv")
    budget = pd.read_csv(TAB / "shot_budget.csv")
    samp = pd.read_csv(TAB / "shot_sampling_h2.csv")
    cases = dict.fromkeys(noise.case.unique())
    P2 = sorted(noise.p2.unique())
else:
    cases = {
        "H2  UCCSD  parity+2q (2 q)": circuit_case("H2", None, PR, "UCCSD"),
        "H2  UCCSD  JW (4 q)": circuit_case("H2", None, JW, "UCCSD"),
        "H4  ADAPT  parity+2q (6 q)": circuit_case("H4", 1.0, PR, "ADAPT"),
        "H4  UCCSD  parity+2q (6 q)": circuit_case("H4", 1.0, PR, "UCCSD"),
    }
    rows = []
    for label, c in cases.items():
        for p in P2:
            nm = depolarizing_model(p)
            E = [noisy_energy(fold_cx(c["circ"], s), c["H"], nm) for s in (1, 3, 5)]
            rows.append({"case": label, "cx": c["cx"], "qubits": c["qubits"], "p2": p,
                         "error_raw": E[0] - c["fci"],
                         "error_zne_linear": zero_noise_extrapolate([1, 3, 5], E, "linear") - c["fci"],
                         "error_zne_richardson": zero_noise_extrapolate([1, 3, 5], E, "richardson") - c["fci"],
                         "error_noiseless": c["e_ideal"] - c["fci"]})
            print(f"{label:28s} CX={c['cx']:4d} p={p:.0e}  raw={rows[-1]['error_raw']:+.2e}  "
                  f"ZNE-lin={rows[-1]['error_zne_linear']:+.2e}  ZNE-Rich={rows[-1]['error_zne_richardson']:+.2e}",
                  flush=True)
    noise = pd.DataFrame(rows)
    noise.to_csv(TAB / "noise_zne.csv", index=False)


    def tolerable_p(df, col):
        """Largest two-qubit error rate with |error| below chemical accuracy (log-log interpolation)."""
        e, p = np.abs(df[col].to_numpy()), df.p2.to_numpy()
        if e[0] > CHEMICAL_ACCURACY:
            return np.nan
        i = np.argmax(e > CHEMICAL_ACCURACY) if (e > CHEMICAL_ACCURACY).any() else None
        if i is None:
            return p[-1]
        lp = np.interp(np.log(CHEMICAL_ACCURACY), np.log(e[i - 1:i + 1]), np.log(p[i - 1:i + 1]))
        return float(np.exp(lp))


    thr = []
    for label, d in noise.groupby("case", sort=False):
        t_raw, t_zne = tolerable_p(d, "error_raw"), tolerable_p(d, "error_zne_richardson")
        thr.append({"case": label, "cx": int(d.cx.iloc[0]), "p_max_raw": t_raw, "p_max_zne_richardson": t_zne,
                    "cx_times_p_max_raw": d.cx.iloc[0] * t_raw})
    thr = pd.DataFrame(thr)
    thr.to_csv(TAB / "noise_thresholds.csv", index=False)
    print(thr.to_string(index=False))

    # --------------------------------------------------------------------------- shot budgets
    budget_rows = []
    for name, r, label in [("H2", None, "H2"), ("LiH", None, "LiH"), ("H4", 1.0, "H4 (1.0 Å)")]:
        prob, _, fop = prepare(name, r)
        for mp in [JW, QubitMapping("parity"), QubitMapping("bravyi_kitaev"), PR]:
            H = mp.map(fop, prob)
            ans = uccsd(prob, mp)
            psi = StatevectorEngine(ans, H).state(run_vqe(ans, H).params)
            b = shot_budget(H, psi, CHEMICAL_ACCURACY)
            budget_rows.append({"system": label, "mapping": mp.name, "qubits": H.num_qubits, **b})
            print(f"{label:11s} {mp.name:20s} terms={b['n_terms']:4d} groups={b['n_groups']:4d} "
                  f"shots(grouped, optimal)={b['shots_grouped_optimal']:.2e}", flush=True)
    budget = pd.DataFrame(budget_rows)
    budget.to_csv(TAB / "shot_budget.csv", index=False)

    # sampling check on H2 (JW): empirical std of the estimator vs shots per group
    c = cases["H2  UCCSD  JW (4 q)"]
    prob, H, _ = prepare("H2")
    ans = uccsd(prob, JW)
    psi = StatevectorEngine(ans, H).state(run_vqe(ans, H).params)
    groups = measurement_groups(H)
    sig = group_std(groups, psi)
    rng = np.random.default_rng(0)
    SHOTS = [100, 300, 1000, 3000, 10000] if args.quick else [100, 300, 1000, 3000, 10000, 30000, 100000]
    samp = []
    for S in SHOTS:
        vals = [sampled_energy(H, psi, S, rng) for _ in range(60 if args.quick else 200)]
        samp.append({"shots_per_group": S, "total_shots": S * len(groups), "mean_error": np.mean(vals) - prob.references["FCI"],
                     "std": np.std(vals), "predicted_std": np.sqrt(np.sum(sig**2) / S)})
    samp = pd.DataFrame(samp)
    samp.to_csv(TAB / "shot_sampling_h2.csv", index=False)
    print(samp.to_string(index=False))

# --------------------------------------------------------------------------- figure
setup()
fig, axes = plt.subplots(1, 3, figsize=(17, 4.9))
colors = dict(zip(cases, [PALETTE[2], PALETTE[0], PALETTE[3], PALETTE[1]]))
ax = axes[0]
ax.axhspan(1e-7, CHEMICAL_ACCURACY, color=CHEM_ACC_COLOR, alpha=0.7, lw=0)
for label, d in noise.groupby("case", sort=False):
    dashed = "UCCSD" in label and "H4" in label     # overlaps the ADAPT curve almost exactly
    ax.loglog(d.p2, np.abs(d.error_raw), "--" if dashed else "-", marker="s" if dashed else "o",
              mfc="white" if dashed else None, color=colors[label], label=f"{label}: {d.cx.iloc[0]} CX")
ax.set(xlabel="two-qubit depolarising error p", ylabel="|E − E$_{FCI}$| (Hartree)",
       title="(a) Gate noise, no mitigation")
ax.set_ylim(1e-6, 2)
ax.legend(fontsize=7.5, loc="upper left")
ax.text(P2[-1], CHEMICAL_ACCURACY * 0.6, "chemical accuracy ", ha="right", va="top", fontsize=8, color=INK2)

ax = axes[1]
ax.axhspan(1e-7, CHEMICAL_ACCURACY, color=CHEM_ACC_COLOR, alpha=0.7, lw=0)
for label in ["H2  UCCSD  JW (4 q)", "H4  ADAPT  parity+2q (6 q)"]:
    d = noise[noise.case == label]
    c = colors[label]
    ax.loglog(d.p2, np.abs(d.error_raw), "-o", color=c, label=f"{label.split('(')[0].strip()}: raw")
    ax.loglog(d.p2, np.maximum(np.abs(d.error_zne_linear), 1e-7), "--s", color=c, mfc="white", label="   ZNE linear")
    ax.loglog(d.p2, np.maximum(np.abs(d.error_zne_richardson), 1e-7), ":D", color=c, label="   ZNE Richardson")
ax.set(xlabel="two-qubit depolarising error p", ylabel="|E − E$_{FCI}$| (Hartree)",
       title="(b) Zero-noise extrapolation (CX folding ×1, ×3, ×5)")
ax.set_ylim(1e-6, 2)
ax.legend(fontsize=7.5, loc="upper left")

ax = axes[2]
ax.axhspan(1e-7, CHEMICAL_ACCURACY, color=CHEM_ACC_COLOR, alpha=0.7, lw=0)
ax.loglog(samp.total_shots, samp["std"], "o", color=PALETTE[0], ms=7, label="sampled std (H$_2$, JW, 5 QWC groups)")
ax.loglog(samp.total_shots, samp.predicted_std, "-", color=PALETTE[0], lw=1.2, label="predicted  σ/√shots")
need = budget[(budget.system == "H2") & (budget.mapping == "jordan_wigner")].shots_grouped_uniform.iloc[0]
ax.axvline(need, color=MUTED, ls=":", lw=1)
ax.text(need * 1.1, 0.03, f"≈{need:.1e} shots\nfor 1.6 mHa", fontsize=8, color=INK2)
ax.set(xlabel="total shots per energy evaluation", ylabel=r"statistical error of $\langle H \rangle$ (Hartree)",
       title="(c) Shot noise")
ax.set_ylim(1e-4, 0.1)
ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, FIG / "fig4_noise.png")
print("saved fig4")
