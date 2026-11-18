"""Experiment 2 — what each ansatz costs on hardware, and what each optimiser costs to train it.

(a) Resource table: for H2, LiH, H4 (equilibrium) and H4 (stretched), every mapping
    (JW, parity, BK, parity + two-qubit reduction) and ansatz (UCCSD, ADAPT-VQE, HEA):
    qubits, parameters, CX count and depth after transpiling to IBM's native basis with
    all-to-all connectivity and on a heavy-hex lattice, and the energy error vs FCI.
(b) Accuracy vs CX cost: ADAPT-VQE convergence path compared with UCCSD and with
    hardware-efficient circuits of increasing depth.
(c) Optimisers: energy error vs number of energy evaluations, counting a parameter-shift
    gradient as 2k evaluations, which is the cost on real hardware.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vqechem import CHEMICAL_ACCURACY
from vqechem.ansatz import Ansatz, excitation_pool, hardware_efficient, uccsd
from vqechem.circuits import ansatz_circuit, element_cx_counts, resource_counts
from vqechem.mappings import QubitMapping
from vqechem.pipeline import FIG, TAB, prepare
from vqechem.plotting import CHEM_ACC_COLOR, INK2, METHOD_COLORS, PALETTE, savefig, setup
from vqechem.simulator import StatevectorEngine
from vqechem.vqe import adapt_vqe, run_vqe

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

MAPS = [QubitMapping("jordan_wigner"), QubitMapping("parity"), QubitMapping("bravyi_kitaev"),
        QubitMapping("parity", reduce=True)]
JW = MAPS[0]
SYSTEMS = [("H2", None, "H2"), ("LiH", None, "LiH"), ("H4", 1.0, "H4 (1.0 Å)"), ("H4", 2.0, "H4 (2.0 Å)")]
HEA_REPS = [1, 2] if args.quick else [1, 2, 3, 4, 6]
HEA_STARTS = [0.1, np.pi] if args.quick else [0.1, 0.1, np.pi, np.pi]

rows, adapt_paths, hea_rows = [], {}, []
for name, r, label in SYSTEMS:
    prob, H_jw, fop = prepare(name, r)
    fci = prob.references["FCI"]
    ad = adapt_vqe(prob, JW, H_jw, grad_tol=1e-3)
    chosen = [e.label for e in ad.extra["ansatz"].elements]
    for mp in MAPS:
        H = H_jw if mp is JW else mp.map(fop, prob)
        pool = {e.label: e for e in excitation_pool(prob, mp)}
        ans_list = [("UCCSD", uccsd(prob, mp), None),
                    ("ADAPT-VQE", Ansatz("ADAPT", mp.n_qubits(prob), mp.hf_index(prob),
                                         [pool[l] for l in chosen]), ad.params)]
        for aname, ans, params in ans_list:
            E = run_vqe(ans, H).energy if params is None else StatevectorEngine(ans, H).energy(params)
            circ = ansatz_circuit(ans)
            a2a, hh = resource_counts(circ), resource_counts(circ, "heavy-hex")
            rows.append({"system": label, "mapping": mp.name, "ansatz": aname, "qubits": ans.n_qubits,
                         "params": ans.n_params, "pauli_terms_H": len(H),
                         "cx_all_to_all": a2a["cx"], "depth_all_to_all": a2a["depth"],
                         "cx_heavy_hex": hh["cx"], "depth_heavy_hex": hh["depth"],
                         "error_vs_FCI_Ha": E - fci})
            print(f"{label:11s} {mp.name:20s} {aname:9s} q={ans.n_qubits:2d} k={ans.n_params:3d} "
                  f"CX={a2a['cx']:5d} (heavy-hex {hh['cx']:5d})  err={E - fci:+.2e}", flush=True)
    # ADAPT path: error vs cumulative CX of the operators added so far (JW, all-to-all)
    cx_ops = element_cx_counts(ad.extra["ansatz"])
    trace = ad.extra["trace"]
    adapt_paths[label] = pd.DataFrame({
        "n_ops": [t["n_params"] for t in trace],
        "cx": [int(np.sum(cx_ops[:t["n_params"]])) for t in trace],
        "error": [t["energy"] - fci for t in trace],
        "max_gradient": [t["max_gradient"] for t in trace]})
    # hardware-efficient ansatz of increasing depth
    if name in ("LiH", "H4") and (r is None or r == 1.0):
        for reps in HEA_REPS:
            hea = hardware_efficient(H_jw.num_qubits, reps, JW.hf_index(prob))
            errs = [run_vqe(hea, H_jw, x0=np.random.default_rng(s).uniform(-sc, sc, hea.n_params)).energy - fci
                    for s, sc in enumerate(HEA_STARTS)]
            cx = resource_counts(ansatz_circuit(hea))["cx"]
            hea_rows.append({"system": label, "reps": reps, "params": hea.n_params, "cx_all_to_all": cx,
                             "best_error": min(errs), "worst_error": max(errs), "median_error": np.median(errs)})
            print(f"  HEA reps={reps}: k={hea.n_params} CX={cx} errors {np.round(errs, 5)}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(TAB / "resources.csv", index=False)
hea_df = pd.DataFrame(hea_rows)
hea_df.to_csv(TAB / "hea_depth.csv", index=False)
pd.concat([d.assign(system=k) for k, d in adapt_paths.items()]).to_csv(TAB / "adapt_paths.csv", index=False)

# --------------------------------------------------------------------------- optimisers
opt_rows = []
OPTS = {"BFGS": 2000, "L-BFGS-B": 2000, "COBYLA": 3000 if args.quick else 20000,
        "Nelder-Mead": 3000 if args.quick else 20000, "SPSA": 300 if args.quick else 3000}
for name, r, label in [("LiH", None, "LiH"), ("H4", 1.0, "H4 (1.0 Å)")]:
    prob, H, _ = prepare(name, r)
    fci = prob.references["FCI"]
    ans = uccsd(prob, JW)
    for opt, it in OPTS.items():
        out = run_vqe(ans, H, optimizer=opt, maxiter=it, x0=np.zeros(ans.n_params))
        k = ans.n_params
        per = {"BFGS": 1 + 2 * k, "L-BFGS-B": 1 + 2 * k, "COBYLA": 1, "Nelder-Mead": 1, "SPSA": 3}[opt]  # SPSA: 2 + 1 blocking
        best = np.minimum.accumulate(np.array(out.history) - fci)
        evals = (np.arange(len(best)) + 1) * per
        reach = evals[np.argmax(best < CHEMICAL_ACCURACY)] if (best < CHEMICAL_ACCURACY).any() else np.nan
        opt_rows.append({"system": label, "optimizer": opt, "final_error": out.energy - fci,
                         "evals_to_chem_acc": reach, "total_evals": int(evals[-1]),
                         "curve_evals": evals.tolist(), "curve_error": best.tolist()})
        print(f"{label} {opt:12s} final err {out.energy - fci:.2e}  evals to chem. acc. {reach}", flush=True)
opt_df = pd.DataFrame(opt_rows)
opt_df.drop(columns=["curve_evals", "curve_error"]).to_csv(TAB / "optimizers.csv", index=False)

# --------------------------------------------------------------------------- figure
setup()
fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
ax = axes[0]
sub = res[res.mapping == "jordan_wigner"]
labels = [s[2] for s in SYSTEMS]
bars = [("UCCSD", "cx_all_to_all", METHOD_COLORS["VQE-UCCSD"], None, "UCCSD, all-to-all"),
        ("UCCSD", "cx_heavy_hex", METHOD_COLORS["VQE-UCCSD"], "///", "UCCSD, heavy-hex"),
        ("ADAPT-VQE", "cx_all_to_all", METHOD_COLORS["ADAPT-VQE"], None, "ADAPT, all-to-all"),
        ("ADAPT-VQE", "cx_heavy_hex", METHOD_COLORS["ADAPT-VQE"], "///", "ADAPT, heavy-hex")]
w = 0.2
for i, (an, col, c, hatch, lab) in enumerate(bars):
    vals = [sub[(sub.system == s) & (sub.ansatz == an)][col].iloc[0] for s in labels]
    x = np.arange(len(labels)) + (i - 1.5) * w
    ax.bar(x, vals, w * 0.92, color=c if hatch is None else "white", edgecolor=c, hatch=hatch, lw=1.2, label=lab)
    for xx, v in zip(x, vals):
        ax.text(xx, v * 1.08, str(v), ha="center", fontsize=7, color=INK2, rotation=90)
ax.set_yscale("log")
ax.set_xticks(np.arange(len(labels)), labels)
ax.set(ylabel="CX gates (Jordan–Wigner)", title="(a) Two-qubit gate cost after transpilation")
ax.set_ylim(1, 2e5)
ax.legend(fontsize=8, ncol=2, loc="upper left")
ax.grid(axis="x", visible=False)

ax = axes[1]
ax.axhspan(1e-10, CHEMICAL_ACCURACY, color=CHEM_ACC_COLOR, alpha=0.7, lw=0)
cols = {"LiH": PALETTE[0], "H4 (1.0 Å)": PALETTE[2], "H4 (2.0 Å)": PALETTE[1]}
for lab, d in adapt_paths.items():
    if lab == "H2":
        continue
    c = cols[lab]
    ax.plot(np.maximum(d.cx, 1), np.maximum(np.abs(d.error), 1e-9), "-o", ms=3, color=c, label=f"ADAPT-VQE  {lab}")
    u = res[(res.system == lab) & (res.ansatz == "UCCSD") & (res.mapping == "jordan_wigner")].iloc[0]
    ax.plot(u.cx_all_to_all, max(abs(u.error_vs_FCI_Ha), 1e-9), "*", ms=14, color=c, mec="white", mew=0.8)
    h = hea_df[hea_df.system == lab]
    if len(h):
        ax.plot(h.cx_all_to_all, h.best_error, "^--", color=c, ms=6, lw=1, mfc="white")
ax.plot([], [], "*", color=INK2, ms=12, label="UCCSD (full)")
ax.plot([], [], "^--", color=INK2, mfc="white", lw=1, label="HEA, reps " + ",".join(map(str, HEA_REPS)))
ax.set(xscale="log", yscale="log", xlabel="CX gates (all-to-all)", ylabel="E − E$_{FCI}$ (Hartree)",
       title="(b) Accuracy vs circuit cost")
ax.set_ylim(1e-7, 0.5)
ax.legend(fontsize=7.5, loc="lower left")

ax = axes[2]
ax.axhspan(1e-10, CHEMICAL_ACCURACY, color=CHEM_ACC_COLOR, alpha=0.7, lw=0)
oc = {"BFGS": PALETTE[0], "L-BFGS-B": PALETTE[6], "COBYLA": PALETTE[1], "Nelder-Mead": PALETTE[4], "SPSA": PALETTE[3]}
for _, rr in opt_df[opt_df.system == "LiH"].iterrows():
    ax.plot(rr.curve_evals, np.maximum(rr.curve_error, 1e-9), color=oc[rr.optimizer], lw=1.6, label=rr.optimizer)
ax.set(xscale="log", yscale="log", xlabel="energy evaluations on hardware (gradient = 2k)",
       ylabel="best E − E$_{FCI}$ so far", title="(c) Optimisers — LiH UCCSD (92 parameters)")
ax.set_ylim(1e-6, 0.1)
ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, FIG / "fig3_circuits_and_optimizers.png")
print("saved fig3")
