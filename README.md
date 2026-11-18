# Quantum-Classical Simulation of Molecular Electronic Structure Using Variational Quantum Algorithms

[![tests](https://github.com/A669-TECH/vqe-molecular-simulation/actions/workflows/tests.yml/badge.svg)](https://github.com/A669-TECH/vqe-molecular-simulation/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![qiskit](https://img.shields.io/badge/qiskit-%E2%89%A51.3-6929C4)
![pyscf](https://img.shields.io/badge/PySCF-2.x-orange)
![license](https://img.shields.io/badge/license-MIT-green)

**Research question.** How accurately can hybrid quantum-classical algorithms approximate molecular ground-state energies, and what does reaching that accuracy cost in qubits, gates, optimiser calls, noise tolerance and measurement shots?

This repository builds the whole chain from scratch and checks each link against an independent reference:

```
molecule ──PySCF──▶ MO integrals ──second quantisation──▶ fermionic H ──JW / parity / BK──▶ qubit H
   │                                                                                          │
   └──▶ classical references: HF, MP2, CCSD, CCSD(T), FCI           VQE: UCCSD · ADAPT · HEA ◀─┘
                                                                     │
                       circuits (Qiskit) → CX counts, heavy-hex routing, noise, ZNE, shot budgets
```

It covers H₂ (4 qubits), LiH (12 qubits, all electrons) and the strongly correlated linear H₄ chain (8 qubits), in the STO-3G basis.

---

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **The fermion-to-qubit mappings are written from first principles and match Qiskit Nature term by term.** Jordan–Wigner, parity and Bravyi–Kitaev are built from their binary encoding matrices. Projected onto the right electron-number sector, each Hamiltonian's lowest eigenvalue reproduces the FCI energy to 10⁻⁸ Ha. | `tests/` |
| 2 | **VQE-UCCSD reaches chemical accuracy along entire bond-breaking curves for H₂ and LiH.** For H₂ it is exact to machine precision. For LiH the largest error is 0.13 mHa. The LiH equilibrium bond length (1.5475 Å) and vibrational frequency (1679.2 vs 1679.0 cm⁻¹) agree with FCI. | Fig. 2, `spectroscopic_constants.csv` |
| 3 | **When H₄ is stretched (strong correlation), coupled cluster breaks down but VQE stays variational.** CCSD and CCSD(T) overshoot *below* the exact energy by up to 31 and 35 mHa. UCCSD stays above FCI but drifts to 5.3 mHa error. **ADAPT-VQE stays within 3 mHa and is chemically accurate at 15 of 17 geometries**, compared with 9 of 17 for UCCSD and CCSD. | Fig. 2 |
| 4 | **ADAPT-VQE gives the same accuracy at a fraction of the cost.** On LiH it uses 30 operators instead of 92 and 480 CX instead of 1,139, for the same 0.01 mHa error. | Fig. 3, `resources.csv` |
| 5 | **The choice of mapping and the hardware topology dominate gate cost.** Jordan–Wigner gives the cheapest UCCSD circuits: 1,139 CX for LiH against 1,969–2,075 for BK/parity. Routing onto IBM's heavy-hex lattice multiplies the CX count by 3–6 (LiH UCCSD: 7,134 CX). | Fig. 3a |
| 6 | **The hardware-efficient ansatz is cheap but does not reach chemical accuracy here.** It needs only 7–66 CX, but for LiH it barely improves on Hartree–Fock: the error is 17–20 mHa (HF: 20.4 mHa) at every depth from 1 to 6 layers and for every initialisation tried. For H₄ its best result is 6.5 mHa, with large spread between runs. | Fig. 3b, `hea_depth.csv` |
| 7 | **Rule of thumb: error ≈ 1 Ha × N<sub>CX</sub> × p.** Unmitigated depolarising noise gives this scaling, so chemical accuracy needs N<sub>CX</sub>·p ≲ 1.6 × 10⁻³. The 2-qubit H₂ circuit tolerates p ≤ 8×10⁻⁴. A 209-CX H₄ circuit fails even at p = 10⁻⁵. Zero-noise extrapolation raises the tolerable p by 6–9×. | Fig. 4a,b |
| 8 | **Measurement cost grows quickly.** Reaching 1.6 mHa needs about 5×10⁴ shots per energy evaluation for H₂ and about 2×10⁶ for LiH. Grouping commuting Pauli terms cuts this by 3–6×. With hundreds of evaluations per optimisation, LiH costs about 10⁹ shots. | Fig. 4c, `shot_budget.csv` |

---

## Theory in brief

**Electronic Hamiltonian (second quantisation).** RHF orbitals from PySCF give the integrals h<sub>pq</sub> and (pq|rs):

$$\hat H = E_\text{core} + \sum_{pq,\sigma} h_{pq}\,a^\dagger_{p\sigma}a_{q\sigma} + \tfrac12\sum_{pqrs,\sigma\tau}(pq|rs)\,a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}$$

**Fermion → qubit.** An encoding stores qubit values b = β·n (mod 2). The update, parity and remainder sets U, P, R, read off β, give

$$a_j^\dagger = \tfrac12\left(X_{U(j)}X_jZ_{P(j)} - i\,X_{U(j)}Y_jZ_{R(j)}\right)$$

β = identity gives Jordan–Wigner, β = lower-triangular ones gives the parity encoding, and the Fenwick-tree matrix gives Bravyi–Kitaev. In the parity encoding, two qubits store the conserved parities of N<sub>α</sub> and N<sub>α</sub>+N<sub>β</sub>, so they can be removed (*two-qubit reduction*).

**Ansätze.**

| Ansatz | Form | Notes |
|---|---|---|
| UCCSD | ∏<sub>k</sub> exp(θ<sub>k</sub>(τ<sub>k</sub> − τ<sub>k</sub><sup>†</sup>)) on \|HF⟩ | all spin-conserving singles and doubles, one Trotter step |
| ADAPT-VQE | grows the product one operator at a time, picking argmax<sub>k</sub> \|⟨[H, A<sub>k</sub>]⟩\| | Grimsley et al. 2019; stops when the largest gradient is < 10⁻³ |
| HEA | [R<sub>Y</sub> R<sub>Z</sub> on every qubit → CX ladder] × reps | EfficientSU2-style, hardware-native |

Because (τ − τ<sup>†</sup>)³ = −(τ − τ<sup>†</sup>), each UCC factor is exactly 1 + sin θ A + (1 − cos θ) A². The simulator uses this, together with **adjoint-mode gradients** (all k derivatives in about 3 passes over the circuit), so a full LiH curve runs in minutes.

---

## Results

### 0. Qubit Hamiltonians

<p align="center"><img src="results/figures/fig1_hamiltonians.png" width="100%"></p>

| System | Mapping | Qubits | Pauli terms | Max weight | Mean weight | QWC groups |
|---|---|---|---|---|---|---|
| H₂ | Jordan–Wigner | 4 | 15 | 4 | 2.29 | 5 |
| H₂ | parity + 2q reduction | **2** | **5** | 2 | 1.50 | 2 |
| LiH | Jordan–Wigner | 12 | 631 | 12 | 5.16 | **136** |
| LiH | Bravyi–Kitaev | 12 | 631 | **10** | 5.81 | 211 |
| LiH | parity + 2q reduction | **10** | 631 | 10 | 4.93 | 165 |
| H₄ | Jordan–Wigner | 8 | 185 | 8 | 3.96 | 46 |
| H₄ | Bravyi–Kitaev | 8 | 185 | 7 | 4.11 | **34** |

Bravyi–Kitaev lowers the *maximum* Pauli weight (O(log n) vs O(n)). At 8–12 qubits, though, its *mean* weight is still higher than Jordan–Wigner's.

### 1. Potential-energy curves

<p align="center"><img src="results/figures/fig2_dissociation.png" width="100%"></p>

| Max \|E − E<sub>FCI</sub>\| over the curve (mHa) | HF | MP2 | CCSD | CCSD(T) | VQE-UCCSD | ADAPT-VQE | VQE-HEA |
|---|---|---|---|---|---|---|---|
| H₂ (0.3–2.8 Å) | 263 | 85 | 10⁻⁷ | 10⁻⁷ | 10⁻¹² | 10⁻¹² | 10⁻¹² |
| LiH (0.9–4.1 Å) | 160 | 58 | 0.13 | 0.07 | **0.13** | 0.16 | 65 |
| H₄ (0.5–2.5 Å) | 460 | 170 | 31 *(below FCI)* | 35 *(below FCI)* | 5.3 | **3.0** | 120 |
| H₄: points within 1.6 mHa | 0/17 | 0/17 | 9/17 | 8/17 | 9/17 | **15/17** | 0/17 |

Spectroscopic constants (quartic fit around the minimum, STO-3G):

| | r<sub>e</sub> (Å) HF / FCI / UCCSD | ω<sub>e</sub> (cm⁻¹) HF / FCI / UCCSD / ADAPT |
|---|---|---|
| H₂ | 0.7119 / 0.7348 / 0.7348 | 5470 / 4968 / 4968 / 4968 |
| LiH | 1.5108 / 1.5475 / 1.5475 | 1866 / 1679.0 / 1679.2 / 1679.1 |

VQE reproduces the correlation correction to geometry and frequency that Hartree–Fock misses (HF overestimates ω<sub>e</sub> by about 10%). The remaining gap to experiment (4401 and 1406 cm⁻¹) comes from the minimal STO-3G basis, not from the quantum algorithm.

### 2. Circuit cost and optimisers

<p align="center"><img src="results/figures/fig3_circuits_and_optimizers.png" width="100%"></p>

CX counts after transpiling to IBM's native basis {CX, RZ, SX, X} at optimisation level 3:

| System | Ansatz | Params | CX: JW | CX: parity | CX: BK | CX: parity+2q | CX: JW on heavy-hex | Error (mHa) |
|---|---|---|---|---|---|---|---|---|
| H₂ | UCCSD | 3 | 17 | 16 | 16 | **2** | 52 | 0 |
| LiH | UCCSD | 92 | 1,139 | 2,075 | 1,969 | 1,693 | 7,134 | 0.011 |
| LiH | **ADAPT** | **30** | **480** | 774 | 797 | 656 | 3,085 | 0.011 |
| H₄ (1.0 Å) | UCCSD | 26 | 291 | 503 | 481 | 382 | 1,277 | 0.080 |
| H₄ (1.0 Å) | ADAPT | 14 | 182 | 282 | 261 | 209 | 679 | 0.085 |
| H₄ (2.0 Å) | UCCSD | 26 | 291 | 503 | 481 | 382 | 1,277 | 4.56 ✗ |
| H₄ (2.0 Å) | ADAPT | 15 | 197 | 309 | 281 | 234 | 787 | **0.37** |

Optimisers, measured in hardware energy evaluations (a parameter-shift gradient costs 2k evaluations):

| Optimiser | LiH (92 params): evals to 1.6 mHa | H₄ (26 params): evals to 1.6 mHa | Final error LiH |
|---|---|---|---|
| COBYLA | **538** | **184** | 0.011 mHa |
| L-BFGS-B (parameter shift) | 925 | 265 | 0.011 mHa |
| BFGS (parameter shift) | 925 | 371 | 0.011 mHa |
| SPSA (calibrated, blocking) | never (stuck at HF) | 348 | 20 mHa |
| Nelder–Mead | 15,700 | never | 0.84 mHa |

### 3. Noise, error mitigation and shots

<p align="center"><img src="results/figures/fig4_noise.png" width="100%"></p>

The noise model is exact density-matrix simulation in Qiskit Aer, with two-qubit depolarising error p and single-qubit error p/10, evaluated at the noiseless optimum. The ZNE scale factors 3 and 5 are made by folding each CX into CX(CX·CX)<sup>m</sup>.

| Circuit | CX | Largest p for chemical accuracy: raw | with ZNE (Richardson) | N<sub>CX</sub> · p<sub>max</sub> |
|---|---|---|---|---|
| H₂ UCCSD, parity + 2q (2 qubits) | 2 | 8.3 × 10⁻⁴ | 4.9 × 10⁻³ | 1.7 × 10⁻³ |
| H₂ UCCSD, JW (4 qubits) | 14 | 1.1 × 10⁻⁴ | 9.5 × 10⁻⁴ | 1.5 × 10⁻³ |
| H₄ ADAPT, parity + 2q (6 qubits) | 209 | < 10⁻⁵ | 1.1 × 10⁻⁴ | — |

Typical two-qubit error rates on current superconducting devices are of order 10⁻³. At those rates, VQE circuits with more than a few dozen CX cannot reach chemical accuracy, even with ZNE. The H₄ result also shows that with *bound* parameters the transpiler deletes excitations whose optimal angle is ~0, so the executed UCCSD (211 CX) is barely larger than ADAPT (209 CX).

Shots per energy evaluation for 1.6 mHa standard error, at the UCCSD optimum:

| System | Mapping | QWC groups | One term per setting (optimal allocation) | QWC grouped (optimal allocation) |
|---|---|---|---|---|
| H₂ | any | 2–5 | 4.9 × 10⁴ | 4.9 × 10⁴ |
| LiH | Jordan–Wigner | 136 | 6.0 × 10⁶ | **1.9 × 10⁶** |
| H₄ (1.0 Å) | Bravyi–Kitaev | 34 | 7.1 × 10⁶ | **1.2 × 10⁶** |

The sampled-shot simulator agrees with the analytic σ/√N prediction from 500 to 500,000 shots (Fig. 4c).

### Running on real hardware

`scripts/hardware_vqe_demo.py` optimises the 2-qubit H₂ circuit and evaluates it with an **Estimator primitive**. Locally it uses Aer with real shot sampling. With `--backend <ibm_device>` it runs through `qiskit-ibm-runtime`, with readout-error mitigation. Local runs at 20,000 shots per basis:

| Setting | Energy (Ha) | Error vs FCI |
|---|---|---|
| noiseless | −1.13788 ± 0.0025 | −0.6 mHa (statistical) |
| p = 10⁻² | −1.11817 ± 0.0030 | +19.1 mHa (matches the density-matrix result) |

---

## Reproduce

```bash
git clone https://github.com/A669-TECH/vqe-molecular-simulation.git
cd vqe-molecular-simulation
pip install -e ".[dev]"

pytest -q                         # 20 tests, ~5 s
bash scripts/run_all.sh           # every table and figure, ~20 min on 2 CPU cores
bash scripts/run_all.sh --quick   # smoke run (used in CI)
python scripts/hardware_vqe_demo.py --p2 1e-3   # or --backend ibm_xxx
```

Each experiment script also accepts `--plot-only`, which redraws its figure from the saved tables.

### What the tests check
- Canonical anticommutation relations for all three encodings.
- Qubit Hamiltonians identical to Qiskit Nature's `JordanWignerMapper`, `ParityMapper` and `BravyiKitaevMapper`.
- The Hartree–Fock basis state reproduces the PySCF RHF energy in every mapping, including the reduced one.
- The lowest eigenvalue in the N-electron sector equals the PySCF FCI energy; H₂ matches the textbook −1.137306 Ha.
- Adjoint gradients agree with finite differences; Qiskit circuits reproduce the simulator's statevector.
- The energy matches an independently optimised Qiskit Nature `UCCSD` circuit.
- CX folding leaves the ideal unitary unchanged; sampled energies are unbiased with the predicted variance.

## Repository structure

```
src/vqechem/
  molecule.py     PySCF: geometries, RHF, active-space integrals, HF/MP2/CCSD/CCSD(T)/FCI
  fermion.py      second-quantised Hamiltonian, excitation generators, HF occupation
  mappings.py     JW / parity / BK from encoding matrices, parity two-qubit reduction
  ansatz.py       UCCSD, excitation pool, hardware-efficient ansatz
  simulator.py    exact statevector engine with adjoint gradients
  vqe.py          VQE (BFGS, L-BFGS-B, COBYLA, Nelder-Mead, SPSA) and ADAPT-VQE
  circuits.py     Qiskit circuits, transpilation, CX/depth on all-to-all and heavy-hex
  noise.py        Aer noise models, CX folding + ZNE, QWC grouping, shot budgets, shot sampling
  pipeline.py     molecule name → qubit Hamiltonian
scripts/
  run_hamiltonians.py            Fig. 1: Hamiltonian structure per mapping
  run_dissociation.py            Fig. 2: PES, errors, spectroscopic constants
  run_circuits_and_optimizers.py Fig. 3: CX cost, ADAPT vs UCCSD vs HEA, optimisers
  run_noise.py                   Fig. 4: depolarising noise, ZNE, shot noise
  hardware_vqe_demo.py           Estimator primitive: Aer or IBM hardware
  run_all.sh
results/tables/   every number in this README, as CSV
results/figures/  every figure
tests/            correctness tests (run in CI)
```

## Limitations and future work

- **Basis set and system size.** STO-3G and ≤ 12 qubits keep exact simulation and FCI cheap. The next step is larger active spaces (e.g. N₂ triple-bond breaking in cc-pVDZ) with an MPS or sparse simulator.
- **Noise model.** The depolarising model captures how errors scale but not coherent, crosstalk or T₁/T₂ errors. Device-calibrated noise models (`qiskit-ibm-runtime` fake backends) and probabilistic error amplification are natural extensions.
- **Hardware-efficient training.** The HEA failures are consistent with barren plateaus and local minima. Symmetry-preserving hardware ansätze, or layer-wise training, would test that diagnosis.
- **Measurement.** Fully commuting (not only qubit-wise) grouping, classical shadows, or low-rank factorisation of the two-electron tensor could cut the shot count further.
- **Beyond VQE.** Sample-based quantum diagonalisation (SQD), quantum phase estimation resource counts, and excited states (qEOM/VQD).

## References

1. A. Peruzzo et al., *A variational eigenvalue solver on a photonic quantum processor*, Nat. Commun. 5, 4213 (2014).
2. P. J. J. O'Malley et al., *Scalable quantum simulation of molecular energies*, PRX 6, 031007 (2016).
3. A. Kandala et al., *Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets*, Nature 549, 242 (2017).
4. J. T. Seeley, M. J. Richard & P. J. Love, *The Bravyi–Kitaev transformation for quantum computation of electronic structure*, JCP 137, 224109 (2012).
5. S. Bravyi, J. M. Gambetta, A. Mezzacapo & K. Temme, *Tapering off qubits to simulate fermionic Hamiltonians*, arXiv:1701.08213 (2017).
6. H. R. Grimsley et al., *An adaptive variational algorithm for exact molecular simulations on a quantum computer*, Nat. Commun. 10, 3007 (2019).
7. J. Romero et al., *Strategies for quantum computing molecular energies using the unitary coupled cluster ansatz*, QST 4, 014008 (2018).
8. K. Temme, S. Bravyi & J. M. Gambetta, *Error mitigation for short-depth quantum circuits*, PRL 119, 180509 (2017).
9. T. Giurgica-Tiron et al., *Digital zero noise extrapolation for quantum error mitigation*, IEEE QCE (2020).
10. J. Tilly et al., *The variational quantum eigensolver: a review of methods and best practices*, Phys. Rep. 986, 1 (2022).
11. Q. Sun et al., *Recent developments in the PySCF program package*, JCP 153, 024109 (2020).
12. J. Goings, [*Variational Quantum Eigensolver (VQE) example*](https://joshuagoings.com/2020/08/20/VQE/) (2020).

## Citation

```bibtex
@software{vqechem2026,
  author = {Mahnoori, Aman},
  title  = {Quantum-Classical Simulation of Molecular Electronic Structure Using Variational Quantum Algorithms},
  year   = {2026},
  url    = {https://github.com/A669-TECH/vqe-molecular-simulation}
}
```

MIT License.
