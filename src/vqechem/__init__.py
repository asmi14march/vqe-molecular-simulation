"""vqechem — hybrid quantum-classical simulation of molecular electronic structure.

Pipeline
--------
molecule   PySCF: geometry -> RHF -> MO integrals (active space) + classical references
           (HF, MP2, CCSD, CCSD(T), FCI/CASCI).
fermion    Second-quantised electronic Hamiltonian and excitation operators.
mappings   Fermion-to-qubit encodings (Jordan-Wigner, parity, Bravyi-Kitaev) built from their
           binary encoding matrices, plus the parity two-qubit (Z2) reduction.
ansatz     UCCSD, hardware-efficient and ADAPT ansaetze as sequences of exponentials.
simulator  Exact statevector evaluation with adjoint (reverse-mode) analytic gradients.
vqe        VQE driver (SciPy optimisers + SPSA) and ADAPT-VQE.
circuits   Qiskit circuits for every ansatz and gate/depth counts (all-to-all and heavy-hex).
noise      Aer density-matrix noise models, zero-noise extrapolation and shot-budget analysis.
"""

__version__ = "0.1.0"

HARTREE_TO_KCAL = 627.5094740631
CHEMICAL_ACCURACY = 1.6e-3  # Hartree (1 kcal/mol)
