"""Evaluate the optimised H2 VQE circuit with Qiskit primitives — locally or on IBM hardware.

The 2-qubit (parity + two-qubit reduction) UCCSD circuit is optimised on the exact simulator,
then its energy is estimated with an Estimator primitive:

    python scripts/hardware_vqe_demo.py                         # Aer, noiseless shots
    python scripts/hardware_vqe_demo.py --p2 1e-2               # Aer, depolarising noise
    python scripts/hardware_vqe_demo.py --backend ibm_brisbane  # real device (qiskit-ibm-runtime)
"""
import argparse

from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from vqechem.ansatz import uccsd
from vqechem.circuits import ansatz_circuit
from vqechem.mappings import QubitMapping
from vqechem.noise import depolarizing_model
from vqechem.pipeline import prepare
from vqechem.vqe import run_vqe

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default=None)
ap.add_argument("--shots", type=int, default=20000)
ap.add_argument("--p2", type=float, default=0.0, help="two-qubit depolarising error for the local Aer run")
args = ap.parse_args()

mapping = QubitMapping("parity", reduce=True)
prob, _, fop = prepare("H2")
H = mapping.map(fop, prob)
ans = uccsd(prob, mapping)
opt = run_vqe(ans, H)
qc = ansatz_circuit(ans, opt.params)

if args.backend is None:
    from qiskit.primitives import BackendEstimatorV2
    from qiskit_aer import AerSimulator
    backend = AerSimulator(noise_model=depolarizing_model(args.p2), seed_simulator=11)
    # real shot sampling: one measurement circuit per commuting group, shots = 1 / precision^2
    est = BackendEstimatorV2(backend=backend, options={"default_precision": 1 / args.shots ** 0.5})
    where = f"Aer (p2 = {args.p2}), {args.shots} shots per measurement basis"
else:
    from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService
    backend = QiskitRuntimeService().backend(args.backend)
    est = EstimatorV2(mode=backend)
    est.options.default_shots = args.shots
    est.options.resilience_level = 1          # readout-error mitigation (TREX)
    where = args.backend

isa = generate_preset_pass_manager(optimization_level=3, backend=backend).run(qc)
obs = H.apply_layout(isa.layout)
res = est.run([(isa, obs)]).result()[0]
E, std = float(res.data.evs), float(res.data.stds)
fci = prob.references["FCI"]
print(f"Backend: {where}   CX in transpiled circuit: {isa.count_ops().get('cx', isa.count_ops().get('ecr', 0))}")
print(f"E(estimator) = {E:.6f} ± {std:.6f} Ha")
print(f"E(exact VQE) = {opt.energy:.6f} Ha    FCI = {fci:.6f} Ha    error = {E - fci:+.2e} Ha")
