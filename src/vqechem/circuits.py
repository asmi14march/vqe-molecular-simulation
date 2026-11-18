"""Qiskit circuits for the ansaetze, and hardware resource counts.

Every excitation generator A maps to a sum of mutually commuting Pauli strings, so
exp(theta A) = exp(-i theta (iA)) is compiled exactly by one first-order product formula
of a PauliEvolutionGate. Resource counts are taken after transpiling to IBM's native basis
{CX, RZ, SX, X} with full optimisation, both with all-to-all connectivity and on a
heavy-hex lattice (the topology of IBM Eagle/Heron devices), where routing adds SWAPs.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import CouplingMap

from .ansatz import Ansatz

BASIS = ["cx", "rz", "sx", "x"]


def _hermitian(A: SparsePauliOp) -> SparsePauliOp:
    Hg = (1j * A).simplify()
    return SparsePauliOp(Hg.paulis, np.real(Hg.coeffs))


def ansatz_circuit(ansatz: Ansatz, params=None) -> QuantumCircuit:
    n = ansatz.n_qubits
    qc = QuantumCircuit(n)
    for q in range(n):
        if (ansatz.reference_index >> q) & 1:
            qc.x(q)
    k = 0
    for e in ansatz.elements:
        if e.kind == "fixed":
            _, c, t = e.gate
            qc.cx(c, t)
            continue
        th = Parameter(f"t{k:03d}") if params is None else float(params[k])
        k += 1
        if e.kind == "exc":
            qc.append(PauliEvolutionGate(_hermitian(e.generator), time=th), range(n))
        else:
            label = e.generator.paulis[0].to_label()
            q = n - 1 - next(i for i, ch in enumerate(label) if ch != "I")
            ch = label[n - 1 - q]
            {"Y": qc.ry, "Z": qc.rz, "X": qc.rx}[ch](th, q)
    return qc


def heavy_hex(n_qubits: int) -> CouplingMap:
    d = 3
    while CouplingMap.from_heavy_hex(d).size() < n_qubits:
        d += 2
    return CouplingMap.from_heavy_hex(d)


def resource_counts(circuit: QuantumCircuit, topology: str = "all-to-all", seed: int = 7) -> dict:
    kwargs = dict(basis_gates=BASIS, optimization_level=3, seed_transpiler=seed)
    if topology == "heavy-hex":
        kwargs["coupling_map"] = heavy_hex(circuit.num_qubits)
    t = transpile(circuit, **kwargs)
    ops = t.count_ops()
    two_q_depth = t.depth(lambda g: g.operation.num_qubits == 2)
    return {"cx": int(ops.get("cx", 0)), "depth": int(t.depth()), "cx_depth": int(two_q_depth),
            "single_qubit_gates": int(sum(v for k, v in ops.items() if k in ("rz", "sx", "x"))),
            "transpiled": t}


def element_cx_counts(ansatz: Ansatz) -> list[int]:
    """CX count of each parameterised element on its own (all-to-all), for cost curves."""
    out = []
    for e in ansatz.elements:
        if e.kind == "exc":
            qc = QuantumCircuit(ansatz.n_qubits)
            qc.append(PauliEvolutionGate(_hermitian(e.generator), time=Parameter("t")), range(ansatz.n_qubits))
            out.append(resource_counts(qc)["cx"])
        elif e.kind == "rot":
            out.append(0)
    return out
