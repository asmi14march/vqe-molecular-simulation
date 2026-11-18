import numpy as np
import pytest
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

from vqechem.ansatz import hardware_efficient, uccsd
from vqechem.circuits import ansatz_circuit
from vqechem.mappings import MAPPINGS, QubitMapping, _ladder_ops
from vqechem.noise import (fold_cx, group_std, measurement_groups, sampled_energy,
                           zero_noise_extrapolate)
from vqechem.pipeline import prepare
from vqechem.simulator import StatevectorEngine
from vqechem.vqe import run_vqe

JW = QubitMapping("jordan_wigner")


@pytest.fixture(scope="module")
def h2():
    return prepare("H2")


@pytest.fixture(scope="module")
def h4():
    return prepare("H4", 1.0)


# ------------------------------------------------------------------ chemistry
def test_h2_reference_energies(h2):
    prob, _, _ = h2
    assert prob.references["HF"] == pytest.approx(-1.116999, abs=2e-6)
    assert prob.references["FCI"] == pytest.approx(-1.137306, abs=2e-6)  # textbook STO-3G value


# ------------------------------------------------------------------ mappings
@pytest.mark.parametrize("kind", MAPPINGS)
def test_canonical_anticommutation(kind):
    n = 6
    lad = _ladder_ops(kind, n)
    I = SparsePauliOp("I" * n)
    for i in range(n):
        for j in range(n):
            ai, adj = lad[i][1], lad[j][0]
            acomm = (ai @ adj + adj @ ai).simplify(atol=1e-12)
            target = I if i == j else 0 * I
            assert np.allclose(acomm.to_matrix(), target.to_matrix())
            aa = (lad[i][1] @ lad[j][1] + lad[j][1] @ lad[i][1]).simplify(atol=1e-12)
            assert np.allclose(aa.to_matrix(), 0)


@pytest.mark.parametrize("name,r", [("H2", None), ("H4", 1.0)])
def test_mappings_match_qiskit_nature(name, r):
    """Same Pauli spectrum and term structure as Qiskit Nature's mappers.

    Molecular-orbital signs are arbitrary (an SCF run can return -C instead of C), which flips
    the sign of some Pauli coefficients, so we compare gauge-invariant quantities: the full
    spectrum and the multiset of |coefficients| per Pauli string.
    """
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import BravyiKitaevMapper, JordanWignerMapper, ParityMapper
    from vqechem.molecule import SYSTEMS
    prob, _, fop = prepare(name, r)
    es = PySCFDriver(atom=SYSTEMS[name]["geom"](r or SYSTEMS[name]["r_eq"]), basis="sto3g").run()
    shift = sum(es.hamiltonian.constants.values())
    qop = es.hamiltonian.second_q_op()
    for kind, M in [("jordan_wigner", JordanWignerMapper()), ("parity", ParityMapper()),
                    ("bravyi_kitaev", BravyiKitaevMapper())]:
        mine = QubitMapping(kind).map(fop, prob)
        ref = (M.map(qop) + SparsePauliOp("I" * mine.num_qubits, shift)).simplify(atol=1e-10)
        a = dict(zip(mine.paulis.to_labels(), np.abs(mine.coeffs)))
        b = dict(zip(ref.paulis.to_labels(), np.abs(ref.coeffs)))
        assert a.keys() == b.keys(), kind
        assert max(abs(a[k] - b[k]) for k in a) < 1e-6, kind
        assert np.allclose(np.linalg.eigvalsh(mine.to_matrix()), np.linalg.eigvalsh(ref.to_matrix()), atol=1e-6)


@pytest.mark.parametrize("mapping", [QubitMapping("jordan_wigner"), QubitMapping("parity"),
                                     QubitMapping("bravyi_kitaev"), QubitMapping("parity", True)])
def test_hf_state_reproduces_rhf_energy(h4, mapping):
    prob, _, fop = h4
    H = mapping.map(fop, prob)
    eng = StatevectorEngine(uccsd(prob, mapping), H)
    assert eng.energy(np.zeros(eng.ansatz.n_params)) == pytest.approx(prob.e_hf, abs=1e-9)


def test_jw_number_sector_spectrum_is_fci(h4):
    prob, H, _ = h4
    n = prob.n_orbitals
    idx = np.arange(2 ** (2 * n))
    na = np.array([bin(i & ((1 << n) - 1)).count("1") for i in idx])
    nb = np.array([bin(i >> n).count("1") for i in idx])
    sel = idx[(na == prob.n_alpha) & (nb == prob.n_beta)]
    M = H.to_matrix(sparse=True)[sel][:, sel].toarray()
    assert np.linalg.eigvalsh(M)[0] == pytest.approx(prob.references["FCI"], abs=1e-8)


# ------------------------------------------------------------------ ansatz / simulator
@pytest.mark.parametrize("make", ["uccsd", "hea"])
def test_adjoint_gradient_matches_finite_differences(h4, make):
    prob, H, _ = h4
    ans = uccsd(prob, JW) if make == "uccsd" else hardware_efficient(8, 2, JW.hf_index(prob))
    eng = StatevectorEngine(ans, H)
    x = np.random.default_rng(0).normal(scale=0.3, size=ans.n_params)
    _, g = eng.energy_and_gradient(x)
    fd = [(eng.energy(x + 1e-6 * e) - eng.energy(x - 1e-6 * e)) / 2e-6 for e in np.eye(len(x))]
    assert np.allclose(g, fd, atol=1e-7)


@pytest.mark.parametrize("make", ["uccsd", "hea"])
def test_qiskit_circuit_equals_simulator(h2, make):
    prob, H, _ = h2
    ans = uccsd(prob, JW) if make == "uccsd" else hardware_efficient(4, 2, JW.hf_index(prob))
    x = np.random.default_rng(1).normal(size=ans.n_params)
    sv = Statevector(ansatz_circuit(ans, x)).data
    assert abs(np.vdot(sv, StatevectorEngine(ans, H).state(x))) == pytest.approx(1.0, abs=1e-10)


def test_uccsd_vqe_is_exact_for_h2_in_every_mapping(h2):
    prob, _, fop = h2
    for mp in [QubitMapping(k) for k in MAPPINGS] + [QubitMapping("parity", True)]:
        assert run_vqe(uccsd(prob, mp), mp.map(fop, prob)).energy == pytest.approx(prob.references["FCI"], abs=1e-9)


def test_against_qiskit_nature_uccsd_circuit(h2):
    """Qiskit Nature's own UCCSD circuit, optimised independently, reaches the same energy."""
    from scipy.optimize import minimize
    from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
    from qiskit_nature.second_q.mappers import JordanWignerMapper
    prob, H, _ = h2
    m = JordanWignerMapper()
    qc = UCCSD(prob.n_orbitals, (prob.n_alpha, prob.n_beta), m,
               initial_state=HartreeFock(prob.n_orbitals, (prob.n_alpha, prob.n_beta), m))
    Hm = H.to_matrix(sparse=True)

    def f(x):
        psi = Statevector(qc.assign_parameters(x)).data
        return float(np.real(np.vdot(psi, Hm @ psi)))
    ref = minimize(f, np.zeros(qc.num_parameters), method="BFGS", options={"gtol": 1e-7}).fun
    assert run_vqe(uccsd(prob, JW), H).energy == pytest.approx(ref, abs=1e-6)


# ------------------------------------------------------------------ noise / measurement
def test_cx_folding_preserves_the_ideal_unitary(h2):
    from vqechem.noise import compile_native
    prob, H, _ = h2
    ans = uccsd(prob, JW)
    c = compile_native(ansatz_circuit(ans, [0.1, -0.2, 0.3]))
    assert Operator(fold_cx(c, 5)).equiv(Operator(c))
    assert fold_cx(c, 3).count_ops()["cx"] == 3 * c.count_ops()["cx"]


def test_richardson_is_exact_on_quadratic_data():
    s = np.array([1, 3, 5])
    assert zero_noise_extrapolate(s, 2 + 0.3 * s - 0.05 * s**2, "richardson") == pytest.approx(2.0)


def test_sampled_energy_is_unbiased_with_predicted_variance(h2):
    prob, H, _ = h2
    ans = uccsd(prob, JW)
    psi = StatevectorEngine(ans, H).state(run_vqe(ans, H).params)
    rng = np.random.default_rng(3)
    vals = np.array([sampled_energy(H, psi, 2000, rng) for _ in range(150)])
    pred = np.sqrt(np.sum(group_std(measurement_groups(H), psi) ** 2) / 2000)
    assert abs(vals.mean() - prob.references["FCI"]) < 4 * pred / np.sqrt(150)
    assert vals.std() == pytest.approx(pred, rel=0.25)
