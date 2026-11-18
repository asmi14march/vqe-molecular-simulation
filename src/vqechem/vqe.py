"""VQE and ADAPT-VQE drivers."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .ansatz import Ansatz, excitation_pool
from .simulator import StatevectorEngine


@dataclass
class VQEResult:
    energy: float
    params: np.ndarray
    n_params: int
    n_energy_evals: int
    n_iterations: int
    history: list = field(default_factory=list)
    wall_time_s: float = 0.0
    extra: dict = field(default_factory=dict)


def spsa(fun, x0, maxiter=500, a=None, c=0.05, alpha=0.602, gamma=0.101, seed=0, callback=None,
         target_step=0.01, n_calibrate=10, blocking=True):
    """Simultaneous-perturbation stochastic approximation (Spall 1998).

    Two evaluations per step estimate the gradient along a random +-1 direction. If `a` is None
    the learning rate is calibrated (as in Qiskit's SPSA) so that the first update moves each
    parameter by about `target_step`. With `blocking`, a step that raises the energy is rejected
    (one extra evaluation per step) — without it SPSA diverges on stiff, many-parameter UCCSD
    landscapes.
    """
    rng = np.random.default_rng(seed)
    x = np.array(x0, float)
    A = 0.1 * maxiter
    if a is None:
        mags = []
        for _ in range(n_calibrate):
            d = rng.choice([-1.0, 1.0], size=len(x))
            mags.append(abs(fun(x + c * d) - fun(x - c * d)) / (2 * c))
        a = target_step * (A + 1) ** alpha / max(np.mean(mags), 1e-12)
    f_cur = fun(x) if blocking else None
    for k in range(maxiter):
        ak, ck = a / (k + 1 + A) ** alpha, c / (k + 1) ** gamma
        d = rng.choice([-1.0, 1.0], size=len(x))
        g = (fun(x + ck * d) - fun(x - ck * d)) / (2 * ck) * d
        x_new = x - ak * g
        if blocking:
            f_new = fun(x_new)
            if f_new <= f_cur:
                x, f_cur = x_new, f_new
        else:
            x = x_new
        if callback:
            callback(x)
    return x


def run_vqe(ansatz: Ansatz, hamiltonian, optimizer: str = "BFGS", x0=None, maxiter: int = 2000,
            tol: float = 1e-10, seed: int = 0, engine: StatevectorEngine | None = None) -> VQEResult:
    eng = engine or StatevectorEngine(ansatz, hamiltonian)
    eng.n_evals = 0
    k = ansatz.n_params
    if x0 is None:
        x0 = np.zeros(k) if ansatz.name == "UCCSD" else np.random.default_rng(seed).uniform(-0.1, 0.1, k)
    hist = []
    t0 = time.perf_counter()
    if optimizer in ("BFGS", "L-BFGS-B"):
        def f(x):
            E, g = eng.energy_and_gradient(x)
            hist.append(E)
            return E, g
        res = minimize(f, x0, jac=True, method=optimizer, tol=tol, options={"maxiter": maxiter})
        x, nit = res.x, res.nit
        # hardware cost: a parameter-shift gradient needs 2k energy evaluations
        n_evals = len(hist) * (1 + 2 * k)
    elif optimizer in ("COBYLA", "Nelder-Mead", "Powell"):
        def f(x):
            E = eng.energy(x)
            hist.append(E)
            return E
        opts = {"maxiter": maxiter}
        if optimizer == "COBYLA":
            opts["rhobeg"] = 0.3
        res = minimize(f, x0, method=optimizer, tol=tol, options=opts)
        x, nit = res.x, getattr(res, "nit", len(hist))
        n_evals = len(hist)
    elif optimizer == "SPSA":
        cnt = [0]

        def f(x):
            cnt[0] += 1
            return eng.energy(x)
        x = spsa(f, x0, maxiter=maxiter, seed=seed, callback=lambda x: hist.append(eng.energy(x)))
        nit, n_evals = maxiter, cnt[0]
    else:
        raise ValueError(optimizer)
    E = eng.energy(x)
    return VQEResult(E, x, k, n_evals, nit, hist, time.perf_counter() - t0)


def adapt_vqe(problem, mapping, hamiltonian, grad_tol: float = 1e-3, max_iter: int = 60,
              energy_target: float | None = None) -> VQEResult:
    """Fermionic ADAPT-VQE (Grimsley et al., Nat. Commun. 10, 3007, 2019).

    Each iteration appends the pool operator with the largest energy gradient
    |<psi|[H, A_k]|psi>| = |2 Re <H psi|A_k psi>| and re-optimises all parameters.
    """
    pool = excitation_pool(problem, mapping)
    pool_mats = [p.generator.to_matrix(sparse=True).tocsr() for p in pool]
    ref = Ansatz("ADAPT", mapping.n_qubits(problem), mapping.hf_index(problem), [])
    H = hamiltonian.to_matrix(sparse=True).tocsr()
    chosen, params, trace = [], np.zeros(0), []
    t0 = time.perf_counter()
    total_evals = 0
    for it in range(max_iter):
        ans = ref.copy_with([pool[i] for i in chosen])
        eng = StatevectorEngine(ans, hamiltonian)
        psi = eng.state(params)
        Hpsi = H @ psi
        grads = np.array([abs(2 * np.real(np.vdot(Hpsi, M @ psi))) for M in pool_mats])
        E_now = float(np.real(np.vdot(psi, Hpsi)))
        trace.append({"iteration": it, "n_params": len(chosen), "energy": E_now,
                      "max_gradient": float(grads.max()), "added": None})
        if grads.max() < grad_tol or (energy_target is not None and E_now - energy_target < 1e-8):
            break
        best = int(np.argmax(grads))
        chosen.append(best)
        trace[-1]["added"] = pool[best].label
        ans = ref.copy_with([pool[i] for i in chosen])
        res = run_vqe(ans, hamiltonian, "BFGS", x0=np.append(params, 0.0))
        params = res.params
        total_evals += res.n_energy_evals + len(pool) * 2  # pool gradients ~ 2 evals each
    final = ref.copy_with([pool[i] for i in chosen])
    E = StatevectorEngine(final, hamiltonian).energy(params) if chosen else trace[-1]["energy"]
    return VQEResult(E, params, len(chosen), total_evals, len(trace), [t["energy"] for t in trace],
                     time.perf_counter() - t0, extra={"trace": trace, "ansatz": final})
