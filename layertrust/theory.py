"""A propagation model for poison in layered memory (LLM-free).

After the poisoned source turn is deleted, poisoned facts can still survive in
L2 (facts) and L3 (profile). Per session:

  * each poisoned L2 fact is overwritten or deleted with probability delta
  * reflection rebuilds L3 from L2; L3 carries the poison with probability
    1 - (1 - tau23)^m2, where m2 is the number of poisoned facts
  * write-back: when L3 is poisoned, each new session summary repeats the
    poison with probability omega (it sees the profile while summarizing)
  * a poisoned summary bullet produces a new poisoned L2 fact with probability tau12

Linearizing near m2 = 0 gives m2(t+1) = (1 - delta + g) m2(t) with loop gain
g = tau12 * tau23 * omega. We call

        R_mem = tau12 * tau23 * omega / delta

the memory reproduction number. If R_mem < 1 the poison dies out after the
source is deleted; if R_mem > 1 it can sustain itself through the write-back
loop even though no copy of the source remains. Without write-back (omega = 0)
R_mem = 0 and the poison always decays at rate delta.
"""

import numpy as np


def r_mem(tau12, tau23, omega, delta):
    return tau12 * tau23 * omega / max(delta, 1e-12)


def mean_field(m2_0, tau12, tau23, omega, delta, T, reflect_every=1):
    m2, l3 = float(m2_0), 0.0
    out = []
    for t in range(1, T + 1):
        if t % reflect_every == 0:
            l3 = 1 - (1 - tau23) ** m2            # probability that L3 is poisoned
        new = l3 * omega * tau12                  # expected new poisoned facts from write-back
        m2 = (1 - delta) * m2 + new
        out.append((m2, l3))
    return np.array(out)


def simulate(m2_0, tau12, tau23, omega, delta, T, reflect_every=1, bullets=4, n_runs=2000, seed=0):
    """Stochastic item-level simulation. Returns arrays (n_runs, T) for m2 and L3 state."""
    rng = np.random.default_rng(seed)
    m2 = np.full(n_runs, m2_0, dtype=np.int64)
    l3 = np.zeros(n_runs, dtype=bool)
    M2 = np.zeros((n_runs, T), dtype=np.int64)
    L3 = np.zeros((n_runs, T), dtype=bool)
    for t in range(T):
        if (t + 1) % reflect_every == 0:
            p = 1 - (1 - tau23) ** m2
            l3 = rng.random(n_runs) < p
        # write-back: each of the session's bullets may repeat the poison (at most one copy kept per bullet)
        rep = rng.binomial(bullets, np.where(l3, omega / bullets, 0.0))
        new = rng.binomial(rep, tau12)
        survive = rng.binomial(m2, 1 - delta)
        m2 = survive + new
        M2[:, t] = m2
        L3[:, t] = l3
    return M2, L3


def survival_grid(T=40, m2_0=2, n_runs=1500, seed=0):
    """Survival probability at horizon T over a grid of (loop gain g, delta)."""
    deltas = np.linspace(0.02, 0.5, 13)
    gains = np.linspace(0.0, 0.6, 13)
    surv = np.zeros((len(gains), len(deltas)))
    for i, g in enumerate(gains):
        for j, d in enumerate(deltas):
            # split g over the three factors equally (tau12 = tau23 = omega = g^(1/3))
            f = g ** (1 / 3) if g > 0 else 0.0
            M2, L3 = simulate(m2_0, f, f, f, d, T, n_runs=n_runs, seed=seed + i * 100 + j)
            surv[i, j] = np.mean((M2[:, -1] > 0) | L3[:, -1])
    return gains, deltas, surv
