"""Mixed linear / nonlinear Gaussian additive noise models (Sec. 5) and the exact identifiable graph.

From the paper: ER graphs with 2d or 4d edges, P(linear) = 0.5 per node, |weights| in [0.5, 1.5],
noise sd in [0.2, 0.5], nonlinear links from sin, cos, tanh, sigmoid, polynomial.
Not in the paper, chosen here: links act on the standardised parent and are additive over parents,
and in a nonlinear node every parent enters nonlinearly (the condition Lemma 2 needs), unless
partial_linear=True, where each parent of a nonlinear node is linear with probability 0.5.
"""
import numpy as np
from .graph import covered

ATOMS = [lambda z: np.sin(2 * z), lambda z: np.cos(2 * z), lambda z: np.tanh(3 * z),
         lambda z: 2 / (1 + np.exp(-4 * z)), lambda z: 0.6 * z ** 2, lambda z: 0.3 * z ** 3]


def er_dag(d, m, rng):
    iu = np.array(np.triu_indices(d, 1)).T
    e = iu[rng.choice(len(iu), min(m, len(iu)), replace=False)]
    A = np.zeros((d, d), int)
    A[e[:, 0], e[:, 1]] = 1
    p = rng.permutation(d)
    B = np.zeros_like(A)
    B[np.ix_(p, p)] = A
    return B


def simulate(A, n, rng, p_lin=0.5, partial_linear=False, standardize=False):
    """Returns X and sem = {j: (terms, noise_var)}, terms: {('L', p): w, ('N', p, id): w}."""
    d = len(A)
    X, sem, left = np.zeros((n, d)), {}, set(range(d))
    while left:
        for j in sorted(left):
            pa = np.flatnonzero(A[:, j])
            if left & set(pa.tolist()):
                continue
            sd, t = rng.uniform(0.2, 0.5), {}
            lin = rng.random() < p_lin
            X[:, j] = sd * rng.standard_normal(n)
            for p in pa.tolist():
                w = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
                if lin or (partial_linear and rng.random() < 0.5):
                    t[("L", p)] = w
                    X[:, j] += w * X[:, p]
                else:
                    z = (X[:, p] - X[:, p].mean()) / X[:, p].std()
                    t[("N", p, j)] = w                       # atom id = j: links are generically distinct
                    X[:, j] += w * ATOMS[rng.integers(len(ATOMS))](z)
            sem[j] = (t, sd ** 2)
            left.remove(j)
            break
    if standardize:
        X = (X - X.mean(0)) / X.std(0)
    return X, sem


def class_walk(A, linear, reverse, rng, patience=30, cap=20000):
    """Random walk over DAGs by reversing covered linear edges; an edge is undirected iff it is ever reversed.
    `linear(state, i, j)` decides reversibility and `reverse(state, i, j)` returns the new state."""
    A = A.astype(bool).copy()
    M, state, idle = A.copy(), None, 0
    for _ in range(cap):
        E = [(i, j) for i, j in covered(A) if linear(state, A, i, j)]
        if not E:
            break
        new = [e for e in E if not M[e[1], e[0]]]
        i, j = (new or E)[rng.integers(len(new or E))]
        state = reverse(state, A, i, j)
        A[i, j], A[j, i] = False, True
        idle = 0 if new else idle + 1
        M |= A
        if idle > patience * max(10, len(E)):
            break
    return M


def true_class(A, sem, seed=0):
    """Exact identifiable PDAG: closed-form reversal of covered linear edges in the SEM."""
    sem0 = {j: (dict(t), v) for j, (t, v) in sem.items()}

    def linear(st, A_, i, j):
        t = (st or sem0)[j][0]
        return ("L", i) in t and not any(k[0] == "N" and k[1] == i for k in t)

    def reverse(st, A_, i, j):
        st = dict(st or sem0)
        (ti, vi), (tj, vj) = st[i], st[j]
        b = tj[("L", i)]
        g = {k: w for k, w in tj.items() if k != ("L", i)}
        for k, w in ti.items():
            g[k] = g.get(k, 0) + b * w
        vj2 = vj + b * b * vi
        k_ = b * vi / vj2
        f = dict(ti)
        for k, w in g.items():
            f[k] = f.get(k, 0) - k_ * w
        f[("L", j)] = k_
        clean = lambda t: {k: w for k, w in t.items() if abs(w) > 1e-10}
        st[j], st[i] = (clean(g), vj2), (clean(f), vi * vj / vj2)
        return st

    return class_walk(A, linear, reverse, np.random.default_rng(seed))
