"""LNMIX for mixed linear/nonlinear Gaussian ANMs.

Fact. For a positive density p on variables R, H_jj = d^2 log p / dx_j^2 is constant iff
X_j | X_{R minus j} is Gaussian with constant variance, i.e. iff j can be the sink of a Gaussian ANM on R.
So a constant diagonal does not say that j is a sink of the true graph. What the data determine is the set of
faithful DAGs that admit a Gaussian ANM for p. Two of them differ by reversals of covered edges i->j with
a linear effect: p(x_i, x_j | pa) stays Gaussian-ANM in both directions iff d f_j / d x_i is constant.

Steps
 1. initial order: repeatedly remove the variable with the most constant diagonal of the score Jacobian;
 2. sparsest DAG: search over orders and single-edge changes on the extended BIC of the Gaussian ANM, with tie
    moves along covered linear edges to leave local optima;
 3. output class: walk over covered linear reversals. An edge is directed iff it is never reversed.
"""
import numpy as np
from .stein import hessian
from .graph import ancestors, covered
from .regress import Additive, inliers
from .data import class_walk
from .order_search import OrderSearch, topological


def peel_order(X, eta=1e-2):
    """Topological order (sources first): repeatedly remove the variable with the most constant diagonal.
    The Hessian is in standardised units, so the order does not depend on the units of X."""
    act, out = list(range(X.shape[1])), []
    while len(act) > 1:
        H = hessian(X[:, act], eta, "white", diag_only=True)
        out.append(act.pop(int(np.argmin(H.var(0) / H.mean(0) ** 2))))
    return (out + act)[::-1]


def _search(R, A, max_pa, tol=1e-6):
    """Best single-edge change (add, delete, reverse) until the score stops improving."""
    d = len(A)
    A = A.astype(bool).copy()
    s = lambda j, P: R.fit(j, np.flatnonzero(P))["score"]
    while True:
        anc = ancestors(A)
        base = [s(j, A[:, j]) for j in range(d)]
        best, mv = -tol, None
        dele = {}
        for i, j in np.argwhere(A):
            P = A[:, j].copy()
            P[i] = False
            dele[i, j] = g = s(j, P) - base[j]
            if g < best:
                best, mv = g, ("d", i, j)
        for i, j in np.argwhere(~(A | A.T | np.eye(d, dtype=bool))):
            if anc[j, i] or A[:, j].sum() >= max_pa:
                continue
            P = A[:, j].copy()
            P[i] = True
            g = s(j, P) - base[j]
            if g < best:
                best, mv = g, ("a", i, j)
        for i, j in np.argwhere(A):
            if (A[i] & anc[:, j]).any() or A[:, i].sum() >= max_pa:     # another path i ~> j
                continue
            P = A[:, i].copy()
            P[j] = True
            g = dele[i, j] + s(i, P) - base[i]
            if g < best:
                best, mv = g, ("r", i, j)
        if mv is None:
            return A, sum(base)
        k, i, j = mv
        A[i, j] = k == "a"
        if k == "r":
            A[j, i] = True


def _linear(R, G, i, j):
    return i not in R.fit(j, np.flatnonzero(G[:, j]))["nl"]


def _perturb(R, A, best, max_pa, restarts, rng):
    """Leave local optima: random reversals, or tie moves inside the current class, then search again."""
    fails, d = 0, len(A)
    while fails < restarts:
        B = A.copy()
        if fails % 2:                                  # random reversals of any edges that keep B acyclic
            for _ in range(int(rng.integers(1, 4))):
                E = np.argwhere(B)
                if len(E):
                    i, j = E[rng.integers(len(E))]
                    B[i, j] = False
                    if not ancestors(B)[i, j]:
                        B[j, i] = True
        else:                                          # tie moves inside the current class
            for _ in range(int(rng.integers(1, 2 * d + 1))):
                E = [e for e in covered(B) if _linear(R, B, *e)]
                if not E:
                    break
                i, j = E[rng.integers(len(E))]
                B[i, j], B[j, i] = False, True
        if (B != A).any():
            B, sc = _search(R, B, max_pa)
            if sc < best - 1e-6:
                A, best, fails = B, sc, 0
                continue
        fails += 1
    return A, best


def lnmix(X, seed=0, gamma=1.0, trim=40, alpha=1e-3, a_lin=0.01, eta=1e-2, max_pa=20, restarts=20, ks=(4, 9), jac=True,
          info=False):
    """X: n x d array. Returns the PDAG M: M[i, j] and not M[j, i] is i -> j, M[i, j] and M[j, i] is i - j.
    gamma: weight of the extended-BIC term, 2 gamma log(d) per parent. trim: rows with a value more than this many
    robust standard deviations from the median are left out."""
    X = inliers(X, trim)
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    R = Additive(X, ks=ks, a_lin=a_lin, gamma=gamma)
    # 1. initial order from the diagonal of the score Jacobian
    order, inits = peel_order(X, eta) if jac else None, []
    if jac:
        A = np.zeros((d, d), bool)
        for pos, j in enumerate(order):
            A[R.prune(j, order[:pos], alpha), j] = True
        inits.append(A)
    inits.append(np.zeros((d, d), bool))
    # 2. sparsest DAG: best local optimum of the score, then perturb and re-optimise
    O = OrderSearch(R, max_pa)
    A = min((_search(R, G, max_pa) for G in inits), key=lambda t: t[1])[0]
    best = np.inf
    for o in (topological(A), order if jac else rng.permutation(d)):
        B, sc = _search(R, O.dag(O.run(o, rng)[0]), max_pa)
        if sc < best - 1e-6:
            A, best = B, sc
    A, best = _perturb(R, A, best, max_pa, restarts, rng)
    # 3. class of DAGs that generate the same distribution
    M = class_walk(A, lambda st, G, i, j: _linear(R, G, i, j), lambda st, G, i, j: None, rng)
    return (M, A, order, R) if info else M
