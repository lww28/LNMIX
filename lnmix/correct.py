"""LNMIX for mixed linear/nonlinear Gaussian ANMs.

Fact. For a positive density p on variables R, H_jj = d^2 log p / dx_j^2 is constant iff
X_j | X_{R minus j} is Gaussian with constant variance, i.e. iff j can be the sink of a Gaussian ANM on R.
So a constant diagonal does not say that j is a sink of the true graph, and off-diagonal variances do not
separate parents from spouses or from children. What the data determine is the set of
faithful DAGs that admit a Gaussian ANM for p. Two of them differ by reversals of covered edges i->j with
a linear effect: p(x_i, x_j | pa) stays Gaussian-ANM in both directions iff d f_j / d x_i is constant.

Steps
 1. score Jacobian: screen of candidate neighbours, and an initial order by peeling constant diagonals;
 2. sparsest DAG: pruning, then greedy search on the Gaussian-ANM BIC (add / delete / reverse), with tie
    moves along covered linear edges to leave local optima (this removes spouse links);
 3. output class: walk over covered linear reversals. An edge is directed iff it is never reversed.
"""
import numpy as np
from .stein import hessian
from .graph import ancestors, covered
from .regress import Additive
from .data import class_walk
from .order_search import OrderSearch, topological


def peel_order(X, eta=1e-2, rule="white", crit="ratio"):
    """Topological order (sources first): repeatedly remove the node with the most constant diagonal.
    The Hessian is in standardised units, so the order does not depend on the units of X."""
    act, out = list(range(X.shape[1])), []
    while len(act) > 1:
        H = hessian(X[:, act], eta, rule, diag_only=True)
        out.append(act.pop(int(np.argmin(H.var(0) if crit == "var" else H.var(0) / H.mean(0) ** 2))))
    return (out + act)[::-1]


def _search(R, A, cand, max_pa, tol=1e-6):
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
        for i, j in np.argwhere(cand & ~A & ~A.T):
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


def lnmix_correct(X, seed=0, alpha=1e-3, a_lin=0.01, eta=1e-2, n_cand=None, max_pa=20, restarts=20, ks=(4, 9),
                  crit="ratio", rule="white", starts=("peel", "empty"),
                  search="both", jac=True, init=None, info=False):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    R = Additive(X, ks=ks, a_lin=a_lin)
    # 1. score Jacobian: candidate neighbours and initial order
    S = np.abs(hessian(X, eta, rule)).mean(0) if jac else np.zeros((d, d))
    np.fill_diagonal(S, -np.inf)
    cand = np.zeros((d, d), bool)
    m = min(n_cand or d - 1, d - 1)                    # None: every node is a candidate
    for j in range(d):
        if jac:
            cand[np.argsort(-S[j])[:m], j] = True
        marg = [R.fit(j, [i])["score"] if i != j else np.inf for i in range(d)]
        cand[np.argsort(marg)[:m // 2 if jac else m], j] = True
    cand |= cand.T
    np.fill_diagonal(cand, False)
    R.cand = cand
    order, inits = peel_order(X, eta, rule, crit) if jac else None, []
    if jac and "peel" in starts:
        A = np.zeros((d, d), bool)
        for pos, j in enumerate(order):
            A[R.prune(j, [i for i in order[:pos] if cand[i, j]], alpha), j] = True
        inits.append(A)
    if "empty" in starts:
        inits.append(np.zeros((d, d), bool))
    if init is not None:
        inits.append(init.astype(bool))
        cand |= inits[-1] | inits[-1].T
    # 2. sparsest DAG: best local optimum of the BIC, then perturb and re-optimise
    if search == "order":
        O = OrderSearch(R, cand, max_pa)
        o = min((O.run(topological(G) if G.any() else order, rng) for G in inits[:1]), key=lambda t: t[1])[0]
        A, best = _search(R, O.dag(o), cand, max_pa)
    else:
        A, best = min((_search(R, G, cand, max_pa) for G in inits), key=lambda t: t[1])
        if search == "both":
            O = OrderSearch(R, cand, max_pa)
            A, best = _search(R, O.dag(O.run(topological(A), rng)[0]), cand, max_pa)
    fails = 0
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
            B, sc = _search(R, B, cand, max_pa)
            if sc < best - 1e-6:
                A, best, fails = B, sc, 0
                continue
        fails += 1
    # 3. class of DAGs that generate the same distribution
    M = class_walk(A, lambda st, G, i, j: _linear(R, G, i, j), lambda st, G, i, j: None, rng)
    return (M, A, order, R) if info else M
