"""Checks: Stein Hessian, exact class vs brute force, the algorithm on small graphs."""
import itertools
import numpy as np
from lnmix.data import er_dag, simulate, true_class
from lnmix.graph import cpdag, is_dag, covered
from lnmix.regress import Additive
from lnmix.stein import hessian
from lnmix.main import lnmix
from lnmix.metrics import evaluate, evaluate_moral
from lnmix.moral import moral_graph


def show(M):
    M = np.asarray(M, bool)
    return ", ".join(f"{i}{'-' if M[j, i] else '->'}{j}" for i, j in np.argwhere(M) if not (M[j, i] and i > j)) or "(empty)"


def t_stein():
    r = np.random.default_rng(0)
    L = np.array([[1, 0, 0], [.8, .6, 0], [0, .5, .7]])
    X = r.standard_normal((1500, 3)) @ L.T
    sd = X.std(0)
    T = -np.linalg.inv(L @ L.T) * np.outer(sd, sd)
    H = np.median(hessian(X), 0)
    print("Stein Hessian, Gaussian: max rel. error of the median", np.abs(H - T).max() / np.abs(T).max())
    assert np.abs(H - T).max() / np.abs(T).max() < 0.35


def t_cpdag():
    A = np.zeros((4, 4), int); A[0, 2] = A[1, 2] = A[2, 3] = 1
    assert (cpdag(A) == A.astype(bool)).all()
    A = np.zeros((3, 3), int); A[0, 1] = A[1, 2] = 1
    assert (cpdag(A) == (A + A.T).astype(bool)).all()


def t_class(reps=25, n=40000):
    """Exact class vs brute force: all DAGs of the MEC whose Gaussian-ANM likelihood equals that of the truth."""
    rng, ok, amb = np.random.default_rng(1), 0, 0
    for r in range(reps):
        d = 4
        A = er_dag(d, 4, rng)
        X, sem = simulate(A, n, rng, partial_linear=r % 2 == 1)
        C = true_class(A, sem)
        R = Additive(X, ks=(12,), a_lin=2.0)                 # all parents nonlinear
        ll = lambda B: sum(R.fit(j, np.flatnonzero(B[:, j]))["score"] - np.log(n) * 13 * B[:, j].sum() for j in range(d)) / n
        E, base, U, gaps = np.argwhere(np.triu(A + A.T)), ll(A), A.astype(bool).copy(), []
        for fl in itertools.product([0, 1], repeat=len(E)):
            B = np.zeros((d, d), int)
            for (i, j), f in zip(E, fl):
                B[(j, i) if f else (i, j)] = 1
            if is_dag(B) and (cpdag(B) == cpdag(A)).all():
                g = ll(B) - base
                gaps.append(g)
                if g < 0.003:
                    U |= B.astype(bool)
        same = (U == C).all()
        ok += same
        if not same:
            print("  mismatch: exact", show(C), "| brute force", show(U), "| gaps", np.round(sorted(gaps), 4)[:8])
    print(f"exact class = brute force on {ok}/{reps} random 4-node models")
    return ok / reps


def t_moral(reps=10):
    """The moral graph is the same for every DAG of a class, and the estimators recover it on small graphs."""
    f1 = {"dag": [], "score_matching": [], "regression": []}
    for r in range(reps):
        rng = np.random.default_rng([500 + r, 10, 2])
        A = er_dag(10, 20, rng)
        X, sem = simulate(A, 1000, rng)
        for C in (cpdag(A), true_class(A, sem)):
            assert evaluate(C, A, C)["moral_errors"] == 0
        for m in f1:
            N = moral_graph(X, m)
            assert (N == N.T).all() and not N.diagonal().any()
            f1[m].append(evaluate_moral(N, A)["moral_f1"])
    print("moral graph, d=10, mean F1:", {m: round(float(np.mean(v)), 3) for m, v in f1.items()})
    assert np.mean(f1["dag"]) > 0.95 and np.mean(f1["score_matching"]) > 0.88 and np.mean(f1["regression"]) > 0.88


def t_small(n=1000, reps=10):
    sd = .4
    def spouse(r):      # h->j nonlinear, i = j + k linear.   0=h 1=j 2=k 3=i
        N = r.standard_normal((n, 4)) * sd; h = N[:, 0] / sd; j = np.sin(2 * h) + N[:, 1]; k = N[:, 2] * 2
        return np.c_[h, j, k, j + k + N[:, 3]], [(0, 1), (1, 3), (2, 3)]
    def chain(r):       # i->j nonlinear, j->k linear
        N = r.standard_normal((n, 3)) * sd; i = N[:, 0] / sd; j = np.sin(2 * i) + N[:, 1]
        return np.c_[i, j, j + N[:, 2]], [(0, 1), (1, 2)]
    def diamond(r):     # all linear: l->i, l->j, i->k, j->k.  0=l 1=i 2=j 3=k
        N = r.standard_normal((n, 4)) * sd; l = N[:, 0]; i = l + N[:, 1]; j = l + N[:, 2]
        return np.c_[l, i, j, i + j + N[:, 3]], [(0, 1), (0, 2), (1, 3), (2, 3)]
    def mixpar(r):      # child linear in j, nonlinear in m: 0=j 1=m 2=c
        N = r.standard_normal((n, 3)) * sd; j = N[:, 0]; m = N[:, 1] / sd
        return np.c_[j, m, j + np.sin(2 * m) + N[:, 2]], [(0, 2), (1, 2)]
    for f in (spouse, chain, diamond, mixpar):
        print(f"small example {f.__name__}")
        for name, alg in (("estimate", lnmix),):
            res = {}
            for s in range(reps):
                X, E = f(np.random.default_rng(100 + s))
                k = show(alg(X, seed=s))
                res[k] = res.get(k, 0) + 1
            print(f"   true {E}   {name}: ", sorted(res.items(), key=lambda t: -t[1])[:3])


if __name__ == "__main__":
    t_stein(); t_cpdag(); t_class(); t_moral(); t_small()
    print("tests done")
