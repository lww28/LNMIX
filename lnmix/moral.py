"""Moral graph discovery (Markov network): i - j iff d^2 log p(x) / dx_i dx_j is not zero everywhere.

Under an additive Gaussian noise model this is the case exactly when j is in the Markov blanket of i, i.e. a parent, a
child or another parent of a child (Lemma 1 of the paper). The estimators differ in how they decide that an entry is zero.
"""
import numpy as np
from .graph import moral
from .main import lnmix
from .order_search import OrderSearch
from .regress import Additive, inliers
from .score_matching import ScoreMatching
from .stein import hessian


def moral_graph(X, method="dag", trim=40, seed=0, gamma=None, alpha=1e-3, threshold=None):
    """X: n samples x d variables. Returns a symmetric boolean d x d matrix with an empty diagonal.

    method: "dag"             moral graph of the DAG found by `lnmix`. The most accurate; slower for d >= 50.
            "score_matching"  estimate the score by score matching, link i - j if entry (i, j) of its Jacobian is not zero.
            "stein"           the same with a kernel (Stein) estimate: link if the mean of |d^2 log p / dx_i dx_j|
                              (standardised data) reaches the threshold. Default threshold: 95% quantile of the same
                              quantity after permuting every column. Needs many samples when d is large.
            "regression"      regress every variable on all others with additive splines, backward elimination at level
                              alpha; i - j if either regression keeps the other variable. Takes seconds.
    gamma: weight of the extended BIC for "dag" and "score_matching"; larger gives fewer links.
    trim:  rows with a value more than this many robust standard deviations from the median are left out (None: keep all)."""
    gamma = {"dag": 1.0, "score_matching": 0.5}.get(method) if gamma is None else gamma
    if method == "dag":
        return moral(np.asarray(lnmix(X, seed=seed, gamma=gamma, trim=trim, info=True)[1]))
    X = inliers(np.asarray(X, float), trim)
    n, d = X.shape
    others = lambda j: [i for i in range(d) if i != j]
    if method == "regression":
        R, M = Additive(X, gamma=0.5), np.zeros((d, d), bool)
        O = OrderSearch(R)
        full = (d - 1) * (R.ks[0] + 1) <= 0.6 * n            # otherwise forward selection on the extended BIC
        for j in range(d):
            M[list(R.backward(j, others(j), alpha) if full else O.parents(j, others(j))[0]), j] = True
        return M | M.T
    if method == "score_matching":
        S, M = ScoreMatching(X), np.zeros((d, d), bool)
        for j in range(d):
            M[S.neighbours(j, 2 * gamma * np.log(d)), j] = True
        return M | M.T
    if method == "stein":
        H = lambda Y: np.abs(hessian(Y, 1e-6, "rank")).mean(0)
        S, off, rng = H(X), ~np.eye(d, dtype=bool), np.random.default_rng(seed)
        if threshold is None:
            null = [H(np.stack([rng.permutation(X[:, l]) for l in range(d)], 1))[off] for _ in range(5)]
            threshold = np.quantile(np.concatenate(null), 0.95)
        return (S >= threshold) & off
    raise ValueError(method)
