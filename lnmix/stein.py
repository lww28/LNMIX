"""Stein estimator of the score Jacobian (Li & Turner 2017; Rolland et al. 2022), all d x d entries.

Product RBF kernel with per-variable bandwidth s_l. One Cholesky factorisation gives every entry.
The returned Hessian is in standardised units: H_ij * std_i * std_j (invariant to units).
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _sq(U):
    g = (U ** 2).sum(1)
    return np.maximum(g[:, None] + g[None] - 2 * U @ U.T, 0)


def bandwidth(X, rule="median"):
    """median: s_l = c std_l with c the median pairwise distance of the standardised data (SCORE's heuristic, unit-free).
    rank:   s_l = c std_l with c the largest value for which the kernel matrix has numerical rank close to n (Sec. 4.4 of the paper)."""
    sd = X.std(0)
    D = _sq((X - X.mean(0)) / sd)
    c = np.sqrt(np.median(D[np.triu_indices(len(X), 1)]))
    if rule == "rank":
        for m in (2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1):
            w = np.linalg.eigvalsh(np.exp(-D / (2 * (m * c) ** 2)))
            if (w > 1e-6 * w[-1]).sum() >= 0.95 * len(X):
                break
        c *= m
    return c * sd


def hessian(X, eta=1e-2, rule="median", diag_only=False):
    """n x d x d array (or n x d if diag_only) of d^2 log p / dx_i dx_j, times std_i std_j.

    rule="white": estimate in whitened coordinates y = W x and map back, H_x = W' H_y W. The estimate is then
    affine equivariant, which matters when noise is small and variables are strongly correlated."""
    if rule == "white":
        sd = X.std(0)
        Z = (X - X.mean(0)) / sd
        W = np.linalg.inv(np.linalg.cholesky(np.cov(Z.T).reshape(len(sd), -1) + 1e-10 * np.eye(len(sd))))
        Y = Z @ W.T
        H = W.T @ (_hessian(Y, eta) / (Y.std(0)[:, None] * Y.std(0))) @ W
        return np.einsum("kii->ki", H).copy() if diag_only else H
    return _hessian(X, eta, diag_only, rule)


def _hessian(X, eta=1e-2, diag_only=False, rule="median"):
    n, d = X.shape
    s, sd = bandwidth(X, rule), X.std(0)
    U = (X - X.mean(0)) / s
    K = np.exp(-_sq(U) / 2)
    F = cho_factor(K + eta * np.eye(n), lower=True, check_finite=False)
    k1, KU = K.sum(1), K @ U
    G = -cho_solve(F, U * k1[:, None] - KU, check_finite=False)
    r = sd / s
    if diag_only:
        R = U ** 2 * k1[:, None] - 2 * U * KU + K @ U ** 2 - k1[:, None]
        return (cho_solve(F, R, check_finite=False) - G ** 2) * r ** 2
    a, b = np.triu_indices(d)
    R = U[:, a] * U[:, b] * k1[:, None] - U[:, a] * KU[:, b] - U[:, b] * KU[:, a] + K @ (U[:, a] * U[:, b])
    R[:, a == b] -= k1[:, None]
    J = (cho_solve(F, R, check_finite=False) - G[:, a] * G[:, b]) * r[a] * r[b]
    H = np.empty((n, d, d))
    H[:, a, b] = J
    H[:, b, a] = J
    return H
