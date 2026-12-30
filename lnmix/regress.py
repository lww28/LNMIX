"""Fast additive spline regressions from one global Gram matrix, with linear / nonlinear parts per parent."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import chi2, f as Fdist


def inliers(X, c):
    """Rows where every variable is within c robust standard deviations of its median. Inside this box the score
    grad log p is the same as before, but a few huge values no longer dominate the regressions."""
    if not c:
        return X
    r = np.abs(X - np.median(X, 0))
    s = 1.4826 * np.median(r, 0)
    return X[(r <= c * np.where(s > 0, s, np.inf)).all(1)]


class Additive:
    def __init__(self, X, ks=(4, 9), a_lin=0.01, gamma=0.0):
        n, d = X.shape
        k = max(ks)
        self.n, self.d, self.ks, self.a_lin = n, d, ks, a_lin
        self.edge_cost = 2 * gamma * np.log(d)         # extended BIC: every parent also pays for the choice among d variables
        Z = (X - X.mean(0)) / X.std(0)
        cols = []
        for j in range(d):
            z = Z[:, j]
            q = np.quantile(z, np.linspace(0, 1, k))
            q = (q + np.linspace(z.min(), z.max(), k)) / 2      # between quantile and uniform knots
            t = np.r_[[q[0]] * 3, q, [q[-1]] * 3]
            B = BSpline.design_matrix(np.clip(z, q[0], q[-1]), t, 3).toarray()      # k+2 columns
            L = np.c_[np.ones(n), z]
            B = B - L @ np.linalg.lstsq(L, B, rcond=None)[0]
            U, s, _ = np.linalg.svd(B, full_matrices=False)
            cols.append(np.c_[z, U[:, :k] * np.sqrt(n)])
        P = np.concatenate(cols, 1)
        self.G = P.T @ P / n + 1e-9 * np.eye(P.shape[1])
        self.w = k + 1
        self.cache = {}

    def _solve(self, j, idx):
        y = j * self.w
        C = np.linalg.inv(self.G[np.ix_(idx, idx)])
        b = C @ self.G[idx, y]
        return C, b, max(self.G[y, y] - self.G[idx, y] @ b, 1e-12)

    def fit(self, j, pa):
        """dict: score (BIC, lower is better), p (presence p-value), pn (nonlinearity p-value), nl.
        The number of nonlinear columns per parent is chosen from ks by BIC."""
        key = (j, tuple(sorted(int(p) for p in pa)))
        if key not in self.cache:
            ks = self.ks if key[1] else self.ks[:1]
            self.cache[key] = min((self._fit(j, key[1], k) for k in ks), key=lambda o: o["score"])
        return self.cache[key]

    def _fit(self, j, pa, k):
        n, w = self.n, self.w
        if not pa:
            return dict(score=n * np.log(self.G[j * w, j * w]), p={}, pn={}, nl=frozenset())

        def wald(C, b, rss, pos, df):
            q = b[pos] @ np.linalg.solve(C[np.ix_(pos, pos)], b[pos])
            return float(Fdist.sf(q / len(pos) / (rss / (n - df)), len(pos), n - df))
        full = [np.arange(p * w, p * w + k + 1) for p in pa]
        idx = np.concatenate(full)
        C, b, rss = self._solve(j, idx)
        pn = {p: wald(C, b, rss, np.arange(a * (k + 1) + 1, (a + 1) * (k + 1)), len(idx) + 1) for a, p in enumerate(pa)}
        nl = frozenset(p for p in pa if pn[p] < self.a_lin)
        blocks = [B if p in nl else B[:1] for p, B in zip(pa, full)]
        idx = np.concatenate(blocks)
        C, b, rss = self._solve(j, idx)
        pv, o = {}, 0
        for p, B in zip(pa, blocks):
            pv[p] = wald(C, b, rss, np.arange(o, o + len(B)), len(idx) + 1)
            o += len(B)
        return dict(score=n * np.log(rss) + np.log(n) * len(idx) + self.edge_cost * len(pa), p=pv, pn=pn, nl=nl)

    def prune(self, j, pa, alpha=1e-3):
        """Backward elimination."""
        pa = list(pa)
        while pa:
            p = self.fit(j, pa)["p"]
            q = max(p, key=p.get)
            if p[q] < alpha:
                break
            pa.remove(q)
        return pa

    def backward(self, j, pa, alpha=None):
        """Backward elimination from all of pa with ks[0] spline terms per parent: drop the nonlinear part of a parent, or
        the parent, while this improves the score (alpha=None) or is not significant (likelihood ratio tests at level
        alpha; a_lin for the nonlinear part). Fast, because the inverse Gram matrix is updated instead of recomputed."""
        w, n, k, m, L = self.w, self.n, self.ks[0], len(pa), np.log(self.n)
        if alpha is None:
            gain = (k + 1) * L + self.edge_cost, k * L, L + self.edge_cost
        else:
            gain = chi2.isf(alpha, k + 1), chi2.isf(self.a_lin, k), chi2.isf(alpha, 1)
        y, ix = j * w, np.arange(m * (k + 1)).reshape(m, k + 1)
        cols = np.concatenate([np.arange(p * w, p * w + k + 1) for p in pa])
        C = np.linalg.inv(self.G[np.ix_(cols, cols)])
        b = C @ self.G[cols, y]
        rss = max(self.G[y, y] - self.G[cols, y] @ b, 1e-12)
        on, nl = np.ones(m, bool), np.ones(m, bool)
        while on.any():
            best, both, lin = (0.0, None, None, 0.0), np.flatnonzero(on & nl), np.flatnonzero(on & ~nl)
            N = n if alpha is None else n - 1 - on.sum() - k * len(both)
            for a, c, g in ((both, ix[both], gain[0]), (both, ix[both, 1:], gain[1]), (lin, ix[lin, :1], gain[2])):
                if len(a):
                    inc = np.einsum("ci,ci->c", b[c], np.linalg.solve(C[c[:, :, None], c[:, None, :]], b[c][..., None])[..., 0])
                    v = N * np.log1p(np.maximum(inc, 0) / rss) - g
                    t = int(np.argmin(v))
                    if v[t] < best[0]:
                        best = (float(v[t]), a[t], c[t], max(float(inc[t]), 0.0))
            if best[1] is None:
                break
            _, a, c, inc = best
            D = np.linalg.solve(C[np.ix_(c, c)], np.c_[C[c], b[c]])
            b, C, rss = b - C[:, c] @ D[:, -1], C - C[:, c] @ D[:, :-1], rss + inc
            on[a], nl[a] = len(c) == k and nl[a], False
        return [pa[a] for a in np.flatnonzero(on)]
