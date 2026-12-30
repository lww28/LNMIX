"""Fast additive spline regressions from one global Gram matrix, with linear / nonlinear parts per parent."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import f as Fdist


class Additive:
    def __init__(self, X, ks=(4, 9), a_lin=0.01):
        n, d = X.shape
        k = max(ks)
        self.n, self.d, self.ks, self.a_lin = n, d, ks, a_lin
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
        return dict(score=n * np.log(rss) + np.log(n) * len(idx), p=pv, pn=pn, nl=nl)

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
