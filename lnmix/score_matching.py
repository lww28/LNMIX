"""Score matching for additive Gaussian noise models.

In this model log p(x) is a sum of functions of one and of two variables. The score s_j = d log p / dx_j is then linear in
products of functions of x_j and of x_i, and entry (i, j) of the score Jacobian is zero everywhere iff s_j has no term with
x_i. The score matching loss E[s_j^2 / 2 + d s_j / dx_j] (Hyvarinen and Dayan 2005) is quadratic in the coefficients, so
every fit is a linear solve and no density has to be normalised.
"""
import numpy as np
from scipy.interpolate import BSpline


class ScoreMatching:
    def __init__(self, X, k=4, knots=6):
        n, d = X.shape
        self.n, self.d, self.f, self.df = n, d, [], []
        for z in ((X - X.mean(0)) / X.std(0)).T:             # basis: z and k splines without linear part, and derivatives
            q = (np.quantile(z, np.linspace(0, 1, knots)) + np.linspace(z.min(), z.max(), knots)) / 2
            t = np.r_[[q[0]] * 3, q, [q[-1]] * 3]
            b = BSpline(t, np.eye(len(t) - 4), 3)
            B, dB, L = b(z), b.derivative()(z), np.c_[np.ones(n), z]
            c = np.linalg.lstsq(L, B, rcond=None)[0]
            _, s, V = np.linalg.svd(B - L @ c, full_matrices=False)
            T = V[:k].T / s[:k] * np.sqrt(n)
            self.f.append(np.c_[z, (B - L @ c) @ T])
            self.df.append(np.c_[np.ones(n), (dB - c[1]) @ T])
        # Terms of a pair: (1, x_j, splines of x_j) times (x_i, splines of x_i). Groups that enter together: functions of
        # x_i only (i is a parent), x_i times functions of x_j (i is a child), and products (spouses).
        ix = np.arange((k + 2) * (k + 1)).reshape(k + 2, k + 1)
        g = [ix[:1, :1], ix[:1, :3], ix[:1], ix[:4, :1], ix[:, :1], ix[:2, :2], ix[:4, :3], ix,
             np.r_[ix[0, :3], ix[:4, 0]], np.r_[ix[0], ix[:, 0]]]
        self.groups = [np.unique(v) for v in g]

    def _own(self, j):
        o = np.ones((self.n, 1))
        return np.c_[o, self.f[j]], np.c_[0 * o, self.df[j]]

    def _pair(self, j, i):
        a, b = self._own(j)
        p = self.f[i][:, None, :]
        return (a[:, :, None] * p).reshape(self.n, -1), (b[:, :, None] * p).reshape(self.n, -1)

    def _fit(self, F, dF):
        """Minimiser of the loss for s_j = F theta, and the matrix of its quadratic form."""
        G = F.T @ F / self.n + 1e-6 * np.eye(F.shape[1])
        return G, -np.linalg.solve(G, dF.mean(0))

    def neighbours(self, j, cost=0.0):
        """Variables i for which entry (i, j) of the score Jacobian is not zero. Forward selection with robust score tests, then
        backward elimination with robust Wald tests. Every term costs log(n), and every new variable costs `cost` more."""
        n, L = self.n, np.log(self.n)
        F, dF = self._own(j)
        own, pairs, terms, cols = F.shape[1], {i: self._pair(j, i) for i in range(self.d) if i != j}, {}, {}
        while F.shape[1] < n // 5:
            G, th = self._fit(F, dF)
            s, best = F @ th, (0.0, None, None)
            for i, (g, dg) in pairs.items():
                W = np.linalg.solve(G, F.T @ g / n)
                u = (g - F @ W) * s[:, None] + dg - dF @ W       # gradient of the loss for the new terms, per sample
                m, V = u.mean(0), u.T @ u / n + 1e-8 * np.eye(g.shape[1])
                for c in self.groups:
                    c = np.setdiff1d(c, terms.get(i, []))
                    if len(c):
                        v = n * m[c] @ np.linalg.solve(V[np.ix_(c, c)], m[c]) - len(c) * L - (0 if i in terms else cost)
                        if v > best[0]:
                            best = (v, i, c)
            _, i, c = best
            if i is None:
                break
            terms[i] = np.r_[terms.get(i, []), c].astype(int)
            cols[i] = np.r_[cols.get(i, []), np.arange(F.shape[1], F.shape[1] + len(c))].astype(int)
            F, dF = np.c_[F, pairs[i][0][:, c]], np.c_[dF, pairs[i][1][:, c]]
        while cols:
            keep = np.concatenate([np.arange(own), *cols.values()]).astype(int)
            f, df = F[:, keep], dF[:, keep]
            G, th = self._fit(f, df)
            u = f * (f @ th)[:, None] + df
            Gi = np.linalg.inv(G)
            C, o, gain = Gi @ (u.T @ u / n) @ Gi / n, own, {}
            for i, v in cols.items():
                r = np.arange(o, o + len(v))
                o += len(v)
                gain[i] = th[r] @ np.linalg.solve(C[np.ix_(r, r)] + 1e-12 * np.eye(len(r)), th[r]) - len(r) * L - cost
            i = min(gain, key=gain.get)
            if gain[i] > 0:
                break
            del cols[i]
        return list(cols)
