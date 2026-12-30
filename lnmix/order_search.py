"""Order-based search (in the spirit of BOSS): move each node to its best position until nothing improves.
Parents given an order come from grow-shrink on the Gaussian-ANM BIC of regress.Additive."""
import numpy as np


class OrderSearch:
    def __init__(self, R, cand, max_pa=12):
        self.R, self.cand, self.max_pa, self.memo = R, cand, max_pa, {}

    def parents(self, u, pre):
        S = frozenset(p for p in pre if self.cand[p, u])
        if (u, S) not in self.memo:
            self.memo[u, S] = self._grow_shrink(u, sorted(S))
        return self.memo[u, S]

    def _grow_shrink(self, u, S):
        R, w, n = self.R, self.R.w, self.R.n
        L, sel = np.log(n), []
        if S:
            cols = np.concatenate([np.arange(p * w, (p + 1) * w) for p in S] + [[u * w]])
            A = R.G[np.ix_(cols, cols)].copy()
            left = list(range(len(S)))
            while left and len(sel) < self.max_pa:
                ix = np.array(left)[:, None] * w + np.arange(w)
                B, g, rss = A[ix[:, :, None], ix[:, None, :]], A[ix, -1], A[-1, -1]
                best = (0.0, None, 0)
                for k in (0,) + tuple(R.ks):
                    b = B[:, :k + 1, :k + 1] + 1e-8 * np.eye(k + 1)
                    red = np.einsum("ci,ci->c", g[:, :k + 1], np.linalg.solve(b, g[:, :k + 1, None])[..., 0])
                    v = n * np.log(np.maximum(1 - red / rss, 1e-9)) + (k + 1) * L
                    a = int(np.argmin(v))
                    if v[a] < best[0]:
                        best = (float(v[a]), a, k)
                if best[1] is None:
                    break
                c = ix[best[1], :best[2] + 1]
                A -= A[:, c] @ np.linalg.solve(A[np.ix_(c, c)] + 1e-8 * np.eye(len(c)), A[c])
                sel.append(S[left.pop(best[1])])
        s = R.fit(u, sel)["score"]
        while sel:
            t = [(R.fit(u, [q for q in sel if q != p])["score"], p) for p in sel]
            m, p = min(t)
            if m >= s:
                break
            s = m
            sel.remove(p)
        return tuple(sel), s

    def run(self, order, rng, max_pass=20):
        o = [int(v) for v in order]
        d = len(o)
        total = sum(self.parents(u, o[:k])[1] for k, u in enumerate(o))
        for _ in range(max_pass):
            moved = False
            for v in rng.permutation(d).tolist():
                r = [u for u in o if u != v]
                a = np.array([self.parents(u, r[:k])[1] for k, u in enumerate(r)])
                b = np.array([self.parents(u, r[:k] + [v])[1] for k, u in enumerate(r)])
                sv = np.array([self.parents(v, r[:p])[1] for p in range(d)])
                tot = sv + np.r_[0, np.cumsum(a)] + np.r_[np.cumsum(b[::-1])[::-1], 0]
                p = int(np.argmin(tot))
                if tot[p] < total - 1e-6:
                    o, total, moved = r[:p] + [v] + r[p:], float(tot[p]), True
            if not moved:
                break
        return o, total

    def dag(self, order):
        A = np.zeros((len(order),) * 2, bool)
        for k, u in enumerate(order):
            A[list(self.parents(u, order[:k])[0]), u] = True
        return A


def topological(A):
    A, left, out = A.astype(bool), set(range(len(A))), []
    while left:
        out += (new := [v for v in sorted(left) if not (set(np.flatnonzero(A[:, v]).tolist()) & left)])
        left -= set(new)
    return out
