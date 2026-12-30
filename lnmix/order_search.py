"""Order-based search (in the spirit of BOSS): move each node to its best position until nothing improves.
Parents given an order come from forward selection and from backward elimination on the score of regress.Additive."""
import numpy as np


class OrderSearch:
    def __init__(self, R, max_pa=20):
        self.R, self.max_pa, self.memo = R, max_pa, {}

    def parents(self, u, pre):
        S = frozenset(pre)
        if (u, S) not in self.memo:
            self.memo[u, S] = self._select(u, sorted(S))
        return self.memo[u, S]

    def _select(self, u, S):
        """Best of the two starts, each followed by single removals. Forward selection misses parents whose effects cancel."""
        if not S:
            return (), self.R.fit(u, [])["score"]
        sel, missed = self._forward(u, S)
        starts = [sel] + ([self.R.backward(u, S)] if missed else [])
        return min((self._shrink(u, s) for s in starts if len(s) <= self.max_pa), key=lambda o: o[1])

    def _shrink(self, u, sel):
        R, sel = self.R, list(sel)
        s = R.fit(u, sel)["score"]
        while sel:
            m, p = min((R.fit(u, [q for q in sel if q != p])["score"], p) for p in sel)
            if m >= s:
                break
            s = m
            sel.remove(p)
        return tuple(sel), s

    def _forward(self, u, S):
        """Forward selection, and whether backward elimination is worth a try: only if the variables left out still
        explain more than chance."""
        R, w, n, k0 = self.R, self.R.w, self.R.n, self.R.ks[0]
        L, sel, used = np.log(n), [], 1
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
                v = n * np.log(np.maximum(1 - red / rss, 1e-9)) + (k + 1) * L + R.edge_cost
                a = int(np.argmin(v))
                if v[a] < best[0]:
                    best = (float(v[a]), a, k)
            if best[1] is None:
                break
            c = ix[best[1], :best[2] + 1]
            A -= A[:, c] @ np.linalg.solve(A[np.ix_(c, c)] + 1e-8 * np.eye(len(c)), A[c])
            used += len(c)
            sel.append(S[left.pop(best[1])])
        q = len(left) * (k0 + 1)
        if not left or len(S) * (k0 + 1) > n // 2 or q >= n - used:
            return sel, False
        r = (np.array(left)[:, None] * w + np.arange(k0 + 1)).ravel()
        full = A[-1, -1] - A[r, -1] @ np.linalg.solve(A[np.ix_(r, r)] + 1e-8 * np.eye(q), A[r, -1])
        extra = n * np.log(A[-1, -1] / max(full, 1e-12)) + n * np.log(1 - q / (n - used))
        return sel, extra > 3 * np.sqrt(2 * q) + 2 * (L + R.edge_cost)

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
