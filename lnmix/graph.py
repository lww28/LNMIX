"""Graph utilities. PDAG convention: M[i,j]=1,M[j,i]=0 is i->j; M[i,j]=M[j,i]=1 is i-j."""
import itertools
import numpy as np


def ancestors(A):
    """R[i,j] = True iff there is a directed path i -> ... -> j (length >= 1)."""
    R = A.astype(bool).copy()
    for k in range(len(A)):
        R |= R[:, [k]] & R[[k], :]
    return R


def is_dag(A):
    return not ancestors(A).diagonal().any()


def moral(A):
    B = A.astype(bool)
    M = B | B.T | ((B.astype(int) @ B.T.astype(int)) > 0)
    np.fill_diagonal(M, False)
    return M


def meek(M):
    """Close a PDAG under Meek rules R1-R4."""
    M = M.astype(bool).copy()
    d = len(M)
    changed = True
    while changed:
        changed = False
        D = M & ~M.T
        N = M | M.T
        for a, b in np.argwhere(M & M.T):
            into_b = np.flatnonzero(D[:, b])
            hit = (D[:, a] & ~N[:, b] & (np.arange(d) != b)).any()               # R1  c->a-b
            hit = hit or (D[a] & D[:, b]).any()                                   # R2  a->c->b
            if not hit:
                mid = [c for c in into_b if M[a, c] and M[c, a]]
                hit = any(not N[c, e] for c, e in itertools.combinations(mid, 2)) # R3
            if not hit:                                                           # R4  a-e, e->c->b, e,b nonadj
                hit = any(M[a, e] and M[e, a] and not N[e, b] and N[a, c] and D[e, c]
                          for c in into_b for e in range(d) if e not in (a, b, c))
            if hit:
                M[b, a] = False
                changed = True
                break
    return M


def cpdag(A):
    """CPDAG (Markov equivalence class) of a DAG."""
    A = A.astype(bool)
    N = A | A.T
    M = N.copy()
    for k in range(len(A)):
        for i, j in itertools.combinations(np.flatnonzero(A[:, k]), 2):
            if not N[i, j]:
                M[k, i] = M[k, j] = False
    return meek(M)


def covered(A):
    """Covered edges i->j of a DAG: PA_j = PA_i + {i}."""
    out = []
    for i, j in np.argwhere(A):
        p = A[:, j].copy()
        p[i] = 0
        if (p == A[:, i]).all():
            out.append((int(i), int(j)))
    return out
