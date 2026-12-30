import numpy as np
from .graph import moral


def _code(M):
    M = M.astype(bool)
    return M.astype(int) + 2 * M.T.astype(int)       # 0 none, 1 i->j, 2 j->i, 3 undirected


def shd(M, T):
    """Number of node pairs whose link differs (absent, ->, <-, undirected)."""
    return int(np.triu(_code(M) != _code(T), 1).sum())


def evaluate_moral(N, A):
    """N estimated moral graph (symmetric), A true DAG."""
    iu = np.triu_indices(len(A), 1)
    m, t = np.asarray(N, bool)[iu], moral(A)[iu]
    tp = (m & t).sum()
    return dict(moral_prec=tp / max(m.sum(), 1), moral_rec=tp / max(t.sum(), 1), moral_f1=2 * tp / max(m.sum() + t.sum(), 1),
                moral_errors=int((m != t).sum()), moral_true=int(t.sum()))


def evaluate(M, A, C):
    """M estimate, A true DAG, C the exact identifiable PDAG.
    Directed P/R count only directed edges with the true direction; `len_` also accepts undirected ones."""
    M, A, C = (Z.astype(bool) for Z in (M, A, C))
    D, U = M & ~M.T, M & M.T
    tp, tpu, m = (D & A).sum(), (U & A).sum(), D.sum() + U.sum() / 2
    f = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    p, r = tp / max(m, 1), tp / max(A.sum(), 1)
    pl, rl = (tp + tpu) / max(m, 1), (tp + tpu) / max(A.sum(), 1)
    dC = C & ~C.T
    N = M | M.T | moral(D)                            # parents of a common child are always directed when not adjacent
    return dict(shd=shd(M, A), shd_class=shd(M, C), prec=p, rec=r, f1=f(p, r), len_prec=pl, len_rec=rl, len_f1=f(pl, rl),
                dir_err=float((D & ~A).sum() / max(D.sum(), 1)),
                id_rec=float((D & dC).sum() / max(dC.sum(), 1)),
                n_edge=int(m), n_dir=int(D.sum()), class_dir=int(dC.sum()), true_edge=int(A.sum()), **evaluate_moral(N, A))
