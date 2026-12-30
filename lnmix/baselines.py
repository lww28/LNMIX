"""Baselines. All return a PDAG (bool matrix). Library failures are raised, never replaced."""
import numpy as np
from scipy.stats import norm
from .stein import hessian
from .regress import Additive


def score_order(X, eta=1e-2):
    """SCORE (Rolland et al. 2022): peel argmin Var(H_jj), in the original units of X."""
    act, out, sd = list(range(X.shape[1])), [], X.std(0)
    while len(act) > 1:
        H = hessian(X[:, act], eta, diag_only=True) / sd[act] ** 2
        out.append(act.pop(int(np.argmin(H.var(0)))))
    return (out + act)[::-1]


def _prune(X, order, alpha=1e-3):
    R, A = Additive(X), np.zeros((X.shape[1],) * 2, bool)
    for k, j in enumerate(order):
        A[R.prune(j, order[:k], alpha), j] = True
    return A


def score(X, seed=0):
    return _prune(X, score_order(X))


def varsort(X, seed=0):
    return _prune(X, list(np.argsort(X.var(0))))


def _cl(G):
    """causal-learn endpoint matrix -> PDAG (G[i,j]=-1, G[j,i]=1 is i->j)."""
    return (G == -1) & ((G.T == 1) | (G.T == -1))


def pc_fisherz(X, seed=0, test="fisherz"):
    from causallearn.search.ConstraintBased.PC import pc
    return _cl(pc(X, 0.05, test, show_progress=False).G.graph)


def pc_kci(X, seed=0):
    return pc_fisherz(X, test="kci")


def ges_gs(X, seed=0):
    from causallearn.search.ScoreBased.GES import ges
    Z = (X - X.mean(0)) / X.std(0)
    return _cl(ges(Z, score_func="local_score_marginal_general")["G"].graph)


def notears(X, seed=0):
    from castle.algorithms import Notears
    m = Notears()
    m.learn(X - X.mean(0))
    return np.asarray(m.causal_matrix).astype(bool)


def notears_mlp(X, seed=0):
    import torch
    from castle.algorithms import NotearsNonlinear
    torch.manual_seed(seed)
    m = NotearsNonlinear(device_type="cpu")
    m.learn(X - X.mean(0))
    return np.asarray(m.causal_matrix).astype(bool)


def ges_bic(X, seed=0):
    """GES with the linear-Gaussian BIC."""
    from causallearn.search.ScoreBased.GES import ges
    return _cl(ges(X - X.mean(0), score_func="local_score_BIC")["G"].graph)


def partial_corr(X, seed=0, alpha=1e-3):
    """Moral graph of a linear Gaussian model: nonzero partial correlations given all other variables (Fisher z)."""
    n, d = X.shape
    P = np.linalg.inv(np.corrcoef(X.T))
    r = -P / np.sqrt(np.outer(P.diagonal(), P.diagonal()))
    np.fill_diagonal(r, 0)
    return 2 * norm.sf(np.sqrt(n - d - 1) * np.abs(np.arctanh(r))) < alpha
