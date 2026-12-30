"""python sachs.py OUT_DIR : Sachs et al. (2005), 853 observational cells (first condition). Needs data/ (see README)."""
import sys
import numpy as np
import pandas as pd
from bench import run
from lnmix.metrics import shd
D, E = pd.read_csv("data/cyto_full_data.csv"), pd.read_csv("data/cyto_full_target.csv")
v = list(D.columns)
A = np.zeros((len(v),) * 2, bool)
for a, b in E.itertuples(index=False):
    A[v.index(a), v.index(b)] = True
X = D.values[:853].astype(float)
rows = []
for tr, Z in (("raw", X), ("std", (X - X.mean(0)) / X.std(0)), ("log", (lambda L: (L - L.mean(0)) / L.std(0))(np.log(X)))):
    for m in ("empty", "lnmix", "lnmix_nojac", "score", "varsort", "pc_fisherz", "notears", "ges_bic"):
        M, n = run(m, Z)
        M = M.astype(bool)
        dr = M & ~M.T
        rows.append(dict(scale=tr, method=m, cells=n, shd=shd(M, A), skeleton_hits=int((np.triu(M | M.T) & (A | A.T)).sum()),
                         directed_hits=int((dr & A).sum()), reversed=int((dr & A.T & ~A).sum()), edges=int(np.triu(M | M.T).sum())))
R = pd.DataFrame(rows)
print("reference edges", int(A.sum())); print(R.to_string()); R.to_csv(sys.argv[1] + "/sachs.csv", index=False)
