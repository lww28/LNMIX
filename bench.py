"""python bench.py --out DIR --d 10,20 --methods lnmix,score --reps 10 [--er 2,4 --n 1000 --plin .5]"""
import argparse, os, signal, time, traceback
from functools import partial
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
import pandas as pd
from lnmix import baselines as B
from lnmix.main import lnmix
from lnmix.data import er_dag, simulate, true_class
from lnmix.graph import cpdag
from lnmix.metrics import evaluate, evaluate_moral
from lnmix.moral import moral_graph
from lnmix.regress import inliers


def lnmix_nojac(X, seed=0, trim=40):
    return lnmix(X, seed=seed, trim=trim, jac=False)


def empty(X, seed=0):
    return np.zeros((X.shape[1],) * 2, bool)


METHODS = dict(lnmix=lnmix, lnmix_nojac=lnmix_nojac, empty=empty, ges_bic=B.ges_bic, score=B.score, varsort=B.varsort, pc_fisherz=B.pc_fisherz,
               pc_kci=B.pc_kci, ges_gs=B.ges_gs, notears=B.notears, notears_mlp=B.notears_mlp)
MORAL = {f"moral_{m}": partial(moral_graph, method=m, trim=None) for m in ("score_matching", "regression", "stein")}      # only a moral graph
MORAL["moral_partial_corr"] = B.partial_corr


def run(m, X, seed=0, trim=40):
    """Every method gets the same rows: those without extreme values."""
    Z = inliers(X, trim)
    return {**METHODS, **MORAL}[m](Z, seed=seed, **({"trim": None} if m.startswith("lnmix") else {})), len(Z)


def job(t):
    m, d, er, n, plin, part, std, seed, limit = t
    rng = np.random.default_rng([seed, d, er])
    A = er_dag(d, er * d, rng)
    X, sem = simulate(A, n, rng, plin, part, std)
    row = dict(method=m, d=d, er=er, n=n, plin=plin, partial=part, std=std, seed=seed)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
    t0 = time.time()
    try:
        C = true_class(A, sem)
        if m == "oracle_class":
            M = C
        elif m == "oracle_mec":
            M = cpdag(A)
        else:
            t0 = time.time()
            signal.alarm(limit)
            M, row["rows"] = run(m, X, seed)
            signal.alarm(0)
        row.update(evaluate_moral(M, A) if m in MORAL else evaluate(M, A, C), status="ok")
    except TimeoutError:
        row["status"] = "timeout"
    except Exception as e:
        row["status"] = f"{type(e).__name__}: {e}"[:200]
        traceback.print_exc()
    signal.alarm(0)
    row["time"] = time.time() - t0
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--name", default="bench")
    p.add_argument("--d", default="10"); p.add_argument("--er", default="2,4"); p.add_argument("--n", default="1000")
    p.add_argument("--plin", default="0.5"); p.add_argument("--methods", default="lnmix,score")
    p.add_argument("--reps", type=int, default=10); p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--partial", action="store_true"); p.add_argument("--std", action="store_true")
    p.add_argument("--limit", type=int, default=7200); p.add_argument("--procs", type=int, default=os.cpu_count() // 2)
    a = p.parse_args()
    ints = lambda s: [int(v) for v in s.split(",")]
    T = [(m, d, er, n, pl, a.partial, a.std, s, a.limit) for d in ints(a.d) for er in ints(a.er) for n in ints(a.n)
         for pl in map(float, a.plin.split(",")) for s in range(a.seed0, a.seed0 + a.reps) for m in a.methods.split(",")]
    os.makedirs(a.out, exist_ok=True)
    rows, path = [], os.path.join(a.out, a.name + ".csv")
    with mp.get_context("spawn").Pool(a.procs, maxtasksperchild=4) as pool:
        for k, r in enumerate(pool.imap_unordered(job, T)):
            rows.append(r)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"[{k + 1}/{len(T)}] {r['method']} d={r['d']} ER{r['er']} s={r['seed']} {r['status']} shd={r.get('shd')} "
                  f"class={r.get('shd_class')} t={r['time']:.1f}", flush=True)
    D = pd.DataFrame(rows)
    print("status:\n", D.groupby(["method", "status"]).size().to_string())
    ok = D[D.status == "ok"]
    if len(ok):
        c = [v for v in ("shd", "shd_class", "prec", "rec", "f1", "len_f1", "dir_err", "id_rec", "n_edge", "class_dir", "true_edge", "moral_f1", "time") if v in ok]
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print(ok.groupby(["er", "d", "n", "plin", "method"])[c].mean().round(3).to_string())


if __name__ == "__main__":
    main()
