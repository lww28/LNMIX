# LNMIX: causal discovery with mixed linear and nonlinear additive noise models

Code for the problem studied in *Causal Discovery with Mixed Linear and Nonlinear Additive Noise Models: A Scalable
Approach* (Liu, Huang, Gao, Ke, Bondell, Gong; CLeaR 2024, [PMLR 236:1237-1263](https://proceedings.mlr.press/v236/liu24b.html)).

## Problem

Each variable is a function of its parents plus independent Gaussian noise,

    X_j = f_j(X_PA(j)) + N_j,    N_j ~ N(0, sigma_j^2),

where every f_j may be **linear or nonlinear**, and the noise variances are unknown and may differ.

- If all f_j are nonlinear, the whole DAG is identifiable.
- If all f_j are linear, only the Markov equivalence class is identifiable.
- Real systems mix both. The DAG is then **partially identifiable**: more edges can be oriented than in the Markov
  equivalence class, but not always all of them.

The goal is to orient every edge that the data can orient, and to leave the others undirected.

## Core idea

Nonlinear mechanisms leave a trace in the distribution, and this trace also orients neighbouring linear edges.
In the chain `i -> j -> k` with f_j nonlinear and f_k linear, PC returns `i - j - k`. Here both edges are identifiable:
`i -> j` because it is nonlinear, and `j -> k` because reversing it would create a collider at j.

In terms of the score s(x) = grad log p(x): the diagonal entry ds_j/dx_j is constant exactly when X_j, given the other
variables, is Gaussian with constant variance, that is, when j can be placed last in a causal order. For an edge `i -> j`
where j has no other parents than i and the parents of i, the direction is not identifiable exactly when the effect of i on j is linear.

## Usage

```bash
pip install git+https://github.com/lww28/LNMIX      # needs only numpy and scipy
```

```python
from lnmix.main import lnmix
M = lnmix(X)                  # X: array of shape (n samples, d variables)
# M[i, j] and not M[j, i]:  i -> j
# M[i, j] and M[j, i]:      i - j, direction not identifiable
```

### Moral graph only

```python
from lnmix.moral import moral_graph
N = moral_graph(X, method="score_matching")   # X: n x d array; returns a symmetric boolean d x d matrix
N = moral_graph(X)                            # moral graph of the DAG found by LNMIX
```

## Algorithm

`lnmix/main.py`:

1. **Initial order.** Estimate the Jacobian of the score with the Stein estimator and repeatedly remove the variable
   with the most constant diagonal entry.
2. **Graph search.** Regress each variable on its parents with additive splines, where each parent is linear or nonlinear,
   and score the graph with the extended BIC: every parent costs 2 log(d) on top of log(n) per coefficient, which keeps
   false edges out when there are many candidates. Search over orders and single-edge changes, starting from step 1 and
   from the empty graph.
3. **Orientation.** Reverse, one at a time, the edges `i -> j` that have a linear effect and satisfy PA(j) = PA(i) + {i}.
   These moves lead to the other DAGs that generate the same distribution. Edges that are never reversed are
   directed, the others are undirected.

Samples with an extreme value (more than 40 robust standard deviations from the median) are left out first, because a few
of them can dominate the regressions.

Assumptions: Gaussian noise, no hidden confounders, faithfulness, and effects that are additive over parents.

## Results

Mean structural Hamming distance over 10 random graphs (lower is better), n = 1000, half of the mechanisms linear.
"Limit" is the distance of the exact identifiable graph to the true DAG: undirected edges count as errors, so it is not 0.
All methods get the same samples, without the extreme ones.

| data | graph | this code | SCORE | variance order | NOTEARS | NOTEARS-MLP | PC (Fisher z) | empty graph | limit |
|---|---|---|---|---|---|---|---|---|---|
| raw | d=10, ER2 | **1.1** | 3.8 | 5.3 | 13.8 | 10.6 | 13.3 | 20 | 1.0 |
| raw | d=20, ER2 | **2.7** | 16.4 | 14.6 | 28.3 | 26.8 | 31.0 | 40 | 2.4 |
| raw | d=50, ER2 | **4.8** | 65.3 | 54.4 | 68.5 | - | 73.1 | 100 | 4.0 |
| raw | d=100, ER2 | **8.5** | 99.8 | 106.5 | 132.2 | - | 147.3 | 200 | 6.8 |
| raw | d=10, ER4 | 7.2 | **3.7** | 7.1 | 25.5 | 18.7 | 35.9 | 40 | 2.4 |
| raw | d=20, ER4 | **4.0** | 31.8 | 39.1 | 62.7 | 65.2 | 76.5 | 80 | 1.4 |
| raw | d=50, ER4 | **10.9** | 114.9 | 148.8 | 141.4 | - | 187.3 | 200 | 2.4 |
| raw | d=100, ER4 | **16.9** | 262.1 | 280.9 | 297.2 | - | 353.6 | 400 | 6.0 |
| standardized | d=10, ER2 | **1.1** | 22.0 | 23.5 | 17.4 | - | 13.3 | 20 | 1.0 |
| standardized | d=20, ER2 | **2.6** | 71.2 | 63.4 | 35.0 | - | 31.0 | 40 | 2.4 |
| standardized | d=50, ER2 | **4.8** | 210.5 | 249.5 | 85.6 | - | 73.1 | 100 | 4.0 |
| standardized | d=100, ER2 | **8.5** | 544.3 | 587.4 | 163.3 | - | 147.3 | 200 | 6.8 |
| standardized | d=10, ER4 | **7.2** | 34.3 | 30.5 | 36.9 | - | 35.9 | 40 | 2.4 |
| standardized | d=20, ER4 | **4.0** | 128.2 | 127.3 | 77.6 | - | 76.5 | 80 | 1.4 |
| standardized | d=50, ER4 | **11.0** | 621.4 | 640.2 | 191.2 | - | 187.3 | 200 | 2.4 |
| standardized | d=100, ER4 | **16.5** | 1699.0 | 1820.7 | 367.3 | - | 353.6 | 400 | 6.0 |

Moral graph, raw data, mean F1 (1 is perfect):

| graph | `moral_graph(X)` | `score_matching` | `regression` | partial correlations | SCORE | NOTEARS | PC (Fisher z) |
|---|---|---|---|---|---|---|---|
| d=10, ER2 | **1.00** | 0.97 | 0.95 | 0.83 | 0.97 | 0.54 | 0.71 |
| d=20, ER2 | **1.00** | 0.93 | 0.93 | 0.76 | 0.92 | 0.51 | 0.58 |
| d=50, ER2 | **0.99** | 0.87 | 0.87 | 0.69 | 0.79 | 0.48 | 0.55 |
| d=100, ER2 | **0.99** | 0.85 | 0.87 | 0.71 | 0.81 | 0.52 | 0.53 |
| d=10, ER4 | **0.99** | 0.96 | 0.97 | 0.90 | **0.99** | 0.76 | 0.63 |
| d=20, ER4 | **0.97** | 0.87 | 0.88 | 0.77 | 0.93 | 0.63 | 0.41 |
| d=50, ER4 | **0.97** | 0.73 | 0.82 | 0.70 | 0.85 | 0.55 | 0.31 |
| d=100, ER4 | **0.97** | 0.63 | 0.78 | 0.65 | 0.75 | 0.52 | 0.29 |

The last three columns are the moral graphs of the graphs that these methods return.

Other settings, d = 20, raw data, SHD:

| setting | graph | this code | SCORE |
|---|---|---|---|
| 10% of mechanisms linear | ER2 / ER4 | **1.1** / **7.1** | 12.9 / 39.7 |
| 90% of mechanisms linear | ER2 / ER4 | **4.2** / **7.2** | 21.3 / 31.8 |
| nonlinear nodes with some linear parents | ER2 / ER4 | **3.4** / **3.2** | 20.8 / 22.8 |
| n = 300 / n = 3000 | ER2 | **3.3** / **2.0** | 13.9 / 27.3 |

Sachs protein data (853 cells, of which 3 extreme ones are left out, 11 variables, 18 reference edges), raw: this code 16, SCORE 17, variance order 17, empty graph 18, PC 19, NOTEARS 20.

Run time per graph on one CPU core: 2-3 s (d = 10), 10-30 s (d = 20), 2-8 min (d = 50), 23-54 min (d = 100). `moral_graph` alone: with `score_matching` 1-5 s (d = 10 and 20), 16-28 s (d = 50), 1-2 min (d = 100); with `regression` less than 10 s.

SCORE and variance order use spline-based pruning here instead of the original CAM pruning in R. All per-graph results are in `results/`.

## Files

| file | content |
|---|---|
| `lnmix/main.py` | the algorithm |
| `lnmix/moral.py` | moral graph only |
| `lnmix/stein.py`, `score_matching.py` | estimators of the score and its Jacobian |
| `lnmix/regress.py`, `order_search.py` | spline regressions, search over orders |
| `lnmix/data.py` | simulated models and their exact identifiable graph |
| `lnmix/baselines.py` | SCORE, variance order, PC, GES, NOTEARS |
| `bench.py`, `sachs.py`, `tests.py` | experiments and tests |

```bash
pip install -r requirements.txt             # also installs the baselines
python tests.py
python bench.py --out out --name raw --d 10,20 --methods lnmix,score,pc_fisherz,notears,moral_score_matching
python bench.py --out out --name std --std --d 10,20 --methods lnmix,score,pc_fisherz,notears
```

`sachs.py` reads `data/cyto_full_data.csv` and `data/cyto_full_target.csv` from the Causal Discovery Toolbox (`cdt`).

## Citation

```bibtex
@inproceedings{liu2024mixed,
  title     = {Causal Discovery with Mixed Linear and Nonlinear Additive Noise Models: A Scalable Approach},
  author    = {Liu, Wenqin and Huang, Biwei and Gao, Erdun and Ke, Qiuhong and Bondell, Howard and Gong, Mingming},
  booktitle = {Proceedings of the Third Conference on Causal Learning and Reasoning},
  series    = {PMLR}, volume = {236}, pages = {1237--1263}, year = {2024}
}
```
