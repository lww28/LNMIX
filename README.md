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

## Algorithm

`lnmix/main.py`:

1. **Initial order.** Estimate the Jacobian of the score with the Stein estimator and repeatedly remove the variable
   with the most constant diagonal entry.
2. **Graph search.** Regress each variable on its parents with additive splines, where each parent is linear or nonlinear,
   and score the graph with the Gaussian BIC. Search over orders and single-edge changes, starting from step 1 and from the empty graph.
3. **Orientation.** Reverse, one at a time, the edges `i -> j` that have a linear effect and satisfy PA(j) = PA(i) + {i}.
   These moves lead to the other DAGs that generate the same distribution. Edges that are never reversed are
   directed, the others are undirected.

Assumptions: Gaussian noise, no hidden confounders, faithfulness, and effects that are additive over parents.

## Usage

```bash
pip install -r requirements.txt
```

```python
from lnmix.main import lnmix
M = lnmix(X)                  # X: array of shape (n samples, d variables)
# M[i, j] and not M[j, i]:  i -> j
# M[i, j] and M[j, i]:      i - j, direction not identifiable
```

## Results

Mean structural Hamming distance over 10 random graphs (lower is better), n = 1000, half of the mechanisms linear.
"Limit" is the distance of the exact identifiable graph to the true DAG: undirected edges count as errors, so it is not 0.

| data | graph | this code | SCORE | variance order | NOTEARS | NOTEARS-MLP | PC (Fisher z) | empty graph | limit |
|---|---|---|---|---|---|---|---|---|---|
| raw | d=10, ER2 | **1.3** | 3.6 | 5.3 | 13.9 | 10.8 | 13.3 | 20 | 1.0 |
| raw | d=20, ER2 | **3.6** | 17.0 | 14.6 | 28.6 | 27.6 | 30.9 | 40 | 2.4 |
| raw | d=50, ER2 | **18.3** | 69.8 | 60.1 | 85.0 | - | 74.8 | 100 | 4.0 |
| raw | d=100, ER2 | **66.7** | 141.6 | 148.8 | 174.9 | - | 150.0 | 200 | 6.8 |
| raw | d=10, ER4 | 7.5 | **3.4** | 7.0 | 24.4 | 22.0 | 36.9 | 40 | 2.4 |
| raw | d=20, ER4 | **5.5** | 33.9 | 37.4 | 68.6 | 65.8 | 75.2 | 80 | 1.4 |
| raw | d=50, ER4 | **33.8** | 191.4 | 203.3 | 190.9 | - | 193.6 | 200 | 2.4 |
| raw | d=100, ER4 | **105.7** | 806.4 | 840.4 | 433.6* | - | 370.6 | 400 | 5.8* |
| standardized | d=10, ER2 | **1.3** | 22.1 | 24.3 | 17.4 | - | 13.3 | 20 | 1.0 |
| standardized | d=20, ER2 | **3.6** | 70.5 | 65.9 | 34.6 | - | 30.9 | 40 | 2.4 |
| standardized | d=50, ER2 | **17.9** | 217.6 | 224.0 | 85.1 | - | 74.8 | 100 | 4.0 |
| standardized | d=100, ER2 | **64.5** | 579.5 | 508.6 | 164.4 | - | 150.0 | 200 | 6.8 |
| standardized | d=10, ER4 | **6.9** | 34.5 | 24.4 | 36.5 | - | 36.9 | 40 | 2.4 |
| standardized | d=20, ER4 | **5.7** | 127.3 | 115.6 | 76.4 | - | 75.2 | 80 | 1.4 |
| standardized | d=50, ER4 | **45.6** | 634.9 | 542.3 | 193.4 | - | 193.6 | 200 | 2.4 |
| standardized | d=100, ER4 | **107.5** | 1930.6 | 1602.7 | 374.8 | - | 370.6 | 400 | 5.8* |

\* Mean over 9 graphs.

Other settings, d = 20, raw data:

| setting | graph | this code | SCORE |
|---|---|---|---|
| 10% of mechanisms linear | ER2 / ER4 | **3.5** / **10.1** | 10.8 / 32.1 |
| 90% of mechanisms linear | ER2 / ER4 | **7.1** / **17.7** | 21.3 / 31.8 |
| nonlinear nodes with some linear parents | ER2 / ER4 | **4.1** / **9.5** | 21.1 / 23.0 |
| n = 300 / n = 3000 | ER2 | **7.8** / **4.0** | 13.9 / 28.5 |

Sachs protein data (853 cells, 11 variables, 18 reference edges), raw: this code 15, SCORE 17, NOTEARS 18, empty graph 18.

Run time per graph on one CPU core: about 3 s (d = 10), 15-40 s (d = 20), 2-7 min (d = 50), 15-40 min (d = 100).

SCORE and variance order use spline-based pruning here instead of the original CAM pruning in R. All per-graph results are in `results/`.

## Files

| file | content |
|---|---|
| `lnmix/main.py` | the algorithm |
| `lnmix/stein.py`, `regress.py`, `order_search.py` | score Jacobian, spline regressions, search over orders |
| `lnmix/data.py` | simulated models and their exact identifiable graph |
| `lnmix/baselines.py` | SCORE, variance order, PC, GES, NOTEARS |
| `bench.py`, `sachs.py`, `tests.py` | experiments and tests |

```bash
python tests.py
python bench.py --out out --name raw --d 10,20 --methods lnmix,score,pc_fisherz,notears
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
