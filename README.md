# Can the Shape of a Call Graph Predict Slow Requests?

Tail latency prediction on Alibaba's microservice traces. MADRE project, M2 Computer Science (RES), Sorbonne Université, 2026-2027.
Authors: Mokhtar BENKIRANE, Samah MOUMEN.

## Question
When a user request reaches Alibaba, it triggers a tree of calls between microservices: its **call graph**. Luo et al. (SoCC '21) describe these graphs on average, but they never predict anything for a single request.

We ask: **from the structure of one request's call graph (size, depth, width, shared and stateful services), can we tell whether this request will be among the slowest of its service?**

## Data
[Alibaba Microservices Trace v2021](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2021), table `MSCallGraph`. We use 3 consecutive files (`MSCallGraph_0` to `_2`, about 15 min of traffic, 19 M calls).

```bash
mkdir -p MSCallGraph && cd MSCallGraph
for i in 0 1 2; do
  curl -O https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces/MSCallGraph/MSCallGraph_$i.tar.gz
  tar -xzf MSCallGraph_$i.tar.gz
done
cd ..
```

## Reproduce
Python 3.12:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python build_features.py 0 1 2      # 19 M calls -> 211 k requests (about 4 min)
.venv/bin/python eda.py 0-1-2                 # exploration: graph sizes, depth, latency tail
.venv/bin/python analysis.py 0-1-2            # Q1 and Q2
.venv/bin/python train.py 0-1-2 0.95          # Q3, slow = above the p95 of the service
.venv/bin/python train.py 0-1-2 0.99          # robustness check, slow = above the p99
.venv/bin/python errors.py 0-1-2               # error analysis (needs train.py 0.95 first)
.venv/bin/python trace_quality.py 0 1 2       # known trace errors: calls sharing an rpcid
.venv/bin/python train.py 0-1-2 0.95 clean    # Q3 again without the requests that have such errors
```

On macOS, LightGBM also needs `brew install libomp`.

## Pipeline
| Step | File | What it does |
|---|---|---|
| 1 | `build_features.py` | Reads the CSV files with DuckDB and removes duplicated calls (client and server side). It keeps requests whose root call (`rpcid = 0`) is present, which gives the end-to-end latency and the online service. It then computes the structural features (full graph, and the first two tiers only) and labels a request as slow if its latency is above the p95 of its service. |
| 2 | `eda.py` | Exploration: distribution of graph sizes and depths, compared with Luo et al., and the latency tail of each service. |
| 3 | `analysis.py` | Q1: Spearman correlation between shape and latency (normalised by service). Q2: slow vs. normal requests (Mann-Whitney test), and the lift of each microservice. |
| 4 | `train.py` | Q3: time-based cross-validation (5 folds, expanding window, the future is never used to predict the past). It compares logistic regression, random forest and LightGBM (random search), on 5 feature sets: `n_calls` only, early (two first tiers), full shape, `n_calls` + service (fair baseline, since slow is defined per service) and full shape + service. Metrics: PR-AUC, ROC-AUC, F1, and the precision of the top 1 % alerts. |
| 5 | `errors.py` | Error analysis: which slow requests the shape model catches or misses, by request size and by service. |
| 6 | `trace_quality.py` | Counts the known errors of the 2021 trace (Huye et al., ICPE 2024): several calls logged under the same `rpcid`, and requests whose root row is missing. Lists the affected requests for `train.py ... clean`. |
| - | `check.py` | First look at the raw trace. |
| - | `report/` | 3-page IEEE report (LaTeX source and PDF). |
| - | `slides/` | Defense slides (LaTeX Beamer source and PDF). |

## Main results
Best model for each feature set, mean ± std over the 5 time folds (211 k requests). P@1% is the precision of the 1 % most risky requests. "Clean" = the 140 k requests without merged `rpcid`s (see `trace_quality.py`).

| Features | p95: PR-AUC | P@1% | p95, clean: PR-AUC | p99: PR-AUC |
|---|---|---|---|---|
| random | 0.052 | 0.05 | 0.054 | 0.012 |
| `n_calls` only | 0.092 ± 0.009 | 0.19 | 0.093 | 0.026 ± 0.008 |
| early (2 first tiers) | 0.074 ± 0.008 | 0.20 | 0.092 | 0.028 ± 0.010 |
| `n_calls` + service | 0.159 ± 0.007 | 0.42 | 0.179 | 0.033 ± 0.007 |
| **full shape (LightGBM)** | **0.187 ± 0.006** | **0.49** | **0.194** | **0.041 ± 0.008** |
| full shape + service | 0.217 ± 0.010 | 0.57 | 0.207 | 0.051 ± 0.012 |

Take-away:
- Call-graph structure is associated with slow requests: the full shape reaches about 3.6× random.
- It adds information beyond the size of the request relative to its service: full shape + service beats `n_calls` + service in all 5 folds, also on clean requests (the gap is smaller there).
- The model flags a small set of high-risk requests (half of its top 1 % alerts are slow) but its recall is low (22 %). It catches large slow requests (PR-AUC 0.33 on the largest quarter) and misses small ones, whose shape looks normal.
- We found little signal in the first two tiers alone, so this is a diagnosis tool rather than an early warning.
- About a third of the kept requests contain calls logged under the same `rpcid` (Huye et al., ICPE 2024). Rebuilding the graphs with [CASPER](https://github.com/docc-lab/casper) is a natural next step.

The detailed metrics are in `results/` and the plots in `figures/`.

## Reference
S. Luo et al., *Characterizing Microservice Dependency and Performance: Alibaba Trace Analysis*, ACM SoCC 2021, pp. 412-426. doi:10.1145/3472883.3487003

D. Huye, L. Liu and R. R. Sambasivan, *Systemizing and Mitigating Topological Inconsistencies in Alibaba's Microservice Call-graph Datasets*, ACM/SPEC ICPE 2024. doi:10.1145/3629526.3645043
