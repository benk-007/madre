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
.venv/bin/python analysis.py 0-1-2            # Q1 and Q2
.venv/bin/python train.py 0-1-2 0.95          # Q3, slow = above the p95 of the service
.venv/bin/python train.py 0-1-2 0.99          # robustness check, slow = above the p99
```

On macOS, LightGBM also needs `brew install libomp`.

## Pipeline
| Step | File | What it does |
|---|---|---|
| 1 | `build_features.py` | Reads the CSV files with DuckDB and removes duplicated calls (client and server side). It keeps requests whose root call (`rpcid = 0`) is present, which gives the end-to-end latency and the online service. It then computes the structural features (full graph, and the first two tiers only) and labels a request as slow if its latency is above the p95 of its service. |
| 2 | `analysis.py` | Q1: Spearman correlation between shape and latency (normalised by service). Q2: slow vs. normal requests (Mann-Whitney test), and the lift of each microservice. |
| 3 | `train.py` | Q3: time-based cross-validation (5 folds, expanding window, the future is never used to predict the past). It compares logistic regression, random forest and LightGBM (random search), on 4 feature sets: `n_calls` only, early (two first tiers), full shape, and full shape + service. Metrics: PR-AUC, ROC-AUC, F1, and the precision of the top 1 % alerts. |
| - | `check.py` | First look at the raw trace. |

## Results
See `results/` (metrics) and `figures/` (plots used in the report).

## Reference
S. Luo et al., *Characterizing Microservice Dependency and Performance: Alibaba Trace Analysis*, ACM SoCC 2021, pp. 412-426. doi:10.1145/3472883.3487003
