# Can the Shape of a Call Graph Predict Slow Requests?

Tail latency prediction on Alibaba's microservice traces. MADRE project, M2 Computer Science (RES), Sorbonne Université, 2026-2027.
Authors: Mokhtar BENKIRANE, Samah MOUMEN.

## Question
When a user request reaches Alibaba, it triggers a tree of calls between microservices: its **call graph**. Luo et al. (SoCC '21), who released the trace, describe these graphs by classes. We look at each request:

**From the structure of one request's call graph (size, depth, width, shared and stateful services), can we tell whether this request will be among the slowest of its service?**

## Main results
211 k requests, 5 time-based folds, slow = above the p95 of the service. PR-AUC, mean ± std over the folds. P@1% is the precision of the 1 % most risky requests.

| Features | PR-AUC | P@1% |
|---|---|---|
| random | 0.052 | 0.05 |
| `n_calls` only | 0.092 ± 0.009 | 0.19 |
| early (2 first tiers) | 0.074 ± 0.008 | 0.20 |
| `n_calls` + service (fair baseline) | 0.159 ± 0.007 | 0.42 |
| **full shape (LightGBM)** | **0.187 ± 0.006** | **0.49** |
| full shape + service | 0.217 ± 0.010 | 0.57 |

Does the shape still add something beyond the size and the service? (LightGBM with a smaller search, so the first line differs slightly from the table above. Intervals: paired bootstrap over 10-second windows.)

| Test | `n_calls` + service | shape + service | Gap [95 % interval] |
|---|---|---|---|
| main test (p95) | 0.158 | 0.220 | +0.062 [0.057, 0.066] |
| stricter rules (see below) | 0.161 | 0.226 | +0.065 [0.059, 0.069] |
| requests without trace errors (34 %) | 0.122 | 0.162 | +0.040 [0.031, 0.048] |
| graphs repaired with CASPER | 0.158 | 0.209 | +0.051 [0.046, 0.055] |
| slow = above p90 | 0.255 | 0.328 | +0.074 [0.069, 0.078] |
| slow = above p99 (services with at least 1,000 training requests) | 0.034 | 0.057 | +0.022 [0.015, 0.034] |
| same model, used 2 h later | 0.149 | 0.200 | +0.051 [0.046, 0.057] |
| same model, used 4 h later | 0.138 | 0.182 | +0.045 [0.041, 0.048] |
| same model, used 6 h later | 0.135 | 0.178 | +0.042 [0.037, 0.048] |
| same model, used 8 h later | 0.128 | 0.164 | +0.036 [0.033, 0.041] |
| same model, used 10 h later | 0.125 | 0.167 | +0.042 [0.037, 0.046] |

In the time folds, the p95 of each service comes from the training data only. For the later periods, it is the p95 of the service in that period (`results/hours_*.json` also gives the scores with the first p95: the gap stays between +0.035 and +0.060).

- **What the model is good for.** It ranks a small set of risky requests: 49 % of its top 1 % scores are slow, but they cover only 9 % of the slow requests. At the best F1 threshold, the recall is about 20 %: it still misses most slow requests, mainly small ones whose shape looks normal.
- **Part of the signal is early.** 10 ms after the start, on requests still running, the calls already logged give 0.260 against 0.123 for the service alone (random: 0.067). Most of it comes from the number of calls so far (0.235).
- **Depth and width alone already help.** Added to the number of calls and the service, depth and fan-out raise the PR-AUC from 0.158 to 0.204 (+0.046 [0.042, 0.050]). The other counts (call types, distinct and hot microservices) reach 0.213: both carry much of the same information, since depth and fan-out add only +0.007 [0.005, 0.009] on top of them.
- **No single feature explains the gain.** At equal service and equal number of calls, we see no effect of the width, and a small one of the depth.
- **In our test, which microservices are called matters more than how they are arranged.** Adding their names (with the call type) gives +0.031; adding the caller-callee pairs and the subtrees of height 1 and 2 on top gives nothing more. We did not train a graph neural network.
- **Machine load does not help here**, but the public load tables cover at most 39 % of the microservices of a request.
- **The result holds with stricter rules.** The gap remains (+0.065) with: thresholds and services chosen on the first 80 % of the training part, no request running across two parts, no hot features (they are defined on the whole trace). With training labels shuffled inside each service, the PR-AUC falls to 0.055 (random: 0.052), as expected without a leak.

The report and the slides give the limits of these results. All detailed metrics are in `results/`, all plots in `figures/`.

## Data
[Alibaba Microservices Trace v2021](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2021). The main results only need three files of the `MSCallGraph` table (about 15 min of traffic, 19 M calls):

```bash
BASE=https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces
mkdir -p MSCallGraph
for i in 0 1 2; do
  curl -L $BASE/MSCallGraph/MSCallGraph_$i.tar.gz | tar -xz -C MSCallGraph
done
```

The extra checks also use five other periods of the same day (2 to 10 hours later) and two load tables:

```bash
for i in 24 25 26 48 49 50 72 73 74 96 97 98 120 121 122; do
  curl -L $BASE/MSCallGraph/MSCallGraph_$i.tar.gz | tar -xz -C MSCallGraph
done
mkdir -p MSResource MSRTQps
curl -L $BASE/MSResource/MSResource_0.tar.gz | tar -xz -C MSResource
curl -L $BASE/MSRTQps/MSRTQps_0.tar.gz | tar -xz -C MSRTQps
```

## Reproduce
Python 3.12. On macOS, LightGBM also needs `brew install libomp`.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# main results
python build_features.py 0 1 2         # 19 M calls -> 211 k requests (about 4 min)
python eda.py 0-1-2                    # exploration: graph sizes, depth, latency tail
python analysis.py 0-1-2               # Q1 and Q2
python train.py 0-1-2 0.95             # Q3, slow = above the p95 of the service
python train.py 0-1-2 0.99             # same with the p99
python errors.py 0-1-2                 # which slow requests are caught or missed
python trace_quality.py 0 1 2          # known trace errors
python train.py 0-1-2 0.95 clean       # Q3 without the requests that share an rpcid

# extra experiments
python check_data.py 0 1 2             # stricter trace checks, and what is visible after 10/25/50 ms
python experiments.py 0-1-2            # fair baseline, ablations, partial graphs, clean traces (neither error: 34 % of the requests)
python experiments.py 0-1-2 --q 0.99 --min-train 1000
python load_and_time.py cpu 0-1-2      # does CPU load help? (needs MSResource)
for m in topology strict trees labels seeds control lead recent; do python more_checks.py $m 0-1-2; done

# other hours of the day
for p in "24 25 26" "48 49 50" "72 73 74" "96 97 98" "120 121 122"; do
  python build_features.py $(echo $p)
  python load_and_time.py hours 0-1-2 ${p// /-}
done
python more_checks.py periods 0-1-2 24-25-26 48-49-50 72-73-74 96-97-98 120-121-122
python plot_extra.py 0-1-2             # all the figures of the report and the slides (needs results/ and data/requests_0-1-2.parquet)

# graphs repaired with CASPER (several hours, can be stopped and restarted)
mkdir -p casper && curl -L -o casper/trace_builder.py \
  https://raw.githubusercontent.com/docc-lab/casper/main/trace_builder.py
python rebuild_traces.py 0-1-2
python more_checks.py repaired 0-1-2
python train.py 0-1-2r 0.95
```

## Files
| File | What it does |
|---|---|
| `build_features.py` | Reads the CSV files with DuckDB and keeps one row per (request, `rpcid`), because a call can be logged on both sides. Keeps the requests whose root call (`rpcid = 0`) is present, which gives the end-to-end latency and the online service. Computes the structural features and the label. |
| `eda.py` | Exploration: graph sizes and depths compared with Luo et al., latency tail of each service. |
| `analysis.py` | Q1: correlation between shape and latency. Q2: slow against normal requests, lift of each microservice. |
| `train.py` | Q3: time-based cross-validation (5 folds, expanding window, always tested on a later block). Logistic regression, random forest and LightGBM with random search, on 5 feature sets. |
| `errors.py` | Which slow requests are caught or missed, by size and by service. |
| `trace_quality.py`, `check_data.py` | Measure the known errors of the 2021 trace (Huye et al.): several calls under one `rpcid`, missing parents. `check_data.py` also computes the partial graphs. |
| `experiments.py` | Fair baseline, ablations, partial graphs after 10, 25 and 50 ms, clean traces, tests at equal service and size. |
| `load_and_time.py` | CPU of the called microservices; one model tested on other hours of the day. |
| `more_checks.py` | Depth and fan-out alone, stricter rules, raw trees, p90 label, random seeds, shuffled labels, time left after an alert, recent load, repaired graphs, training on several periods. |
| `rebuild_traces.py` | Repairs the graphs with [CASPER](https://github.com/docc-lab/casper), then computes the same features. |
| `common.py` | Folds, model, metrics and bootstrap shared by the extra checks. |
| `plot_extra.py` | One command for all the figures of the report and the slides (vector PDF), from the saved results. |
| `check.py` | First look at the raw trace. |
| `report/`, `slides/` | 3-page IEEE report and defence slides (LaTeX source and PDF). |

## About the repaired graphs
CASPER uses the duplicated rows of the trace to split calls that share an `rpcid` and to add missing parents. We run its `rebuild` mode with one correction: the original code removes the descendants of a call with `startswith("0.1")`, which also matches its siblings `0.10`, `0.11`... The CASPER code has no licence, so it is not copied here. We used the version of `trace_builder.py` with SHA-256 `975190d16baac2d003ee9bc7c74ef18f9816f4ad971a33ce84b3a1fb5b414cd0`.
The repair changes the size of 67 % of the graphs (54 % get more calls, 12 % fewer) but the average size stays close (43.4 calls before, 41.2 after). It is not perfect: 3 % of the graphs lose more than half of their calls, because CASPER cannot place every call below a shared `rpcid`. The results stay almost the same: full shape 0.184, `n_calls` + service 0.158, full shape + service 0.209 (`train.py 0-1-2r 0.95`).

## References
- S. Luo et al., *Characterizing Microservice Dependency and Performance: Alibaba Trace Analysis*, ACM SoCC 2021, pp. 412-426. doi:10.1145/3472883.3487003
- D. Huye, L. Liu and R. R. Sambasivan, *Systemizing and Mitigating Topological Inconsistencies in Alibaba's Microservice Call-graph Datasets*, ACM/SPEC ICPE 2024. doi:10.1145/3629526.3645043
