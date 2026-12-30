"""More checks of the main result (same folds, models and training-only thresholds).

topology : do depth and fan-out alone add something to the size and the service? And the other counts
           (call types, distinct and hot microservices)?
strict   : the same, with stricter rules: threshold and list of services from the first 80 % of the
           training part, no request running across two parts, no hot features (defined on the whole trace).
trees    : does the raw tree say more than our 15 counts? We count the microservices called, the
           (caller, callee) pairs and the subtrees of height 1 and 2 (Weisfeiler-Lehman labels, the
           information that a message-passing graph neural network can use), and give them to LightGBM.
labels   : another definition of slow (p90 instead of p95).
seeds    : 5 repetitions of the search and training with other random seeds.
control  : training labels shuffled inside each service. A leak would keep the score above the base rate.
lead     : partial graphs. How many slow requests are caught T ms after the start, and how much
           time is left before they end?
recent   : are the called microservices slower or busier than usual just before the request? Response
           time and call rate of the PREVIOUS minute (MSRTQps table), divided by their own past average.
repaired : the main comparison on the graphs repaired with CASPER (needs rebuild_traces.py).
periods  : train on five periods of the day instead of one, test on the last one.

Usage: python more_checks.py {topology|strict|trees|labels|seeds|control|lead|recent|repaired} 0-1-2
       python more_checks.py periods 0-1-2 24-25-26 48-49-50 72-73-74 96-97-98 120-121-122
"""
import json, sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from common import SHAPE, SVC, bootstrap, fit_predict, metrics, split, time_folds, tuned_lgbm

mode, tag, others = sys.argv[1], sys.argv[2], sys.argv[3:]
BASE = {"n_calls + service": ["n_calls", SVC], "shape + service": SHAPE + [SVC]}
PAIR = ("shape + service", "n_calls + service")
read = lambda t: pd.read_parquet(f"data/requests_{t}.parquet")
out = dict(tag=tag)


def table(rows, keys=("features",)):
    m = pd.DataFrame(rows).drop(columns="fold", errors="ignore").groupby(list(keys), sort=False).mean()
    print("\n", m.round(3).to_string(), "\n", flush=True)
    return m.reset_index().to_dict("records")


def strict_labels(fit, te, q=0.95):
    """Everything is learnt on the first 80 % of the training part; requests that overlap the next part are dropped."""
    tr, va = split(fit); out = []
    tr = tr[tr.ts + tr.latency_ms < va.ts.min()]; va = va[va.ts + va.latency_ms < te.ts.min()]
    g = tr.groupby("service").latency_ms; thr = g.quantile(q)[g.size() >= 100]
    for d in (tr, va, te):
        d = d[d.service.isin(thr.index)].copy(); d["y"] = (d.latency_ms > d.service.map(thr)).astype(int); out.append(d)
    return out


def compare_sets(df, sets, q=0.95, seed=42, shuffle=False, strict=False):
    rows, tests = [], []
    for k, fit, te in time_folds(df, q):
        if shuffle:
            rng = np.random.default_rng(k)
            fit["y"] = fit.groupby("service").y.transform(lambda v: rng.permutation(v.values))
        tr, va = split(fit)
        if strict:
            tr, va, te = strict_labels(fit, te, q)
        P = {s: fit_predict(tr, va, te, c, k, seed) for s, c in sets.items()}
        rows += [dict(features=s, fold=k + 1, **metrics(te.y.values, p)) for s, p in P.items()]
        tests.append((te.y.values, te.ts.values // 10_000, P)); print(f"fold {k + 1} done", flush=True)
    return rows, tests


if mode in ("topology", "strict"):
    TOPO = ["max_fanout", "mean_fanout", "depth"]
    ORDER = ["n_calls", "n_services", "n_rpc", "n_mq", "n_http", "n_user"] + TOPO     # same column order as in experiments.py
    KEEP = [c for c in ORDER + [c for c in SHAPE if c not in ORDER] if mode == "topology" or "hot" not in c]
    SETS = {"n_calls + service": ["n_calls", SVC], "n_calls + topology + service": ["n_calls"] + TOPO + [SVC],
            "n_calls + other counts + service": [c for c in KEEP if c not in TOPO] + [SVC], "shape + service": KEEP + [SVC]}
    rows, tests = compare_sets(read(tag), SETS, strict=mode == "strict")
    size, topo, types, full = SETS
    out.update(metrics=table(rows), differences=[bootstrap(tests, *c) for c in
               [(topo, size), (types, size), (full, size), (full, topo), (full, types)]])

elif mode == "trees":
    files = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in tag.split("-")) + "]"
    f = Path(f"data/trees_{tag}.parquet")
    if not f.exists():
        con = duckdb.connect(config=dict(memory_limit="2500MB", temp_directory="data/tmp", preserve_insertion_order=False))
        con.execute(f"""CREATE TABLE c AS SELECT traceid, rpcid, regexp_replace(rpcid, '\\.[^.]*$', '') AS parent,
                hash(min(dm), min(rpctype)) AS l0
            FROM read_csv({files}, header=true, all_varchar=true) SEMI JOIN 'data/requests_{tag}.parquet' USING (traceid)
            GROUP BY traceid, rpcid""")
        for i in (1, 2):              # new label = own label + sorted labels of the children
            con.execute(f"""CREATE TABLE c{i} AS SELECT a.*, hash(a.l{i - 1}, coalesce(k.kids, [])) AS l{i}
                FROM {'c' if i == 1 else 'c1'} a LEFT JOIN (SELECT traceid, parent, list_sort(list(l{i - 1})) AS kids
                    FROM {'c' if i == 1 else 'c1'} WHERE rpcid <> '0' GROUP BY 1, 2) k
                ON k.traceid = a.traceid AND k.parent = a.rpcid""")
        con.execute("CREATE TABLE e AS SELECT a.traceid, hash(p.l0, a.l0) AS lab FROM c a JOIN c p "
                    "ON p.traceid = a.traceid AND p.rpcid = a.parent WHERE a.rpcid <> '0'")
        con.execute(f"""COPY (WITH x AS (SELECT traceid, 'name' AS kind, l0 AS lab FROM c UNION ALL SELECT traceid, 'pair', lab FROM e
                UNION ALL SELECT traceid, 'tree1', l1 FROM c2 UNION ALL SELECT traceid, 'tree2', l2 FROM c2),
              n AS (SELECT traceid, kind, lab, count(*) AS n FROM x GROUP BY ALL),
              big AS (SELECT kind, lab, row_number() OVER (ORDER BY kind, lab) - 1 AS code FROM n GROUP BY kind, lab HAVING count(*) >= 100)
            SELECT traceid, kind, code::INT AS code, n::FLOAT AS n FROM n JOIN big USING (kind, lab)) TO '{f}' (FORMAT parquet)""")
        con.close()
    df = read(tag).sort_values(["ts", "traceid"]).reset_index(drop=True)
    x = pd.read_parquet(f); x["row"] = x.traceid.map(pd.Series(df.index, index=df.traceid)).astype("int32")
    kinds = x.groupby("code").kind.first()
    M = sparse.csr_matrix((x.n.values, (x.row.values, x.code.values)), shape=(len(df), len(kinds)), dtype="float32"); del x
    out["labels_seen_in_100_requests"] = kinds.value_counts().to_dict(); print(out)
    df["row"] = df.index
    SETS = {"shape + service": [], "shape + service + names": ["name"], "shape + service + trees": ["name", "pair", "tree1", "tree2"],
            "service + trees": ["name", "pair", "tree1", "tree2"]}
    rows, tests = [], []
    for k, fit, te in time_folds(df):
        tr, va = split(fit); P = {}
        freq = np.asarray((M[fit.row.values] > 0).sum(axis=0)).ravel()       # labels chosen on the training part only
        for s, ks in SETS.items():
            dense = [SVC] + (SHAPE if s.startswith("shape") else [])
            cols = np.flatnonzero(np.isin(kinds.values, ks) & (freq >= 100))
            X = [sparse.hstack([sparse.csr_matrix(d[dense].values.astype("float32")), M[d.row.values][:, cols]], format="csr")
                 for d in (tr, va, te)]
            P[s] = tuned_lgbm(X[0], tr.y, X[1], va.y, X[2], [0], k)
            rows.append(dict(features=s, fold=k + 1, columns=X[0].shape[1], **metrics(te.y.values, P[s])))
        tests.append((te.y.values, te.ts.values // 10_000, P)); print(f"fold {k + 1} done", flush=True)
    out["metrics"] = table(rows)
    out["differences"] = [bootstrap(tests, a, "shape + service") for a in list(SETS)[1:]]

elif mode == "labels":
    rows, tests = compare_sets(read(tag), {**BASE, "n_calls": ["n_calls"], "shape": SHAPE}, q=0.90)
    out.update(q=0.90, metrics=table(rows), differences=[bootstrap(tests, *PAIR), bootstrap(tests, "shape", "n_calls")])

elif mode == "repaired":
    rows, tests = compare_sets(read(f"{tag}r"), {**BASE, "n_calls": ["n_calls"], "shape": SHAPE})
    out.update(metrics=table(rows), differences=[bootstrap(tests, *PAIR), bootstrap(tests, "shape", "n_calls")])

elif mode == "seeds":
    allrows = []
    for seed in range(42, 47):
        rows, _ = compare_sets(read(tag), BASE, seed=seed); allrows += [dict(seed=seed, **r) for r in rows]
    m = pd.DataFrame(allrows).groupby(["seed", "features"]).pr_auc.mean().unstack()
    m["gap"] = m[PAIR[0]] - m[PAIR[1]]; print(m.round(4).to_string()); print(m.agg(["mean", "std"]).round(4).to_string())
    out.update(per_seed=m.reset_index().to_dict("records"), mean=m.mean().to_dict(), std=m.std().to_dict())

elif mode == "control":
    rows, _ = compare_sets(read(tag), BASE, shuffle=True)
    out["metrics"] = table(rows)

elif mode == "lead":
    df = read(tag).merge(pd.read_parquet(f"data/flags_{tag}.parquet"), on="traceid", validate="1:1"); rows = []
    for T in (10, 25, 50):
        cols = [f"t{T}_{c}" for c in ["calls", "depth", "services", "rpc", "stateful"]] + [SVC]
        for k, fit, te in time_folds(df):
            slow_all = te.y.sum()                              # every slow request, even those already finished at T
            keep = lambda d: d[(d.latency_ms > T) & (d.thr > T)]
            fit, te = keep(fit), keep(te); tr, va = split(fit)
            p = fit_predict(tr, va, te, cols, k); o = np.argsort(-p, kind="stable")
            for share in (0.01, 0.05):
                hit = te.iloc[o[:int(len(te) * share)]]; ok = hit[hit.y == 1]
                rows.append(dict(T=T, alerts=share, fold=k + 1, precision=hit.y.mean(), slow_caught=len(ok) / slow_all,
                                 median_ms_before_slow_threshold=(ok.thr - T).median(), median_ms_before_end=(ok.latency_ms - T).median()))
        print(f"T = {T} ms done", flush=True)
    out["metrics"] = table(rows, ("T", "alerts"))

elif mode == "recent":
    df = read(tag); files = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in tag.split("-")) + "]"
    con = duckdb.connect(config=dict(memory_limit="2500MB", temp_directory="data/tmp", preserve_insertion_order=False))
    con.execute(f"""CREATE TABLE m AS SELECT msname, CAST(timestamp AS BIGINT) // 60000 AS minute,
            avg(CAST(value AS DOUBLE)) FILTER (metric = 'providerRPC_RT') AS rt,
            sum(CAST(value AS DOUBLE)) FILTER (metric = 'providerRPC_MCR') AS rate
        FROM read_csv('MSRTQps/MSRTQps_0.csv', header=true, all_varchar=true)
        WHERE metric LIKE 'provider%' AND CAST(timestamp AS BIGINT) <= {int(df.ts.max())} GROUP BY ALL""")
    past = "OVER (PARTITION BY msname ORDER BY minute ROWS UNBOUNDED PRECEDING)"
    con.execute(f"""CREATE TABLE rel AS SELECT msname, minute + 1 AS minute, rt / nullif(avg(rt) {past}, 0) AS rt,
                    rate / nullif(avg(rate) {past}, 0) AS rate FROM m""")          # + 1: seen by the requests of the next minute
    con.execute(f"CREATE TABLE req AS SELECT traceid, ts // 60000 AS minute FROM 'data/requests_{tag}.parquet'")
    REC = ["rt_mean", "rt_max", "rate_mean", "rate_max", "covered"]
    x = con.execute(f"""WITH d AS (SELECT DISTINCT c.traceid, c.dm FROM read_csv({files}, header=true, all_varchar=true) c
                SEMI JOIN req USING (traceid) WHERE c.dm NOT IN ('', '(?)', 'UNKNOWN', 'NAN'))
        SELECT traceid, avg(rel.rt) AS rt_mean, max(rel.rt) AS rt_max, avg(rel.rate) AS rate_mean, max(rel.rate) AS rate_max,
               avg((rel.rt IS NOT NULL)::INT) AS covered
        FROM d JOIN req USING (traceid) LEFT JOIN rel ON rel.msname = d.dm AND rel.minute = req.minute GROUP BY 1""").df()
    con.close(); df = df.merge(x, on="traceid", how="left"); df = df[df.ts >= 60_000]     # no previous minute for the first one
    med = df.groupby("service").latency_ms.transform("median")
    out.update(requests=len(df), share_requests_with_some_value=float((df.covered > 0).mean()), mean_share_covered=float(df.covered.mean()),
               spearman_with_normalised_latency={c: float(df[c].corr(df.latency_ms / med, method="spearman")) for c in REC[:4]})
    print(json.dumps(out, indent=2))
    SETS = {"service": [SVC], "service + recent load": [SVC] + REC, "shape + service": SHAPE + [SVC],
            "shape + service + recent load": SHAPE + [SVC] + REC}
    rows, tests = compare_sets(df, SETS)
    small, q = [], []                                         # the same scores, on the smallest quarter of the requests
    for (k, _, te), (y, win, P) in zip(time_folds(df), tests):
        m = te.n_calls.values <= te.n_calls.quantile(0.25); small.append((y[m], win[m], {s: p[m] for s, p in P.items()}))
        q += [dict(features=s, **metrics(y[m], p[m])) for s, p in P.items()]
    pairs = [("shape + service + recent load", "shape + service"), ("service + recent load", "service")]
    out.update(metrics=table(rows), differences=[bootstrap(tests, *c) for c in pairs])
    print("smallest quarter of the requests:"); out.update(small_metrics=table(q), small_differences=[bootstrap(small, *c) for c in pairs])

elif mode == "periods":
    d = {t: read(t).sort_values(["ts", "traceid"]) for t in [tag] + others}
    codes = {s: i for i, s in enumerate(sorted(set().union(*[set(x.service) for x in d.values()])))}
    for x in d.values():                                       # slow = above the p95 of the service in its own period
        x[SVC] = x.service.map(codes); x["y"] = (x.latency_ms > x.groupby("service").latency_ms.transform(lambda v: v.quantile(0.95))).astype(int)
    test, rows, P = d[others[-1]], [], {}
    train = {"first period": [tag], "previous period": [others[-2]], "all previous periods": [tag] + others[:-1]}
    for name, tags in train.items():
        tr, va = split(pd.concat([d[t] for t in tags]))
        for s, c in BASE.items():
            P[f"{s}, {name}"] = p = fit_predict(tr, va, test, c, 0)
            rows.append(dict(training=name, features=s, training_requests=len(tr) + len(va), **metrics(test.y.values, p)))
    T = [(test.y.values, test.ts.values // 10_000, P)]
    out.update(test=others[-1], metrics=table(rows, ("training", "features")),
               differences=[bootstrap(T, f"{PAIR[0]}, {n}", f"{PAIR[1]}, {n}") for n in train]
               + [bootstrap(T, f"{PAIR[0]}, all previous periods", f"{PAIR[0]}, {n}") for n in list(train)[:2]])

Path(f"results/check_{mode}_{tag}.json").write_text(json.dumps(out, indent=2, default=float))
print(f"\n-> results/check_{mode}_{tag}.json")
