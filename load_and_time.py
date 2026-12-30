"""Two checks of the limitations: machine load, and another hour of the day.

G. load        : average CPU of the called microservices (MSResource, one value per container and
                 per minute) at the start of the request. Does it add anything to the shape?
                 MSResource covers one cluster only, so we first measure how many calls it covers.
H. other hour  : train on the first period, test on a later one (2 to 10 hours later).

Same models, folds and training-only thresholds as train.py; intervals are a paired bootstrap over
10-second windows of the test blocks.

Usage: python load_and_time.py cpu   0-1-2
       python load_and_time.py hours 0-1-2 72-73-74
"""
import json, sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from common import N_BLOCKS, SHAPE, SVC, bootstrap, fit_predict, metrics, split

mode, tag = sys.argv[1], sys.argv[2]
RES = Path("results"); RES.mkdir(exist_ok=True)
CPU = ["cpu_mean", "cpu_max", "cpu_covered"]
# cpu_mean also reveals WHICH microservices were called (some are always busy). The relative load
# compares each microservice with its own past average, so only the load itself is left.
REL = ["cpu_rel_mean", "cpu_rel_max"]

df = pd.read_parquet(f"data/requests_{tag}.parquet").sort_values(["ts", "traceid"]).reset_index(drop=True)
out = dict(tag=tag)

if mode == "cpu":
    ids = tag.split("-")
    src = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in ids) + "]"
    con = duckdb.connect(); con.execute("SET memory_limit='3GB'"); con.execute("SET preserve_insertion_order=false")
    # one value per microservice and per minute, only for the minutes of our requests
    con.execute(f"""CREATE TABLE cpu AS
        SELECT msname, CAST(timestamp AS BIGINT) // 60000 AS minute, avg(CAST({{c}} AS DOUBLE)) AS cpu
        FROM read_csv('MSResource/MSResource_0.csv', header=true, all_varchar=true)
        WHERE CAST(timestamp AS BIGINT) <= {int(df.ts.max())} GROUP BY ALL""".format(
        c=[c for c in pd.read_csv("MSResource/MSResource_0.csv", nrows=1).columns if "cpu" in c][0]))
    con.execute("""CREATE TABLE load AS SELECT *, cpu / nullif(avg(cpu) OVER (PARTITION BY msname ORDER BY minute
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 0) AS rel FROM cpu""")
    con.execute(f"CREATE TABLE req AS SELECT traceid, ts // 60000 AS minute FROM 'data/requests_{tag}.parquet'")
    # load at the START of the request: same minute for all its calls, so nothing comes from the future
    load = con.execute(f"""
        WITH d AS (SELECT DISTINCT c.traceid, c.dm FROM read_csv({src}, header=true, all_varchar=true) c
                   SEMI JOIN req USING (traceid) WHERE c.dm NOT IN ('', '(?)', 'UNKNOWN', 'NAN'))
        SELECT d.traceid, avg(cpu.cpu) AS cpu_mean, max(cpu.cpu) AS cpu_max, avg((cpu.cpu IS NOT NULL)::INT) AS cpu_covered,
               avg(cpu.rel) AS cpu_rel_mean, max(cpu.rel) AS cpu_rel_max
        FROM d JOIN req USING (traceid) LEFT JOIN load AS cpu ON cpu.msname = d.dm AND cpu.minute = req.minute
        GROUP BY d.traceid""").df()
    df = df.merge(load, on="traceid", how="left"); df["cpu_covered"] = df.cpu_covered.fillna(0)
    out.update(requests=len(df), microservices_in_table=con.execute("SELECT count(DISTINCT msname) FROM cpu").fetchone()[0],
               minutes=con.execute("SELECT count(DISTINCT minute) FROM cpu").fetchone()[0],
               share_requests_with_some_cpu=float(df.cpu_mean.notna().mean()),
               mean_share_of_microservices_covered=float(df.cpu_covered.mean()))
    print(json.dumps(out, indent=2))
    df = df[df.cpu_mean.notna()].reset_index(drop=True)      # compare on the requests where CPU is known
    df[SVC] = df["service"].astype("category").cat.codes
    df["block"] = np.arange(len(df)) * N_BLOCKS // len(df)
    SETS = {"service": [SVC], "service + cpu": [SVC] + CPU, "service + relative cpu": [SVC] + REL, "n_calls + service": ["n_calls", SVC],
            "shape + service": SHAPE + [SVC], "shape + service + cpu": SHAPE + [SVC] + CPU + REL}
    rows, tests = [], []
    for k in range(N_BLOCKS - 1):
        fit, te = df[df.block <= k].copy(), df[df.block == k + 1].copy()
        thr = fit.groupby("service").latency_ms.quantile(0.95)
        te = te[te.service.isin(thr.index)]
        for d in (fit, te):
            d["y"] = (d.latency_ms > d.service.map(thr)).astype(int)
        tr, va = split(fit)
        P = {s: fit_predict(tr, va, te, c, k) for s, c in SETS.items()}
        rows += [dict(features=s, fold=k + 1, **metrics(te.y.values, p)) for s, p in P.items()]
        tests.append((te.y.values, te.ts.values // 10_000, P)); print(f"fold {k + 1} done", flush=True)
    pairs = [("shape + service + cpu", "shape + service"), ("service + cpu", "service"), ("service + relative cpu", "service"),
             ("shape + service", "service + cpu"), ("shape + service", "n_calls + service")]
    # Q1-like view: is a request slower than usual for its service when its microservices are busier?
    med = df.groupby("service").latency_ms.transform("median")
    for c in ["cpu_max", "cpu_rel_max"]:
        out[f"spearman_{c}_vs_normalised_latency"] = float(df[c].corr(df.latency_ms / med, method="spearman"))
        print(c, "vs normalised latency: Spearman", round(out[f"spearman_{c}_vs_normalised_latency"], 3))
    name = f"cpu_{tag}"

elif mode == "hours":
    tag2 = sys.argv[3]
    late = pd.read_parquet(f"data/requests_{tag2}.parquet").sort_values(["ts", "traceid"]).reset_index(drop=True)
    thr, thr2 = df.groupby("service").latency_ms.quantile(0.95), late.groupby("service").latency_ms.quantile(0.95)
    common = thr.index.intersection(thr2.index); codes = pd.Series(range(len(thr)), index=thr.index)
    df[SVC] = df.service.map(codes); df["y"] = (df.latency_ms > df.service.map(thr)).astype(int)
    out.update(test_tag=tag2, hours_between=float((late.ts.min() - df.ts.min()) / 3.6e6), test_requests=len(late),
               share_test_requests_in_known_services=float(late.service.isin(common).mean()))
    late = late[late.service.isin(common)].copy(); late[SVC] = late.service.map(codes)
    print(json.dumps(out, indent=2))
    tr, va = split(df)
    SETS = {"n_calls": ["n_calls"], "n_calls + service": ["n_calls", SVC], "shape": SHAPE, "shape + service": SHAPE + [SVC]}
    P = {s: fit_predict(tr, va, late, c, 0) for s, c in SETS.items()}
    rows, tests = [], []
    for label, t in [("threshold of the first period", thr), ("threshold of the test period", thr2)]:
        y = (late.latency_ms > late.service.map(t)).astype(int).values
        rows += [dict(features=s, label=label, **metrics(y, p)) for s, p in P.items()]
        tests.append((y, late.ts.values // 10_000, P))
    pairs = [("shape + service", "n_calls + service"), ("shape", "n_calls")]
    name = f"hours_{tag}_to_{tag2}"

t = pd.DataFrame(rows)
keys = ["features"] if mode == "cpu" else ["label", "features"]
m = t.drop(columns=["fold"], errors="ignore").groupby(keys, sort=False).mean()
print("\n", m.round(3).to_string(), "\n")
out["metrics"] = m.reset_index().to_dict("records")
if mode == "cpu":
    out["differences"] = [bootstrap(tests, *p) for p in pairs]
else:                                   # one interval per definition of "slow"
    out["differences"] = {lab: [bootstrap([x], *p) for p in pairs] for lab, x in zip(["first", "test"], tests)}
(RES / f"{name}.json").write_text(json.dumps(out, indent=2, default=float))
print(f"\n-> results/{name}.json")
