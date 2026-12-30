"""Extra experiments: does SHAPE add anything once we know the service and the request size?

A. fair baseline   : n_calls + service, against full shape + service
B. ablations       : full shape + service, minus one group of features
C. single features : which structural feature helps most (all with the service)?
D. partial graphs  : what is visible T ms after the start, on requests still running at T and whose
                     service threshold is above T (otherwise they are already known to be slow)
E. clean traces    : A again, on requests without rpcid conflict nor missing parent
F. Q1/Q2 again     : Spearman inside each service; slow rate at equal service AND equal size

Same time folds and training-only thresholds as train.py. For each fold, all feature sets try the
same hyper-parameters. Intervals: paired bootstrap over 10-second windows of the test blocks,
because requests that are close in time are not independent.

Usage: python experiments.py 0-1-2 [--q 0.95] [--min-train 0] [--search 5] [--only-partial]
       python experiments.py 0-1-2 --q 0.99 --min-train 1000      (reliable p99 thresholds)
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--q", type=float, default=0.95)
ap.add_argument("--min-train", type=int, default=0, help="min. training requests per service")
ap.add_argument("--only-partial", action="store_true", help="rerun D only, keep the other saved results")
ap.add_argument("--search", type=int, default=5); ap.add_argument("--boot", type=int, default=500)
a = ap.parse_args()
OUT = f"{a.tag}_p{round(a.q * 100)}" + (f"_min{a.min_train}" if a.min_train else "")
RES = Path("results"); RES.mkdir(exist_ok=True)
N_BLOCKS, CUTS, SVC = 6, [10, 25, 50], "service_id"

GROUPS = {"size": ["n_calls", "n_services", "n_rpc", "n_mq", "n_http", "n_user"],
          "width": ["max_fanout", "mean_fanout"], "depth": ["depth"],
          "stateful": ["n_mc", "n_db", "n_stateful"], "hot": ["n_hot_calls", "n_hot_services"],
          "missing names": ["frac_missing_name"]}
SHAPE = sum(GROUPS.values(), [])
EARLY = ["e_calls", "e_services", "e_rpc", "e_stateful", "e_mq", "e_http", "e_hot"]

df = pd.read_parquet(f"data/requests_{a.tag}.parquet").sort_values(["ts", "traceid"]).reset_index(drop=True)
df["block"] = np.arange(len(df)) * N_BLOCKS // len(df)
df[SVC] = df["service"].astype("category").cat.codes
flags = Path(f"data/flags_{a.tag}.parquet")
if flags.exists():
    df = df.merge(pd.read_parquet(flags), on="traceid", how="left", validate="1:1")
else:
    print("!! run check_data.py first to get experiments D and E")


def candidates(k):
    r = np.random.default_rng(100 + k)
    return [dict(learning_rate=r.choice([0.02, 0.05, 0.1]), num_leaves=int(r.choice([15, 31, 63])),
                 min_child_samples=int(r.choice([20, 50, 100])), subsample=r.choice([0.7, 0.9]),
                 colsample_bytree=r.choice([0.6, 0.8, 1.0]), reg_lambda=r.choice([0.0, 1.0, 5.0]))
            for _ in range(a.search)]


def fit_predict(tr, va, te, cols, k):
    best = (-1, None)
    for p in candidates(k):
        m = lgb.LGBMClassifier(n_estimators=1000, subsample_freq=1, random_state=42, verbose=-1, **p)
        m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], eval_metric="average_precision",
              categorical_feature=[SVC] if SVC in cols else "auto",
              callbacks=[lgb.early_stopping(50, verbose=False)])
        s = average_precision_score(va.y, m.predict_proba(va[cols])[:, 1])
        if s > best[0]:
            best = (s, m)
    pv, pt = best[1].predict_proba(va[cols])[:, 1], best[1].predict_proba(te[cols])[:, 1]
    pr, rc, th = precision_recall_curve(va.y, pv)
    return pt, th[np.argmax((2 * pr * rc / np.clip(pr + rc, 1e-9, None))[:-1])]


def folds(data):
    """Labels use the threshold of each service computed on the training blocks only."""
    for k in range(N_BLOCKS - 1):
        fit, te = data[data.block <= k].copy(), data[data.block == k + 1].copy()
        g = fit.groupby("service")["latency_ms"]
        thr = g.quantile(a.q)[g.size() >= max(a.min_train, 1)]
        for d in (fit, te):
            d["thr"] = d.service.map(thr); d["y"] = (d.latency_ms > d.thr).astype(int)
        yield k, fit[fit.service.isin(thr.index)], te[te.service.isin(thr.index)]


def run(data, sets, keep=lambda d: d):
    """-> table of metrics, and per-fold test predictions."""
    rows, preds = [], {s: [] for s in sets}
    for k, fit, te in folds(data):
        fit, te = keep(fit), keep(te)
        cut = int(len(fit) * 0.8); tr, va = fit.iloc[:cut], fit.iloc[cut:]
        if min(tr.y.sum(), va.y.sum(), te.y.sum()) < 10:
            print(f"   fold {k + 1} skipped (fewer than 10 slow requests)"); continue
        for s, cols in sets.items():
            p, th = fit_predict(tr, va, te, cols, k)
            top = np.argsort(-p, kind="stable")[:max(1, len(p) // 100)]
            y = te.y.values; hit = p >= th
            rows.append(dict(features=s, fold=k + 1, base_rate=y.mean(), pr_auc=average_precision_score(y, p),
                             roc_auc=roc_auc_score(y, p), prec_top1=y[top].mean(),
                             recall=hit[y == 1].mean(), precision=y[hit].mean() if hit.any() else np.nan))
            preds[s].append(pd.DataFrame(dict(y=y, p=p, service=te.service.values, win=te.ts.values // 10_000)))
        print(f"   fold {k + 1} done", flush=True)
    t = pd.DataFrame(rows)
    if t.empty:
        return t, preds
    m = t.groupby("features", sort=False).mean().drop(columns="fold")
    m.insert(2, "x_random", m.pr_auc / m.base_rate)
    return m, preds


def weighted_ap(d):
    """Function weights -> average precision (sorted once: fast enough for a bootstrap)."""
    o = np.argsort(-d.p.values, kind="stable"); y, p = d.y.values[o], d.p.values[o]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]         # ties share one threshold
    def f(w):
        w = w[o]; tp, n = np.cumsum(w * y)[ends], np.cumsum(w)[ends]
        return float((np.diff(np.r_[0, tp]) * tp / np.maximum(n, 1e-12)).sum() / max(tp[-1], 1e-12))
    return f


def compare(preds, s1, s2):
    """PR-AUC(s1) - PR-AUC(s2), mean over folds, with a 95 % interval."""
    rng = np.random.default_rng(0); point, boot = [], []
    for d1, d2 in zip(preds[s1], preds[s2]):
        f1, f2 = weighted_ap(d1), weighted_ap(d2)
        _, w = np.unique(d1.win.values, return_inverse=True); n = w.max() + 1
        point.append(f1(np.ones(len(w))) - f2(np.ones(len(w))))
        b = []
        for _ in range(a.boot):
            c = np.bincount(rng.integers(0, n, n), minlength=n)[w].astype(float)
            b.append(f1(c) - f2(c))
        boot.append(b)
    lo, hi = np.percentile(np.mean(boot, axis=0), [2.5, 97.5])
    r = dict(a=s1, b=s2, diff=float(np.mean(point)), lo=float(lo), hi=float(hi))
    print(f"   {s1}  minus  {s2}: {r['diff']:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    return r


def per_service(preds, s):
    """ROC-AUC inside each service (0.5 = random, whatever the slow rate), mean over folds."""
    r = [dict(service=v, auc=roc_auc_score(g.y, g.p)) for d in preds[s] for v, g in d.groupby("service")
         if 5 <= g.y.sum() < len(g)]
    if not r:
        return None
    x = pd.DataFrame(r).groupby("service").auc.mean()
    return dict(services=len(x), median=float(x.median()), q25=float(x.quantile(.25)),
                q75=float(x.quantile(.75)), share_above_0_6=float((x > 0.6).mean()))


def show(title, t):
    print(f"\n=== {title} ===\n{t.round(3).to_string()}\n", flush=True)
    out[title] = t.reset_index().to_dict("records")


out = dict(tag=a.tag, q=a.q, min_train=a.min_train, n=len(df))
if a.only_partial:
    out = json.loads((RES / f"experiments_{OUT}.json").read_text())
MAIN = {"n_calls": ["n_calls"], "service only": [SVC], "n_calls + service": ["n_calls", SVC],
        "shape": SHAPE, "shape + service": SHAPE + [SVC], "early tiers + service": EARLY + [SVC]}
ABL = {f"without {g}": [c for c in SHAPE if c not in cs] + [SVC] for g, cs in GROUPS.items()}
ONE = {f"{c} + service": [c, SVC] for c in ["depth", "max_fanout", "n_stateful", "n_hot_calls"]}

if not a.only_partial:
    print("A-C. feature sets")
    t, P = run(df, {**MAIN, **ABL, **ONE})
    show("A fair baseline", t.loc[list(MAIN)]); show("B ablations of shape + service", t.loc[list(ABL)])
    show("C single features", t.loc[list(ONE)])
    print("differences in PR-AUC, with 95 % intervals:")
    out["differences"] = [compare(P, *c) for c in [
        ("shape + service", "n_calls + service"), ("n_calls + service", "n_calls"), ("shape", "n_calls"),
        ("n_stateful + service", "depth + service"), ("n_hot_calls + service", "depth + service")]
        + [("shape + service", g) for g in ABL]]
    out["per_service_roc_auc"] = {s: per_service(P, s) for s in ["n_calls + service", "shape + service"]}
    print("\nROC-AUC inside each service:", json.dumps(out["per_service_roc_auc"], indent=2))

if flags.exists():
    varying = float((df.ts_span > 0).mean())
    out["share_varying_timestamps"] = varying
    print(f"\nD. partial graphs (timestamps vary inside {varying:.0%} of the requests)")
    if varying < 0.5:
        print("   !! timestamps are mostly constant inside a request: D is not usable with this trace")
    for T in CUTS:
        cols = [f"t{T}_{c}" for c in ["calls", "depth", "services", "rpc", "stateful"]]
        t, PT = run(df, {f"t{T}: service only": [SVC], f"t{T}: calls so far + service": [cols[0], SVC],
                         f"t{T}: shape so far + service": cols + [SVC]},
                    keep=lambda d, T=T: d[(d.latency_ms > T) & (d.thr > T)])
        if len(t):
            show(f"D after {T} ms, requests still running", t)
            out[f"D diff {T}"] = [compare(PT, f"t{T}: shape so far + service", f"t{T}: {b}")
                                  for b in ["service only", "calls so far + service"]]
            out[f"D requests {T}"] = int(((df.latency_ms > T) & (df.service_p95 > T)).sum())
    if a.only_partial:
        (RES / f"experiments_{OUT}.json").write_text(json.dumps(out, indent=2, default=float)); raise SystemExit
    clean = df[~(df.has_conflict.astype(bool) | df.has_missing_parent.astype(bool))]
    print(f"\nE. clean traces only: {len(clean)} requests ({len(clean) / len(df):.0%})")
    out["clean_requests"] = len(clean)
    t, PC = run(clean, {s: MAIN[s] for s in ["n_calls", "n_calls + service", "shape", "shape + service"]})
    if len(t):
        show("E clean traces", t)
        out["E diff"] = compare(PC, "shape + service", "n_calls + service")

print("\nF. Q1/Q2 inside services")
g = df.groupby("service"); rho = {}
for c in ["n_calls", "depth", "max_fanout", "n_stateful", "n_hot_calls"]:
    r = pd.Series([spearmanr(x[c], x.latency_ms)[0] for _, x in g if x[c].nunique() > 1])
    rho[c] = dict(services=len(r), median=float(r.median()), q25=float(r.quantile(.25)), q75=float(r.quantile(.75)))
print("Spearman inside each service:\n", pd.DataFrame(rho).T.round(3).to_string())
out["spearman_within_service"] = rho
# At equal service and equal number of calls, are wide / deep / stateful / hot graphs slower?
df["slow_q"] = (df.latency_ms > g.latency_ms.transform(lambda v: v.quantile(a.q))).astype(int)
strata = ["service", "n_calls"]; mh = {}
for c in ["max_fanout", "depth", "n_stateful", "n_hot_calls"]:
    d = df[strata + ["slow_q", c]].copy(); d["hi"] = d[c] > d.groupby(strata)[c].transform("median")
    n = d.groupby(strata).slow_q.transform("size")
    s = d.assign(A=d.hi & (d.slow_q == 1), B=d.hi & (d.slow_q == 0), C=~d.hi & (d.slow_q == 1),
                 D=~d.hi & (d.slow_q == 0)).groupby(strata)[["A", "B", "C", "D"]].sum()
    N = s.sum(axis=1); den = (s.B * s.C / N).sum()
    used = (s.A + s.B > 0) & (s.C + s.D > 0)
    if not den or not (s.A * s.D).sum():
        continue
    R, S, P, Q = s.A * s.D / N, s.B * s.C / N, (s.A + s.D) / N, (s.B + s.C) / N
    var = ((P * R).sum() / (2 * R.sum() ** 2) + (P * S + Q * R).sum() / (2 * R.sum() * S.sum())
           + (Q * S).sum() / (2 * S.sum() ** 2))                 # Robins-Breslow-Greenland
    o = R.sum() / S.sum(); e = np.exp(1.96 * np.sqrt(var))
    mh[c] = dict(odds_ratio=float(o), lo=float(o / e), hi=float(o * e),
                 requests_compared=int(N[used].sum()))
print("\nOdds of being slow, high vs. low value, at equal service and size (Mantel-Haenszel, 1 = no effect):\n",
      pd.DataFrame(mh).T.round(2).to_string())
out["odds_ratio_equal_size"] = mh

(RES / f"experiments_{OUT}.json").write_text(json.dumps(out, indent=2, default=float))
print(f"\n-> results/experiments_{OUT}.json")
