"""Error analysis: which slow requests does the shape model catch, and which does it miss?

We retrain LightGBM on the full shape with the hyper-parameters chosen by train.py on
the last fold (train = blocks 0-4, test = block 5), and look at its errors by request
size and by service.

Usage: python errors.py 0-1-2
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1] if len(sys.argv) > 1 else "0-1-2"
FIG, RES = Path("figures"), Path("results")
SHAPE = ["n_calls", "depth", "n_services", "max_fanout", "mean_fanout", "n_rpc", "n_mc", "n_db",
         "n_mq", "n_http", "n_user", "n_stateful", "n_hot_calls", "n_hot_services", "frac_missing_name"]
params = json.loads((RES / f"cv_{tag}_p95.json").read_text())["lgb_params_last_fold_shape"]

df = pd.read_parquet(f"data/requests_{tag}.parquet").sort_values("ts").reset_index(drop=True)
df["block"] = np.arange(len(df)) * 6 // len(df)
fit, te = df[df.block <= 4].copy(), df[df.block == 5].copy()
p95 = fit.groupby("service")["latency_ms"].quantile(0.95)
for d in (fit, te):
    d["y"] = (d.latency_ms > d.service.map(p95)).astype(int)
te = te[te.service.isin(p95.index)]
cut = int(len(fit) * 0.8)
tr, va = fit.iloc[:cut], fit.iloc[cut:]

m = lgb.LGBMClassifier(n_estimators=1000, subsample_freq=1, random_state=42, verbose=-1, **params)
m.fit(tr[SHAPE], tr.y, eval_set=[(va[SHAPE], va.y)], eval_metric="average_precision",
      callbacks=[lgb.early_stopping(50, verbose=False)])
pv = m.predict_proba(va[SHAPE])[:, 1]
pr, rc, th = precision_recall_curve(va.y, pv)
thr = th[np.argmax((2 * pr * rc / np.clip(pr + rc, 1e-9, None))[:-1])]
te["score"] = m.predict_proba(te[SHAPE])[:, 1]
te["pred"] = (te.score >= thr).astype(int)
print(f"test: {len(te)} requests, {te.y.sum()} slow, PR-AUC {average_precision_score(te.y, te.score):.3f}")

# ---------- 1. errors by request size ----------
te["size"] = pd.qcut(te.n_calls, 4, labels=["Q1 small", "Q2", "Q3", "Q4 large"])
by_size = te.groupby("size", observed=True).apply(lambda g: pd.Series({
    "requests": len(g), "slow_rate": g.y.mean(),
    "recall": g.loc[g.y == 1, "pred"].mean(),
    "precision": g.loc[g.pred == 1, "y"].mean() if g.pred.sum() else np.nan,
    "pr_auc": average_precision_score(g.y, g.score) if g.y.sum() else np.nan}))
print("\nby request size (quartiles of n_calls):\n", by_size.round(3).to_string())

# ---------- 2. how much of the slowness the model misses ----------
fn, tp = te[(te.y == 1) & (te.pred == 0)], te[(te.y == 1) & (te.pred == 1)]
print(f"\nslow requests caught: {len(tp)}  missed: {len(fn)}")
print(f"median n_calls  caught {tp.n_calls.median():.0f}  missed {fn.n_calls.median():.0f}  "
      f"normal {te[te.y == 0].n_calls.median():.0f}")

# ---------- 3. by service (10 largest services in the test block) ----------
top = te.service.value_counts().head(10).index
by_svc = te[te.service.isin(top)].groupby("service").apply(lambda g: pd.Series({
    "requests": len(g), "slow": int(g.y.sum()),
    "pr_auc": average_precision_score(g.y, g.score) if g.y.sum() else np.nan,
    "random": g.y.mean()}))
by_svc["lift"] = by_svc.pr_auc / by_svc.random
by_svc.index = [f"S{i + 1}" for i in range(len(by_svc))]   # service ids are anonymised hashes
print("\n10 largest services:\n", by_svc.round(3).to_string())
print(f"services where the model beats random by 2x or more: {(by_svc.lift >= 2).sum()} / {len(by_svc)}")

# ---------- figure ----------
plt.rcParams.update({"font.size": 8, "figure.dpi": 150})
fig, axs = plt.subplots(1, 2, figsize=(6, 2.2))
by_size[["recall", "precision"]].plot.bar(ax=axs[0], rot=0, color=["#1F3864", "#C0392B"])
axs[0].set_xlabel("request size (n_calls quartile)"); axs[0].set_ylim(0, 1)
axs[1].bar(by_svc.index, by_svc.lift, color="#1F3864"); axs[1].axhline(1, ls="--", c="grey", lw=0.8)
axs[1].set_ylabel("PR-AUC / random"); axs[1].set_xlabel("10 largest services")
fig.tight_layout(); fig.savefig(FIG / f"errors_{tag}.png"); plt.close(fig)

(RES / f"errors_{tag}.json").write_text(json.dumps(dict(
    by_size=by_size.round(4).reset_index().to_dict("records"),
    caught=len(tp), missed=len(fn),
    median_calls=dict(caught=float(tp.n_calls.median()), missed=float(fn.n_calls.median()),
                      normal=float(te[te.y == 0].n_calls.median())),
    by_service=by_svc.round(4).reset_index().to_dict("records")), indent=2, default=float))
print(f"\n-> {FIG}/errors_{tag}.png, {RES}/errors_{tag}.json")
