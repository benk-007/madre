"""Step 2: can we predict that a request will be slow from the SHAPE of its call graph?

Input  : data/requests_<tag>.parquet  (1 row = 1 request, output of build_features.py)
Output : results/cv_<tag>_p<q>.csv / .json + figures/*_<tag>_p<q>.png
Usage  : ~/madre-venv/bin/python train.py 0-1-2 [0.95|0.99] [clean]
         "clean" drops the requests with merged rpcids found by trace_quality.py

Method
  1. Time-based cross-validation (expanding window): the data are cut in 6 blocks of
     equal size in time order; fold k trains on blocks 0..k and tests on block k+1
     (5 folds). We never use the future to predict the past.
  2. Inside each fold, the last 20 % of the training part is a validation set used for
     early stopping, hyper-parameter search and the F1 decision threshold.
  3. The "slow" threshold (p95 of each service) is computed on the training part only.
  4. Feature sets    : n_calls only (baseline) | early (first 2 tiers)
                       | full shape | n_calls + service id | full shape + service id
     Models          : logistic regression | random forest | LightGBM (random search)
  5. Metrics         : PR-AUC (main), ROC-AUC, F1, precision of the top 1 % alerts.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1] if len(sys.argv) > 1 else "0-1-2"
Q = float(sys.argv[2]) if len(sys.argv) > 2 else 0.95
CLEAN = len(sys.argv) > 3 and sys.argv[3] == "clean"
OUT = f"{tag}_p{round(Q * 100)}" + ("_clean" if CLEAN else "")
SEED, N_BLOCKS, N_SEARCH = 42, 6, 10
FIG, RES = Path("figures"), Path("results"); FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)

SHAPE = ["n_calls", "depth", "n_services", "max_fanout", "mean_fanout", "n_rpc", "n_mc", "n_db",
         "n_mq", "n_http", "n_user", "n_stateful", "n_hot_calls", "n_hot_services", "frac_missing_name"]
EARLY = ["e_calls", "e_services", "e_rpc", "e_stateful", "e_mq", "e_http", "e_hot"]
FEATURE_SETS = {"baseline (n_calls)": ["n_calls"], "early (2 first tiers)": EARLY,
                "full shape": SHAPE, "n_calls + service": ["n_calls", "service_id"],
                "full shape + service": SHAPE + ["service_id"]}
# "slow" is defined per service, so a fair baseline must also know the service:
# 50 calls can be normal for one service and huge for another.
LABELS = ["n_calls", "early", "shape", "n_calls+svc", "shape+svc"]

df = pd.read_parquet(f"data/requests_{tag}.parquet")
if CLEAN:
    bad = pd.read_parquet(f"data/conflict_traces_{tag}.parquet").traceid
    df = df[~df.traceid.isin(bad)]
    print(f"clean mode: {len(df)} requests left")
df = df.sort_values("ts").reset_index(drop=True)
df["service_id"] = df["service"].astype("category").cat.codes
df["block"] = np.arange(len(df)) * N_BLOCKS // len(df)


# ---------------------------------------------------------------- models
def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))

def forest():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_samples=0.5,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)

LGB_BASE = dict(n_estimators=1000, subsample_freq=1, random_state=SEED, verbose=-1)

def lgb_search(Xtr, ytr, Xva, yva, cat):
    """Random search of LightGBM hyper-parameters, chosen on the validation PR-AUC."""
    best = None
    for _ in range(N_SEARCH):
        p = dict(learning_rate=rng.choice([0.02, 0.05, 0.1]), num_leaves=int(rng.choice([15, 31, 63])),
                 min_child_samples=int(rng.choice([20, 50, 100])), subsample=rng.choice([0.7, 0.9]),
                 colsample_bytree=rng.choice([0.6, 0.8, 1.0]), reg_lambda=rng.choice([0.0, 1.0, 5.0]))
        m = lgb.LGBMClassifier(**LGB_BASE, **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
              categorical_feature=cat, callbacks=[lgb.early_stopping(50, verbose=False)])
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        if best is None or ap > best[0]:
            best = (ap, m, p)
    return best[1], best[2]


def scores(y, p_test, y_val, p_val):
    pr, rc, th = precision_recall_curve(y_val, p_val)          # F1 threshold chosen on validation
    thr = th[np.argmax((2 * pr * rc / np.clip(pr + rc, 1e-9, None))[:-1])]
    k = max(1, int(0.01 * len(p_test)))                          # top 1 % alerts
    top = np.argsort(-p_test)[:k]
    return dict(pr_auc=average_precision_score(y, p_test), roc_auc=roc_auc_score(y, p_test),
                f1=f1_score(y, p_test >= thr), prec_top1=float(y[top].mean()))


# ---------------------------------------------------------------- cross-validation
rows, last = [], {}
for k in range(N_BLOCKS - 1):
    fit, te = df[df.block <= k].copy(), df[df.block == k + 1].copy()
    p95 = fit.groupby("service")["latency_ms"].quantile(Q)            # threshold from the past only
    for d in (fit, te):
        d["thr"] = d["service"].map(p95)
    fit, te = fit[fit.thr.notna()], te[te.thr.notna()]
    fit["y"], te["y"] = (fit.latency_ms > fit.thr).astype(int), (te.latency_ms > te.thr).astype(int)
    cut = int(len(fit) * 0.8)
    tr, va = fit.iloc[:cut], fit.iloc[cut:]
    print(f"fold {k + 1}: train {len(tr):6d}  val {len(va):6d}  test {len(te):6d}  slow(test) {te.y.mean():.3f}")
    rows.append(dict(fold=k + 1, features="random", model="-", pr_auc=te.y.mean(), roc_auc=0.5,
                     f1=np.nan, prec_top1=te.y.mean()))

    for fs, cols in FEATURE_SETS.items():
        cat = ["service_id"] if "service_id" in cols else "auto"
        for name in ["logistic regression", "random forest", "LightGBM (tuned)"]:
            if name == "LightGBM (tuned)":
                m, params = lgb_search(tr[cols], tr.y, va[cols], va.y, cat)
            else:
                if "service_id" in cols:          # service id is a category, only LightGBM uses it
                    continue
                X = np.log1p(tr[cols]) if name == "logistic regression" else tr[cols]
                m = (logreg() if name == "logistic regression" else forest()).fit(X, tr.y)
                params = {}
            tf = (lambda X: np.log1p(X)) if name == "logistic regression" else (lambda X: X)
            pv, pt = m.predict_proba(tf(va[cols]))[:, 1], m.predict_proba(tf(te[cols]))[:, 1]
            r = dict(fold=k + 1, features=fs, model=name, **scores(te.y.values, pt, va.y.values, pv))
            rows.append(r)
            if k == N_BLOCKS - 2:
                last[(fs, name)] = (te.y.values, pt, m, cols, params)

res = pd.DataFrame(rows)
res.to_csv(RES / f"cv_{OUT}.csv", index=False)
summ = res.groupby(["features", "model"], sort=False)[["pr_auc", "roc_auc", "f1", "prec_top1"]].agg(["mean", "std"])
print("\n=== mean ± std over the 5 time folds ===")
for (fs, mo), r in summ.iterrows():
    print(f"{fs:22s} {mo:20s} PR-AUC {r.pr_auc['mean']:.3f}±{r.pr_auc['std']:.3f}  "
          f"ROC-AUC {r.roc_auc['mean']:.3f}  F1 {r.f1['mean']:.3f}  P@top1% {r.prec_top1['mean']:.3f}")

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "figure.dpi": 150})

# (a) PR-AUC per feature set and model (mean ± std over folds)
s = res[res.features != "random"].groupby(["features", "model"], sort=False)["pr_auc"].agg(["mean", "std"]).reset_index()
models = ["logistic regression", "random forest", "LightGBM (tuned)"]
fig, ax = plt.subplots(figsize=(3.8, 2.4))
x = np.arange(len(FEATURE_SETS)); w = 0.27
for j, mo in enumerate(models):
    sub = s[s.model == mo].set_index("features").reindex(FEATURE_SETS.keys())
    ax.bar(x + (j - 1) * w, sub["mean"], w, yerr=sub["std"], capsize=2, label=mo)
ax.axhline(res[res.features == "random"].pr_auc.mean(), ls="--", c="grey", lw=0.8, label="random")
ax.set_xticks(x, LABELS, rotation=20, ha="right"); ax.set_ylabel("PR-AUC (5 time folds)")
ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(FIG / f"pr_auc_models_{OUT}.png"); plt.close(fig)

# (b) PR curves of LightGBM on the last fold
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for fs in FEATURE_SETS:
    y, pt, *_ = last[(fs, "LightGBM (tuned)")]
    pr, rc, _ = precision_recall_curve(y, pt)
    ax.plot(rc, pr, label=f"{fs} (AP={average_precision_score(y, pt):.2f})")
ax.axhline(y.mean(), ls="--", c="grey", lw=0.8, label=f"random ({y.mean():.2f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(FIG / f"pr_curves_{OUT}.png"); plt.close(fig)

# (c) feature importance (gain) of LightGBM on full shape, last fold
_, _, m, cols, params = last[("full shape", "LightGBM (tuned)")]
imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
imp = (imp / imp.sum()).sort_values()
fig, ax = plt.subplots(figsize=(3.4, 2.8))
imp.plot.barh(ax=ax, color="#1F3864"); ax.set_xlabel("Share of total gain")
fig.tight_layout(); fig.savefig(FIG / f"feature_importance_{OUT}.png"); plt.close(fig)

# (d) slow rate vs size and depth (whole data, label with the global p95 of each service)
y_all = (df.latency_ms > df.groupby("service")["latency_ms"].transform(lambda v: v.quantile(Q))).astype(int)
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.2), sharey=True)
y_all.groupby(pd.qcut(df["n_calls"], 10, duplicates="drop"), observed=True).mean().mul(100).plot(ax=axs[0], marker="o", ms=3)
axs[0].set_xlabel("n_calls (decile)"); axs[0].set_ylabel("% slow"); axs[0].set_xticklabels([])
g = y_all.groupby(df["depth"].clip(upper=12)).agg(["mean", "size"]); g = g[g["size"] >= 100]
g["mean"].mul(100).plot(ax=axs[1], marker="o", ms=3); axs[1].set_xlabel("depth")
fig.tight_layout(); fig.savefig(FIG / f"slow_rate_vs_shape_{OUT}.png"); plt.close(fig)

summ.columns = [f"{a}_{b}" for a, b in summ.columns]
(RES / f"cv_{OUT}.json").write_text(json.dumps(dict(
    tag=tag, slow_quantile=Q, n_requests=len(df), folds=N_BLOCKS - 1,
    summary=summ.reset_index().to_dict("records"),
    lgb_params_last_fold_shape=params,
    importance_last_fold_shape=imp.sort_values(ascending=False).round(4).to_dict()), indent=2, default=float))
print(f"\n-> {RES}/cv_{OUT}.csv/.json and figures/*_{OUT}.png")
