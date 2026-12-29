"""Shared by load_and_time.py and more_checks.py: feature lists, tuned LightGBM, metrics, bootstrap."""
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
N_BLOCKS, N_SEARCH, N_BOOT, SVC = 6, 5, 500, "service_id"
SHAPE = ["n_calls", "depth", "n_services", "max_fanout", "mean_fanout", "n_rpc", "n_mc", "n_db",
         "n_mq", "n_http", "n_user", "n_stateful", "n_hot_calls", "n_hot_services", "frac_missing_name"]


def tuned_lgbm(Xtr, ytr, Xva, yva, Xte, cat, k, seed=42):
    """Small random search on the validation part; every feature set of a fold tries the same candidates."""
    r, best = np.random.default_rng(100 + k + (seed - 42) * 1000), (-1, None)
    for _ in range(N_SEARCH):
        p = dict(learning_rate=r.choice([0.02, 0.05, 0.1]), num_leaves=int(r.choice([15, 31, 63])),
                 min_child_samples=int(r.choice([20, 50, 100])), subsample=r.choice([0.7, 0.9]),
                 colsample_bytree=r.choice([0.6, 0.8, 1.0]), reg_lambda=r.choice([0.0, 1.0, 5.0]))
        m = lgb.LGBMClassifier(n_estimators=1000, subsample_freq=1, random_state=seed, verbose=-1, **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision", categorical_feature=cat,
              callbacks=[lgb.early_stopping(50, verbose=False)])
        s = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        if s > best[0]:
            best = (s, m)
    return best[1].predict_proba(Xte)[:, 1]


def fit_predict(tr, va, te, cols, k, seed=42):
    return tuned_lgbm(tr[cols], tr.y, va[cols], va.y, te[cols], [SVC] if SVC in cols else "auto", k, seed)


def split(fit):
    """Last 20 % of the training time = validation."""
    cut = int(len(fit) * 0.8)
    return fit.iloc[:cut], fit.iloc[cut:]


def time_folds(df, q=0.95):
    """Expanding window; the slow threshold of each service comes from the training blocks only."""
    df = df.sort_values(["ts", "traceid"]).reset_index(drop=True)
    df[SVC] = df["service"].astype("category").cat.codes
    block = np.arange(len(df)) * N_BLOCKS // len(df)
    for k in range(N_BLOCKS - 1):
        fit, te = df[block <= k].copy(), df[block == k + 1].copy()
        thr = fit.groupby("service").latency_ms.quantile(q)
        te = te[te.service.isin(thr.index)]
        for d in (fit, te):
            d["thr"] = d.service.map(thr); d["y"] = (d.latency_ms > d.thr).astype(int)
        yield k, fit, te


def metrics(y, p):
    """calib_error: mean gap between predicted and observed slow rate, over 10 groups of equal size."""
    top = np.argsort(-p, kind="stable")[:max(1, len(p) // 100)]
    calib = np.mean([abs(p[g].mean() - y[g].mean()) for g in np.array_split(np.argsort(p, kind="stable"), 10)])
    return dict(base_rate=y.mean(), pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                prec_top1=y[top].mean(), calib_error=calib)


def bootstrap(tests, a, b):
    """PR-AUC(a) - PR-AUC(b), mean over the test sets, with a 95 % interval (10-second windows)."""
    rng = np.random.default_rng(0); point, boot = [], []
    for y, win, P in tests:
        _, w = np.unique(win, return_inverse=True); n = w.max() + 1
        ap = lambda s, c=None: average_precision_score(y, P[s], sample_weight=c)
        point.append(ap(a) - ap(b))
        boot.append([ap(a, c) - ap(b, c) for c in
                     (np.bincount(rng.integers(0, n, n), minlength=n)[w].astype(float) for _ in range(N_BOOT))])
    lo, hi = np.percentile(np.mean(boot, axis=0), [2.5, 97.5])
    print(f"{a}  minus  {b}: {np.mean(point):+.4f}  [{lo:+.4f}, {hi:+.4f}]   per test set: {np.round(point, 3)}")
    return dict(a=a, b=b, diff=float(np.mean(point)), lo=float(lo), hi=float(hi), per_test=[float(v) for v in point])
