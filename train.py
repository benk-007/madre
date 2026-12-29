"""Étape 2 : peut-on prédire qu'une requête sera lente à partir de la FORME de son graphe d'appels ?

Entrée  : data/requests_<i>.parquet  (1 ligne = 1 requête, sortie de build_features.py)
Sortie  : results/metrics.json + figures/*.png
Usage   : ~/madre-venv/bin/python train.py 0-1-2 [0.95|0.99]

Idée :
  1. Découpage dans le TEMPS : début = apprentissage, fin = test (comme en vrai : on prédit le futur).
  2. Seuil « lent » (p95 de chaque service) recalculé sur l'apprentissage seulement (pas de fuite).
  3. Modèles comparés :
     - hasard           : PR-AUC = taux de lentes (~5 %)
     - baseline         : LightGBM sur n_calls seul
     - forme            : LightGBM sur toutes les variables de forme
     - forme + service  : idem + identité du service
  4. Mesures : PR-AUC (principale), ROC-AUC, F1 (seuil choisi sur la validation).
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

i = sys.argv[1] if len(sys.argv) > 1 else "0"
SLOW_Q = float(sys.argv[2]) if len(sys.argv) > 2 else 0.95   # p95 par défaut, p99 pour le test de solidité
SEED = 42
TAG = f"{i}_p{round(SLOW_Q * 100)}"
FIG, RES = Path("figures"), Path("results")
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

SHAPE = ["n_calls", "depth", "n_services", "max_fanout", "mean_fanout",
         "n_rpc", "n_mc", "n_db", "n_mq", "n_http", "n_user", "n_stateful",
         "n_hot_calls", "n_hot_services", "frac_missing_name"]

df = pd.read_parquet(f"data/requests_{i}.parquet").sort_values("ts").reset_index(drop=True)
df["service_id"] = df["service"].astype("category").cat.codes

# --- 1. découpage temporel 60 / 15 / 25 ---
n = len(df)
a, b = int(n * 0.60), int(n * 0.75)
part = np.array(["train"] * a + ["val"] * (b - a) + ["test"] * (n - b))
df["part"] = part

# --- 2. étiquette « lente » avec le p95 du service calculé sur train seulement ---
p95 = df[df.part == "train"].groupby("service")["latency_ms"].quantile(SLOW_Q)
df["p95_train"] = df["service"].map(p95)
df = df[df["p95_train"].notna()].copy()          # services absents du train : on les retire
df["y"] = (df["latency_ms"] > df["p95_train"]).astype(int)
tr, va, te = (df[df.part == p] for p in ("train", "val", "test"))
print(f"requêtes : train {len(tr)}  val {len(va)}  test {len(te)}")
print(f"taux de lentes : train {tr.y.mean():.3f}  val {va.y.mean():.3f}  test {te.y.mean():.3f}")

# --- 3. modèles ---
params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              random_state=SEED, verbose=-1)

def fit_eval(name, cols, cat=None):
    m = lgb.LGBMClassifier(**params)
    m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], eval_metric="average_precision",
          categorical_feature=cat or "auto",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    pv, pt = m.predict_proba(va[cols])[:, 1], m.predict_proba(te[cols])[:, 1]
    # seuil qui maximise F1 sur la validation, appliqué tel quel au test
    pr, rc, th = precision_recall_curve(va.y, pv)
    f1s = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    thr = th[np.argmax(f1s[:-1])]
    yhat = (pt >= thr).astype(int)
    r = dict(model=name, pr_auc=average_precision_score(te.y, pt), roc_auc=roc_auc_score(te.y, pt),
             f1=f1_score(te.y, yhat), precision=float((te.y[yhat == 1]).mean()) if yhat.sum() else 0.0,
             recall=float(yhat[te.y.values == 1].mean()), threshold=float(thr), n_trees=m.best_iteration_)
    print(f"{name:16s} PR-AUC {r['pr_auc']:.3f}  ROC-AUC {r['roc_auc']:.3f}  F1 {r['f1']:.3f}"
          f"  (P {r['precision']:.2f} / R {r['recall']:.2f})")
    return m, pt, r

results = [dict(model="hasard", pr_auc=float(te.y.mean()), roc_auc=0.5, f1=None)]
print(f"{'hasard':16s} PR-AUC {te.y.mean():.3f}")
models, preds = {}, {}
for name, cols, cat in [("baseline n_calls", ["n_calls"], None),
                        ("forme", SHAPE, None),
                        ("forme + service", SHAPE + ["service_id"], ["service_id"])]:
    models[name], preds[name], r = fit_eval(name, cols, cat)
    results.append(r)

# --- 4. figures ---
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

# 4a. courbes précision-rappel
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for name, pt in preds.items():
    pr, rc, _ = precision_recall_curve(te.y, pt)
    ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(te.y, pt):.2f})")
ax.axhline(te.y.mean(), ls="--", c="grey", lw=0.8, label=f"hasard ({te.y.mean():.2f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=6); fig.tight_layout()
fig.savefig(FIG / f"pr_curves_{TAG}.png"); plt.close(fig)

# 4b. importance des variables (gain) du modèle « forme »
m = models["forme"]
imp = pd.Series(m.booster_.feature_importance("gain"), index=SHAPE)
imp = (imp / imp.sum()).sort_values()
fig, ax = plt.subplots(figsize=(3.4, 2.8))
imp.plot.barh(ax=ax, color="#1F3864"); ax.set_xlabel("Share of total gain")
fig.tight_layout(); fig.savefig(FIG / f"feature_importance_{TAG}.png"); plt.close(fig)

# 4c. taux de lentes selon la taille et la profondeur (toutes les données)
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.2), sharey=True)
q = pd.qcut(df["n_calls"], 10, duplicates="drop")
df.groupby(q, observed=True)["y"].mean().mul(100).plot(ax=axs[0], marker="o", ms=3)
axs[0].set_xlabel("n_calls (decile)"); axs[0].set_ylabel("% slow"); axs[0].set_xticklabels([])
g = df.groupby(df["depth"].clip(upper=12))["y"].agg(["mean", "size"])
g = g[g["size"] >= 100]                           # on cache les profondeurs trop rares (ex. 5 requêtes à 0)
g["mean"].mul(100).plot(ax=axs[1], marker="o", ms=3)
axs[1].set_xlabel("depth")
fig.tight_layout(); fig.savefig(FIG / f"slow_rate_vs_shape_{TAG}.png"); plt.close(fig)

out = dict(file=i, n=dict(train=len(tr), val=len(va), test=len(te)),
           slow_rate=dict(train=tr.y.mean(), val=va.y.mean(), test=te.y.mean()),
           results=results, importance=imp.sort_values(ascending=False).round(4).to_dict())
(RES / f"metrics_{TAG}.json").write_text(json.dumps(out, indent=2, default=float))
print("\nimportance (gain, modèle forme) :")
print(imp.sort_values(ascending=False).round(3).to_string())
print(f"\nfigures -> {FIG}/   métriques -> {RES}/metrics_{TAG}.json")
