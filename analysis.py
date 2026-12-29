"""Step 3: answers to questions Q1 and Q2 of the project proposal.

Q1: is the structure of the graph (size, depth, width) related to latency?
    -> Spearman correlation between each feature and the latency NORMALISED by service
       (latency / median of the service), to compare very different services.
Q2: do shared (hot) or stateful (Memcached, databases) microservices appear more in slow requests?
    -> slow vs. normal means + Mann-Whitney test
    -> "lift" of each microservice: P(present | slow) / P(present | normal)

Usage: python analysis.py 0-1-2   (output of build_features.py 0 1 2)
"""
import json, sys
from pathlib import Path
import duckdb
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1] if len(sys.argv) > 1 else "0"
files = tag.split("-")
FIG, RES = Path("figures"), Path("results"); FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
df = pd.read_parquet(f"data/requests_{tag}.parquet")
df["lat_norm"] = df["latency_ms"] / df.groupby("service")["latency_ms"].transform("median")
df["frac_stateful"] = df["n_stateful"] / df["n_calls"]
df["frac_hot"] = df["n_hot_calls"] / df["n_calls"]
print(f"{len(df)} requests, {df.service.nunique()} services, {df.slow.mean():.1%} slow")

# ---------- Q1 ----------
q1 = {}
for c in ["n_calls", "depth", "max_fanout", "mean_fanout", "n_services"]:
    rho, p = spearmanr(df[c], df["lat_norm"])
    q1[c] = dict(rho=round(rho, 3), p=p)
    print(f"Q1  {c:12s} rho = {rho:+.3f}  (p = {p:.1e})")

# ---------- Q2a: slow vs. normal ----------
q2 = {}
for c in ["n_stateful", "frac_stateful", "n_mc", "n_db", "n_hot_services", "frac_hot", "n_calls"]:
    s, f = df.loc[df.slow == 1, c], df.loc[df.slow == 0, c]
    p = mannwhitneyu(s, f).pvalue
    q2[c] = dict(slow_mean=s.mean(), normal_mean=f.mean(), ratio=s.mean() / max(f.mean(), 1e-9), p=p)
    print(f"Q2  {c:15s} slow {s.mean():8.3f}  normal {f.mean():8.3f}  x{s.mean()/max(f.mean(),1e-9):.2f}  (p = {p:.1e})")

# ---------- Q2b: which microservices are over-represented in slow requests? ----------
con = duckdb.connect(); con.execute("SET memory_limit='4GB'")
con.register("req", df[["traceid", "slow"]])
csvs = ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in files)
lift = con.execute(f"""
WITH pres AS (                      -- (request, called microservice, call type)
  SELECT DISTINCT c.traceid, c.dm, c.rpctype
  FROM read_csv([{csvs}], header=true, all_varchar=true) c
  JOIN req USING (traceid)
  WHERE c.dm NOT IN ('', '(?)', 'UNKNOWN') AND c.dm IS NOT NULL
), tot AS (SELECT sum(slow) AS ns, count(*) - sum(slow) AS nf FROM req)
SELECT dm, any_value(rpctype) AS rpctype,
       sum(r.slow) AS in_slow, count(*) - sum(r.slow) AS in_normal,
       (sum(r.slow) / any_value(tot.ns)) / ((count(*) - sum(r.slow) + 1) / any_value(tot.nf)) AS lift
FROM pres JOIN req r USING (traceid), tot
GROUP BY dm HAVING count(*) >= 500
ORDER BY lift DESC
""").df()
lift.to_csv(RES / "lift_microservices.csv", index=False)
print(f"\nQ2b  {len(lift)} microservices present in >= 500 requests")
print("type of the 20 most over-represented :", lift.head(20).rpctype.value_counts().to_dict())
print("type of the 20 least over-represented:", lift.tail(20).rpctype.value_counts().to_dict())
print(lift.head(10)[["rpctype", "in_slow", "in_normal", "lift"]].round(2).to_string())

# ---------- figure: features of slow vs. normal requests ----------
cols = ["n_calls", "max_fanout", "n_stateful", "n_hot_services"]
fig, axs = plt.subplots(1, len(cols), figsize=(7, 1.9))
for ax, c in zip(axs, cols):
    data = [df.loc[df.slow == 0, c], df.loc[df.slow == 1, c]]
    ax.boxplot(data, showfliers=False, widths=0.6)
    ax.set_xticks([1, 2], ["normal", "slow"]); ax.set_title(c, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "slow_vs_normal.png", dpi=150); plt.close(fig)

(RES / "analysis.json").write_text(json.dumps(dict(files=files, n=len(df), q1=q1, q2=q2), indent=2, default=float))
print(f"\n-> {RES}/analysis.json, {RES}/lift_microservices.csv, {FIG}/slow_vs_normal.png")
