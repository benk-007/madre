"""Exploratory analysis: what do the call graphs and their latencies look like?

We compare our sample with the numbers reported by Luo et al. (SoCC '21) to check
that our cleaned data behaves like the whole trace, and we look at how heavy the
latency tail of each service is.

Usage: python eda.py 0-1-2
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1] if len(sys.argv) > 1 else "0-1-2"
FIG, RES = Path("figures"), Path("results"); FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
df = pd.read_parquet(f"data/requests_{tag}.parquet")

# ---------- graph size and depth, next to the paper ----------
size = dict(
    services_median=float(df.n_services.median()),
    share_more_than_40_services=float((df.n_services > 40).mean()),     # paper: > 10 %
    calls_median=float(df.n_calls.median()), calls_p99=float(df.n_calls.quantile(0.99)),
    depth_mean=float(df.depth.mean()), depth_mode=int(df.depth.mode()[0]),  # paper: 4.27 / 3
    share_depth_above_10=float((df.depth > 10).mean()),                  # paper: > 4 %
)

# ---------- latency tail per service ----------
g = df.groupby("service")["latency_ms"]
tail = pd.DataFrame({"p50": g.median(), "p95": g.quantile(0.95), "p99": g.quantile(0.99), "n": g.size()})
tail["p95_over_p50"] = tail.p95 / tail.p50
tail["p99_over_p50"] = tail.p99 / tail.p50
lat = dict(
    latency_p50_ms=float(df.latency_ms.median()), latency_p99_ms=float(df.latency_ms.quantile(0.99)),
    services=len(tail), median_p95_over_p50=float(tail.p95_over_p50.median()),
    median_p99_over_p50=float(tail.p99_over_p50.median()),
    share_services_p99_above_10x_p50=float((tail.p99_over_p50 > 10).mean()),
)

for k, v in {**size, **lat}.items():
    print(f"{k:34s} {v:.3f}" if isinstance(v, float) else f"{k:34s} {v}")

# ---------- figure ----------
plt.rcParams.update({"font.size": 8, "figure.dpi": 150})
fig, axs = plt.subplots(1, 3, figsize=(7, 2.1))
x = np.sort(df.n_calls.values)
axs[0].plot(x, np.arange(1, len(x) + 1) / len(x)); axs[0].set_xscale("log")
axs[0].set_xlabel("calls per request"); axs[0].set_ylabel("CDF")
d = df.depth.clip(upper=15).value_counts(normalize=True).sort_index() * 100
axs[1].bar(d.index, d.values, color="#1F3864"); axs[1].set_xlabel("depth (15 = 15+)"); axs[1].set_ylabel("% of requests")
r = np.sort((df.latency_ms / df.groupby("service")["latency_ms"].transform("median")).values)
axs[2].plot(r, 1 - np.arange(1, len(r) + 1) / len(r)); axs[2].set_xscale("log"); axs[2].set_yscale("log")
axs[2].axvline(tail.p95_over_p50.median(), ls="--", c="grey", lw=0.8)
axs[2].set_xlabel("latency / median of its service"); axs[2].set_ylabel("P(X > x)")
fig.tight_layout(); fig.savefig(FIG / f"eda_{tag}.png"); plt.close(fig)

tail.sort_values("n", ascending=False).round(2).to_csv(RES / f"latency_tail_per_service_{tag}.csv")
(RES / f"eda_{tag}.json").write_text(json.dumps({**size, **lat}, indent=2))
print(f"\n-> {FIG}/eda_{tag}.png, {RES}/eda_{tag}.json")
