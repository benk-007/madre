"""Two figures from the saved results: how early is the signal, and does it hold at other hours?

Usage: python plot_extra.py 0-1-2      (after experiments.py and load_and_time.py hours)
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1]
RES, FIG = Path("results"), Path("figures")
plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})
RED, BLUE, GREY = "#C0392B", "#2F5DA8", "#777777"


def lines(ax, x, series):
    """series: (values, label, colour, style, label shift in points); each line is named at its right end."""
    for y, label, c, ls, dy in series:
        ax.plot(x, y, ls, color=c, lw=1.8 if ls == "-" else 1.1, marker="o" if ls == "-" else None, ms=4)
        ax.annotate(label, (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=7)
    ax.set_ylim(0); ax.grid(axis="y", lw=0.4, alpha=0.5); ax.set_axisbelow(True)


# 1) Partial graphs: what the first T ms already tell, on the requests still running at T
d = json.loads((RES / f"experiments_{tag}_p95.json").read_text()); cuts = [10, 25, 50]
get = lambda name, m: [next(r[m] for r in d[f"D after {t} ms, requests still running"] if r["features"] == f"t{t}: {name}")
                       for t in cuts]
fig, ax = plt.subplots(figsize=(3.6, 2.3))
lines(ax, cuts, [(get("shape so far + service", "pr_auc"), "shape so far + service", RED, "-", 4),
                 (get("calls so far + service", "pr_auc"), "calls so far + service", BLUE, "-", -4),
                 (get("service only", "pr_auc"), "service only", GREY, "-", 0),
                 (get("service only", "base_rate"), "random", GREY, "--", 0)])
ax.set_xticks(cuts); ax.set_xlim(5, 84); ax.set_xlabel("time since the start of the request (ms)"); ax.set_ylabel("PR-AUC")
fig.tight_layout(); fig.savefig(FIG / f"early_signal_{tag}.png"); plt.close(fig)

# 2) One model trained on the first 15 minutes, tested on later periods
h = sorted((json.loads(p.read_text()) for p in RES.glob(f"hours_{tag}_to_*.json") if not p.name.startswith("._")),
           key=lambda r: r["hours_between"])
val = lambda r, f, m="pr_auc": next(x[m] for x in r["metrics"] if x["features"] == f and "test period" in x["label"])
x = [r["hours_between"] for r in h]
fig, ax = plt.subplots(figsize=(3.6, 2.3))
lines(ax, x, [([val(r, "shape + service") for r in h], "shape + service", RED, "-", 0),
              ([val(r, "n_calls + service") for r in h], "calls + service", BLUE, "-", 0),
              ([val(r, "n_calls", "base_rate") for r in h], "random", GREY, "--", 0)])
ax.set_xticks([round(v) for v in x]); ax.set_xlim(1, 14.5); ax.set_xlabel("hours after the training period"); ax.set_ylabel("PR-AUC")
fig.tight_layout(); fig.savefig(FIG / f"other_hours_{tag}.png"); plt.close(fig)
