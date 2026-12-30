"""All the figures of the report and the slides, from the saved results (vector PDF for LaTeX, PNG for a quick look).

Usage: python plot_extra.py 0-1-2      (after analysis.py, train.py, experiments.py and load_and_time.py hours)
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

tag = sys.argv[1]
RES, FIG = Path("results"), Path("figures")
plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
RED, BLUE, GREY = "#C0392B", "#2F5DA8", "#777777"


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png"); plt.close(fig)


def lines(ax, x, series, size=7):
    """series: (values, label, colour, style, marker, label shift in points); each line is named at its right end."""
    for y, label, c, ls, mk, dy in series:
        ax.plot(x, y, ls, color=c, lw=1.8 if ls == "-" else 1.1, marker=mk, ms=4)
        ax.annotate(label, (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=size,
                    bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_ylim(0); ax.grid(axis="y", lw=0.4, alpha=0.5); ax.set_axisbelow(True)


# 1) Partial graphs: what the first T ms already tell, on the requests still running at T
d = json.loads((RES / f"experiments_{tag}_p95.json").read_text()); cuts = [10, 25, 50]
get = lambda name, m: [next(r[m] for r in d[f"D after {t} ms, requests still running"] if r["features"] == f"t{t}: {name}")
                       for t in cuts]
for name, size, font, small, right, br in ((f"early_signal_{tag}", (3.6, 2.3), 8, 7, 84, " "),               # report
                                           (f"early_signal_slides_{tag}", (3.03, 2.6), 10, 9.5, 88, "\n")):  # slides, larger text
    with plt.rc_context({"font.size": font}):
        fig, ax = plt.subplots(figsize=size); gap = 4 if br == " " else 9
        lines(ax, cuts, [(get("shape so far + service", "pr_auc"), f"shape so far{br}+ service", RED, "-", "o", gap),
                         (get("calls so far + service", "pr_auc"), f"calls so far{br}+ service", BLUE, "-", "s", -gap),
                         (get("service only", "pr_auc"), "service only", GREY, "-", "^", 0),
                         (get("service only", "base_rate"), "random", GREY, "--", None, 0)], small)
        ax.set_xticks(cuts); ax.set_xlim(5, right); ax.set_ylabel("PR-AUC")
        ax.set_xlabel(f"time since the start{br}of the request (ms)")
        save(fig, name)

# 2) One model trained on the first 15 minutes, tested on later periods
h = sorted((json.loads(p.read_text()) for p in RES.glob(f"hours_{tag}_to_*.json") if not p.name.startswith("._")),
           key=lambda r: r["hours_between"])
val = lambda r, f, m="pr_auc": next(x[m] for x in r["metrics"] if x["features"] == f and "test period" in x["label"])
x = [r["hours_between"] for r in h]
fig, ax = plt.subplots(figsize=(3.6, 2.3))
lines(ax, x, [([val(r, "shape + service") for r in h], "shape + service", RED, "-", "o", 0),
              ([val(r, "n_calls + service") for r in h], "calls + service", BLUE, "-", "s", 0),
              ([val(r, "n_calls", "base_rate") for r in h], "random", GREY, "--", None, 0)])
ax.set_xticks([round(v) for v in x]); ax.set_xlim(1, 14.5); ax.set_xlabel("hours after the training period"); ax.set_ylabel("PR-AUC")
save(fig, f"other_hours_{tag}")

# 3) Normal against slow requests
df = pd.read_parquet(f"data/requests_{tag}.parquet")
names = {"n_calls": "number of calls", "max_fanout": "max. fan-out", "n_stateful": "stateful calls",
         "n_hot_services": "hot microservices"}
fig, axs = plt.subplots(1, len(names), figsize=(3.6, 1.15))      # real size of one IEEE column, so the text stays readable
for ax, (c, name) in zip(axs, names.items()):
    b = ax.boxplot([df.loc[df.slow == s, c] for s in (0, 1)], showfliers=False, widths=0.6, patch_artist=True,
                   medianprops=dict(color="black", lw=1.2), boxprops=dict(lw=0.7), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    for box, colour in zip(b["boxes"], ("#E3E3E3", "#E3A49C")):
        box.set_facecolor(colour)
    ax.set_xticks([1, 2], ["normal", "slow"]); ax.set_title(name, fontsize=6.5); ax.set_ylim(0); ax.tick_params(labelsize=6.5, length=2, pad=1.5)
fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0, 0.975, 1)); save(fig, "slow_vs_normal", tight=False)

# 4) The models of train.py: mean and standard deviation over the 5 time folds
r = pd.read_csv(RES / f"cv_{tag}_p95.csv"); s = r.groupby(["features", "model"], sort=False).pr_auc.agg(["mean", "std"])
sets = {"baseline (n_calls)": "calls", "early (2 first tiers)": "first 2\ntiers", "full shape": "shape",
        "n_calls + service": "calls +\nservice", "full shape + service": "shape +\nservice"}
models = {"logistic regression": "#B9CBE4", "random forest": "#6F93C4", "LightGBM (tuned)": "#1F3864"}
plt.rcParams["font.size"] = 10                                             # drawn at its real size on the slide
fig, ax = plt.subplots(figsize=(3.14, 2.75)); w = 0.27
for i, f in enumerate(sets):
    here = [m for m in models if (f, m) in s.index]
    for j, m in enumerate(here):
        mean, std = s.loc[(f, m)]; at = i + (j - (len(here) - 1) / 2) * w
        ax.bar(at, mean, w * 0.92, yerr=std, capsize=2, color=models[m], error_kw=dict(lw=0.8),
               label=m if i == 0 else None)
        if m.startswith("LightGBM"):
            alone = len(here) == 1                                             # next to other bars, the number stays above its group
            ax.text(at if alone else at + 0.55 * w, mean + std + 0.004, f"{mean:.3f}", ha="center" if alone else "right", fontsize=9)
rand = s.loc[("random", "-"), "mean"]
ax.axhline(rand, ls="--", c=GREY, lw=0.9, label="random")
ax.set_xticks(np.arange(len(sets)), sets.values(), fontsize=8.5); ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 0.25)
fig.legend(*ax.get_legend_handles_labels(), fontsize=9, frameon=False, loc="upper center", ncol=2, columnspacing=1, handlelength=1.3,
           borderaxespad=0.1)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.86)); save(fig, f"pr_auc_models_{tag}_p95", tight=False)
