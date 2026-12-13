"""Figures and tables for the report, from runs/*/log.jsonl and runs/analysis.json.

python plots.py   -> report/figs/*.pdf, report/tables/*.tex
Missing runs are skipped, so it can be re-run as the queue fills in.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, FIG, TAB = "runs", "report/figs", "report/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
COL = {"none": "#7f7f7f", "shanten": "#1f77b4", "live": "#2ca02c", "faan": "#d62728", "anneal": "#9467bd"}
W1, W2 = 3.3, 6.9   # one / two AAAI columns, inches

# condition label -> (shaping, coef, ent, run names)
CONDS = [
    ("none",          "none",    "--",  "0.01", ["pilot_none", "none_s0", "none_s1", "none_s2"]),
    ("shanten 0.1",   "shanten", "0.1", "0.01", ["shanten_s0", "shanten_s1", "shanten_s2"]),
    ("live 0.1",      "live",    "0.1", "0.01", ["live_s0", "live_s1"]),
    ("faan 0.1",      "faan",    "0.1", "0.01", ["faan_s0", "faan_s1"]),
    ("shanten 0.3",   "shanten", "0.3", "0.01", ["shanten_c03_s0", "shanten_c03_s1", "shanten_c03_s2"]),
    ("shanten 1.0",   "shanten", "1.0", "0.01", ["shanten_c1_s0"]),
    ("live 0.3",      "live",    "0.3", "0.01", ["live_c03_s0"]),
    ("faan 0.3",      "faan",    "0.3", "0.01", ["faan_c03_s0", "faan_c03_s1", "faan_c03_s2"]),
    ("shanten 0.3, ent 0.003", "shanten", "0.3", "0.003", ["shanten_c03_e003_s0"]),
    ("shanten 0.3, ent 0.03",  "shanten", "0.3", "0.03",  ["shanten_c03_e03_s0", "shanten_c03_e03_s1"]),
    ("shanten 0.3, ent 0.1",   "shanten", "0.3", "0.1",   ["shanten_c03_e1_s0"]),
    ("faan 0.3, ent 0.03$\\to$0.003", "faan", "0.3", "0.03$\\to$0.003",
     ["faan_c03_anneal_s0", "faan_c03_anneal_s1", "faan_c03_anneal_s2"]),
]


def log(name, iters=1000):
    p = f"{R}/{name}/log.jsonl"
    if not os.path.exists(f"{R}/{name}/done"):
        return None
    rows = [json.loads(l) for l in open(p)]
    return [r for r in rows if r["iter"] <= iters]


def evals(rows, key="greedy_points"):
    e = [r for r in rows if key in r]
    return np.array([r["iter"] for r in e]), np.array([r[key] for r in e])


def smooth(y, k=10):   # trailing mean over k evals (= 100 iters)
    c = np.cumsum(np.insert(y, 0, 0.0))
    return np.array([(c[i + 1] - c[max(0, i + 1 - k)]) / (i + 1 - max(0, i + 1 - k)) for i in range(len(y))])


def last250(rows, key="greedy_points"):
    it, y = evals(rows, key)
    return y[it > it.max() - 250].mean()


A = json.load(open(f"{R}/analysis.json"))
held = {k.replace(" [final]", ""): v for k, v in A.items()}


def route_H(routes):
    p = np.array([v for v in routes.values() if v > 0])
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------- Figure 1: learning curves by shaping

def band(ax, names, color, label, ls="-", iters=1000):
    curves = []
    for n in names:
        rows = log(n, iters)
        if rows:
            it, y = evals(rows)
            curves.append(smooth(y))
    if not curves:
        return
    L = min(map(len, curves)); C = np.array([c[:L] for c in curves]); x = it[:L]
    ax.plot(x, C.mean(0), color=color, ls=ls, lw=1.3, label=f"{label} (n={len(curves)})")
    if len(curves) > 1:
        ax.fill_between(x, C.min(0), C.max(0), color=color, alpha=0.15, lw=0)


fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
for ax, coef, title in zip(axs, ("0.1", "0.3"), ("shaping coefficient 0.1", "shaping coefficient 0.3")):
    band(ax, CONDS[0][4], COL["none"], "none", ls="--")
    for lab, phi, c, ent, names in CONDS:
        if c == coef and ent == "0.01":
            band(ax, names, COL[phi], phi)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(title); ax.set_xlabel("PPO iteration (256 hands each)")
    ax.legend(loc="upper left")
axs[0].set_ylabel("points / hand vs 3 greedy")
fig.savefig(f"{FIG}/curves_shaping.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: long run + annealing

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
rows = log("faan_c03_long_s1", 3000)
if rows:
    it, y = evals(rows); _, d = evals(rows, "greedy_dealin")
    axs[0].plot(it, smooth(y, 25), color=COL["faan"], lw=1.3, label="points / hand (left)")
    ax2 = axs[0].twinx(); ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
    ax2.plot(it, 100 * smooth(d, 25), color="k", lw=1, ls=":", label="deal-in % (right)")
    ax2.set_ylabel("deal-in rate (%)"); ax2.set_ylim(3, 9)
    axs[0].axhline(0, color="k", lw=0.5)
    h1, l1 = axs[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    axs[0].legend(h1 + h2, l1 + l2, loc="lower right")
axs[0].set_title("faan 0.3, 3000 iterations (seed 1)"); axs[0].set_xlabel("PPO iteration")
axs[0].set_ylabel("points / hand vs 3 greedy (250-iter mean)")
band(axs[1], CONDS[7][4], COL["faan"], "fixed ent 0.01")
band(axs[1], CONDS[-1][4], COL["anneal"], "ent 0.03$\\to$0.003")
axs[1].axhline(0, color="k", lw=0.5)
axs[1].set_title("faan 0.3: fixed vs annealed entropy bonus"); axs[1].set_xlabel("PPO iteration")
axs[1].legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{FIG}/long_anneal.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: what separates good agents

pts, rdy, rH, cols = [], [], [], []
for lab, phi, c, ent, names in CONDS:
    for n in names:
        if n in held:
            h = held[n]
            pts.append(h["points"]); rdy.append(h["ever_ready"]); rH.append(route_H(h["routes"])); cols.append(COL[phi])
g = held["greedy (reference)"]
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.1))
axs[0].scatter(rdy, pts, c=cols, s=12)
axs[0].set_xlabel("hands reaching ready"); axs[0].set_ylabel("held-out points / hand")
axs[0].set_title(f"r = {np.corrcoef(rdy, pts)[0, 1]:+.2f}")
axs[1].scatter(rH, pts, c=cols, s=12)
axs[1].axvline(route_H(g["routes"]), color="k", lw=0.6, ls="--"); axs[1].text(route_H(g["routes"]), max(pts), " greedy", va="top", fontsize=7)
axs[1].set_xlabel("route entropy (bits)"); axs[1].set_title(f"r = {np.corrcoef(rH, pts)[0, 1]:+.2f}")
for phi in ("none", "shanten", "live", "faan"):
    axs[0].scatter([], [], c=COL[phi], s=12, label=phi)
axs[0].legend(loc="upper left", fontsize=6.5, handletextpad=0.1)
# entropy sweep on shanten 0.3: held-out points and route entropy
sweep = [("0.003", ["shanten_c03_e003_s0"]), ("0.01", CONDS[4][4]), ("0.03", CONDS[9][4]), ("0.1", ["shanten_c03_e1_s0"])]
for i, (e, names) in enumerate(sweep):
    hs = [held[n] for n in names if n in held]
    axs[2].scatter([i] * len(hs), [h["points"] for h in hs], color=COL["shanten"], s=12)
    ax3 = axs[2]
axt = axs[2].twinx(); axt.spines["right"].set_visible(True); axt.spines["top"].set_visible(False)
for i, (e, names) in enumerate(sweep):
    hs = [held[n] for n in names if n in held]
    axt.scatter([i + 0.12] * len(hs), [route_H(h["routes"]) for h in hs], marker="x", color="k", s=12)
axs[2].set_xticks(range(4), [s[0] for s in sweep]); axs[2].set_xlabel("entropy coefficient (shanten 0.3)")
axs[2].set_title("points (dots) vs routes (x)"); axt.set_ylabel("route entropy (bits)")
fig.tight_layout(); fig.savefig(f"{FIG}/behaviour.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Table: ablation

lines = []
for lab, phi, c, ent, names in CONDS:
    runs = [(n, log(n)) for n in names]
    runs = [(n, r) for n, r in runs if r]
    if not runs:
        continue
    l = np.array([last250(r) for _, r in runs])
    bt = sum(last250(r, "sp_win_rate") > 0.25 for _, r in runs) if "sp_win_rate" in runs[0][1][0] else 0
    hs = [held[n] for n, _ in runs if n in held]
    f = lambda k: f"{np.mean([h[k] for h in hs]):.2f}" if hs else "--"
    hp = f"{np.mean([h['points'] for h in hs]):+.2f}" if hs else "--"
    sd = f" $\\pm$ {l.std(ddof=1):.2f}" if len(l) > 1 else ""
    lines.append(f"{phi} & {c} & {ent} & {len(runs)} & {l.mean():+.2f}{sd} & {bt}/{len(runs)} & {hp} & {f('ever_ready')} & {f('win')} & {f('dealin')} \\\\")
    if lab in ("faan 0.1", "faan 0.3"):
        lines.append("\\midrule")
lines.append("\\midrule")
lines.append(f"greedy & -- & -- & -- & -- & -- & {g['points']:+.2f} & {g['ever_ready']:.2f} & {g['win']:.2f} & {g['dealin']:.2f} \\\\")
open(f"{TAB}/ablation.tex", "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Table: hand routes

order = ["greedy (reference)", "faan_c03_s0", "faan_c03_s1", "faan_c03_s2", "shanten_c03_e1_s0"]
lab = {"greedy (reference)": "greedy", "faan_c03_s0": "faan 0.3 s0", "faan_c03_s1": "faan 0.3 s1",
       "faan_c03_s2": "faan 0.3 s2", "shanten_c03_e1_s0": "shanten 0.3, ent 0.1"}
lines = []
for k in order:
    h = held[k]; r = h["routes"]
    lines.append(f"{lab[k]} & {100 * r['flush']:.0f} & {100 * r['all pungs']:.0f} & {100 * r['dragons']:.0f} & "
                 f"{100 * r['winds']:.0f} & {100 * r['minor']:.0f} & {route_H(r):.2f} & {100 * h['dead_share']:.0f} & {h['avg_faan']:.1f} \\\\")
open(f"{TAB}/routes.tex", "w").write("\n".join(lines) + "\n")
print("wrote", sorted(os.listdir(FIG)), sorted(os.listdir(TAB)))
