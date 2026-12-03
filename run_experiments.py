import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from wsn_sim import run, PROPOSED_W

OUT = "/home/claude/wsn/results"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})
NRUN = 100
METHODS = ["Baseline", "No-energy", "No-trust", "Proposed", "Leach"]
LABEL = {"Baseline": "Shortest-energy", "No-energy": "Energy+Trust only (no residual E)",
         "No-trust": "Energy+Residual E (no trust)", "Proposed": "Proposed",
         "Leach": "LEACH"}
SHORT = {"Baseline": "SE", "No-energy": "w/o RE", "No-trust": "w/o Trust",
         "Proposed": "Proposed", "Leach": "LEACH"}


def batch(method, n, seeds, mal=0.0, weights=None, sink="corner"):
    return [run(method, n, sd, mal, weights, sink_pos=sink) for sd in seeds]


def summarize(rs):
    f = lambda k: np.array([r[k] for r in rs], float)
    return {k: f(k) for k in ["fnd", "rounds", "pdr", "e_per_pkt_mJ", "delivered"]}


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


t0 = time.time()
seeds = range(NRUN)
store = {}

# ---------- E1 / E4: main comparison and attack sweep ----------
rows = []
for mal in [0.0, 0.1, 0.2, 0.3]:
    for m in METHODS:
        rs = batch(m, 5, seeds, mal)
        store[(m, mal)] = rs
        S = summarize(rs)
        rows.append(dict(attack=mal, method=m,
                         FND=S["fnd"].mean(), FND_sd=S["fnd"].std(ddof=1),
                         Life=S["rounds"].mean(), Life_sd=S["rounds"].std(ddof=1),
                         PDR=S["pdr"].mean(), PDR_sd=S["pdr"].std(ddof=1), PDR_ci=ci95(S["pdr"]),
                         E_pkt=S["e_per_pkt_mJ"].mean(), E_pkt_sd=S["e_per_pkt_mJ"].std(ddof=1),
                         Delivered=S["delivered"].mean()))
    print("attack", mal, "done", round(time.time() - t0), "s", flush=True)
main = pd.DataFrame(rows)
main.to_csv(f"{OUT}/E1_E4_main_attack.csv", index=False)

# paired significance (Proposed vs Shortest-energy)
stats = []
for mal in [0.0, 0.1, 0.2, 0.3]:
    a, b = summarize(store[("Proposed", mal)]), summarize(store[("Baseline", mal)])
    for k in ["fnd", "pdr", "e_per_pkt_mJ"]:
        d = a[k] - b[k]
        try:
            p = wilcoxon(a[k], b[k]).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        stats.append(dict(attack=mal, metric=k, mean_diff=d.mean(), p_wilcoxon=p))
pd.DataFrame(stats).to_csv(f"{OUT}/stats_proposed_vs_baseline.csv", index=False)

# ---------- Fig: alive nodes vs rounds (no attack) ----------
def mean_curve(rs, L):
    M = np.zeros((len(rs), L))
    for i, r in enumerate(rs):
        c = r["alive"][:L]
        M[i, :len(c)] = c
        M[i, len(c):] = c[-1]
    return M.mean(0)

L = 300
fig, ax = plt.subplots(figsize=(3.5, 2.5))
sty = {"Baseline": "--", "Proposed": "-", "Leach": ":", "No-trust": "-.", "No-energy": (0, (1, 1))}
for m in ["Baseline", "No-trust", "Proposed", "Leach"]:
    ax.plot(np.arange(1, L + 1), mean_curve(store[(m, 0.0)], L), sty[m], label=SHORT[m], lw=1.3)
ax.set_xlabel("Round"); ax.set_ylabel("Mean alive sensors (of 24)"); ax.set_ylim(0, 25)
ax.legend(fontsize=6.5); fig.tight_layout()
fig.savefig(f"{OUT}/fig_alive_nodes.png", dpi=300); plt.close(fig)

# ---------- Fig: FND boxplot (no attack) ----------
fig, ax = plt.subplots(figsize=(3.5, 2.4))
data = [summarize(store[(m, 0.0)])["fnd"] for m in METHODS]
ax.boxplot(data, tick_labels=[SHORT[m] for m in METHODS], showfliers=False)
ax.set_ylabel("First node death (rounds)")
plt.setp(ax.get_xticklabels(), fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_fnd_box.png", dpi=300); plt.close(fig)

# ---------- Fig: residual energy heatmap at round 20 ----------
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9))
snap_stats = {}
vmax = 0.5
for ax, m in zip(axs, ["Baseline", "Proposed"]):
    sn = np.array([r["snap"] for r in store[(m, 0.0)]])      # runs x 24
    full = np.concatenate([sn, np.full((len(sn), 1), np.nan)], axis=1).mean(0).reshape(5, 5)
    im = ax.imshow(full, cmap="viridis", vmin=0.3, vmax=vmax)
    ax.set_title(SHORT[m] if m == "Proposed" else "Shortest-energy", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(4, 4, "S", ha="center", va="center", color="w", fontsize=7)
    snap_stats[m] = dict(std_J=float(np.mean(sn.std(1))), min_J=float(np.mean(sn.min(1))))
fig.colorbar(im, ax=axs, fraction=0.05, label="J")
fig.savefig(f"{OUT}/fig_residual_heatmap.png", dpi=300, bbox_inches="tight"); plt.close(fig)
json.dump(snap_stats, open(f"{OUT}/E3_residual_stats.json", "w"), indent=1)

# ---------- Fig: PDR vs % malicious ----------
fig, axs = plt.subplots(1, 2, figsize=(3.6, 2.3))
mk = {"Baseline": "s", "No-trust": "^", "No-energy": "v", "Proposed": "o", "Leach": "x"}
for m in METHODS:
    d = main[main.method == m]
    axs[0].errorbar(100 * d.attack, d.PDR, yerr=d.PDR_ci, marker=mk[m], ms=3, lw=1, capsize=2, label=SHORT[m])
    axs[1].plot(100 * d.attack, d.FND, marker=mk[m], ms=3, lw=1)
axs[0].set_xlabel("Malicious nodes (%)"); axs[0].set_ylabel("PDR")
axs[1].set_xlabel("Malicious nodes (%)"); axs[1].set_ylabel("First node death (rounds)")
axs[0].legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_attack.png", dpi=300); plt.close(fig)

# ---------- E5: weight sensitivity at 20% attack ----------
cfgs = [(1.0, 0.0, 0.0), (0.8, 0.1, 0.1), (0.6, 0.2, 0.2), (0.45, 0.30, 0.25),
        (0.34, 0.33, 0.33), (0.3, 0.3, 0.4), (0.2, 0.4, 0.4), (0.4, 0.1, 0.5),
        (0.2, 0.2, 0.6), (0.1, 0.1, 0.8)]
rows = []
for w in cfgs:
    rs = batch("Proposed", 5, range(60), 0.2, weights=w)
    S = summarize(rs)
    rows.append(dict(alpha=w[0], beta=w[1], gamma=w[2], PDR=S["pdr"].mean(), PDR_sd=S["pdr"].std(ddof=1),
                     FND=S["fnd"].mean(), FND_sd=S["fnd"].std(ddof=1), Life=S["rounds"].mean(),
                     E_pkt=S["e_per_pkt_mJ"].mean()))
pd.DataFrame(rows).to_csv(f"{OUT}/E5_weight_sweep.csv", index=False)
print("weights done", round(time.time() - t0), "s", flush=True)

# ---------- E6: scalability at 10% attack ----------
rows = []
for n in [5, 7, 10]:
    for m in ["Baseline", "Proposed", "Leach"]:
        rs = batch(m, n, range(30), 0.1)
        S = summarize(rs)
        rows.append(dict(nodes=n * n, method=m, FND=S["fnd"].mean(), Life=S["rounds"].mean(),
                         PDR=S["pdr"].mean(), PDR_sd=S["pdr"].std(ddof=1), E_pkt=S["e_per_pkt_mJ"].mean()))
    print("grid", n, "done", round(time.time() - t0), "s", flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/E6_scalability.csv", index=False)

# ---------- E7: sink placement (corner vs centre), 10% attack ----------
rows = []
for sink in ["corner", "center"]:
    for m in ["Baseline", "Proposed", "Leach"]:
        rs = batch(m, 5, range(60), 0.1, sink=sink)
        S = summarize(rs)
        rows.append(dict(sink=sink, method=m, FND=S["fnd"].mean(), Life=S["rounds"].mean(),
                         PDR=S["pdr"].mean(), E_pkt=S["e_per_pkt_mJ"].mean()))
pd.DataFrame(rows).to_csv(f"{OUT}/E7_sink_placement.csv", index=False)
print("ALL DONE", round(time.time() - t0), "s")
