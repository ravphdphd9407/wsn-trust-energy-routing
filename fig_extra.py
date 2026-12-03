"""Extra figures from saved CSVs: weight sweep and scalability.
Run after run_experiments.py:  python3 fig_extra.py"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
R = "results"

# weight sweep
w = pd.read_csv(f"{R}/E5_weight_sweep.csv")
lab = ["SE" if (a == 1.0) else f"({a:g},{b:g},{g:g})" for a, b, g in zip(w.alpha, w.beta, w.gamma)]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
x = np.arange(len(w))
ax.bar(x, w.PDR, color="#6A2C9E", alpha=0.85, label="PDR")
ax.set_ylabel("PDR"); ax.set_ylim(0, 0.8)
ax.set_xticks(x); ax.set_xticklabels(lab, rotation=55, ha="right", fontsize=6)
ax.set_xlabel("(\u03b1, \u03b2, \u03b3)")
ax2 = ax.twinx(); ax2.grid(False)
ax2.plot(x, w.FND, "o-", color="#E08A00", ms=3, lw=1.2, label="FND")
ax2.set_ylabel("First node death (rounds)"); ax2.set_ylim(60, 115)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=6, loc="lower left")
fig.tight_layout(); fig.savefig(f"{R}/fig_weight_sweep.png", dpi=300); plt.close(fig)

# scalability
s = pd.read_csv(f"{R}/E6_scalability.csv")
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2))
col = {"Baseline": "#1F5FA8", "Proposed": "#C62828", "Leach": "#6A2C9E"}
nm = {"Baseline": "SE", "Proposed": "Proposed", "Leach": "LEACH"}
nodes = sorted(s.nodes.unique()); xx = np.arange(len(nodes)); bw = 0.26
for i, m in enumerate(["Baseline", "Proposed", "Leach"]):
    d = s[s.method == m].sort_values("nodes")
    axs[0].bar(xx + (i - 1) * bw, d.PDR, bw, color=col[m], label=nm[m])
    axs[1].bar(xx + (i - 1) * bw, d.E_pkt, bw, color=col[m])
for a, yl in zip(axs, ["PDR", "Energy per delivered packet (mJ)"]):
    a.set_xticks(xx); a.set_xticklabels(nodes); a.set_xlabel("Nodes"); a.set_ylabel(yl)
axs[0].legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(f"{R}/fig_scalability.png", dpi=300); plt.close(fig)
print("saved")
