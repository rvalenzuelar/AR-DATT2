"""Remakes the computational-assessment figure (Figure 9) from the values shown in the
R2 report (supporting_reports/R2_ARDATT_computational_assessment.pdf, p. 8 and p. 7 table).
Run: python make_fig09_performance.py
Panel (c) stage shares: preparation and detection+tracking are fixed by the R2 table
(stage time / workflow time). The split inside detection+tracking and inside the remainder
(reading, export, post-processing) is read from the R2 figure and is approximate."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
cfg = ["v1.1 / 450", "v2.2 / 450", "v2.2 / 350"]
col = ["#2B5F9E", "#1B8556", "#C84B3A"]

# R2 table: median [min, max]
t_med = np.array([946.08, 5.88, 6.92]); t_lo = np.array([897.15, 5.85, 6.76]); t_hi = np.array([947.31, 6.00, 6.97])
r_med = np.array([532.8, 429.3, 438.9]); r_lo = np.array([531.3, 424.8, 427.2]); r_hi = np.array([535.5, 429.9, 439.4])
p50 = np.array([589.67, 1.16, 1.67]); p95 = np.array([1056.63, 2.01, 2.76])

stages = ["Algorithm preparation", "Detection", "Tracking", "Reading and loading", "CSV/NPZ export", "Preparation and post-processing"]
share = np.array([[0.0, 99.0, 0.1, 0.0, 0.0, 0.9],
                  [46.6, 28.1, 1.0, 11.5, 1.5, 11.3],
                  [40.3, 34.6, 1.4, 9.8, 2.0, 11.9]])
assert np.allclose(share.sum(1), 100.0, atol=0.05)
scol = ["#A56C93", "#2B5F9E", "#1B8556", "#D09A22", "#8E5BA6", "#9A9A9A"]

fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.2))
x = np.arange(3)

a = ax[0, 0]
a.errorbar(x, t_med, yerr=[t_med - t_lo, t_hi - t_med], fmt="none", ecolor="k", capsize=3, lw=0.8, zorder=2)
a.scatter(x, t_med, c=col, s=40, zorder=3)
for xi, v in zip(x, t_med):
    a.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)
a.set_yscale("log"); a.set_ylim(2, 3000); a.set_xlim(-0.5, 2.5)
a.set_xticks(x, cfg); a.set_ylabel("Workflow time (s, log scale)")
a.grid(axis="y", color="0.9", lw=0.6, zorder=0)

b = ax[0, 1]
b.bar(x, r_med, color=col, width=0.62, zorder=2)
b.errorbar(x, r_med, yerr=[r_med - r_lo, r_hi - r_med], fmt="none", ecolor="k", capsize=3, lw=0.8, zorder=3)
for xi, v, h in zip(x, r_med, r_hi):
    b.annotate(f"{v:.1f}", (xi, h), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5)
b.set_ylim(0, 650); b.set_xticks(x, cfg); b.set_ylabel("Peak resident memory (MiB)")
b.grid(axis="y", color="0.9", lw=0.6, zorder=0)

c = ax[1, 0]
left = np.zeros(3)
for k, (s, cc) in enumerate(zip(stages, scol)):
    c.barh(x, share[:, k], left=left, color=cc, height=0.62, label=s, edgecolor="white", linewidth=0.4)
    left += share[:, k]
c.set_yticks(x, cfg); c.invert_yaxis(); c.set_xlim(0, 100)
c.set_xlabel("Share of workflow time (%)")
c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.2)

d = ax[1, 1]
w = 0.3
d.scatter(x - 0.0, p50, marker="o", s=34, c="#2B5F9E", label="Median (P50)", zorder=3)
d.scatter(x + 0.0, p95, marker="s", s=34, c="#D09A22", label="95th percentile", zorder=3)
for xi, v, h in zip(x, p50, p95):
    d.annotate(f"{v:g}", (xi, v), textcoords="offset points", xytext=(8, -3), ha="left", fontsize=7.5)
    d.annotate(f"{h:g}", (xi, h), textcoords="offset points", xytext=(8, -3), ha="left", fontsize=7.5)
d.set_yscale("log"); d.set_ylim(0.5, 4000); d.set_xlim(-0.5, 2.7)
d.set_xticks(x, cfg); d.set_ylabel("Detection + tracking latency\nper field (ms, log scale)")
d.grid(axis="y", color="0.9", lw=0.6, zorder=0)
d.legend(loc="upper right", frameon=False, fontsize=7.5)

for lab, a_ in zip("abcd", [a, b, c, d]):
    a_.text(-0.02, 1.04, f"({lab})", transform=a_.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="right")
fig.tight_layout(h_pad=2.2, w_pad=2.0)
fig.savefig("fig09_performance.pdf", bbox_inches="tight")
fig.savefig("fig09_performance_preview.png", dpi=200, bbox_inches="tight")
