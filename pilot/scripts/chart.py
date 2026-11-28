"""Bar chart of mean new lines per step for every treatment with results,
in a plain Google Sheets style.

Run:  python scripts/chart.py
Reads results/ladder_*.csv. Writes results/new_lines_per_step.png and
results/new_lines_per_step.csv (paste the csv into Sheets to rebuild the chart there).
"""
import csv, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
rows = []
for f in sorted((ROOT / "results").glob("ladder_*.csv")):
  rows += list(csv.DictReader(open(f, newline="")))

# Each treatment keeps its color no matter which others are present.
# Order and colors pass a colorblind check (blue, red, purple, green).
STYLE = {"t1": ("T1: plain Python, not told to reuse", "#4285F4"),
         "t2": ("T2: plain Python, told to reuse", "#DB4437"),
         "t3": ("T3: scikit-learn, not told to reuse", "#AB47BC"),
         "t4": ("T4: scikit-learn, told to reuse", "#0F9D58")}
ts = [t for t in STYLE if any(r["treatment"] == t for r in rows)]
steps = sorted({int(r["step"]) for r in rows})

def mean(t, k):
  xs = [int(r["new_loc"]) for r in rows if r["treatment"] == t and int(r["step"]) == k]
  return round(sum(xs) / len(xs)) if xs else 0

data = {t: [mean(t, k) for k in steps] for t in ts}
runs = max(int(r["run"]) for r in rows)

with open(ROOT / "results" / "new_lines_per_step.csv", "w", newline="") as f:
  w = csv.writer(f)
  w.writerow(["Ask"] + [STYLE[t][0] for t in ts])
  for i, k in enumerate(steps):
    w.writerow([k] + [data[t][i] for t in ts])

INK, MUTED, GRID = "#202124", "#5F6368", "#E0E0E0"
plt.rcParams.update({"font.family": "Arial", "font.size": 13})
fig, ax = plt.subplots(figsize=(12, 6.75), dpi=150)
group = 0.8
w = group / len(ts)
for j, t in enumerate(ts):
  xs = [i - group / 2 + w * (j + 0.5) for i in range(len(steps))]
  ax.bar(xs, data[t], w * 0.94, color=STYLE[t][1], label=STYLE[t][0], zorder=3)

ax.set_xticks(range(len(steps)))
ax.set_xticklabels([str(k) for k in steps], color=MUTED)
ax.set_xlabel("Ask (step on the ladder)", color=MUTED, labelpad=10)
ax.set_ylabel(f"New lines of code (average of {runs} runs)", color=MUTED, labelpad=10)
ax.tick_params(axis="y", colors=MUTED, length=0)
ax.tick_params(axis="x", length=0)
ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
top = max(max(v) for v in data.values())
ax.set_ylim(0, (int(top * 1.1 / 20) + 1) * 20)
for side in ("top", "right", "left"):
  ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#BDBDBD")

fig.suptitle("New lines of code per step", x=0.06, y=0.95, ha="left", fontsize=18, color=INK)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False,
          labelcolor=INK, handlelength=1, handleheight=1, columnspacing=2)
fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.12)

out = ROOT / "results" / "new_lines_per_step.png"
fig.savefig(out, facecolor="white")
print("wrote", out, "for", ", ".join(ts))
