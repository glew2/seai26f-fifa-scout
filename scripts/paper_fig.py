"""Figure 1 of the paper: new code per step, one line per treatment.

Reads results/runs/*.csv (one row per tagged step) and writes
paper/fig_loc.pdf. Top: median new lines per step. Bottom: median % of the
run's final code that each step added (the course's histogram).

  python scripts/paper_fig.py
"""
import csv, pathlib, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#555555"
STYLE = {  # library = hue; scratch = solid, filled; reuse = dashed, hollow
  "t1": (BLUE, "-", "o", "full", "T1 Python"),
  "t2": (BLUE, "--", "o", "none", "T2 Python, reuse"),
  "t3": (ORANGE, "-", "s", "full", "T3 sklearn"),
  "t4": (ORANGE, "--", "s", "none", "T4 sklearn, reuse"),
  "t5": (AQUA, "-", "^", "full", "T5 ezr"),
  "t6": (AQUA, "--", "^", "none", "T6 ezr, reuse"),
  "t7": (GRAY, ":", "D", "none", "T7 human, reuse"),
}

def runs():
  rows = {}
  for f in sorted((ROOT / "results" / "runs").glob("t*-r*.csv")):
    for r in csv.DictReader(open(f)):
      rows.setdefault(r["treatment"], {}).setdefault(r["run"], {})[int(r["step"])] = r
  return rows

def main():
  rows, steps = runs(), range(1, 11)
  fig, (top, bot) = plt.subplots(2, 1, figsize=(3.4, 4.4), sharex=True)
  for t, (c, ls, m, fill, name) in STYLE.items():
    rs = [r for r in rows[t].values() if len(r) == 10]
    new = [statistics.median(int(r[k]["new_loc"]) for r in rs) for k in steps]
    pct = [statistics.median(100 * int(r[k]["new_loc"]) / int(r[10]["total_loc"]) for r in rs)
           for k in steps]
    kw = dict(color=c, ls=ls, marker=m, fillstyle=fill, lw=1.5, ms=4, label=name)
    top.plot(steps, new, **kw)
    bot.plot(steps, pct, **kw)
  top.set_yscale("log"); bot.set_yscale("log")
  top.set_ylabel("new lines (median)")
  bot.set_ylabel("% of run's final code")
  bot.set_xlabel("step")
  bot.set_xticks(list(steps))
  for ax in (top, bot):
    ax.grid(True, color="#dddddd", lw=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
  top.legend(fontsize=6, ncol=2, frameon=False, loc="upper center",
             bbox_to_anchor=(0.5, 1.32))
  fig.tight_layout()
  out = ROOT / "paper" / "fig_loc.pdf"
  fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=150)
  print("wrote", out)

if __name__ == "__main__":
  main()
