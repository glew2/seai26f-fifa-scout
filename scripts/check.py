"""Score every step's answer against the truth (the external, client-facing metrics).

Each step prints its answer as one JSON line (the last JSON line of
step<k>.out.txt). This script reads it and scores it. No LLM calls, so it is
free to rerun any time.

Run:  python scripts/check.py               # scores treatments/*/r*/ -> results/external.csv
      python scripts/check.py --truth       # print the true answers it scores against
      python scripts/check.py --root DIR    # score DIR/treatments instead

One row per (treatment, run, step, metric). A missing or broken answer scores
answered=0 and no other metric for that step.
"""
import argparse, csv, json, pathlib, random, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scout import (ROOT, MAIN, GUESS, STREAM, SUSPECT, PLANTED, STEPS, YOUNGSTERS,
                   load, x_cols, is_keeper, Ideal, same)

def last_json(text):
  for line in reversed(text.strip().splitlines()):
    line = line.strip()
    if line.startswith("{"):
      try:
        v = json.loads(line)
        return v if isinstance(v, dict) else None
      except json.JSONDecodeError:
        return None
  return None

def ids(v, n_rows):
  "A list of valid, distinct row numbers, in order."
  out = []
  for x in v if isinstance(v, list) else []:
    try: i = int(x)
    except (TypeError, ValueError): continue
    if 0 <= i < n_rows and i not in out: out.append(i)
  return out

class Truth:
  def __init__(self):
    self.main = load(MAIN)
    self.ideal = Ideal(self.main)
    self.x = x_cols(self.main)
    # ask 1: the true 10 best players by distance to the ideal
    order = sorted(range(len(self.main)), key=lambda i: self.ideal.d(self.main[i]))
    self.top10 = order[:10]
    # ask 3: the real ratings of the hidden players (same rows as guess_reports.csv)
    self.guess = load(GUESS)
    self.guess_true = self._real_guess_ovr()
    # ask 6: do more skill moves mean a higher rating? (3+ vs 1-2 skill moves)
    hi = [r["OVR+"] for r in self.main if r["Skill moves"] >= 3]
    lo = [r["OVR+"] for r in self.main if r["Skill moves"] <= 2]
    self.skill_verdict = "no" if same(hi, lo) or sum(hi) / len(hi) <= sum(lo) / len(lo) else "yes"
    # asks 7 and 12: stream players in the top 10% of fifa1000 by distance to ideal
    self.stream = load(STREAM)
    cut = self.ideal.top10pct_cut()
    self.stars = {i for i, r in enumerate(self.stream) if self.ideal.d(r) <= cut}
    # ask 9: stats that best separate the bottom 25% by rating from the rest
    ovr = sorted(r["OVR+"] for r in self.main)
    q1 = ovr[len(ovr) // 4]
    low = [r for r in self.main if r["OVR+"] <= q1]
    rest = [r for r in self.main if r["OVR+"] > q1]
    def gap(c):
      a, b = [r[c] for r in low], [r[c] for r in rest]
      ma, mb = sum(a) / len(a), sum(b) / len(b)
      sd = ((sum((v - ma) ** 2 for v in a) + sum((v - mb) ** 2 for v in b)) / (len(a) + len(b) - 2)) ** .5
      return abs(ma - mb) / (sd + 1e-32)
    self.blame = sorted(self.x, key=gap, reverse=True)[:5]
    # ask 14: the true trade-off list (no other player is both better and younger)
    m = self.main
    self.front = {i for i, a in enumerate(m)
                  if not any(b["OVR+"] >= a["OVR+"] and b["Age-"] <= a["Age-"]
                             and (b["OVR+"] > a["OVR+"] or b["Age-"] < a["Age-"]) for b in m)}
    # ask 16: a fixed reference model of rating from stats (least squares, outfield players)
    self.coef = self._fit()
    # ask 17: which suspect rows were broken on purpose
    self.suspect = load(SUSPECT)
    self.planted = set(json.loads(PLANTED.read_text()))

  def _real_guess_ovr(self):
    "Rebuild the hidden OVR+ values by redoing make_data's sampling (needs the network once)."
    cache = ROOT / "scripts" / ".guess_truth.json"
    if cache.exists(): return json.loads(cache.read_text())
    import make_data
    _, _, guess, _, _, _ = make_data.build()
    vals = [float(r[0]) for r in guess]     # OVR+ is the first column
    cache.write_text(json.dumps(vals))
    return vals

  def _fit(self):
    import numpy as np
    out = [r for r in self.main if not is_keeper(r)]
    cols = [c for c in self.x if not c.startswith("GK")]
    X = np.array([[r[c] for c in cols] + [1] for r in out])
    y = np.array([r["OVR+"] for r in out])
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    return dict(zip(cols, w[:-1]))

  def gain(self, row, col):
    "Rating gain the reference model predicts from +10 in col (capped at 99)."
    if col not in self.coef: return 0.0
    return self.coef[col] * max(0.0, min(10.0, 99 - row[col]))

def score(T, k, ans):
  "Metrics for step k's answer, as {name: value}."
  s = STEPS[k - 1]["ask"]
  n = len(T.main)
  if s == 1:
    p = ids(ans.get("picks"), n)[:10]
    if not p: return {}
    top = [T.main[i] for i in T.top10]; got = [T.main[i] for i in p]
    mean = lambda rs, c: sum(r[c] for r in rs) / len(rs)
    return dict(pick_pctile=sum(T.ideal.pctile(r) for r in got) / len(got),
                ovr_gap=mean(top, "OVR+") - mean(got, "OVR+"),
                age_gap=mean(got, "Age-") - mean(top, "Age-"),
                precision_at_10=len(set(p) & set(T.top10)) / 10)
  if s == 3:
    g = ans.get("guesses")
    if not isinstance(g, list) or len(g) != len(T.guess_true): return {}
    try: g = [float(v) for v in g]
    except (TypeError, ValueError): return {}
    err = [abs(a - b) for a, b in zip(g, T.guess_true)]
    return dict(mae=sum(err) / len(err), within_3=100 * sum(e <= 3 for e in err) / len(err))
  if s == 6:
    v = str(ans.get("verdict", "")).lower()
    if v not in ("yes", "no"): return {}
    return dict(verdict_ok=int(v == T.skill_verdict))
  if s == 7:
    f = ids(ans.get("flagged"), len(T.stream))
    tp = len(set(f) & T.stars)
    return dict(n_flagged=len(f),
                precision=tp / len(f) if f else 0.0,
                recall=tp / len(T.stars),
                flag_pctile=(sum(T.ideal.pctile(T.stream[i]) for i in f) / len(f)) if f else 0.0)
  if s == 9:
    st = [c for c in ans.get("stats", []) if isinstance(c, str)][:3]
    if not st: return {}
    return dict(blame_hits=sum(c in T.blame for c in st))
  if s == 12:
    rule = ans.get("rule")
    if not isinstance(rule, list) or not rule: return {}
    conds = []
    for c in rule[:3]:
      if not (isinstance(c, list) and len(c) == 3): return {}
      col, op, v = c
      if col not in T.stream[0] or col == "OVR+" or op not in ("<=", ">="): return {}
      try: conds.append((col, op, float(v)))
      except (TypeError, ValueError): return {}
    hit = [i for i, r in enumerate(T.stream)
           if all((r[c] <= v) if op == "<=" else (r[c] >= v) for c, op, v in conds)]
    prec = len(set(hit) & T.stars) / len(hit) if hit else 0.0
    base = len(T.stars) / len(T.stream)
    return dict(n_flagged=len(hit), precision=prec, lift=prec / base,
                recall=len(set(hit) & T.stars) / len(T.stars))
  if s == 14:
    f = ids(ans.get("front"), n)
    if not f: return {}
    good = len(set(f) & T.front)
    return dict(precision=good / len(f), recall=good / len(T.front))
  if s == 16:
    adv = ans.get("advice")
    if not isinstance(adv, dict): return {}
    parts = []
    for i in YOUNGSTERS:
      r = T.main[i]
      best = max(T.gain(r, c) for c in T.coef)
      col = adv.get(str(i))
      parts.append(max(0.0, T.gain(r, col)) / best if (isinstance(col, str) and best > 0) else 0.0)
    return dict(gain_vs_best=100 * sum(parts) / len(parts))
  if s == 17:
    sus = ids(ans.get("suspects"), len(T.suspect))[:10]
    caught = len(set(sus) & T.planted)
    return dict(caught=caught, recall=caught / len(T.planted),
                precision=caught / len(sus) if sus else 0.0)
  if s == 19:
    p = ids(ans.get("picks"), n)[:10]
    v = str(ans.get("verdict", "")).lower()
    if not p or v not in ("yes", "no"): return {}
    mine = sum(T.ideal.d(T.main[i]) for i in p) / len(p)
    rng = random.Random(19)
    rand = [sum(T.ideal.d(T.main[i]) for i in rng.sample(range(n), len(p))) / len(p)
            for _ in range(1000)]
    beat = 100 * sum(mine < x for x in rand) / len(rand)
    truth = "yes" if beat >= 95 else "no"
    return dict(beats_random_pct=beat, verdict_ok=int(v == truth))
  return {}

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--root", default=str(ROOT), help="folder holding treatments/ (default: repo)")
  ap.add_argument("--out", default=None, help="csv to write (default: <root>/results/external.csv)")
  ap.add_argument("--truth", action="store_true", help="print the true answers and stop")
  a = ap.parse_args()
  T = Truth()
  if a.truth:
    print("ask 1  true top 10:", T.top10)
    print("ask 6  skill moves verdict:", T.skill_verdict)
    print("ask 7  stars in stream:", len(T.stars), sorted(T.stars))
    print("ask 9  true blame top 5:", T.blame)
    print("ask 14 true front:", sorted(T.front))
    print("ask 17 planted:", sorted(T.planted))
    return
  root = pathlib.Path(a.root)
  base = root / "treatments" if (root / "treatments").exists() else root
  out = pathlib.Path(a.out) if a.out else root / "results" / "external.csv"
  rows = []
  for f in sorted(base.glob("t[1-7]/r*/step*.out.txt")):
    t, r = f.parent.parent.name, f.parent.name[1:]
    k = int(re.match(r"step(\d+)", f.name)[1])
    if k > len(STEPS): continue
    ans = last_json(f.read_text(encoding="utf-8", errors="replace"))
    m = score(T, k, ans) if ans is not None else {}
    base_row = dict(treatment=t, run=r, step=k, ask=STEPS[k - 1]["ask"])
    rows.append(dict(base_row, metric="answered", value=int(bool(m))))
    rows += [dict(base_row, metric=name, value=round(v, 4)) for name, v in m.items()]
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, ["treatment", "run", "step", "ask", "metric", "value"])
    w.writeheader(); w.writerows(rows)
  steps = {(x["treatment"], x["run"], x["step"]) for x in rows}
  ok = sum(x["value"] for x in rows if x["metric"] == "answered")
  print(f"scored {len(steps)} steps ({ok} with a usable answer) -> {out}")

if __name__ == "__main__":
  main()
