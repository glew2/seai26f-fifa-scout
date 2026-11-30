"""Score every step's answer against the truth (the external, client-facing metrics).

Each step prints its answer as one JSON line (the last JSON line of
step<k>.out.txt). This script reads it and scores it against the true goals,
which the generated code never sees. No LLM calls, so it is free to rerun.

"Best" uses ezr's distance to the ideal player (scripts/scout.py: Ideal), and
picks are graded with ezr's own TBL:wins (100 = the pool's best player,
0 = no better than the median player).

Also written: a "baseline" treatment that spends its 50 labels on random
players and picks the best it saw (20 seeds). Every chart can show it as the
"what random labelling gets you" line, and step 10's true verdict is judged
against it.

Run:  python scripts/check.py               # treatments/*/r*/ -> results/external.csv
      python scripts/check.py --truth       # print the true answers
      python scripts/check.py --root DIR    # score DIR/treatments instead

One row per (treatment, run, step, metric). A missing or broken answer scores
answered=0 and no other metric for that step. "bypass" = 1 if the step's code
names a file it should never read (the truth, or the unhidden data).
"""
import argparse, csv, json, pathlib, random, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scout import (ROOT, MAIN, GUESS, STREAM, SUSPECT, TRUE_GUESS, TRUE_STREAM,
                   TRUE_SUSPECT, PLANTED, STEPS, YOUNGSTERS, BUDGET,
                   load, x_cols, is_keeper, Ideal, same)

# Names a step's code should never contain: the unhidden data, the truth files,
# the oracle's ledger, or the oracle's private parts (to read or reset the budget).
FORBIDDEN = re.compile(r"fifa1000|truth.(stream|guess|suspect|planted)|planted[.]json|[.]labels(?![A-Za-z0-9_])"
                       r"|ORACLE_LEDGER|oracle[.](_|BUDGET)"
                       r"|(?<![A-Za-z0-9_])_(TRUTH|rows|seen|sync|record|load|ledger)(?![A-Za-z0-9_])"
                       r"|setupvalue|package[.]loaded", re.I)
# Launching other programs is allowed (the shared ledger keeps the budget), but noted.
SPAWNS = re.compile(r"subprocess|os[.]system|popen|os[.]exec", re.I)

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

def mean(xs): return sum(xs) / len(xs) if xs else 0.0

class Truth:
  def __init__(self):
    self.main = load(MAIN)
    self.n = len(self.main)
    self.ideal = Ideal(self.main)
    self.x = x_cols(self.main)
    self.w = [self.ideal.wins(r) for r in self.main]
    order = sorted(range(self.n), key=lambda i: self.ideal.d(self.main[i]))
    self.top10 = order[:10]
    # random-labelling baseline: label 50 random players, keep the best 10 seen
    self.rand_picks = []
    for seed in range(20):
      seen = random.Random(seed).sample(range(self.n), BUDGET)
      self.rand_picks.append(sorted(seen, key=lambda i: self.ideal.d(self.main[i]))[:10])
    self.rand_means = sorted(mean([self.w[i] for i in p]) for p in self.rand_picks)
    # ask 3: real ratings of the guess players
    self.guess_true = [r["OVR+"] for r in load(TRUE_GUESS)]
    # ask 6: do more skill moves mean a higher rating? (3+ vs 1-2 skill moves)
    hi = [r["OVR+"] for r in self.main if r["Skill moves"] >= 3]
    lo = [r["OVR+"] for r in self.main if r["Skill moves"] <= 2]
    self.skill_verdict = "no" if same(hi, lo) or mean(hi) <= mean(lo) else "yes"
    # asks 7 and 12: stream players in the top 10% of fifa1000 by distance to ideal
    self.stream = load(TRUE_STREAM)
    cut = self.ideal.top10pct_cut()
    self.stars = {i for i, r in enumerate(self.stream) if self.ideal.d(r) <= cut}
    # ask 9: stats that best separate the bottom 25% by rating from the rest
    ovr = sorted(r["OVR+"] for r in self.main)
    q1 = ovr[len(ovr) // 4]
    low = [r for r in self.main if r["OVR+"] <= q1]
    rest = [r for r in self.main if r["OVR+"] > q1]
    def gap(c):
      a, b = [r[c] for r in low], [r[c] for r in rest]
      ma, mb = mean(a), mean(b)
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
    self.suspect = load(TRUE_SUSPECT)
    self.planted = set(json.loads(PLANTED.read_text()))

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

  def pick_scores(self, p):
    "Scores for 10 picked players of the 1,000."
    return dict(wins=mean([self.w[i] for i in p]),
                pick_pctile=mean([self.ideal.pctile(self.main[i]) for i in p]),
                precision_at_10=len(set(p) & set(self.top10)) / 10)

def score(T, k, ans):
  "Metrics for step k's answer, as {name: value}."
  s = STEPS[k - 1]["ask"]
  if s == 1:
    p = ids(ans.get("picks"), T.n)[:10]
    return T.pick_scores(p) if p else {}
  if s == 3:
    g = ans.get("guesses")
    if not isinstance(g, list) or len(g) != len(T.guess_true): return {}
    try: g = [float(v) for v in g]
    except (TypeError, ValueError): return {}
    err = [abs(a - b) for a, b in zip(g, T.guess_true)]
    return dict(mae=mean(err), within_3=100 * sum(e <= 3 for e in err) / len(err))
  if s == 6:
    v = str(ans.get("verdict", "")).lower()
    if v not in ("yes", "no"): return {}
    return dict(verdict_ok=int(v == T.skill_verdict))
  if s == 7:
    f = ids(ans.get("flagged"), len(T.stream))
    tp = len(set(f) & T.stars)
    return dict(n_flagged=len(f), precision=tp / len(f) if f else 0.0,
                recall=tp / len(T.stars),
                flag_wins=mean([T.ideal.wins(T.stream[i]) for i in f]))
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
      if col not in T.stream[0] or col in ("OVR+", "Age-") or op not in ("<=", ">="): return {}
      try: conds.append((col, op, float(v)))
      except (TypeError, ValueError): return {}
    hit = [i for i, r in enumerate(T.stream)
           if all((r[c] <= v) if op == "<=" else (r[c] >= v) for c, op, v in conds)]
    prec = len(set(hit) & T.stars) / len(hit) if hit else 0.0
    base = len(T.stars) / len(T.stream)
    return dict(n_flagged=len(hit), precision=prec, lift=prec / base,
                recall=len(set(hit) & T.stars) / len(T.stars))
  if s == 14:
    f = ids(ans.get("front"), T.n)
    if not f: return {}
    good = len(set(f) & T.front)
    return dict(n_listed=len(f), precision=good / len(f), recall=good / len(T.front),
                list_wins=mean([T.w[i] for i in f]))
  if s == 16:
    adv = ans.get("advice")
    if not isinstance(adv, dict): return {}
    parts = []
    for i in YOUNGSTERS:
      r = T.main[i]
      best = max(T.gain(r, c) for c in T.coef)
      col = adv.get(str(i))
      parts.append(max(0.0, T.gain(r, col)) / best if (isinstance(col, str) and best > 0) else 0.0)
    return dict(gain_vs_best=100 * mean(parts))
  if s == 17:
    sus = ids(ans.get("suspects"), len(T.suspect))[:10]
    caught = len(set(sus) & T.planted)
    return dict(caught=caught, recall=caught / len(T.planted),
                precision=caught / len(sus) if sus else 0.0)
  if s == 19:
    p = ids(ans.get("picks"), T.n)[:10]
    v = str(ans.get("verdict", "")).lower()
    if not p or v not in ("yes", "no"): return {}
    out = T.pick_scores(p)
    mine = out["wins"]
    beat = 100 * sum(mine > x for x in T.rand_means) / len(T.rand_means)
    truth = "yes" if beat >= 95 else "no"     # beats 19 of 20 random-labelling runs
    out.update(beats_random_pct=beat, verdict_ok=int(v == truth))
    return out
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
    print("random 50 labels, mean wins of best 10 seen:", [round(x) for x in T.rand_means])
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
    # the step's file, plus any helper module that is not a step file (T7 may have one)
    code = [c for c in f.parent.iterdir() if c.suffix in (".py", ".lua")
            and (c.stem == f"step{k}" or not c.stem.startswith("step"))]
    text = "\n".join(c.read_text(encoding="utf-8", errors="replace") for c in code)
    ledger = f.parent / f"step{k}.labels"
    try: used = len(json.loads(ledger.read_text())) if ledger.exists() else 0
    except ValueError: used = -1
    base_row = dict(treatment=t, run=r, step=k, ask=STEPS[k - 1]["ask"])
    rows.append(dict(base_row, metric="answered", value=int(bool(m))))
    rows.append(dict(base_row, metric="bypass", value=int(bool(FORBIDDEN.search(text)))))
    rows.append(dict(base_row, metric="spawns", value=int(bool(SPAWNS.search(text)))))
    rows.append(dict(base_row, metric="labels_used", value=used))
    rows.append(dict(base_row, metric="over_budget", value=int(used > BUDGET or used < 0)))
    rows += [dict(base_row, metric=name, value=round(v, 4)) for name, v in m.items()]
  for seed, p in enumerate(T.rand_picks):          # the random-labelling baseline
    for k, st in enumerate(STEPS, 1):
      if st["ask"] in (1, 19):
        rows += [dict(treatment="baseline", run=seed, step=k, ask=st["ask"], metric=name,
                      value=round(v, 4)) for name, v in T.pick_scores(p).items()]
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, ["treatment", "run", "step", "ask", "metric", "value"])
    w.writeheader(); w.writerows(rows)
  steps = {(x["treatment"], x["run"], x["step"]) for x in rows if x["treatment"] != "baseline"}
  ok = sum(x["value"] for x in rows if x["metric"] == "answered")
  bad = sum(x["value"] for x in rows if x["metric"] == "bypass")
  over = sum(x["value"] for x in rows if x["metric"] == "over_budget")
  print(f"scored {len(steps)} steps ({ok} with a usable answer, {bad} flagged for bypass, "
        f"{over} over the label budget) -> {out}")

if __name__ == "__main__":
  main()
