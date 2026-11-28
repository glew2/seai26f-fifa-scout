"""Build the data files from MOOT's all_players.csv.

Run:  python scripts/make_data.py

What it does:
  1. Downloads optimize/behavior_data/all_players.csv from MOOT (17,737 players).
  2. Drops columns that are useless or leak the answer:
       - num, Rank        (Rank just restates OVR, so keeping it is cheating)
       - text columns that MOOT zeroed out (Name, Position, Nation, ...)
  3. Sets our goals: OVR+ (higher rating is better), Age- (younger is better).
     Penalties and Strength lose their old "+" goal markers.
  4. A random 1,000 players (seed 42), as the lecturer advised on Discord
     (A23, Nov 17: "1000 rows, max, picked at random").
  5. 500 NEW players (none of the 1,000, seed 43): 200 to guess, 200 that
     arrive as a stream, and 100 checked for data entry errors (10 of them
     broken on purpose, in stat columns: "planted" errors).

Goals cost money (course glossary: "x columns are cheap observables; the y
columns are verdicts"). So every file the generated code reads shows "?" for
OVR+ and Age-. The code buys the 1,000 players' goals one at a time through
the label oracle (lib/oracle), 50 at most per run. New players can never be
labelled.

Files:
  data/scout1000.csv         the 1,000 players, goals hidden   (code reads this)
  data/guess_reports.csv     200 new players, goals hidden
  data/stream_reports.csv    200 new players, goals hidden
  data/suspect_reports.csv   100 new players, goals hidden, 10 broken
  data/fifa1000.csv          the 1,000 players WITH goals (the oracle's answers;
                             the v1 runs and the pilot read this directly)
  truth/*.csv                the new players WITH goals, for scripts/check.py
  truth/planted.json         which suspect rows are broken
"""
import csv, io, json, random, urllib.request, pathlib

URL = ("https://raw.githubusercontent.com/timm/moot/master/"
       "optimize/behavior_data/all_players.csv")
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, TRUTH = ROOT / "data", ROOT / "truth"
SEED, N = 42, 1000
NEW_SEED = 43
GOALS = ("OVR+", "Age-")

DROP = {"num", "Rank", "Name", "Position", "Preferred foot", "Height", "Weight",
        "Alternative positions", "Nation", "League", "Team", "play style", "url"}
RENAME = {"OVR": "OVR+", "Age": "Age-", "Penalties+": "Penalties", "Strength+": "Strength"}

def write(path, head, rows):
  path.parent.mkdir(exist_ok=True)
  with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(head)
    w.writerows(rows)

def hide(head, rows):
  "Same rows with the goal columns shown as '?'."
  at = [head.index(g) for g in GOALS]
  return [[("?" if j in at else v) for j, v in enumerate(r)] for r in rows]

def plant(rows, head, rng, n=10):
  """Break n rows on purpose, in stat columns, the way a typo would.
  Returns (rows, broken ids). Kinds: a digit typed twice (x10), a dropped
  digit (/10), a stray minus sign."""
  rows = [list(r) for r in rows]
  ids = sorted(rng.sample(range(len(rows)), n))
  stats = [j for j, c in enumerate(head) if c not in GOALS and not c.startswith("GK")
           and c not in ("Weak foot", "Skill moves")]
  kinds = ["x10"] * 4 + ["div10"] * 3 + ["neg"] * 3
  for i, kind in zip(ids, kinds):
    r, j = rows[i], rng.choice(stats)
    v = int(float(r[j]))
    r[j] = str(v * 10 if kind == "x10" else v // 10 if kind == "div10" else -v)
  return rows, ids

def build():
  "Returns (head, main rows, guess rows, stream rows, suspect rows, planted ids)."
  text = urllib.request.urlopen(URL).read().decode("utf-8")
  rows = list(csv.reader(io.StringIO(text)))
  head, body = rows[0], [r for r in rows[1:] if r]
  keep = [j for j, c in enumerate(head) if c not in DROP]
  random.seed(SEED)
  sample = random.sample(body, N)          # same call as always, so the 1,000 never change
  cut = lambda r: [r[j] for j in keep]
  newhead = [RENAME.get(head[j], head[j]) for j in keep]
  taken = {id(r) for r in sample}
  rest = [r for r in body if id(r) not in taken]
  rng = random.Random(NEW_SEED)
  extra = [cut(r) for r in rng.sample(rest, 500)]
  guess, stream, suspect = extra[:200], extra[200:400], extra[400:]
  suspect, planted = plant(suspect, newhead, rng)
  return newhead, [cut(r) for r in sample], guess, stream, suspect, planted

def main():
  head, main_rows, guess, stream, suspect, planted = build()
  write(DATA / "fifa1000.csv", head, main_rows)
  write(DATA / "scout1000.csv", head, hide(head, main_rows))
  for name, rows in (("guess_reports.csv", guess), ("stream_reports.csv", stream),
                     ("suspect_reports.csv", suspect)):
    write(DATA / name, head, hide(head, rows))
    write(TRUTH / name, head, rows)
  (TRUTH / "planted.json").write_text(json.dumps(planted) + "\n")
  print(f"wrote scout1000.csv + fifa1000.csv ({len(main_rows)} rows), guess/stream "
        f"({len(guess)}, {len(stream)}), suspect ({len(suspect)}, 10 planted), truth/")

if __name__ == "__main__":
  main()
