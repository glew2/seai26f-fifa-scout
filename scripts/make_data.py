"""Build the data files from MOOT's all_players.csv.

Run:  python scripts/make_data.py

What it does:
  1. Downloads optimize/behavior_data/all_players.csv from MOOT (17,737 players).
  2. Drops columns that are useless or leak the answer:
       - num, Rank        (Rank just restates OVR, so keeping it is cheating)
       - text columns that MOOT zeroed out (Name, Position, Nation, ...)
  3. Sets our goals: OVR+ (higher rating is better), Age- (younger is better).
     Penalties and Strength lose their old "+" goal markers.
  4. data/fifa1000.csv: a random 1,000 rows (seed 42), as the lecturer advised
     on Discord (A23, Nov 17: "1000 rows, max, picked at random").
  5. Three small files of NEW players (none of them in fifa1000.csv, seed 43),
     so some asks can be scored against an answer the code never sees:
       data/guess_reports.csv    200 players, OVR+ hidden as "?"  (ask 3)
       data/stream_reports.csv   200 players, all columns         (ask 7, ask 12)
       data/suspect_reports.csv  100 players, 10 of them broken on purpose
                                 ("planted" data entry errors)    (ask 17)
     Which suspect rows are broken is saved to scripts/planted.json, outside
     data/, for the checker (scripts/check.py) only. Prompts never mention it.
"""
import csv, io, json, random, urllib.request, pathlib

URL = ("https://raw.githubusercontent.com/timm/moot/master/"
       "optimize/behavior_data/all_players.csv")
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
SEED, N = 42, 1000
NEW_SEED = 43

DROP = {"num", "Rank", "Name", "Position", "Preferred foot", "Height", "Weight",
        "Alternative positions", "Nation", "League", "Team", "play style", "url"}
RENAME = {"OVR": "OVR+", "Age": "Age-", "Penalties+": "Penalties", "Strength+": "Strength"}

def write(name, head, rows):
  with open(DATA / name, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(head)
    w.writerows(rows)

def plant(rows, head, rng, n=10):
  """Break n rows on purpose, in ways a real typo could. Returns (rows, broken ids).
  Kinds: impossible age, a digit typed twice (x10), a dropped digit (/10),
  a minus sign, and a rating far above what the stats support."""
  rows = [list(r) for r in rows]
  ids = sorted(rng.sample(range(len(rows)), n))
  age, ovr = head.index("Age-"), head.index("OVR+")
  stats = [j for j, c in enumerate(head) if c not in ("Age-", "OVR+") and not c.startswith("GK")]
  kinds = ["age_low", "age_high", "x10", "x10", "div10", "div10", "neg", "neg", "ovr_high", "ovr_high"]
  for i, kind in zip(ids, kinds):
    r, j = rows[i], rng.choice(stats)
    if kind == "age_low":    r[age] = "4"
    elif kind == "age_high": r[age] = "104"
    elif kind == "x10":      r[j] = str(int(float(r[j])) * 10)
    elif kind == "div10":    r[j] = str(int(float(r[j])) // 10)
    elif kind == "neg":      r[j] = str(-int(float(r[j])))
    elif kind == "ovr_high": r[ovr] = "99"
  return rows, ids

def build():
  "Returns (head, fifa1000 rows, guess rows, stream rows, suspect rows, planted ids)."
  text = urllib.request.urlopen(URL).read().decode("utf-8")
  rows = list(csv.reader(io.StringIO(text)))
  head, body = rows[0], [r for r in rows[1:] if r]
  keep = [j for j, c in enumerate(head) if c not in DROP]
  random.seed(SEED)
  sample = random.sample(body, N)          # same call as before, so fifa1000.csv is unchanged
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
  DATA.mkdir(exist_ok=True)
  write("fifa1000.csv", head, main_rows)
  ovr = head.index("OVR+")
  write("guess_reports.csv", head, [r[:ovr] + ["?"] + r[ovr + 1:] for r in guess])
  write("stream_reports.csv", head, stream)
  write("suspect_reports.csv", head, suspect)
  (DATA.parent / "scripts" / "planted.json").write_text(json.dumps(planted) + chr(10))
  print(f"wrote fifa1000.csv ({len(main_rows)} rows), guess_reports.csv ({len(guess)}), "
        f"stream_reports.csv ({len(stream)}), suspect_reports.csv ({len(suspect)}, 10 planted)")

if __name__ == "__main__":
  main()
