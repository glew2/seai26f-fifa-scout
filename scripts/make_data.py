"""Build data/fifa1000.csv from MOOT's all_players.csv.

Run:  python scripts/make_data.py

What it does:
  1. Downloads optimize/behavior_data/all_players.csv from MOOT (17,737 players).
  2. Drops columns that are useless or leak the answer:
       - num, Rank        (Rank just restates OVR, so keeping it is cheating)
       - text columns that MOOT zeroed out (Name, Position, Nation, ...)
  3. Sets our goals: OVR+ (higher rating is better), Age- (younger is better).
     Penalties and Strength lose their old "+" goal markers.
  4. Keeps a random 1,000 rows (seed 42), as the lecturer advised on Discord
     (A23, Nov 17: "1000 rows, max, picked at random").
"""
import csv, io, random, urllib.request, pathlib

URL = ("https://raw.githubusercontent.com/timm/moot/master/"
       "optimize/behavior_data/all_players.csv")
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "fifa1000.csv"
SEED, N = 42, 1000

DROP = {"num", "Rank", "Name", "Position", "Preferred foot", "Height", "Weight",
        "Alternative positions", "Nation", "League", "Team", "play style", "url"}
RENAME = {"OVR": "OVR+", "Age": "Age-", "Penalties+": "Penalties", "Strength+": "Strength"}

def main():
  text = urllib.request.urlopen(URL).read().decode("utf-8")
  rows = list(csv.reader(io.StringIO(text)))
  head, body = rows[0], [r for r in rows[1:] if r]
  keep = [j for j, c in enumerate(head) if c not in DROP]
  random.seed(SEED)
  sample = random.sample(body, N)
  OUT.parent.mkdir(exist_ok=True)
  with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([RENAME.get(head[j], head[j]) for j in keep])
    for r in sample:
      w.writerow([r[j] for j in keep])
  print(f"wrote {N} of {len(body)} rows, {len(keep)} columns, seed {SEED} -> {OUT}")

if __name__ == "__main__":
  main()
