"""Record T7 (written by hand) the same way run_ladder.py records T1 to T6.

T7's code lives in treatments/t7/r1/: step1.py ... step10.py, plus any helper
modules you like (for example base.py). It follows the same rules as the LLM
treatments: read data/scout1000.csv and the step's report file only, buy goals
from the oracle (50 labels per program run), print the JSON answer as the last
line, finish in under 60 seconds (the runner's hard stop is 120).

  python scripts/run_t7.py start 3     # start the clock on step 3
  python scripts/run_t7.py try 3       # run step 3 now, record nothing (repeat freely)
  python scripts/run_t7.py done 3      # final run of step 3: record it, commit, tag
  python scripts/run_t7.py done 3 --minutes 95   # say how long it took, if the clock is off
  python scripts/run_t7.py done 1 --base-minutes 600   # add your estimate for the
                                       # copied-in base code (week7 ports) to step 1
  python scripts/run_t7.py status      # what is recorded so far

New lines of code for a step = code lines (not blank, not only a comment)
added to ANY .py file in the folder since the last recorded step. So base
methods count in the step where you first write them, whether they sit in
stepK.py or in a helper module, and editing an earlier file counts too (with
a warning, since the LLMs could not change earlier files). That is what makes
the drop after step 1 visible.

The row goes to results/runs/t7-r1.csv with the same columns as the LLM runs.
For t7: llm_secs holds the time you spent writing the step (start to done),
in_tokens/out_tokens/cost_usd are 0, and model is "human".
Each done step is committed and tagged v2-t7-r1-stepK, like the LLM steps.
"""
import argparse, collections, datetime, json, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scout import STEPS
import run_ladder as L

T, R = "t7", 1
RUN_DIR = L.TREAT / T / f"r{R}"
CLOCK = RUN_DIR / "clock.json"     # when each step's clock started

def code_lines(text):
  return [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]

def at_tag(k, path):
  "The text of path as recorded at step k's tag ('' if it did not exist then)."
  rel = path.relative_to(L.ROOT).as_posix()
  p = L.git("show", f"{L.TAG.format(t=T, r=R, k=k)}:{rel}")
  return p.stdout if p.returncode == 0 else ""

def new_loc(k):
  "Code lines added across all .py files since step k-1 was recorded. Returns (n, notes)."
  n, notes = 0, []
  for f in sorted(RUN_DIR.glob("*.py")):
    now = collections.Counter(code_lines(f.read_text(encoding="utf-8")))
    before = collections.Counter(code_lines(at_tag(k - 1, f))) if k > 1 else collections.Counter()
    added = sum((now - before).values())
    if added:
      n += added
      notes.append(f"{f.name}: +{added}")
      m = f.stem[4:] if f.stem.startswith("step") else ""
      if m.isdigit() and int(m) < k:
        print(f"  WARNING: you changed {f.name}, an earlier step. That counts toward step {k}.")
  return n, notes

def clock():
  return json.loads(CLOCK.read_text()) if CLOCK.exists() else {}

def show(k, ok, secs, out):
  ans = L.last_json(out)
  lab = RUN_DIR / f"step{k}.labels"
  used = len(json.loads(lab.read_text())) if lab.exists() else 0
  print(out.rstrip()[-1500:])
  print(f"\n  runs: {'yes' if ok else 'NO'}, answer line: {'yes' if ans is not None else 'NO'}, "
        f"{used} labels, {secs}s" + ("  (over 60 s: too slow)" if secs > 60 else ""))
  return ans, used

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("what", choices=["start", "try", "done", "status"])
  ap.add_argument("step", nargs="?", type=int)
  ap.add_argument("--minutes", type=float, help="with done: time spent on the step, overriding the clock")
  ap.add_argument("--base-minutes", type=float, default=0,
                  help="with done: estimated time to write the copied-in base code, added to this step")
  a = ap.parse_args()
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  have = L.done_steps(T, R)
  if a.what == "status":
    for k in range(1, len(STEPS) + 1):
      x = have.get(k)
      print(f"step {k:>2}: " + (f"{x['new_loc']} new lines, runs {x['runs_ok']}, answer {x['json_ok']}, "
                                f"{float(x['llm_secs']) / 60:.0f} min" if x else "not recorded"))
    return
  k = a.step
  if not k or not 1 <= k <= len(STEPS): sys.exit(f"give a step number 1 to {len(STEPS)}")
  if k in have: sys.exit(f"step {k} is already recorded (results/runs/t7-r1.csv). Ask before redoing it.")
  missing = [j for j in range(1, k) if j not in have]
  if a.what == "done" and missing: sys.exit(f"record step(s) {missing} first, in order")
  if a.what == "start":
    c = clock(); c[str(k)] = datetime.datetime.now().isoformat(timespec="seconds")
    CLOCK.write_text(json.dumps(c, indent=1))
    st = STEPS[k - 1]
    print(f"step {k} clock started. The ask (number {st['ask']}): {L.asks()[st['ask']]}")
    if st["extra"]:
      print(st["extra"].format(guess="../../../data/guess_reports.csv",
                               stream="../../../data/stream_reports.csv",
                               suspect="../../../data/suspect_reports.csv"))
    print(f"Last line of output must be: {st['answer']}")
    return
  f = RUN_DIR / f"step{k}.py"
  if not f.exists(): sys.exit(f"write {f.relative_to(L.ROOT)} first")
  ok, secs, out = L.run_step(RUN_DIR, k, "py")
  ans, used = show(k, ok, secs, out)
  n, notes = new_loc(k)
  print(f"  new lines so far for step {k}: {n} ({', '.join(notes) or 'none'})")
  if a.what == "try": return
  if a.minutes is not None: spent = a.minutes * 60
  elif str(k) in clock():
    spent = (datetime.datetime.now() - datetime.datetime.fromisoformat(clock()[str(k)])).total_seconds()
  else:
    sys.exit("no clock for this step: run `start` first, or pass --minutes")
  if a.base_minutes:   # keep the split: measured time vs estimate for the base code
    c = clock(); c[f"{k}_split"] = dict(measured_minutes=round(spent / 60, 1),
                                         base_estimate_minutes=a.base_minutes)
    CLOCK.write_text(json.dumps(c, indent=1))
    spent += a.base_minutes * 60
  total = sum(int(x["new_loc"]) for x in have.values()) + n
  row = dict(treatment=T, run=R, step=k, ask=STEPS[k - 1]["ask"], new_loc=n, total_loc=total,
             runs_ok=ok, json_ok=int(ans is not None), out_lines=len(out.strip().splitlines()),
             imports_earlier=L.imports_earlier(f, k), labels_used=used,
             budget_hit=int("budget of" in out), in_tokens=0, out_tokens=0, cost_usd=0,
             llm_secs=round(spent), run_secs=secs, model="human", round_order="",
             who=L.git("config", "user.name").stdout.strip() or "unknown",
             finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
  L.log(L.run_file(T, R), L.FIELDS, row)
  L.git("add", str(RUN_DIR), str(L.run_file(T, R)))
  L.git("commit", "-q", "-m", f"t7 run 1 step {k}")
  L.git("tag", "-f", L.TAG.format(t=T, r=R, k=k))
  print(f"  recorded step {k}: {n} new lines, {spent / 60:.0f} min, committed and tagged "
        f"{L.TAG.format(t=T, r=R, k=k)}")

if __name__ == "__main__":
  main()
