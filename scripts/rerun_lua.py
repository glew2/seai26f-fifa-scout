"""Re-execute T5/T6 steps under Lua 5.1 without new LLM calls.

Rounds 6 to 8 first ran T5/T6 on a machine whose Lua was 5.4, where valid
Lua 5.1 code (the version the prompt promises) can crash. Each prompt holds
the earlier steps' code but never their output, so the generated code is the
same either way: running it again under 5.1 gives what the run should have
recorded. This updates runs_ok, json_ok, out_lines, labels_used, budget_hit
and run_secs in results/runs/<t>-r<r>.csv (new_loc and the LLM columns stay),
and logs old -> new for every step to results/lua_rerun.csv.

  python scripts/rerun_lua.py 6-8
"""
import csv, datetime, json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_ladder as L

KEEP = ["runs_ok", "json_ok", "out_lines", "labels_used", "budget_hit", "run_secs"]

def main():
  print("using", L.check_lua(), flush=True)
  log = L.ROOT / "results" / "lua_rerun.csv"
  for r in L.rounds_arg(sys.argv[1]):
    for t in ("t5", "t6"):
      f = L.run_file(t, r)
      if not f.exists(): continue
      rows = list(csv.DictReader(open(f, newline="")))
      run_dir = L.TREAT / t / f"r{r}"
      for row in rows:
        k = int(row["step"])
        ok, secs, out = L.run_step(run_dir, k, "lua")
        lab = run_dir / f"step{k}.labels"
        new = dict(runs_ok=ok, json_ok=int(L.last_json(out) is not None),
                   out_lines=len(out.strip().splitlines()),
                   labels_used=len(json.loads(lab.read_text())) if lab.exists() else 0,
                   budget_hit=int("budget of" in out), run_secs=secs)
        L.log(log, ["when", "treatment", "run", "step"] + [f"old_{c}" for c in KEEP] + [f"new_{c}" for c in KEEP],
              dict(when=datetime.datetime.now().isoformat(timespec="seconds"), treatment=t, run=r, step=k,
                   **{f"old_{c}": row[c] for c in KEEP}, **{f"new_{c}": new[c] for c in KEEP}))
        changed = row["runs_ok"] != str(ok) or row["json_ok"] != str(new["json_ok"])
        print(f"{t} r{r} step {k}: runs {row['runs_ok']}->{ok}, answer {row['json_ok']}->{new['json_ok']}, "
              f"labels {new['labels_used']}, {secs}s" + ("  CHANGED" if changed else ""), flush=True)
        row.update({c: str(v) for c, v in new.items()})
      with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, L.FIELDS); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
  main()
