# FIFA Scout: the Shrinking-Code Project

CSC 491, SE for AI, NC State, Fall 2026.

This repo tests one idea: if your code is built from small reusable
parts, each new feature should need less new code than the last. We
check that with a made-up client, a football scout, who asks ten
questions about FIFA players. We answer those questions seven
different ways and count how much new code each answer takes.

## The hypothesis and its rival

The Timm hypothesis (from the course, word for word): "Neuro-symbolic
systems improve when their symbolic half is factored into small
reusable structures. The ten skills are synonyms: one machine
(cluster, tree, leaf) wearing ten hats. Hence an LLM, or a human,
extends a well-factored library with less new code, and fewer errors,
than a monolithic one."

The rival: "The ten skills are ten separate problems. Factoring buys
nothing: skill i+1 costs about the same whoever writes it, and
whatever library sits underneath."

How we decide: if new code per step goes down as the steps go on, and
the `same` test says the drop is real, the Timm hypothesis wins. If it
stays flat, the rival wins. We also compare how often each approach
breaks.

## The data and the client

The data is 1,000 random FIFA players from the MOOT collection (seed
42). Each player has stats like pace, passing and reactions, plus two
goals we care about: a higher overall rating (`OVR+`) and a younger
age (`Age-`).

The code never gets to read those two goals for free. In
`data/scout1000.csv` they show up as `?`, and the only way to learn
them is to ask the label oracle in `lib/oracle/`, which answers for at
most 50 players per run. That is how ezr works too (its `budget` is
50), and it keeps the problem honest. An earlier try let the code read
the goals directly, and several steps turned into plain sorting. That
try is kept in `v1/` for the record.

The scout's 20 asks, each tagged with the skill it shows, are in
`docs/requirements.md`. We built ten of them, one per skill:

| Step | What the scout asks | Skill |
|--:|---|---|
| 1 | Find me unusually good young players | remember |
| 2 | Guess a player's overall rating | guess |
| 3 | Do more skill moves mean a higher rating? | certify |
| 4 | Flag reports worth a look as they come in | flow |
| 5 | Why are low-rated players low-rated? | blame |
| 6 | Give me a rule of thumb for a future star | justify |
| 7 | Show me the best trade-offs of quality vs youth | choose |
| 8 | Which one stat should this youngster work on? | fix |
| 9 | Spot a data entry error | spot |
| 10 | Does our method beat picking at random? | race |

Every step prints its answer as one line of JSON at the end, so
`scripts/check.py` can score it against the true answer. The exact
wording of each ask and how it is scored are in `scripts/scout.py`.

## The seven treatments

| # | Who writes each step | Starting code | Told to reuse earlier steps? |
|--:|---|---|:--:|
| t1 | LLM | plain Python | no |
| t2 | LLM | plain Python | yes |
| t3 | LLM | scikit-learn | no |
| t4 | LLM | scikit-learn | yes |
| t5 | LLM | ezr (Lua 5.1) | no |
| t6 | LLM | ezr (Lua 5.1) | yes |
| t7 | us, by hand | our own week 7 Python ports of ezr | as much as we can |

All LLM runs used Claude Sonnet (`--model sonnet`, which was
`claude-sonnet-5-5`). T1 to T6 were each run 10 times (N = 10), in a
balanced order so no treatment always went first. T7 was done once.

Each LLM step is a brand new `claude -p` call in an empty temp folder,
so nothing carries over between steps or runs. It has no tools, no
saved session, no settings files, no CLAUDE.md, no MCP servers and no
skills. The full flag list is in `scripts/run_ladder.py`. The only
thing the model sees is the prompt, which holds the ask, the starting
code and (for the reuse treatments) the earlier steps.

T7 starts from our own week 7 Python versions of ezr (`eg2.py` to
`eg6.py` and `rand.py`, 1,015 lines), copied into
`treatments/t7/r1/`. Those lines count as part of step 1, since that is
where they first show up. Their writing time is our own estimate. It is
kept apart from the measured time in `treatments/t7/r1/clock.json`.

## Running it

You need Python 3 with `scikit-learn` and `numpy`, Lua 5.1 for t5 and
t6 (the runner refuses any other version), and the `claude` CLI for
new LLM runs. Run everything from the repo root.

Run the LLM treatments (round r is run r of t1 to t6):

```bash
python scripts/run_ladder.py --rounds 1-10
python scripts/run_ladder.py --summary
```

Score every step's answer against the truth (writes
`results/external.csv`):

```bash
python scripts/check.py
python scripts/check.py --truth
python scripts/paper_fig.py     # the paper's figure, from results/runs
```

Record a T7 step written by hand (same columns, commits and tags as the
LLM runs):

```bash
python scripts/run_t7.py start 1
python scripts/run_t7.py try 1
python scripts/run_t7.py done 1
```

Teammates running rounds on their own machine should read
`docs/running-rounds.md` first.

## Demos

Any step of any run works on its own. Pick a treatment, a run and a
step:

```bash
cd treatments/t2/r1 && PYTHONPATH=../../../lib/oracle python step3.py
cd treatments/t4/r1 && PYTHONPATH=../../../lib/oracle python step3.py
cd treatments/t7/r1 && PYTHONPATH=../../../lib/oracle python step3.py
cd treatments/t6/r1 && LUA_PATH="../../../lib/ezr/?.lua;../../../lib/oracle/?.lua;;" lua step3.lua
```

t1 and t3 work like t2 and t4, and t5 works like t6. Change `r1` and
`step3` to see any other run or step.

## Steps and tags

Every finished step is its own commit, tagged
`v2-<treatment>-r<run>-step<n>`, for example `v2-t2-r1-step3`. That
makes 610 tags: 100 for each of t1 to t6 and 10 for t7. To see how much
new code a step added:

```bash
git diff --stat v2-t2-r1-step2..v2-t2-r1-step3 -- treatments/t2/r1
```

The runner also logs new lines per step (along with tokens, time,
labels used and whether it ran) in `results/runs/`, one csv per run.
Older tries use other tags: `exp-*` for v1 and plain
`<treatment>-r<run>-step<n>` for the first pilot.

## Statistics

`cohen`, `ks`, `cliffs` and `same` are copied unchanged from the
course's `ezr.lua` into `scripts/same.lua`, and ported to Python in
`scripts/scout.py`. Two numbers count as the same if cohen is at most
.35, cliffs is at most .195 and ks is at most 1.36. We only report a
difference when `same` says there is one.

## Tests

```bash
python tests/test_data.py     # data files match their description
python tests/test_check.py    # the scorer gives right answers full marks
python tests/test_oracle.py   # the oracle counts labels and stops at 50
```

`python scripts/make_data.py` rebuilds all the data from MOOT, though
the data is already committed.

## What is where

| Path | What it holds |
|---|---|
| `data/` | The 1,000 players with goals hidden, the same players with goals (the oracle's answers), and new players for steps 2, 4 and 9 |
| `truth/` | True answers for the new players and the 10 rows we broke on purpose, read only by `check.py` |
| `lib/oracle/` | The label oracle, in Python and Lua |
| `lib/ezr/` | The course's ezr library (Lua) |
| `docs/` | The 20 asks, and how to run rounds |
| `scripts/` | The runner, the scorer, the T7 recorder and the shared step definitions |
| `treatments/` | One folder per treatment, one subfolder per run |
| `results/` | Per run csvs, scores, usage limit pauses and errors |
| `paper/` | The report |
| `pilot/`, `v1/` | Earlier tries, kept for the record |
| `tests/` | Tests |
