# seai26f-fifa-scout: the Shrinking-Code Project (CSC 491, Fall '26)

## Hypotheses

> **The Timm hypothesis.** Neuro-symbolic systems improve when
> their symbolic half is factored into small reusable structures.
> The ten skills are synonyms: one
> machine (cluster, tree, leaf) wearing ten hats. Hence an LLM, or
> a human, extends a well-factored library with less new code, and
> fewer errors, than a monolithic one.

> **The rival.** The ten skills are ten separate problems. Factoring
> buys nothing: skill i+1 costs about the same whoever writes it,
> and whatever library sits underneath.

**Win conditions.** If new code per step falls as steps go on (and `same`
says the drop is real), the Timm hypothesis wins. If it stays flat, the
rival wins.

## Layout

| Path | What |
|------|------|
| `data/fifa1000.csv` | 1,000 random players (seed 42), goals `OVR+` and `Age-` |
| `scripts/make_data.py` | Rebuilds the data file from MOOT |
| `docs/requirements.md` | The 20 scout asks, each tagged with a skill |
| `treatments/t1` ... `t7` | One folder per treatment (see below) |
| `tests/` | Tests |

## Treatments

| # | Who writes skill i+1 | Background code | Told to reuse skills 1..i? |
|--:|----------------------|-----------------|:--:|
| t1 | LLM | plain Python | no |
| t2 | LLM | plain Python | yes |
| t3 | LLM | scikit-learn | no |
| t4 | LLM | scikit-learn | yes |
| t5 | LLM | ezr | no |
| t6 | LLM | ezr | yes |
| t7 | us | our own prior skills | as much as we can |

## Steps and tags

Each finished step is committed and tagged `<treatment>-step<n>`,
for example `t2-step3`. The tag `step0` marks this empty starting point.
New code per step:

```bash
git diff --stat t2-step2..t2-step3 -- treatments/t2
```

## Run

```bash
python scripts/make_data.py     # rebuild the data (already committed)
python tests/test_data.py       # run the tests
```

Demos: one command per step, added here as steps are built.
