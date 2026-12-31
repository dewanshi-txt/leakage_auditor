# Leakage Auditor

A tool in progress that will read a time-series ML paper and its code, and flag possible data leakage with evidence.

**Status:** Phase 1 of 6. Five leak types (decomposition, scaling, future values, random split and window split) work end to end on small synthetic examples. It does not read papers or repositories yet.

## The idea
**Probe 1, change the future.** Change only the *future* values of a series and rebuild the features. If features from the *past* move, the pipeline used information it could not have had.

**Probe 2, compare timestamps.** List the hours each training sample touches. If any fall in the test period, the split leaks.

## Run it
```bash
pip install -r requirements.txt
python run_all.py
python -m pytest
```

## Layout
| Path | Purpose |
|---|---|
| `cards/` | One page per leak type: cause, code pattern, fix, false alarms |
| `pairs/` | Small pipelines that differ only in the leaking step |
| `probes/` | Tests that prove a leak by running the pipeline |
| `labels.csv` | The answer key |
| `run_all.py` | Runs the probe on every script and checks it against the answer key |

## Phase 1 progress
- [x] Decomposition before the split
- [x] Scaler fitted on all data
- [x] Random split on time-ordered data
- [x] Windows built before the split
- [x] Future values used as features
- [ ] Test set used for tuning

## Limits
- The examples are small and hand-made. Passing them shows that the probe works, not how accurate it is on real papers.
- "No leak found" means the probe for that script found nothing. It is not proof that a pipeline is clean.
