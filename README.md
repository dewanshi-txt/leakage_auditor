# Leakage Auditor

A tool in progress that will read a time-series ML paper and its code, and flag possible data leakage with evidence.

**Status:** Phase 1 of 6. One leak type (decomposition) works end to end on small synthetic examples. It does not read papers or repositories yet.

## The idea
Change only the *future* values of a series and rebuild the features. If features from the *past* move, the pipeline used information it could not have had.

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
- [ ] Scaler, imputer or feature selection fitted on all data
- [ ] Random split on time-ordered data
- [ ] Windows built before the split
- [ ] Future values used as features
- [ ] Test set used for tuning

## Limits
- The examples are small and hand-made. Passing them shows that the probe works, not how accurate it is on real papers.
- "No leak found" means this probe found nothing at the cuts it tried. It is not proof that a pipeline is clean.
