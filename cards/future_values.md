# Leakage card: future values used as features

**Applies to:** centred rolling statistics, negative shifts, backfill, and interpolation between known points.

## What it is
A feature stored in the row for hour `t` was computed using values from after `t`.

## Why it inflates scores
The last few hours of the input window carry values from beyond the forecast time, which is what the model has to predict. Only a few hours are affected, but they are the most recent ones, and those usually matter most.

## What it looks like in code
| Code | Looks ahead by |
|---|---|
| `rolling(5, center=True)` | 2 hours |
| `shift(-1)` | 1 hour |
| `bfill()` | up to the length of the gap |
| `interpolate()` | up to the length of the gap |

## How to fix it
| Leaky | Clean |
|---|---|
| `rolling(5, center=True)` | `rolling(5)` |
| `shift(-1)` | `shift(1)` |
| `bfill()` | `ffill()` |

## Looks like a leak but isn't
- `shift(-1)` used to build the **target**. The target is supposed to be a future value.
- A backfilled gap that starts and ends before the forecast time. Both sides are already known by then.
- Known future inputs, such as the hour of the day or public holidays.

## Questions to ask of a paper
1. Is any smoothing centred?
2. How were missing values filled, and was it done on the full series?
3. If the paper doesn't say, the answer is "can't tell", not "leak".

## How we prove it
`probes/future_change.py`: change values from the forecast time onwards, and check whether earlier features move. Backfill shows up only when a gap crosses the forecast time, so the probe has to try every forecast time in the test period.
