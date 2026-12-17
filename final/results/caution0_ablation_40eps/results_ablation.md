# Caution forced to 0 against estimated caution (same policy, same seeds)

| Condition | Pairs | Arm | Success | Crash | Timeout | Max speed | Mean speed | Wh/km | Hard brakes per km |
|---|---|---|---|---|---|---|---|---|---|
| fog 1.0 | 20 | clear (estimated c) | 15/20 | 3/20 | 2/20 | 8.37 | 7.12 | 108.2 | 24.5 |
| fog 1.0 | 20 | fog (estimated c) | 18/20 | 2/20 | 0/20 | 5.65 | 5.48 | 55.8 | 6.2 |
| fog 1.0 | 20 | fog (c = 0) | 15/20 | 3/20 | 2/20 | 8.37 | 7.16 | 106.0 | 21.6 |
| rain 1.0 | 20 | clear (estimated c) | 15/20 | 3/20 | 2/20 | 8.37 | 7.12 | 108.2 | 24.5 |
| rain 1.0 | 20 | rain (estimated c) | 18/20 | 2/20 | 0/20 | 5.73 | 5.48 | 57.0 | 4.7 |
| rain 1.0 | 20 | rain (c = 0) | 16/20 | 3/20 | 1/20 | 8.37 | 7.44 | 105.8 | 16.6 |

## Primary test: max speed, c = 0 against estimated c (paired Wilcoxon, Holm over the 2 conditions)

| Condition | Pairs | Max speed difference (m/s) | p | Holm p | Share of the clear-to-weather reduction that disappears with c = 0 |
|---|---|---|---|---|---|
| fog 1.0 | 20 | +2.72 | 1.9e-06 | 3.8e-06 | 100% |
| rain 1.0 | 20 | +2.64 | 1.9e-06 | 3.8e-06 | 100% |

Episodes finished: 40 of 40.
