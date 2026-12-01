# Model B weather-estimation analysis

Derived from the per-step trace stored in each Model B episode JSON (`trace.kind_hat`: 0 clear / 1 fog / 2 rain; `trace.c_hat`: caution c = predicted level of the predicted kind, 0 if clear).

| Condition | n | episodes with correct modal class | frac steps clear/fog/rain | mean caution c | mean est. fog sev | mean est. rain sev | mean speed |
|---|---|---|---|---|---|---|---|
| clear | 78 | 26/78 | 1.00/0.00/0.00 | 0.00 |  | 0.10 | 7.63 |
| fog 0.3 | 78 | 2/78 | 0.79/0.21/0.00 | 0.01 | 0.05 |  | 7.65 |
| fog 0.6 | 78 | 26/78 | 0.00/1.00/0.00 | 0.29 | 0.29 |  | 7.83 |
| fog 1.0 | 78 | 26/78 | 0.00/1.00/0.00 | 0.99 | 0.99 |  | 7.34 |
| rain 0.3 | 78 | 0/78 | 1.00/0.00/0.00 | 0.00 |  | 0.13 | 7.72 |
| rain 0.6 | 77 | 0/77 | 0.99/0.00/0.01 | 0.00 |  | 0.19 | 7.67 |
| rain 1.0 | 75 | 0/75 | 0.95/0.00/0.05 | 0.02 |  | 0.38 | 7.66 |
