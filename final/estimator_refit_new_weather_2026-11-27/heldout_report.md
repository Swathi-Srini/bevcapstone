# Held-out report (scenes 8200, 8201, 8202, 8203, 8204, 8205, 8206, 8207; per-frame, unfiltered unless stated)

Gates (pre-registered): {'G1': False, 'G2': True, 'G3': False, 'ALL_PASS': False}

| Condition | probe | n | NEW kind recall | NEW c_hat (true) | NEW bias | NEW live-filter recall | OLD kind recall | OLD c_hat |
|---|---|---|---|---|---|---|---|---|
| clear:0.0 | False | 1622 | 0.93 | 0.01 (0.0) | +0.01 | 0.95 | 1.00 | 0.00 |
| fog:0.3 | False | 1622 | 0.99 | 0.27 (0.3) | -0.03 | 0.99 | 0.01 | 0.00 |
| fog:0.45 | True | 1622 | 1.00 | 0.40 (0.45) | -0.05 | 1.00 | 0.99 | 0.14 |
| fog:0.6 | True | 1622 | 1.00 | 0.56 (0.6) | -0.04 | 1.00 | 1.00 | 0.27 |
| fog:0.8 | False | 1622 | 1.00 | 0.81 (0.8) | +0.01 | 1.00 | 1.00 | 0.58 |
| fog:1.0 | False | 1622 | 1.00 | 1.00 (1.0) | -0.00 | 1.00 | 1.00 | 0.99 |
| rain:0.2 | False | 1622 | 0.38 | 0.09 (0.2) | -0.11 | 0.38 | 0.00 | 0.00 |
| rain:0.3 | True | 1622 | 0.70 | 0.21 (0.3) | -0.09 | 0.70 | 0.00 | 0.00 |
| rain:0.45 | True | 1622 | 0.97 | 0.42 (0.45) | -0.03 | 0.98 | 0.00 | 0.00 |
| rain:0.6 | False | 1622 | 1.00 | 0.58 (0.6) | -0.02 | 1.00 | 0.00 | 0.00 |
| rain:1.0 | False | 1622 | 1.00 | 0.97 (1.0) | -0.03 | 1.00 | 0.00 | 0.00 |

Clear frames with c_hat > 0.05: NEW 0.066, OLD 0.000
