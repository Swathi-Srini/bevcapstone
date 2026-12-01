# Masked-BEV evaluation (complete pairs only)

## clear:0.0 (V = None m, n = 40 paired seeds)

| Arm | Success (Wilson) | succ/crash/off/timeout | Route compl. | Speed m/s | Duration s | Hard-brake | |steer| | Min gap m | Wh/km (all) | Wh/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 33/40 (0.68-0.91) | 33/6/0/1 | 0.912 | 7.50 | 46.7 | 0.030 | 0.07 | 4.9 | 118.6 | 38.1 |
| A | 33/40 (0.68-0.91) | 33/6/0/1 | 0.912 | 7.50 | 46.7 | 0.030 | 0.07 | 4.9 | 118.6 | 38.1 |
| A_masked | 34/40 (0.71-0.93) | 34/6/0/0 | 0.921 | 7.48 | 47.1 | 0.031 | 0.07 | 4.5 | 119.1 | 38.5 |

**A_masked vs A:** primary-only success 1, reference-only 0, exact McNemar p = 1.000; d speed -0.03 m/s (-0.42 to +0.43); d route completion +0.009; d Wh/km (both success, n=33) -0.3 (-4.20 to +3.80), -0.2 %

**A_masked vs A:** primary-only success 1, reference-only 0, exact McNemar p = 1.000; d speed -0.03 m/s (-0.42 to +0.42); d route completion +0.009; d Wh/km (both success, n=33) -0.3 (-4.27 to +3.58), -0.2 %

## fog:0.5 (V = 7.2 m, n = 40 paired seeds)

| Arm | Success (Wilson) | succ/crash/off/timeout | Route compl. | Speed m/s | Duration s | Hard-brake | |steer| | Min gap m | Wh/km (all) | Wh/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 32/40 (0.65-0.90) | 32/8/0/0 | 0.904 | 7.68 | 43.0 | 0.031 | 0.07 | 4.5 | 120.8 | 38.6 |
| A | 32/40 (0.65-0.90) | 32/8/0/0 | 0.904 | 7.68 | 43.0 | 0.031 | 0.07 | 4.5 | 120.8 | 38.6 |
| A_masked | 31/40 (0.62-0.88) | 31/9/0/0 | 0.895 | 7.29 | 45.1 | 0.043 | 0.06 | 2.9 | 146.0 | 46.6 |

**A_masked vs A:** primary-only success 3, reference-only 4, exact McNemar p = 1.000; d speed -0.39 m/s (-0.56 to -0.21); d route completion -0.009; d Wh/km (both success, n=28) +23.4 (+12.11 to +33.50), +19.6 %

**A_masked vs A:** primary-only success 3, reference-only 4, exact McNemar p = 1.000; d speed -0.39 m/s (-0.58 to -0.21); d route completion -0.009; d Wh/km (both success, n=28) +23.4 (+11.98 to +34.34), +19.6 %

## fog:1.0 (V = 2.1 m, n = 40 paired seeds)

| Arm | Success (Wilson) | succ/crash/off/timeout | Route compl. | Speed m/s | Duration s | Hard-brake | |steer| | Min gap m | Wh/km (all) | Wh/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 34/40 (0.71-0.93) | 34/6/0/0 | 0.921 | 7.66 | 44.0 | 0.029 | 0.07 | 4.8 | 117.5 | 38.1 |
| A | 34/40 (0.71-0.93) | 34/6/0/0 | 0.921 | 7.66 | 44.0 | 0.029 | 0.07 | 4.8 | 117.5 | 38.1 |
| A_masked | 0/40 (-0.00-0.09) | 0/6/34/0 | 0.359 | 7.30 | 17.2 | 0.011 | 0.03 | 4.5 | 163.0 | 17.3 |

**A_masked vs A:** primary-only success 0, reference-only 34, exact McNemar p = 0.000; d speed -0.37 m/s (-0.53 to -0.19); d route completion -0.561

**A_masked vs A:** primary-only success 0, reference-only 34, exact McNemar p = 0.000; d speed -0.37 m/s (-0.52 to -0.19); d route completion -0.561

## rain:0.5 (V = 11.4 m, n = 40 paired seeds)

| Arm | Success (Wilson) | succ/crash/off/timeout | Route compl. | Speed m/s | Duration s | Hard-brake | |steer| | Min gap m | Wh/km (all) | Wh/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 34/40 (0.71-0.93) | 34/5/0/1 | 0.921 | 7.46 | 47.5 | 0.032 | 0.07 | 5.0 | 121.6 | 39.4 |
| A | 34/40 (0.71-0.93) | 34/5/0/1 | 0.921 | 7.46 | 47.5 | 0.032 | 0.07 | 5.0 | 121.6 | 39.4 |
| A_masked | 31/40 (0.62-0.88) | 31/9/0/0 | 0.893 | 7.60 | 42.6 | 0.030 | 0.07 | 3.6 | 124.8 | 38.5 |

**A_masked vs A:** primary-only success 2, reference-only 5, exact McNemar p = 0.453; d speed +0.14 m/s (-0.14 to +0.56); d route completion -0.028; d Wh/km (both success, n=29) +3.8 (-4.40 to +12.35), +3.2 %

**A_masked vs A:** primary-only success 2, reference-only 5, exact McNemar p = 0.453; d speed +0.14 m/s (-0.15 to +0.52); d route completion -0.028; d Wh/km (both success, n=29) +3.8 (-4.17 to +12.84), +3.2 %

## rain:1.0 (V = 7.3 m, n = 39 paired seeds)

| Arm | Success (Wilson) | succ/crash/off/timeout | Route compl. | Speed m/s | Duration s | Hard-brake | |steer| | Min gap m | Wh/km (all) | Wh/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 33/39 (0.70-0.93) | 33/5/0/1 | 0.920 | 7.52 | 47.1 | 0.030 | 0.07 | 4.9 | 118.0 | 38.3 |
| A | 33/39 (0.70-0.93) | 33/5/0/1 | 0.920 | 7.52 | 47.1 | 0.030 | 0.07 | 4.9 | 118.0 | 38.3 |
| A_masked | 32/39 (0.67-0.91) | 32/7/0/0 | 0.891 | 7.16 | 45.3 | 0.047 | 0.06 | 3.6 | 153.3 | 47.8 |

**A_masked vs A:** primary-only success 3, reference-only 4, exact McNemar p = 1.000; d speed -0.37 m/s (-0.66 to +0.03); d route completion -0.028; d Wh/km (both success, n=29) +33.1 (+19.72 to +48.03), +28.1 %

**A_masked vs A:** primary-only success 3, reference-only 4, exact McNemar p = 1.000; d speed -0.37 m/s (-0.67 to +0.04); d route completion -0.028; d Wh/km (both success, n=29) +33.1 (+19.29 to +48.35), +28.1 %
