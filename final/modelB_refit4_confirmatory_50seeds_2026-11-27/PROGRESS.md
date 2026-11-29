# Progress: expanded weather evaluation (updated 2026-11-29T15:06:54Z)

- **Completed 213 / 350 (60.86%)**; failed 0; pending 137
- Started 2026-11-27T16:20:59Z UTC; deadline (5 days) 2026-12-02T16:20:59Z UTC; elapsed 46.77 h
- Workers now: 2; average runtime per episode 1500 s; throughput 4.83 episodes/h
- **ESTIMATED** remaining 28.5 h -> estimated finish 2026-11-30T19:38:52Z UTC (an estimate, not an actual completion); deadline achievable if it holds: True
- Resources (latest sample): {'utc': '2026-11-29T15:06:54Z', 'workers': 2, 'mem_used_gb': 12.7, 'mem_avail_gb': 1.03, 'cpu_pct': 40.7, 'worker_rss_gb': 6.08, 'done': 213, 'failed': 0}; peak summed worker RAM 8.16 GB
- Blocked: False

| Model | completed / 350 |
|---|---|
| B_refit4 | 213 |

| Condition | completed / 200 |
|---|---|
| clear | 31 |
| fog 0.3 | 31 |
| fog 0.6 | 31 |
| fog 1.0 | 30 |
| rain 0.3 | 30 |
| rain 0.6 | 30 |
| rain 1.0 | 30 |

Outcomes so far: {'success': 173, 'timeout': 16, 'crash': 24}

Running now: B_refit4__fog_1.0__s32030, B_refit4__rain_0.3__s32030
