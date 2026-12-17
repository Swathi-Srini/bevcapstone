# MetaDrive IDM driver on the evaluation seeds (privileged reference)

MetaDrive's stock `IDMPolicy` with default parameters, run on seeds 32000-32049 (one episode per seed), traffic density 0.05, horizon 1600 steps, same environment, scoring and energy module as the camera systems. Runner: `run_eval_idm.py`; per-episode records: `episodes/`.

**This driver reads true simulator state, not camera images, and does not use weather.** Weather in this study changes only camera pixels (friction is constant), so its episode is identical in all seven conditions: one run per seed is the whole evaluation. It is a reference for what the task allows, not a competitor to the camera systems.

| Outcome (50 episodes) | Value |
|---|---|
| Success | 47/50 = 94% (Wilson 95% interval 84-98%) |
| Crash / off-road / timeout | 3 / 0 / 0 |
| Mean speed, all episodes | 7.94 m/s (successful only 7.97) |
| Max speed, mean | 8.33 m/s |
| Estimated energy, all episodes | 92.2 Wh/km (successful only 88.1) |

How to use it in the paper: as a context row, not a significance test. A non-adaptive privileged driver succeeds 94% of the time at about 92 Wh/km; DAgger (camera only) reaches 94% in fog 1.0 and rain 1.0 at 55-57 Wh/km, so its energy saving comes from slowing down, not from a weak driver. In clear weather DAgger (64%) is well below this reference, and that gap should be stated. Energy is estimated traction energy, not battery use. No paired test was run against the camera systems; the numbers are descriptive.