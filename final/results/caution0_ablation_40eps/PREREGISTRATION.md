# Caution-0 ablation, 40 episodes (written 2026-12-01, before any episode of this ablation)

**Question:** does Model B slow down in heavy weather because of its estimated caution input?

**Arms (same policy, maps, traffic and weather pixels):** estimated c (existing confirmatory episodes) against c forced to 0 (new). The only change is the value given to the network.

**Episodes (fixed now, no additions or removals after seeing results):** seeds 32000-32019, fog 1.0 and rain 1.0, density 0.05, horizon 1600. 40 new episodes.
This replaces nothing: the earlier stopped ablation (`modelB_caution_ablation_2026-11-27/`, not committed) is not used.

**Primary outcome:** per-episode max speed, paired by seed, two-sided Wilcoxon, Holm over the 2 conditions, alpha 0.05, all 20 seeds whatever their outcome.
Also reported: the share of the clear-to-weather max-speed reduction that disappears with c = 0.

**Secondary (descriptive):** outcomes, mean speed, Wh/km, hard brakes per km. 20 pairs are too few to judge success or crash differences.

**Interpretation, fixed now:**
- c = 0 raises max speed back towards clear: the slowing depends on the caution input.
- No clear change: the slowing comes from something else (for example the changed camera grid), and the paper must not attribute it to estimated severity.
- Partly back: both contribute; report the share.

**Context:** written after the 50-seed results were known; the seed choice (first 20 of the confirmatory list) does not use their outcomes. Run only after the other jobs on this laptop have finished.
