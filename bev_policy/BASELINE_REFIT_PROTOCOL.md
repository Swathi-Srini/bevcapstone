# BC sparse and BC clear: refit after the camera and depth-filter fixes

Written 2026-12-01, before any run with the fixed code. Written AFTER the earlier baseline results had been seen: say so in the paper.

## What was wrong
1. **Camera poses.** MetaDrive moves every sensor to one default forward pose on `env.reset`. The rig was placed once per environment object, so from the second episode all five cameras looked forward and the stereo pair was identical. In the saved 50-seed BC sparse results, front depth is above zero only for seed 32000 in each of the seven conditions.
2. **Collector.** Before this fix `collect_demos.py` supplied its own frames to `assemble()`, so it never placed the rig at all.
3. **Depth filter.** Commit 732fee6 changed the `filterSpeckles` maximum difference from 2 to the matcher's value (0).
4. **Lane lines.** The old demonstrations contain no route or boundary cells in the BEV; the current code draws them. The old checkpoints were therefore tested on inputs unlike their training inputs.

Old checkpoints and results are kept. They are not overwritten.

## Rules fixed now
* Run `python -m bev_policy.check_cameras` first. If it fails, stop.
* Same demonstration seeds as the old models. BC sparse: 402, 403, 406, 408, 409 (409 validation). BC clear: 300-304 (304 validation). If a seed is rejected by the filters, report it; do not silently substitute another.
* Demonstrations and test use the same perception settings: detector size 640, confidence 0.4, stereo scale 1.0.
* Test seeds 32000-32049; clear, fog 0.3/0.6/1.0, rain 0.3/0.6/1.0; traffic density 0.05; 1600 steps.
* The new results replace the old ones, whether better or worse. All 350 episodes per model; none dropped or rerun because of its outcome.
* One training run per model. No retraining after seeing test results.
* Record the commit hash, the commands and the checkpoint SHA-256.

## Limits
* These settings may differ from the earlier baseline runs, whose command was not recorded.
* The original collection settings (detector size, step limit) were not recorded either: this is a refit, not an exact reproduction.
* Five demonstration episodes per model, with very few braking samples. A weak baseline remains possible.
* The new BEV includes lane lines taken from the simulator. State this in the paper.
* This code has been syntax-checked only. It has not been run.

## Not covered
The PPO model initialised from BC sparse used the same camera placement. Its training command is not in this branch; its owner must decide whether to retrain it.

## Commands (PowerShell, repository root)
```powershell
git fetch origin
git checkout fix-camera-mount-and-speckle-2026-12-01
git rev-parse HEAD
python -m bev_policy.check_cameras
if ($LASTEXITCODE -ne 0) { throw "camera check failed" }

# 1. Demonstrations
foreach ($s in 402,403,406,408,409) {
  python -m bev_policy.collect_demos --episodes 1 --seed $s --max-steps 800 --traffic-density 0.05 `
    --weather clear --weather-level 0 --inference-size 640 --require-arrival --min-projected-object-frames 20 `
    --output-dir bev_policy/data/sparse_traffic_5eps_fixedcam
}
foreach ($s in 300,301,302,303,304) {
  python -m bev_policy.collect_demos --episodes 1 --seed $s --max-steps 800 --traffic-density 0.0 `
    --weather clear --weather-level 0 --inference-size 640 --require-arrival `
    --output-dir bev_policy/data/clear_5eps_fixedcam
}
# STOP and check: each folder must hold exactly the five listed seeds before training.
Get-ChildItem bev_policy/data/sparse_traffic_5eps_fixedcam, bev_policy/data/clear_5eps_fixedcam

# 2. Training
foreach ($m in @(@("sparse_traffic_5eps_fixedcam","bc_sparse_fixedcam_5eps"), @("clear_5eps_fixedcam","bc_clear_fixedcam_5eps"))) {
  python -m bev_policy.train_bc --data-dir "bev_policy/data/$($m[0])" --checkpoint "bev_policy/checkpoints/$($m[1]).pt" `
    --epochs 60 --batch-size 64 --learning-rate 3e-4 --patience 10 --bev-pool-size 1 --seed 2026
}
Get-FileHash bev_policy/checkpoints/bc_*_fixedcam_5eps.pt

# 3. Evaluation: 350 episodes per model; finished conditions are skipped if you rerun this block
$conds = @(@("clear","0.0"), @("fog","0.3"), @("fog","0.6"), @("fog","1.0"), @("rain","0.3"), @("rain","0.6"), @("rain","1.0"))
foreach ($model in "bc_sparse","bc_clear") {
  foreach ($c in $conds) {
    $out = "bev_policy/outputs/${model}_fixedcam_50seed/$($c[0])_$($c[1])"
    if (Test-Path "$out/*_n_50.json") { Write-Host "skip $out (complete)"; continue }
    python -m bev_policy.evaluate --checkpoint "bev_policy/checkpoints/${model}_fixedcam_5eps.pt" `
      --episodes 50 --seed 32000 --num-scenarios 40000 --max-steps 1600 --traffic-density 0.05 `
      --weather $c[0] --weather-level $c[1] --inference-size 640 --confidence-threshold 0.4 --stereo-scale 1.0 `
      --output-dir $out
  }
}
```
A condition that stops part-way must be run again from its first seed (results are written only at the end).
After the first condition, check in its CSV that `mean_front_stereo_valid_fraction` is above 0 for seeds 32001 onward.

## Addendum 2026-12-02 (before any test episode): schedule and stopping rule
* BC sparse is run on the main laptop (the second laptop was dropped). The caution-0 ablation finishes first.
* Test order: seeds in chunks of 10 (32000, 32010, 32020, 32030, 32040), each chunk run for clear, fog 1.0 and rain 1.0. Two worker processes: A takes chunks 32000, 32020, 32040; B takes 32010, 32030.
* Stopping rule: stop at the deadline. Report the seed chunks finished in ALL three conditions, whatever the results, and compare the proposed system on exactly those seeds. Fog 0.3/0.6 and rain 0.3/0.6 are not run unless time remains.
* The camera check and the first training are run once, with the commands above.

## Addendum 2026-12-02 (after demonstrations, before any test episode): rejected demonstration seeds
`check_cameras` passed (front depth valid 0.51 and 0.50; side and rear views differ from the front). With the fixed cameras and the minimum of 20 frames containing a detected vehicle, seeds 403 (0 frames), 406 (1) and 409 (0) were rejected; 402 (44 frames) and 408 (400) were saved. Training needs at least three episodes.
Decision (owner, 2026-12-02): keep the same five seeds and collect 403, 406 and 409 again with the vehicle-frame minimum set to 0 (arrival still required). 402 and 408 keep the minimum of 20. These three demonstrations may contain few or no vehicles. State this in the paper.

## Addendum 2026-12-02 (before any fog/rain test episode): all seven conditions
Decision (owner): also run fog 0.3, fog 0.6, rain 0.3 and rain 0.6 on seeds 32000-32049, in 10-seed chunks ordered by seed chunk first, then fog 0.3, fog 0.6, rain 0.3, rain 0.6. A worker starts these only after its own clear / fog 1.0 / rain 1.0 chunks are finished. The earlier stopping rule applies: at the deadline, report only seed chunks finished in every condition run, and compare the proposed system on exactly those seeds.
