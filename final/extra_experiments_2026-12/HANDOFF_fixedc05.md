# Handoff: run Experiment 1 (fixed caution c = 0.5)

Evaluate the trained DAgger Model B (B_refit4) with the caution input forced to c = 0.5 in all 7 conditions
(clear, fog 0.3/0.6/1.0, rain 0.3/0.6/1.0), seeds 32000-32049 = 350 episodes. Images are still weather-degraded.
Nothing is trained and no existing file is changed. Output goes to new folders `bev_policy/outputs/fixedc05_<condition>/`.

**The work is split.** The owner runs seeds **32000-32009** (70 episodes) on their own machine.
**You run seeds 32010-32049: 280 episodes** (40 seeds x 7 conditions).

**Time and resources:** CPU only (no GPU needed). About 6-10 minutes per episode, so **about 45 hours** for your part
on one machine. Needs about 6-8 GB free RAM and Python 3.11. Keep the PC plugged in; the script below keeps Windows
awake. If you have 16 GB or more free, you can run two windows at once, one with `-Seeds 32010-32029` and one with
`-Seeds 32030-32049`, which roughly halves the time. The run is restartable: start the same command again and finished
episodes are skipped.

## Setup (once)
```
git clone https://github.com/Swathi-Srini/bevcapstone.git
cd bevcapstone
git checkout extra-experiments-2026-12-fixedc05
py -3.11 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```
The model weights, the estimator and `weights/yolov8n.pt` are in the repo.

## Quick check first (about 6 minutes)
```
venv\Scripts\python.exe final\extra_experiments_2026-12\run_modelB_caution.py --mode estimated --conds clear:0.0 --seeds 32000-32000
```
Expected last line: `success steps=446`. If the steps differ, tell the owner before starting the long run.
(Route completion 0.987 and about 90 Wh/km; small differences between machines are normal.)

## The run (your part)
```
powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\run_fixedc05_part.ps1 -Seeds 32010-32049
```
Run it in its own PowerShell window and leave it open. Each finished episode adds one line to
`final\extra_experiments_2026-12\fixedc05_32010-32049.log` and a file under `bev_policy/outputs/fixedc05_<condition>/records/`.
Order is seed by seed over all 7 conditions, so a partial run is still paired.

## When it finishes
Check 280 files in total: `(Get-ChildItem bev_policy\outputs\fixedc05_*\records\*.json).Count`.
Send back the 7 folders `bev_policy/outputs/fixedc05_*` (without the `work` subfolders), or push them:
```
git checkout -b fixedc05-results-part2
git add -f bev_policy/outputs/fixedc05_*/records bev_policy/outputs/fixedc05_*/episodes_raw.csv
git commit -m "Add fixed-caution (c=0.5) results, seeds 32010-32049"
git push -u origin fixedc05-results-part2
```
Do not commit checkpoints or videos. The owner merges your episodes with theirs using `merge_fixedc05.py`.

## Prompt to paste into Claude Code on that machine
> Open this repo (branch `extra-experiments-2026-12-fixedc05`). Read `final/extra_experiments_2026-12/HANDOFF_fixedc05.md`
> and follow it: set up the venv from `requirements-lock.txt`, run the quick check and confirm it ends with `steps=446`,
> then start the run with `run_fixedc05_part.ps1 -Seeds 32010-32049` in a separate PowerShell window that keeps running
> after you finish (use `Start-Process powershell -ArgumentList '-NoExit', ...`). Do not edit any existing file,
> checkpoint or result. If a command fails twice, stop and tell me what failed. Report how many of the 280 episodes are done whenever I ask.
