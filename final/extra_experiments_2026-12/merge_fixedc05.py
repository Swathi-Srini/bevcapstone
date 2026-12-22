"""Merge fixed-caution results made on another machine into this checkout.  Only adds files; never overwrites a record.

    venv/Scripts/python.exe final/extra_experiments_2026-12/merge_fixedc05.py <other bev_policy/outputs folder>

Copies <other>/fixedc05_*/records/*.json into bev_policy/outputs/fixedc05_*/records/ (skipping episodes that already
exist here), rebuilds each episodes_raw.csv, and reports how many of the 350 episodes (50 seeds x 7 conditions) exist.
"""
import shutil
import sys
from pathlib import Path

from common_extra import CONDS, OUTPUTS, SEEDS, rebuild_csv

src = Path(sys.argv[1])
added = 0
for kind, level in CONDS:
    name = f"fixedc05_{'clear' if kind == 'clear' else f'{kind}_{level}'}"
    dst = OUTPUTS / name
    (dst / "records").mkdir(parents=True, exist_ok=True)
    for f in sorted((src / name / "records").glob("*.json")):
        if not (dst / "records" / f.name).exists():
            shutil.copy2(f, dst / "records" / f.name)
            added += 1
    rebuild_csv(dst)
have = {n: len(list((OUTPUTS / n / "records").glob("*.json"))) for n in sorted(p.name for p in OUTPUTS.glob("fixedc05_*"))}
print(f"added {added} episodes; per condition: {have}; total {sum(have.values())} of {len(CONDS) * len(SEEDS)}")
