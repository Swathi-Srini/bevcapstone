"""Collect the PPO-noCaution results and compare them with rs001 and BC-clear.

Read-only apart from ``<outputs>/ppo_nocaution_dagger_rs001_summary.csv``. Run from the repository root:

    python final/extra_experiments_2026-12/nocaution_baseline/analyze_nocaution.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

CONDITIONS = [("clear", 0.0), ("fog", 0.3), ("fog", 0.6), ("fog", 1.0), ("rain", 0.3), ("rain", 0.6), ("rain", 1.0)]
SEEDS = set(range(32000, 32050))
NEW, RS001, BC = "PPO-noCaution", "PPO rs001", "BC clear"
COLUMNS = ("condition", "model", "episodes", "success", "success_rate", "wilson95_low", "wilson95_high",
           "collision", "off_road", "timeout", "route_completion", "mean_speed_mps", "wh_per_km",
           "successful_wh_per_km")


def number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def mean(values) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else math.nan


def wilson(success: int, n: int, z: float = 1.959963984540054):
    p = success / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def read_rows(paths, weather_key: str, level_key: str, wh_key: str) -> dict:
    """{(weather, level): {seed: episode}}. A seed found twice is an error."""
    cells: dict = {}
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                # episodes_raw.csv writes weather as "fog", the BC files too; level is a separate column.
                key = (row[weather_key].split(":")[0], float(row[level_key]))
                seed = int(row["seed"])
                if seed in cells.setdefault(key, {}):
                    raise SystemExit(f"Seed {seed} appears twice for {key} (second copy in {path}).")
                cells[key][seed] = {
                    "outcome": row["outcome"],
                    "route": number(row.get("route_completion")),
                    "speed": number(row.get("mean_speed", row.get("mean_speed_mps"))),
                    "wh": number(row.get(wh_key)),
                }
    return cells


def summarise(condition: str, model: str, episodes: list) -> dict:
    n = len(episodes)
    success = sum(e["outcome"] == "success" for e in episodes)
    low, high = wilson(success, n)
    return {
        "condition": condition, "model": model, "episodes": n, "success": success,
        "success_rate": success / n, "wilson95_low": low, "wilson95_high": high,
        "collision": sum(e["outcome"] in ("crash", "collision") for e in episodes),
        "off_road": sum(e["outcome"] == "off_road" for e in episodes),
        "timeout": sum(e["outcome"] == "timeout" for e in episodes),
        "route_completion": mean(e["route"] for e in episodes),
        "mean_speed_mps": mean(e["speed"] for e in episodes),
        "wh_per_km": mean(e["wh"] for e in episodes),
        "successful_wh_per_km": mean(e["wh"] for e in episodes if e["outcome"] == "success"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parents[3] / "bev_policy" / "outputs")
    args = parser.parse_args()
    out = args.outputs

    new_dirs = sorted(d for d in out.glob("ppo_nocaution_dagger_rs001_*") if d.is_dir())
    hashes = {json.loads((d / "evaluation_manifest.json").read_text(encoding="utf-8"))["checkpoint_sha256"]
              for d in new_dirs if (d / "evaluation_manifest.json").exists()}
    if len(hashes) > 1:
        raise SystemExit(f"Result folders come from different checkpoints: {sorted(hashes)}")

    models = {
        NEW: read_rows([d / "episodes_raw.csv" for d in new_dirs if (d / "episodes_raw.csv").exists()],
                       "weather", "severity", "wh_per_km"),
        RS001: read_rows(sorted(out.glob("ppo_v4_rs001_*/episodes_raw.csv")), "weather", "severity", "wh_per_km"),
        BC: read_rows(sorted(out.glob("bc_clear_fixedcam_50seed/*/*.csv")),
                      "weather", "weather_level", "estimated_wh_per_km"),
    }

    table, missing = [], []
    for weather, level in CONDITIONS:
        condition = f"{weather}:{level:g}"
        have = SEEDS & set(models[NEW].get((weather, level), {}))
        if have != SEEDS:
            missing.append(f"{condition} {len(have)}/50")
        for name, cells in models.items():
            cell = cells.get((weather, level), {})
            # Reference models are cut to the seeds the new baseline has, so partial rows stay paired.
            seeds = sorted((have or SEEDS) & set(cell))
            if seeds and (name != NEW or have):
                table.append(summarise(condition, name, [cell[s] for s in seeds]))

    print(f"checkpoint SHA-256: {next(iter(hashes), 'no PPO-noCaution results yet')}")
    print(f"{'condition':<10}{'model':<15}{'n':>4}{'succ':>6}{'rate':>7}{'coll':>6}{'offrd':>6}{'tout':>6}"
          f"{'route':>7}{'m/s':>6}{'Wh/km':>8}")
    for row in table:
        print(f"{row['condition']:<10}{row['model']:<15}{row['episodes']:>4}{row['success']:>6}"
              f"{row['success_rate']:>7.2f}{row['collision']:>6}{row['off_road']:>6}{row['timeout']:>6}"
              f"{row['route_completion']:>7.2f}{row['mean_speed_mps']:>6.1f}{row['wh_per_km']:>8.1f}")
    print("BC clear used a different evaluator and BEV, and has no route completion (nan).")
    if missing:
        print("PPO-noCaution incomplete: " + ", ".join(missing))

    summary = out / "ppo_nocaution_dagger_rs001_summary.csv"
    if any(row["model"] == NEW for row in table):
        with summary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(table)
        print(f"Wrote {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
