"""Shared by the extra experiments: episodes_raw.csv schema, atomic CSV writing."""
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "bev_policy" / "outputs"
MAIN_CSV = ROOT / "final" / "modelB_refit4_confirmatory_50seeds_2026-11-27" / "episodes_raw.csv"
COLS = MAIN_CSV.open(encoding="utf-8-sig").readline().strip().split(",")
CONDS = [("clear", 0.0), ("fog", 0.3), ("fog", 0.6), ("fog", 1.0), ("rain", 0.3), ("rain", 0.6), ("rain", 1.0)]
SEEDS = list(range(32000, 32050))


def flat(rec, row):
    """One episodes_raw.csv row from an episode's metadata (rec) and measurements (row)."""
    out = {c: row.get(c) for c in COLS}
    out.update({k: rec.get(k) for k in ("model", "seed", "key", "start_utc", "end_utc", "runtime_s", "attempt")})
    out["weather"], out["severity"] = rec["kind"], rec["level"]
    oc = row["outcome"]
    out.update(success=oc == "success", collision=oc == "crash", off_road=oc == "off_road", timeout=oc == "timeout")
    return out


def write_csv(folder, rows):
    folder = Path(folder)
    tmp = folder / "episodes_raw.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: int(r["seed"])))
    os.replace(tmp, folder / "episodes_raw.csv")


def rebuild_csv(folder):
    recs = [json.loads(p.read_text()) for p in sorted((Path(folder) / "records").glob("*.json"))]
    write_csv(folder, [flat(r, r["row"]) for r in recs])
    return len(recs)
