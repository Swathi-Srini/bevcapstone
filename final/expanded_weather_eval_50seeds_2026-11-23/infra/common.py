"""Shared constants and loaders for the expanded weather evaluation (2026-11-23).  EVALUATION INFRASTRUCTURE ONLY: no model, weather or pipeline code is touched.

Every episode is run by the ORIGINAL evaluation script (unchanged) in its own subprocess; this package only schedules, records and summarises.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # repo root (portable: teammates clone the repo anywhere)
OUT = ROOT / "final" / "expanded_weather_eval_50seeds_2026-11-23"
_OLD_PY = r"D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"
PY = os.environ.get("BEV_PY") or (_OLD_PY if os.path.exists(_OLD_PY) else __import__("sys").executable)   # set BEV_PY to your venv python on another machine
DENSITY, HORIZON = 0.05, 1600
SEEDS = list(range(5200, 5210)) + list(range(6040, 6080))
CONDS = [("clear", 0.0), ("fog", 0.3), ("fog", 0.6), ("fog", 1.0), ("rain", 0.3), ("rain", 0.6), ("rain", 1.0)]
MODEL_ORDER = ["A", "B", "BC_clear", "BC_sparse"]
MODELS = {
    "A": dict(script="final/RL_Model_A/code/run_eval_RL_model_A.py", ckpt="bev_policy/checkpoints/ppo_bev_adaptive_safety_v1.zip"),
    "B": dict(script="final/new_weather_existing_models/run_eval.py", ckpt="bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt"),
    "BC_clear": dict(script="final/RL_Model_A/code/run_eval_RL_model_A.py", ckpt="bev_policy/checkpoints/bc_clear_5eps_without_traffic.pt"),
    "BC_sparse": dict(script="final/RL_Model_A/code/run_eval_RL_model_A.py", ckpt="bev_policy/checkpoints/bc_sparse_traffic_5eps.pt"),
}
EXTRA_PINS = {"bev_rl/adaptive/results/severity_estimator/estimator.json": "de8a5aa33b38bc7155246b5193d9c1c09b34ce65f7ef74cfef046c48d00a94bf"}
PINS = {
    "bev_policy/checkpoints/ppo_bev_adaptive_safety_v1.zip": "d45ad3184dc24a0d9d9a0dee24742488fcea5bd6e8e06e05503b24daf2f5156f",
    "bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt": "5ccc3def852e8f0379d9bf5b5d0d6ad0a3c9f65a5072af0bafcaf33b092fca8b",
    "bev_policy/checkpoints/bc_clear_5eps_without_traffic.pt": "d66e8d393a1b40c29aaeec4558fcc8c47b97ef5c5dc022e24ffd1c204d64cc02",
    "bev_policy/checkpoints/bc_sparse_traffic_5eps.pt": "175fd1fa5b3eaf647558677921174fc637fa93cefed2dddc254b51ee695e204c",
    **EXTRA_PINS,
}
# ---- profile "refit": the same infrastructure for Model B with the REFIT estimator (2026-11-27); the default profile is unchanged ----
if os.environ.get("EVAL_PROFILE") == "refit":
    OUT = ROOT / "final" / "modelB_refit_estimator_eval_2026-11-27"
    MODEL_ORDER = ["B_refit"]
    MODELS = {"B_refit": dict(script="final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit_estimator.py", ckpt="bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt")}
    _est = "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather.json"; _pf = ROOT / "final" / "estimator_refit_new_weather_2026-11-27" / "checkpoint_sha256_refit.json"
    PINS = {MODELS["B_refit"]["ckpt"]: PINS[MODELS["B_refit"]["ckpt"]], _est: json.loads(_pf.read_text())[_est]}
    EXTRA_PINS = {}
    # Seed list for the refit queue: edit seeds.json (a JSON list of ints) when the final seed list is known; finished (condition, seed) episodes are never repeated, only missing seeds run.
    _sf = OUT / "seeds.json"
    if _sf.exists(): SEEDS = [int(s) for s in json.loads(_sf.read_text())]
elif os.environ.get("EVAL_PROFILE") == "raintest":   # does B slow down in rain when told the TRUE rain level? (evaluation only; compare with main-eval Model B, whose caution is about 0 in rain)
    OUT = ROOT / "final" / "modelB_rain_oracle_test_2026-11-27"
    MODEL_ORDER = ["B_oracle"]
    CONDS = [("rain", 0.6), ("rain", 1.0)]
    MODELS = {"B_oracle": dict(script="final/modelB_caution_ablation_2026-11-27/run_eval_modelB_caution_ablation.py", ckpt="bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt")}
    PINS = {MODELS["B_oracle"]["ckpt"]: PINS[MODELS["B_oracle"]["ckpt"]], "bev_rl/adaptive/results/severity_estimator/estimator.json": EXTRA_PINS["bev_rl/adaptive/results/severity_estimator/estimator.json"]}
    EXTRA_PINS = {}
    SEEDS = list(range(5200, 5205))
elif os.environ.get("EVAL_PROFILE") == "refit4":   # attempt-4 estimator (PREREGISTRATION_attempt4.md): the FINAL 50-seed confirmatory run, Model B only
    OUT = ROOT / "final" / "modelB_refit4_confirmatory_50seeds_2026-11-27"
    MODEL_ORDER = ["B_refit4"]
    MODELS = {"B_refit4": dict(script="final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py", ckpt="bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt")}
    _est = "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json"; _pf = ROOT / "final" / "estimator_refit_new_weather_2026-11-27" / "checkpoint_sha256_refit4.json"
    PINS = {MODELS["B_refit4"]["ckpt"]: PINS[MODELS["B_refit4"]["ckpt"]], _est: json.loads(_pf.read_text())[_est]}
    EXTRA_PINS = {}
    SEEDS = list(range(32000, 32050))   # FINAL seeds from the user; the run script widens MetaDrive num_scenarios to 40000 so they are accepted
elif os.environ.get("EVAL_PROFILE") == "refit3":   # attempt-3 estimator (PREREGISTRATION_attempt3.md); evaluated only if its gates pass
    OUT = ROOT / "final" / "modelB_refit3_estimator_eval_2026-11-27"
    MODEL_ORDER = ["B_refit3"]
    MODELS = {"B_refit3": dict(script="final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit3_estimator.py", ckpt="bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt")}
    _est = "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v3.json"; _pf = ROOT / "final" / "estimator_refit_new_weather_2026-11-27" / "checkpoint_sha256_refit3.json"
    PINS = {MODELS["B_refit3"]["ckpt"]: PINS[MODELS["B_refit3"]["ckpt"]], _est: json.loads(_pf.read_text())[_est]}
    EXTRA_PINS = {}
    SEEDS = list(range(32000, 32050))   # FINAL confirmatory seeds from the user (2026-11-27), disjoint from every earlier seed; 7 conditions x 50 = 350 episodes
elif os.environ.get("EVAL_PROFILE") == "refit2":   # attempt-2 estimator (PREREGISTRATION_attempt2.md); evaluated only if its gates pass
    OUT = ROOT / "final" / "modelB_refit2_estimator_eval_2026-11-27"
    MODEL_ORDER = ["B_refit2"]
    MODELS = {"B_refit2": dict(script="final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit2_estimator.py", ckpt="bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt")}
    _est = "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v2.json"; _pf = ROOT / "final" / "estimator_refit_new_weather_2026-11-27" / "checkpoint_sha256_refit2.json"
    PINS = {MODELS["B_refit2"]["ckpt"]: PINS[MODELS["B_refit2"]["ckpt"]], _est: json.loads(_pf.read_text())[_est]}
    EXTRA_PINS = {}
    SEEDS = list(range(5200, 5210)) + list(range(6040, 6045))
elif os.environ.get("EVAL_PROFILE") == "acap":   # speed-capped Model A control (final/modelA_speedcap_control_2026-11-27/PREREGISTRATION.md)
    OUT = ROOT / "final" / "modelA_speedcap_control_2026-11-27" / "results"
    MODEL_ORDER = ["A_cap"]
    CONDS = [("fog", 0.3), ("fog", 0.6), ("fog", 1.0)]
    MODELS = {"A_cap": dict(script="final/modelA_speedcap_control_2026-11-27/run_eval_A_speedcap.py", ckpt="bev_policy/checkpoints/ppo_bev_adaptive_safety_v1.zip")}
    PINS = {MODELS["A_cap"]["ckpt"]: PINS[MODELS["A_cap"]["ckpt"]]}
    EXTRA_PINS = {}
    SEEDS = list(range(5200, 5210))   # 10 seeds (user: finish sooner; decided before any A_cap episode ran)
elif os.environ.get("EVAL_PROFILE") == "ablation":   # caution-branch ablation: SAME Model B weights, caution = 0 / caution = true weather level (evaluation only)
    OUT = ROOT / "final" / "modelB_caution_ablation_2026-11-27"
    MODEL_ORDER = ["B_c0", "B_oracle"]
    CONDS = [("fog", 0.3), ("fog", 0.6), ("fog", 1.0)]   # clear omitted: caution is exactly 0 there, so all three arms are bit-identical to main-eval Model B (verified seeds 5200-5202); reuse those. User decision 2026-11-27: fog-focused paper; rain dropped from the ablation (episodes already run stay on disk)
    MODELS = {m: dict(script="final/modelB_caution_ablation_2026-11-27/run_eval_modelB_caution_ablation.py", ckpt="bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt") for m in MODEL_ORDER}
    PINS = {MODELS["B_c0"]["ckpt"]: PINS[MODELS["B_c0"]["ckpt"]], "bev_rl/adaptive/results/severity_estimator/estimator.json": EXTRA_PINS["bev_rl/adaptive/results/severity_estimator/estimator.json"]}
    EXTRA_PINS = {}
    SEEDS = SEEDS[:25]
    _sf = OUT / "seeds.json"
    if _sf.exists(): SEEDS = [int(s) for s in json.loads(_sf.read_text())]
TARGET = len(MODEL_ORDER) * len(CONDS) * len(SEEDS)
PRIOR_RUNTIME_S = {"B_c0": 1600, "B_oracle": 1600, "B_refit": 1600, "B_refit2": 1600, "B_refit3": 1600, "B_refit4": 1600, "A_cap": 600, "A": 600, "B": 1600, "BC_clear": 620, "BC_sparse": 620}   # from the 2026-11-22 audit; only used for the ETA before real data exists
CSV_COLS = ["model", "weather", "severity", "seed", "outcome", "success", "collision", "off_road", "timeout", "route_completion", "steps", "duration_s", "mean_speed", "max_speed",
            "hard_brake_steps", "hard_brake_events", "energy_wh", "distance_m", "wh_per_km", "min_gap_m", "mean_c_hat",
            "est_class_mode", "est_frac_clear", "est_frac_fog", "est_frac_rain", "est_mean_c", "est_max_c", "est_mean_fog_sev", "est_mean_rain_sev",
            "start_utc", "end_utc", "runtime_s", "attempt", "key"]
KIND_NAMES = {0: "clear", 1: "fog", 2: "rain"}   # SeverityEstimator: softmax order clear / fog / rain


def key_of(model, kind, level, seed): return f"{model}__{kind}_{level}__s{seed}"


def all_tasks():
    """Seed-major order: whenever the run is cut off, the completed part is paired (the same seeds for every model and condition).
    Optional OUT/plan.json {"max_seed": {"B": 6055}} stops one model after a seed (user decision 2026-11-27: old-estimator Model B stays at the seeds it has)."""
    cap = {}
    try: cap = json.loads((OUT / "plan.json").read_text())["max_seed"]
    except Exception: pass
    return [(m, k, l, s) for s in SEEDS for (k, l) in CONDS for m in MODEL_ORDER if s <= cap.get(m, 10 ** 9)]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def verify_pins():
    bad = {p: sha256(ROOT / p) for p, h in PINS.items() if sha256(ROOT / p) != h}
    return bad


def atomic_write(path, text):
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def build_cmd(model, kind, level, seed, tmp):
    m = MODELS[model]; cond = f"{kind}:{level}"; seeds = f"{seed}-{seed}"
    base = [PY, m["script"], "--out", str(tmp), "--seeds", seeds, "--conds", cond, "--density", str(DENSITY), "--horizon", str(HORIZON)]
    if model in ("B_c0", "B_oracle"): return base + ["--model", "B", "--worker", "1", "--caution", "zero" if model == "B_c0" else "oracle", "--label", model]
    if model in ("B", "B_refit", "B_refit2", "B_refit3", "B_refit4"): return base + ["--model", "B", "--worker", "1"]
    if model in ("A", "A_cap"): return base + ["--label", model]
    return base + ["--checkpoint", m["ckpt"], "--label", model]


def _num(v):
    if v is None or v == "": return None
    if isinstance(v, bool): return v
    if isinstance(v, str):
        if v in ("True", "False"): return v == "True"
        try: return float(v)
        except ValueError: return v
    return v


def flat(rec):
    """One flat CSV row from an episode record; Model B estimation columns are DERIVED from the recorded per-step trace (nothing new is measured)."""
    r = {k: _num(v) for k, v in rec["row"].items()}
    out = {c: r.get(c) for c in CSV_COLS}
    out.update(model=rec["model"], weather=rec["kind"], severity=rec["level"], seed=rec["seed"], key=rec["key"], start_utc=rec["start_utc"], end_utc=rec["end_utc"],
               runtime_s=rec["runtime_s"], attempt=rec["attempt"])
    oc = r.get("outcome"); out["success"] = oc == "success"; out["collision"] = oc == "crash"; out["off_road"] = oc == "off_road"; out["timeout"] = oc == "timeout"
    tr = rec.get("trace")
    if tr and tr.get("kind_hat"):
        kh = tr["kind_hat"]; ch = tr["c_hat"]; n = len(kh)
        fr = {k: sum(1 for x in kh if x == k) / n for k in (0, 1, 2)}
        out.update(est_class_mode=KIND_NAMES[max(fr, key=fr.get)], est_frac_clear=fr[0], est_frac_fog=fr[1], est_frac_rain=fr[2], est_mean_c=sum(ch) / n, est_max_c=max(ch))
        f = [c for c, k in zip(ch, kh) if k == 1]; ra = [c for c, k in zip(ch, kh) if k == 2]
        out["est_mean_fog_sev"] = sum(f) / len(f) if f else None; out["est_mean_rain_sev"] = sum(ra) / len(ra) if ra else None
    return out


def load_records():
    recs = []
    for p in sorted((OUT / "episodes").glob("*.json")):
        try: recs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception: continue   # a half-written file cannot exist (atomic writes); a corrupt one is ignored and re-run
    return recs


def write_raw_csv(recs):
    rows = [flat(r) for r in recs]
    rows.sort(key=lambda r: (MODEL_ORDER.index(r["model"]), r["weather"], r["severity"], r["seed"]))
    lines = []
    import io
    buf = io.StringIO(); w = csv.DictWriter(buf, CSV_COLS, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    atomic_write(OUT / "episodes_raw.csv", buf.getvalue())
    return rows


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


TARGET = len(all_tasks())   # recomputed after the plan filter (default profile: 1,232 with the old-Model-B cut)
