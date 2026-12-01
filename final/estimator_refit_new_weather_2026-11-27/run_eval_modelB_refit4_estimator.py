"""COPY of final/new_weather_existing_models/run_eval.py for Model B with the ATTEMPT-4 estimator (2026-11-27; P>0.5 rule).  Only three lines differ (EST path, pin file, result label "B_refit"); see `diff`.  Original docstring follows.

Evaluation of EXISTING trained models under the UPDATED weather module (NEW 2026-11-19).  Evaluation only: no training, no fine-tuning, no checkpoint is written.

    python final/new_weather_existing_models/run_eval.py --model B --seeds 5200-5209 --conds "clear:0.0;fog:1.0;rain:1.0" --out final/new_weather_existing_models/model_b --worker 1

Models (naming of the new paper)
  B  = historical "Model C" (adaptive, proposed system): network bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt  (BEVScalarPolicy(1,6,1)), caution c = SeverityEstimator(estimator.json)
       applied to the WEATHERED front-left camera frame at every step (image-estimated, no privileged weather label).  Same interface as bev_rl/adaptive/evaluate_severity_policies.py arm C.
  A  = historical "Model A" (non-adaptive): bev_rl/adaptive/results/camera_dagger_final/e2e_ov_split_final/best.pt  (BEVScalarPolicy(1,6,0)), no caution input (the estimator runs in shadow mode, as historically).

Pipeline (verified per episode, see "weather_check"): MetaDrive 5-camera rig -> CURRENT weather.weather_utils (updated module in this clone) -> YOLO (4 views) + stereo SGBM depth -> CameraGridBuilder BEV -> policy.
Differences from the historical evaluator, all documented in reports/ (nothing else changed):
  * final.code.pipeline.make_pipeline_env: stereo speckleRange restored to the historical 2 (upstream regression removed 77 % of valid depth), YOLO views batched (identical detections), each camera weathered once
    (historical code weathered the stereo pair three times and discarded two results), bit-identical fast weather kernels (final/code/fast_weather.py, verified 18/18 cases).
  * cd.verify_frozen() is replaced by a hash check of the checkpoints + estimator (manifest files differ only by CRLF / upstream additions; see reports/).
Per-episode JSON + one CSV row are written immediately; a finished (model, condition, seed) is never repeated; workers claim tasks through cd.claim.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa: F401  (must precede metadrive on this machine)
import numpy as np

sys.path.insert(0, ".")

A_CKPT = "bev_rl/adaptive/results/camera_dagger_final/e2e_ov_split_final/best.pt"
B_CKPT = "bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt"
EST = "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json"   # CHANGED (refit estimator); original: bev_rl/adaptive/results/severity_estimator/estimator.json
EGO_LEN = 4.5
HARD_BRAKE = -2.0          # m/s^2 (same definition as final/code/analyze_final.py)
CSV_COLS = ["model", "weather", "seed", "outcome", "collision", "off_road", "route_completion", "duration_s", "steps", "mean_speed", "max_speed", "hard_brake_steps", "hard_brake_events",
            "energy_wh", "distance_m", "wh_per_km", "min_gap_m", "mean_c_hat", "wall_s"]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_conds(s): return [(c.split(":")[0], float(c.split(":")[1])) for c in s.split(";")]


def lead_gap(env):
    try:
        g = [o.y_forward_m - 0.5 * (o.length_m + EGO_LEN) for o in env.truth_objects() if abs(o.x_right_m) < 1.6 and o.y_forward_m > 0]
        return float(min(g)) if g else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", choices=["A", "B"], required=True); ap.add_argument("--seeds", default="5200-5209"); ap.add_argument("--conds", default="clear:0.0;fog:1.0;rain:1.0")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--worker", type=int, default=1); ap.add_argument("--horizon", type=int, default=1600); ap.add_argument("--density", type=float, default=0.05)
    a = ap.parse_args()
    from bev_rl.adaptive import camera_dagger as cd
    if a.worker > cd.MAX_WORKERS: return
    torch.set_num_threads(2)
    lo, hi = (a.seeds.split("-") + [a.seeds])[:2]; seeds = list(range(int(lo), int(hi) + 1)); conds = parse_conds(a.conds)
    pins = {p: sha(p) for p in (B_CKPT, EST)}; pin_file = Path("final/estimator_refit_new_weather_2026-11-27/checkpoint_sha256_refit4.json")   # CHANGED: Model B net + refit estimator only
    ref = json.loads(pin_file.read_text()) if pin_file.exists() else None
    if ref and ref != pins: raise SystemExit("checkpoint / estimator hash differs from the pinned values: refusing to evaluate")
    from bev_rl.adaptive.env import SCALE
    from bev_rl.adaptive.severity_estimator import SeverityEstimator
    class ThresholdEstimator(SeverityEstimator):   # ATTEMPT 4 (PREREGISTRATION_attempt4.md): a kind is detected iff its EMA-filtered probability > TAU; everything else is the unchanged parent
        TAU = 0.5
        def update(self, frame):
            from bev_rl.adaptive.visibility_sensor import features
            from bev_rl.adaptive.severity_estimator import predict_frames
            P, L = predict_frames(self.M, features(frame)[None])
            self.p = P[0] if self.p is None else (1 - self.ap) * self.p + self.ap * P[0]
            self.kind_hat = 1 if self.p[1] > self.TAU else (2 if self.p[2] > self.TAU else 0)   # attempt 4: the kind whose probability exceeds 0.5, else clear
            self.c_frame = float(L[0, self.kind_hat]) if self.kind_hat else 0.0
            self.c = self.c_frame if self.c is None else (1 - self.ac) * self.c + self.ac * self.c_frame
            return float(self.c)
    from final.code import pipeline as P
    net, mu, sd = cd.load_net(B_CKPT if a.model == "B" else A_CKPT, a.model == "B", torch)
    for d in ("episodes", "claims"): (a.out / d).mkdir(parents=True, exist_ok=True)
    # record, per episode, how much the CURRENT weather module changed each camera frame (mean |weathered - raw| over pixels, 0-255 scale) - evidence that the weather reaches the perception input
    rec = []; orig_wf = P.weather_frames
    def wf(raw, kind, level, seed):
        out = orig_wf(raw, kind, level, seed)
        if len(rec) < 3 or len(rec) % 100 == 0:
            rec.append({"step_index": len(rec), "mean_abs_change": {n: float(np.mean(np.abs(out[n].astype(np.int16) - raw[n].astype(np.int16)))) for n in raw}, "same_object": {n: out[n] is raw[n] for n in raw}})
        else: rec.append(None)
        return out
    P.weather_frames = wf
    import bev_policy.runtime as RT   # CHANGED (2026-11-27): the live env is built by bev_policy.runtime.make_env, whose default scenario range is [10,10010); the final seeds 32000-32049 need num_scenarios wider. Nothing else changes; the repo files are untouched.
    _orig_make_env = RT.make_env
    RT.make_env = lambda **kw: _orig_make_env(**{**kw, "num_scenarios": 40000})
    env = P.make_pipeline_env(a.density, a.horizon, 77); env.sensor = ThresholdEstimator(Path(EST)); env.c_hat = 0.0
    import weather.weather_utils as WU
    weather_src = str(Path(WU.__file__).resolve())
    csv_path = a.out / "episodes.csv"
    for kind, level in conds:
        for seed in seeds:
            name = f"{a.model}__{kind}_{level}__s{seed}"; res = a.out / "episodes" / f"{name}.json"
            if res.exists() or not cd.claim(a.out / "claims" / name): continue
            t0 = time.time(); rec.clear()
            o, _ = env.reset(options={"scenario_seed": seed, "weather": (kind, level)}); env.drng = np.random.default_rng(seed * 7 + 1); env.sensor.reset(); env.c_hat = 0.0
            tr_ = {k: [] for k in ("speed", "throttle", "steer", "c_hat", "kind_hat", "gap", "energy_wh", "depth_valid", "n_det")}
            while True:
                bev = env.student_bev(); raw = (o[:6] * SCALE).astype(np.float32)
                act = cd.student_act(net, a.model == "B", torch, bev, raw, float(env.c_hat) if a.model == "B" else 0.0, mu, sd)
                tr_["speed"].append(float(env.md.agent.speed)); tr_["c_hat"].append(float(env.c_hat)); tr_["kind_hat"].append(int(env.sensor.kind_hat)); tr_["gap"].append(lead_gap(env))
                tr_["depth_valid"].append(float(env.last_depth_valid)); tr_["n_det"].append(int(sum(len(v) for v in env.last_dets.values())))
                tr_["throttle"].append(float(act[1])); tr_["steer"].append(float(act[0]))
                o, r, te, tr, info = env.step(act); tr_["energy_wh"].append(float(info["energy_wh"]))
                if te or tr: break
            sp = np.asarray(tr_["speed"], float); dec = np.diff(sp) / 0.1 if len(sp) > 1 else np.zeros(0); hb = dec < HARD_BRAKE
            events = int(np.sum(hb & ~np.r_[False, hb[:-1]])) if len(hb) else 0
            dist_km = max(info["distance_m"] / 1000.0, 1e-3); gaps = [g for g in tr_["gap"] if g is not None]
            out = {"model": "B_refit4", "weather": f"{kind}:{level}", "kind": kind, "level": level, "seed": seed, "outcome": info["outcome"], "collision": info["outcome"] == "crash", "off_road": info["outcome"] == "off_road",
                   "steps": int(info["steps"]), "duration_s": info["steps"] * 0.1, "route_completion": float(info["route_completion"]), "energy_wh": float(info["energy_wh"]), "distance_m": float(info["distance_m"]),
                   "wh_per_km": float(info["energy_wh"] / dist_km), "mean_speed": float(info["mean_speed"]), "max_speed": float(sp.max()) if len(sp) else 0.0, "hard_brake_steps": int(hb.sum()), "hard_brake_events": events,
                   "min_gap_m": float(min(gaps)) if gaps else None, "mean_c_hat": float(np.mean(tr_["c_hat"])), "horizon": a.horizon, "density": a.density, "wall_s": round(time.time() - t0),
                   "weather_check": {"module_file": weather_src, "samples": [r_ for r_ in rec if r_]}, "info_keys": sorted(info.keys()), "trace": tr_}
            res.write_text(json.dumps(out))
            new = not csv_path.exists()
            with open(csv_path, "a", newline="") as fh:
                w = csv.DictWriter(fh, CSV_COLS, extrasaction="ignore")
                if new: w.writeheader()
                w.writerow(out)
            print(json.dumps({k: v for k, v in out.items() if k not in ("trace", "weather_check", "info_keys")}), flush=True)
    env.md.close()


if __name__ == "__main__":
    main()
