"""Fit the estimator on the new-weather features (ONE fit, original recipe) and evaluate it on the held-out scenes against the pre-registered gates (PREREGISTRATION.md).

    python final/estimator_refit_new_weather_2026-11-27/fit_and_eval.py fit        (refuses to overwrite)
    python final/estimator_refit_new_weather_2026-11-27/fit_and_eval.py eval       (held-out report; never fits)
Imports fit_model / predict_frames / PROBES from bev_rl/adaptive/severity_estimator.py UNCHANGED.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from bev_rl.adaptive.severity_estimator import KINDS, PROBES, fit_model, predict_frames  # noqa: E402

D = Path("final/estimator_refit_new_weather_2026-11-27"); NEW = D / "estimator_new_weather.json"; OLD = Path("bev_rl/adaptive/results/severity_estimator/estimator.json")
EMA = 0.15


def parse(c): k, l = c.split(":"); return k, float(l)


def load(folder):
    out = []
    for f in sorted(glob.glob(str(folder / "s*.npz"))):
        z = np.load(f, allow_pickle=True); out.append((int(z["seed"]), z["t"], [str(c) for c in z["cond_names"]], z["feat"]))
    return out


def fit():
    X, kind, lvl, groups = [], [], [], []
    for seed, t, names, feat in load(D / "features_fit"):
        for j, cn in enumerate(names):
            k, l = parse(cn)
            if (k, l) in PROBES: continue
            X.append(feat[:, j]); kind += [KINDS.index(k)] * len(t); lvl += [l] * len(t); groups += [seed] * len(t)
    X = np.concatenate(X).astype(float); kind = np.array(kind); lvl = np.array(lvl)
    M = fit_model(X, kind, lvl); M["sources"] = {"fit_scenes": sorted(set(groups)), "frames": int(len(X)), "weather_module": "weather/weather_utils.py as of 2026-11-18", "note": "refit 2026-11-27, original recipe, see PREREGISTRATION.md"}
    if NEW.exists(): raise SystemExit(f"{NEW} exists; refusing to overwrite (one fit only)")
    NEW.write_text(json.dumps(M)); print("fitted on", len(X), "frames from", len(set(groups)), "scenes ->", NEW)


def evaluate(model_path, H):
    M = json.loads(Path(model_path).read_text()); res = {}; ema_a = 1 - (1 - EMA) ** 2   # held-out stride is 2 steps: the live per-step EMA expressed per sample
    for j, cn in enumerate(H[0][2]):
        k, l = parse(cn); frames = []; filt = []
        for seed, t, names, feat in H:
            P, L = predict_frames(M, feat[:, j]); kh = P.argmax(1); ch = np.array([L[i, kh[i]] if kh[i] else 0.0 for i in range(len(kh))]); frames.append((kh, ch))
            p = None; c = None; fc = []                                                # live filter simulation (EMA of kind probabilities, argmax, EMA of the level of that kind)
            for i in range(len(P)):
                p = P[i] if p is None else (1 - ema_a) * p + ema_a * P[i]; kk = int(p.argmax()); cf = L[i, kk] if kk else 0.0; c = cf if c is None else (1 - ema_a) * c + ema_a * cf; fc.append((kk, c))
            filt.append(fc)
        kh = np.concatenate([f[0] for f in frames]); ch = np.concatenate([f[1] for f in frames]); fk = np.array([x[0] for fc in filt for x in fc]); fcv = np.array([x[1] for fc in filt for x in fc])
        k0 = KINDS.index(k)
        res[cn] = dict(n=int(len(kh)), probe=(k, l) in PROBES, kind_recall=float((kh == k0).mean()), c_hat_mean=float(ch.mean()), c_true=l, bias=float(ch.mean() - l), mae=float(np.abs(ch - l).mean()),
                       clear_false_caution_rate=float((ch > 0.05).mean()) if k == "clear" else None, live_filter_kind_recall=float((fk == k0).mean()), live_filter_c_mean=float(fcv.mean()))
    return res


def gates(res):
    g = {}
    g["G1"] = all(v["kind_recall"] >= 0.95 for cn, v in res.items() if parse(cn)[0] != "clear" and parse(cn)[1] >= 0.6) and res["clear:0.0"]["kind_recall"] >= 0.95
    g["G2"] = all(abs(v["bias"]) <= 0.15 for cn, v in res.items() if parse(cn)[0] != "clear" and parse(cn)[1] >= 0.3)
    g["G3"] = res["clear:0.0"]["clear_false_caution_rate"] <= 0.05
    g["ALL_PASS"] = all(g.values()); return g


def eval_cmd():
    H = load(D / "features_heldout"); assert len(H) >= 1
    new = evaluate(NEW, H); old = evaluate(OLD, H); g = gates(new)
    out = dict(heldout_scenes=[h[0] for h in H], gates_new_estimator=g, new=new, old_estimator_same_frames=old)
    (D / "heldout_report.json").write_text(json.dumps(out, indent=1))
    L = ["# Held-out report (scenes " + ", ".join(str(h[0]) for h in H) + "; per-frame, unfiltered unless stated)", "", f"Gates (pre-registered): {g}", "",
         "| Condition | probe | n | NEW kind recall | NEW c_hat (true) | NEW bias | NEW live-filter recall | OLD kind recall | OLD c_hat |", "|---|---|---|---|---|---|---|---|---|"]
    for cn in new:
        a, b = new[cn], old[cn]
        L.append(f"| {cn} | {a['probe']} | {a['n']} | {a['kind_recall']:.2f} | {a['c_hat_mean']:.2f} ({a['c_true']}) | {a['bias']:+.2f} | {a['live_filter_kind_recall']:.2f} | {b['kind_recall']:.2f} | {b['c_hat_mean']:.2f} |")
    L += ["", f"Clear frames with c_hat > 0.05: NEW {new['clear:0.0']['clear_false_caution_rate']:.3f}, OLD {old['clear:0.0']['clear_false_caution_rate']:.3f}"]
    (D / "heldout_report.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    {"fit": fit, "eval": eval_cmd}[sys.argv[1]]()
