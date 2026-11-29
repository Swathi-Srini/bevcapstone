"""Attempt 4 (see PREREGISTRATION_attempt4.md). fit = original recipe (fit_model, unchanged) on all 60 scenes; eval = fresh held-out 8600-8607 (stride 3) with the rule 'kind with probability > 0.5 else clear'."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "."); sys.path.insert(0, "final/estimator_refit_new_weather_2026-11-27")
from bev_rl.adaptive.severity_estimator import KINDS, PROBES, fit_model, predict_frames  # noqa: E402
import fit_and_eval as F1  # noqa: E402

D = Path("final/estimator_refit_new_weather_2026-11-27"); NEW = D / "estimator_new_weather_v4.json"; THR = 0.5; EMA = 0.15
FOLDERS = ("features_fit", "features_heldout", "features_fit2", "features_heldout2", "features_heldout3")


def fit():
    if NEW.exists(): raise SystemExit("exists; one fit only")
    X, kind, lvl, groups = [], [], [], []
    for folder in FOLDERS:
        for seed, t, names, feat in F1.load(D / folder):
            for j, cn in enumerate(names):
                k, l = F1.parse(cn)
                if (k, l) in PROBES: continue
                X.append(feat[:, j]); kind += [KINDS.index(k)] * len(t); lvl += [l] * len(t); groups += [seed] * len(t)
    X = np.concatenate(X).astype(float); M = fit_model(X, np.array(kind), np.array(lvl))
    M["sources"] = {"fit_scenes": sorted(set(groups)), "threshold": THR, "note": "attempt 4, see PREREGISTRATION_attempt4.md"}
    NEW.write_text(json.dumps(M)); print("fitted", len(X), "frames", len(set(groups)), "scenes")


def kind_of(p):   # p: (n,3) probabilities -> 0 clear / 1 fog / 2 rain
    return np.where(p[:, 1] > THR, 1, np.where(p[:, 2] > THR, 2, 0))


def evaluate(model_path, H, rule):
    M = json.loads(Path(model_path).read_text()); res = {}; a = 1 - (1 - EMA) ** 3   # held-out stride 3: the live per-step EMA expressed per sample
    for j, cn in enumerate(H[0][2]):
        k, l = F1.parse(cn); k0 = KINDS.index(k); khs, chs, fk, fc = [], [], [], []
        for seed, t, names, feat in H:
            P, L = predict_frames(M, feat[:, j])
            kh = kind_of(P) if rule else P.argmax(1); ch = np.array([L[i, kh[i]] if kh[i] else 0.0 for i in range(len(kh))]); khs.append(kh); chs.append(ch); p = None; c = None
            for i in range(len(P)):
                p = P[i] if p is None else (1 - a) * p + a * P[i]
                kk = int(kind_of(p[None])[0]) if rule else int(p.argmax())
                cf = L[i, kk] if kk else 0.0; c = cf if c is None else (1 - a) * c + a * cf; fk.append(kk); fc.append(c)
        kh = np.concatenate(khs); ch = np.concatenate(chs); fk = np.array(fk); fc = np.array(fc)
        res[cn] = dict(n=int(len(kh)), probe=(k, l) in PROBES, kind_recall=float((kh == k0).mean()), c_hat_mean=float(ch.mean()), c_true=l, bias=float(ch.mean() - l), mae=float(np.abs(ch - l).mean()),
                       clear_false_caution_rate=float((ch > 0.05).mean()) if k == "clear" else None, live_filter_kind_recall=float((fk == k0).mean()), live_filter_c_mean=float(fc.mean()))
    return res


def ev():
    H = F1.load(D / "features_heldout4"); assert len(H) >= 1
    new = evaluate(NEW, H, True); old = evaluate(F1.NEW, H, False); g = F1.gates(new)
    (D / "heldout_report_attempt4.json").write_text(json.dumps(dict(heldout_scenes=[h[0] for h in H], gates_new_estimator=g, new=new, attempt1_estimator_same_frames=old), indent=1))
    L = ["# Attempt 4 held-out report (scenes " + ", ".join(str(h[0]) for h in H) + f"), rule: kind with P > {THR}", "", f"Gates: {g}", "",
         "| Condition | probe | n | v4 kind recall | v4 c_hat (true) | v4 bias | v4 live recall | attempt-1 recall | attempt-1 c_hat |", "|---|---|---|---|---|---|---|---|---|"]
    for cn in new:
        a, b = new[cn], old[cn]
        L.append(f"| {cn} | {a['probe']} | {a['n']} | {a['kind_recall']:.2f} | {a['c_hat_mean']:.2f} ({a['c_true']}) | {a['bias']:+.2f} | {a['live_filter_kind_recall']:.2f} | {b['kind_recall']:.2f} | {b['c_hat_mean']:.2f} |")
    L += ["", f"Clear frames c_hat>0.05: v4 {new['clear:0.0']['clear_false_caution_rate']:.3f}, attempt-1 {old['clear:0.0']['clear_false_caution_rate']:.3f}"]
    (D / "heldout_report_attempt4.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    {"fit": fit, "eval": ev}[sys.argv[1]]()
