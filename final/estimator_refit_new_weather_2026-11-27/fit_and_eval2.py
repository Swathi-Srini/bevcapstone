"""Attempt 2 (see PREREGISTRATION_attempt2.md). `fit` = original recipe with clear-class weight x3; `eval` = fresh held-out gates. Reuses fit_and_eval.evaluate/gates unchanged."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "."); sys.path.insert(0, "final/estimator_refit_new_weather_2026-11-27")
import bev_rl.adaptive.severity_estimator as S  # noqa: E402
from bev_rl.adaptive.severity_estimator import KINDS, PROBES  # noqa: E402
import fit_and_eval as F1  # noqa: E402

D = Path("final/estimator_refit_new_weather_2026-11-27"); NEW = D / "estimator_new_weather_v2.json"; CLEAR_W = 3.0


def fit():
    if NEW.exists(): raise SystemExit("exists; one fit only")
    X, kind, lvl, groups = [], [], [], []
    for folder in ("features_fit", "features_heldout", "features_fit2"):
        for seed, t, names, feat in F1.load(D / folder):
            for j, cn in enumerate(names):
                k, l = F1.parse(cn)
                if (k, l) in PROBES: continue
                X.append(feat[:, j]); kind += [KINDS.index(k)] * len(t); lvl += [l] * len(t); groups += [seed] * len(t)
    X = np.concatenate(X).astype(float); kind = np.array(kind); lvl = np.array(lvl)
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; w = np.zeros(len(kind))
    for k in range(3): w[kind == k] = 1.0 / max(1, (kind == k).sum())
    w[kind == 0] *= CLEAR_W
    W = S.fit_softmax(Z, kind, w, S.LAM_CLS); reg = {}
    for k in (1, 2):
        m = (kind == 0) | (kind == k); reg[k] = S.fit_ridge(Z[m], lvl[m], S.LAM_REG)
    M = {"mu": mu.tolist(), "sd": sd.tolist(), "W": W.tolist(), "reg_w": {str(k): reg[k][0].tolist() for k in reg}, "reg_b": {str(k): reg[k][1] for k in reg}, "n_train": int(len(kind)),
         "lam_cls": S.LAM_CLS, "lam_reg": S.LAM_REG, "sources": {"fit_scenes": sorted(set(groups)), "clear_weight": CLEAR_W, "note": "attempt 2, see PREREGISTRATION_attempt2.md"}}
    NEW.write_text(json.dumps(M)); print("fitted", len(X), "frames", len(set(groups)), "scenes")


def ev():
    H = F1.load(D / "features_heldout2"); assert len(H) >= 1
    new = F1.evaluate(NEW, H); old = F1.evaluate(F1.NEW, H); g = F1.gates(new)
    (D / "heldout_report_attempt2.json").write_text(json.dumps(dict(heldout_scenes=[h[0] for h in H], gates_new_estimator=g, new=new, attempt1_estimator_same_frames=old), indent=1))
    L = ["# Attempt 2 held-out report (scenes " + ", ".join(str(h[0]) for h in H) + ")", "", f"Gates: {g}", "",
         "| Condition | probe | n | v2 kind recall | v2 c_hat (true) | v2 bias | v2 live recall | attempt-1 recall | attempt-1 c_hat |", "|---|---|---|---|---|---|---|---|---|"]
    for cn in new:
        a, b = new[cn], old[cn]
        L.append(f"| {cn} | {a['probe']} | {a['n']} | {a['kind_recall']:.2f} | {a['c_hat_mean']:.2f} ({a['c_true']}) | {a['bias']:+.2f} | {a['live_filter_kind_recall']:.2f} | {b['kind_recall']:.2f} | {b['c_hat_mean']:.2f} |")
    L += ["", f"Clear frames c_hat>0.05: v2 {new['clear:0.0']['clear_false_caution_rate']:.3f}, attempt-1 {old['clear:0.0']['clear_false_caution_rate']:.3f}"]
    (D / "heldout_report_attempt2.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    {"fit": fit, "eval": ev}[sys.argv[1]]()
