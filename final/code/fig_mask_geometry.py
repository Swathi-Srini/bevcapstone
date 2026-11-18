"""Figure: visibility mask geometry on a real BEV (NEW 2026-11-19).  Illustrative scene at density 0.30 (so that vehicles are inside the 17.5 m window); the SAME BEV is masked for every weather.

    python final/code/fig_mask_geometry.py --out final/figures/mask_geometry
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch
import numpy as np

sys.path.insert(0, ".")
from final.code import visibility_mask as VM
from final.code.masked_env import MaskedBEVEnv
from final.code.pilot_mask import load_a, act


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=6901); a = ap.parse_args(); a.out.parent.mkdir(parents=True, exist_ok=True)
    net, mu, sd = load_a(); env = MaskedBEVEnv([a.seed], traffic_density=0.30, horizon=600, masked=False, mu=mu, sd=sd)
    obs, _ = env.reset(options={"scenario_seed": a.seed, "weather": ("clear", 0.0)}); best, best_n = None, -1
    for t in range(400):
        obs, r, te, tr, out = env.step(act(net, obs)); n = int((env.raw_bev == 1.0).sum())
        if n > best_n and abs(env.raw_bev[:, 0:3]).sum() >= 0: best, best_n = env.raw_bev.copy(), n
        if te or tr: break
    env.close(); np.save(a.out.with_suffix(".npy"), best)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cols = {-1.0: "#6b6b6b", 0.0: "#f2f2f2", 0.5: "#2f7fd8", 0.8: "#e8a317", 0.9: "#2aa84a", 1.0: "#d62728"}; vals = sorted(cols)
    cmap = ListedColormap([cols[v] for v in vals]); norm = BoundaryNorm([-1.5, -0.5, 0.25, 0.65, 0.85, 0.95, 1.5], cmap.N)
    panels = [("clear", 0.0)] + [("fog", L) for L in (0.25, 0.5, 0.75, 1.0)] + [("rain", L) for L in (0.25, 0.5, 0.75, 1.0)]
    fig, axs = plt.subplots(2, 5, figsize=(13, 6.2)); axs = axs.ravel(); axs[5].axis("off")
    order = [0, 1, 2, 3, 4, None, 5, 6, 7, 8]
    for ax, idx in zip(axs, order):
        if idx is None: continue
        kind, L = panels[idx]; V = VM.visibility_distance_m(kind, L); img = VM.apply_mask(best, V)
        ax.imshow(img, cmap=cmap, norm=norm, extent=[-10, 10, -2.5, 17.5], interpolation="nearest", aspect="equal")
        if V is not None:
            th = np.linspace(-np.pi / 2, np.pi / 2 + 0.0, 200); ax.plot(V * np.sin(np.linspace(-np.pi, np.pi, 400)), V * np.cos(np.linspace(-np.pi, np.pi, 400)), "k--", lw=0.8)
        ax.set_xlim(-10, 10); ax.set_ylim(-2.5, 17.5)
        ax.set_title(("clear: V = none" if V is None else f"{kind} {L:g}: V = {V:.1f} m") + f"\nvisible cells {int(VM.mask(V).sum())}/4096", fontsize=9); ax.set_xticks([-10, 0, 10]); ax.set_yticks([0, 10]); ax.tick_params(labelsize=7)
    axs[5].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cols[v]) for v in vals], labels=["hidden / unknown", "free", "route centreline (kept)", "lane boundary", "ego (kept)", "vehicle"], loc="center", fontsize=9, frameon=False)
    fig.suptitle("Visibility-distance BEV mask on one scene (x right, y forward, metres; dashed circle = visibility distance V)", fontsize=10); fig.tight_layout(); fig.savefig(a.out.with_suffix(".png"), dpi=170); fig.savefig(a.out.with_suffix(".pdf"))
    print("saved", a.out, "occupied cells in scene", best_n)


if __name__ == "__main__":
    main()
