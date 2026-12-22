"""Rule-based baseline: IDM car following + pure-pursuit lane keeping.

PRIVILEGED INFORMATION: the lead vehicle's gap and speed, and the route lane geometry, are read from MetaDrive's
ground-truth state.  The controller does not use the camera to see the road or traffic, so it is a reference for the
task, not a like-for-like competitor of the camera policy.

capped : desired speed v*(c) = 30 (1 - c/3) / 3.6 m/s with c from the paper's v4 estimator on the weathered
         front-left image (same frame and same weather noise seed as the DAgger evaluator).
nocap  : desired speed 30/3.6 m/s (c = 0).  Weather changes only pixels (friction is constant), so one run per seed
         is copied to all seven conditions.

Environment, outcome classification and energy are those of the paper's evaluator.

    venv/Scripts/python.exe final/extra_experiments_2026-12/idm_baseline.py --variant capped
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

from common_extra import CONDS, ROOT, OUTPUTS, rebuild_csv

T_HEADWAY, S0, A_MAX, B_COMF, DELTA = 1.5, 2.0, 1.5, 2.0, 4.0
V_MAX = 30.0 / 3.6
EGO_LEN, WHEELBASE = 4.5, 2.6
LOOK_MIN, LOOK_GAIN, STEER_GAIN = 5.0, 0.8, 1.0    # pure pursuit: lookahead = max(LOOK_MIN, LOOK_GAIN * v)
KP_SPEED, KFF_ACCEL = 0.6, 0.25                    # pedal = KP * (v_ref - v) + KFF * a_idm
EST = "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def route_chain(md, ahead=60.0):
    """Lanes along the route starting with the ego's lane, covering at least `ahead` metres -> (lanes, ego s)."""
    ag = md.agent
    lane = ag.lane
    nodes = list(ag.navigation.checkpoints)
    graph = md.current_map.road_network.graph
    lanes = [lane]
    s0 = float(lane.local_coordinates(ag.position)[0])
    covered = lane.length - s0
    start, end, idx = lane.index
    i = nodes.index(end) if end in nodes else None
    while covered < ahead and i is not None and i + 1 < len(nodes):
        seg = graph[nodes[i]][nodes[i + 1]]
        lanes.append(seg[min(idx, len(seg) - 1)])
        covered += lanes[-1].length
        i += 1
    return lanes, s0


def point_at(lanes, s0, dist):
    s = s0 + dist
    for lane in lanes[:-1]:
        if s <= lane.length:
            return lane.position(s, 0.0)
        s -= lane.length
    return lanes[-1].position(s, 0.0)


def lead_vehicle(md, lanes, s0):
    """Nearest object ahead on the route lanes -> (bumper gap m, speed along lane m/s) or None."""
    ag, best = md.agent, None
    for obj in md.engine.get_objects(lambda o: hasattr(o, "speed")).values():
        if obj is ag:
            continue
        offset = -s0
        for lane in lanes:
            s, lat = lane.local_coordinates(obj.position)
            if 0.0 <= s <= lane.length and abs(lat) < 0.5 * lane.width_at(float(s)) and offset + s > 0:
                gap = offset + s - 0.5 * (getattr(obj, "LENGTH", EGO_LEN) + EGO_LEN)
                v = float(obj.speed) * math.cos(wrap(float(obj.heading_theta) - float(lane.heading_theta_at(float(s)))))
                if best is None or gap < best[0]:
                    best = (gap, v)
                break
            offset += lane.length
    return best


class Controller:
    def __init__(self):
        self.v_ref = 0.0

    def act(self, md, v0):
        ag = md.agent
        v = float(ag.speed)
        lanes, s0 = route_chain(md)
        look = max(LOOK_MIN, LOOK_GAIN * v)
        target = point_at(lanes, s0, look)
        dx, dy = target[0] - ag.position[0], target[1] - ag.position[1]
        alpha = wrap(math.atan2(dy, dx) - float(ag.heading_theta))
        delta = math.atan2(2 * WHEELBASE * math.sin(alpha), max(math.hypot(dx, dy), 1.0))
        steer = STEER_GAIN * delta / math.radians(ag.config["max_steering"] if "max_steering" in ag.config else 40.0)
        accel = 1.0 - (v / v0) ** DELTA
        lead = lead_vehicle(md, lanes, s0)
        if lead is not None:
            gap, v_lead = lead
            s_star = S0 + max(0.0, v * T_HEADWAY + v * (v - v_lead) / (2 * math.sqrt(A_MAX * B_COMF)))
            accel -= (s_star / max(gap, 0.1)) ** 2
        accel = max(A_MAX * accel, -8.0)
        # reference speed integrates the IDM acceleration and never runs far ahead of the real speed
        self.v_ref = min(max(self.v_ref + accel * 0.1, 0.0), v0, v + 1.0)
        pedal = KP_SPEED * (self.v_ref - v) + KFF_ACCEL * accel
        return [max(-1.0, min(1.0, steer)), max(-1.0, min(1.0, pedal))]


def make_env():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import torch  # noqa: F401  (must precede metadrive on this machine)
    from final.code import pipeline as P
    import bev_policy.runtime as RT
    original = RT.make_env
    RT.make_env = lambda **kw: original(**{**kw, "num_scenarios": 40000})
    return P.make_pipeline_env(0.05, 1600, 77)


def make_estimator():
    from pathlib import Path
    from bev_rl.adaptive.severity_estimator import SeverityEstimator, predict_frames
    from bev_rl.adaptive.visibility_sensor import features

    class Threshold(SeverityEstimator):      # identical to the DAgger evaluator
        def update(self, frame):
            P, L = predict_frames(self.M, features(frame)[None])
            self.p = P[0] if self.p is None else (1 - self.ap) * self.p + self.ap * P[0]
            self.kind_hat = 1 if self.p[1] > 0.5 else (2 if self.p[2] > 0.5 else 0)
            self.c_frame = float(L[0, self.kind_hat]) if self.kind_hat else 0.0
            self.c = self.c_frame if self.c is None else (1 - self.ac) * self.c + self.ac * self.c_frame
            return float(self.c)

    return Threshold(Path(EST))


def front_left(md, kind, level, step):
    """The weathered front-left frame the DAgger evaluator would see at this step."""
    import numpy as np
    from manual_drive_stereo_yolo_weather import apply_synchronized_stereo_weather, frame_from_sensor
    left = frame_from_sensor(md, "front_left_camera")
    if kind == "clear" or level <= 0:
        return left
    np.random.seed(20261114 + int(md.engine.global_seed) * 100003 + step)
    return apply_synchronized_stereo_weather(left, frame_from_sensor(md, "front_right_camera"), kind, level)[0]


def episode(env, sensor, kind, level, seed):
    import numpy as np
    env.reset(options={"scenario_seed": seed, "weather": (kind, level)})
    ctl, speed, c_hat, gaps = Controller(), [], [], []
    if sensor:
        sensor.reset()
    step = 0
    while True:
        c = sensor.update(front_left(env.md, kind, level, step)) if sensor else 0.0
        lead = lead_vehicle(env.md, *route_chain(env.md))
        gaps += [lead[0]] if lead else []
        speed.append(float(env.md.agent.speed))
        c_hat.append(c)
        _, _, term, trunc, info = env.step(ctl.act(env.md, V_MAX * (1 - c / 3.0)))
        step += 1
        if term or trunc:
            break
    sp = np.asarray(speed)
    hard = np.diff(sp) / 0.1 < -2.0
    dist_km = max(info["distance_m"] / 1000.0, 1e-3)
    return {"outcome": info["outcome"], "route_completion": float(info["route_completion"]), "steps": int(info["steps"]),
            "duration_s": info["steps"] * 0.1, "mean_speed": float(info["mean_speed"]), "max_speed": float(sp.max()),
            "hard_brake_steps": int(hard.sum()), "hard_brake_events": int(np.sum(hard & ~np.r_[False, hard[:-1]])),
            "energy_wh": float(info["energy_wh"]), "distance_m": float(info["distance_m"]),
            "wh_per_km": float(info["energy_wh"] / dist_km), "min_gap_m": float(min(gaps)) if gaps else None,
            "mean_c_hat": float(np.mean(c_hat))}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def folder_for(variant, kind, level):
    return OUTPUTS / f"idm_{variant}_{'clear' if kind == 'clear' else f'{kind}_{level}'}"


def save(variant, kind, level, seed, row, start, runtime):
    out = folder_for(variant, kind, level)
    (out / "records").mkdir(parents=True, exist_ok=True)
    model = f"IDM_{variant}"
    key = f"{model}__{kind}_{level}__s{seed}"
    rec = dict(model=model, kind=kind, level=level, seed=seed, key=key, start_utc=start, end_utc=now(), runtime_s=runtime, attempt=1, row=row)
    (out / "records" / f"{key}.json").write_text(json.dumps(rec))
    rebuild_csv(out)
    return out / "records" / f"{key}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["capped", "nocap"], required=True)
    ap.add_argument("--conds", default=";".join(f"{k}:{l}" for k, l in CONDS))
    ap.add_argument("--seeds", default="32000-32049")
    ap.add_argument("--tune", action="store_true", help="print results only, write nothing")
    a = ap.parse_args()
    lo, hi = (a.seeds.split("-") + [a.seeds])[:2]
    conds = [(c.split(":")[0], float(c.split(":")[1])) for c in a.conds.split(";")]
    env = make_env()
    sensor = make_estimator() if a.variant == "capped" else None
    for seed in range(int(lo), int(hi) + 1):
        for kind, level in (conds if sensor else [("clear", 0.0)]):
            targets = [(kind, level)] if sensor else conds
            if not a.tune and all((folder_for(a.variant, k, l) / "records" / f"IDM_{a.variant}__{k}_{l}__s{seed}.json").exists() for k, l in targets):
                continue
            start, t0 = now(), time.time()
            row = episode(env, sensor, kind, level, seed)
            print(f"{a.variant} {kind}:{level} s{seed}: {row['outcome']} steps={row['steps']} rc={row['route_completion']:.3f} "
                  f"v={row['mean_speed']:.2f} wh/km={row['wh_per_km']:.1f} c={row['mean_c_hat']:.2f} ({time.time() - t0:.0f} s)", flush=True)
            if not a.tune:
                for k, l in targets:
                    save(a.variant, k, l, seed, row, start, round(time.time() - t0, 1))
    env.md.close()


if __name__ == "__main__":
    main()
