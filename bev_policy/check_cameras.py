"""Run BEFORE collecting, training or evaluating: are the five cameras still in place after a SECOND reset?

    python -m bev_policy.check_cameras

Uses two seeds outside every training and test range.  Exit code 0 = pass, 1 = fail.  Writes nothing.
"""
import numpy as np
import torch  # noqa: F401  (must precede metadrive)

from bev_state import BEVStateAssembler
from bev_policy.runtime import make_env
from manual_drive_stereo_yolo_weather import CAMERA_RIGS, frame_from_sensor, front_stereo_depth


def main() -> int:
    env, assembler = make_env(use_idm=False, render=False, traffic_density=0.05, horizon=100,
                              num_scenarios=40000), BEVStateAssembler()
    passed = True
    try:
        for episode, seed in enumerate((31000, 31001), 1):
            env.reset(seed=seed)
            assembler.mount_if_needed(env)
            for _ in range(10):
                env.step([0.0, 0.5])
            frames = {name: frame_from_sensor(env, name) for name in CAMERA_RIGS}
            front = frames["front_left_camera"].astype(float)
            diff = {name: float(np.abs(frames[name].astype(float) - front).mean())
                    for name in CAMERA_RIGS if name != "front_left_camera"}
            depth = front_stereo_depth(frames["front_left_camera"], frames["front_right_camera"], assembler.matcher)
            valid = float((depth > 0).mean())
            ok = valid > 0.05 and diff["front_right_camera"] > 0.5 and all(
                diff[name] > 5.0 for name in ("left_camera", "right_camera", "rear_camera"))
            passed &= ok
            print(f"episode {episode}: valid front depth {valid:.3f}; mean pixel difference from front-left: "
                  + ", ".join(f"{name} {value:.1f}" for name, value in diff.items())
                  + f" -> {'PASS' if ok else 'FAIL'}")
    finally:
        env.close()
    print("ALL PASS" if passed else "FAILED: do not collect, train or evaluate")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
