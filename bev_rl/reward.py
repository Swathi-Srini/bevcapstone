"""Shaped route-driving reward for BC-initialized PPO.

The terms follow the attached specification, with weights scaled for MetaDrive's
0.1 s decisions and normalized so no single dense term overwhelms route progress.
The energy term uses canonical mechanical traction work (positive work only), not
battery energy. All geometry signals are training reward signals, not observations.

All inputs are privileged *training signals* (lane geometry, route progress). The
reward is never part of the actor's observation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RewardConfig:
    dt: float = 0.1
    v_ref_mps: float = 10.0          # progress normaliser: +1/step when advancing at v_ref
    v_cap_mps: float = 12.0          # PDF target speed; penalise only above this
    w_progress: float = 1.0
    w_speed: float = 0.05           # * speed * lane_ok; modest incentive to make progress
    w_lateral: float = 0.5           # * d^2   (d in metres)
    w_heading: float = 5.0           # * psi^2 (psi in rad)
    w_action_delta: float = 0.1      # * ||a_t - a_{t-1}||^2   (control smoothness)
    w_jerk: float = 0.1             # * (jerk / jerk_scale)^2
    jerk_scale_mps3: float = 10.0
    w_brake: float = 0.2             # * brake command in [0, 1]  (unnecessary braking)
    w_overspeed: float = 0.5         # * ((v - v_cap)+ / overspeed_scale)^2
    overspeed_scale_mps: float = 2.0
    w_energy_per_kj: float = 0.1     # mechanical traction kJ per decision step
    still_penalty: float = 0.2       # if v < still_speed (anti-stationary)
    still_speed_mps: float = 0.5
    success_bonus: float = 500.0
    crash_penalty: float = -200.0
    offroad_penalty: float = -30.0
    progress_clip_steps: float = 3.0  # clip |ds| to this many reference steps (guards logging glitches)
    max_lateral_m: float = 3.0
    progress_is_distance: bool = False
    energy_in_joules: bool = False
    jerk_is_delta_acceleration: bool = False
    lane_penalty_each_step: bool = False
    terminal_lane_penalty: bool = False

    @classmethod
    def pdf_metadrive(cls, dt: float) -> "RewardConfig":
        """PDF Section 8 reward, with canonical MetaDrive mechanical work in joules."""
        return cls(
            dt=dt, v_ref_mps=10.0, v_cap_mps=12.0,
            w_progress=10.0, w_speed=1.0, w_lateral=3.0, w_heading=8.0,
            w_action_delta=0.0, w_jerk=0.1, jerk_scale_mps3=1.0,
            w_brake=0.5, w_overspeed=0.5, overspeed_scale_mps=1.0,
            # PDF uses 0.01 per joule; this is the equivalent coefficient per kJ.
            w_energy_per_kj=10.0, still_penalty=5.0, still_speed_mps=0.5,
            success_bonus=500.0, crash_penalty=-200.0,
            offroad_penalty=-30.0, progress_clip_steps=3.0, max_lateral_m=3.0,
            progress_is_distance=True,
            jerk_is_delta_acceleration=True, lane_penalty_each_step=True,
            terminal_lane_penalty=True,
        )

    def to_dict(self) -> dict:
        return asdict(self)


def step_reward(cfg: RewardConfig, *, ds_m: float, speed_mps: float, lateral_m: float, heading_err_rad: float,
                action, prev_action, jerk_mps3: float, outcome: str | None,
                energy_kj: float = 0.0,
                delta_acceleration_mps2: float | None = None) -> tuple[float, dict]:
    """Return (reward, components). ``outcome`` in {None,'success','crash','off_road'}."""
    limit = cfg.progress_clip_steps * cfg.v_ref_mps * cfg.dt
    ds = min(max(ds_m, -limit), limit)
    if not cfg.progress_is_distance:
        ds = min(ds, cfg.v_cap_mps * cfg.dt)  # legacy profile: cap progress credit above target speed
    lane_ok = max(0.0, 1.0 - abs(lateral_m) / cfg.max_lateral_m)
    acceleration_change = (delta_acceleration_mps2
                           if cfg.jerk_is_delta_acceleration and delta_acceleration_mps2 is not None
                           else jerk_mps3 / cfg.jerk_scale_mps3)
    energy_measure = max(0.0, energy_kj) * (1000.0 if cfg.energy_in_joules else 1.0)
    if cfg.lane_penalty_each_step:
        lane_component = cfg.offroad_penalty * max(0.0, abs(lateral_m) - cfg.max_lateral_m)
    else:
        lane_component = (cfg.offroad_penalty * abs(lateral_m) if outcome == "off_road" else
                          cfg.offroad_penalty * max(0.0, abs(lateral_m) - cfg.max_lateral_m))
    terminal = {"success": cfg.success_bonus, "crash": cfg.crash_penalty}.get(outcome, 0.0)
    if cfg.terminal_lane_penalty and outcome == "off_road":
        terminal += cfg.offroad_penalty * abs(lateral_m)
    comps = {
        "progress": cfg.w_progress * (ds if cfg.progress_is_distance else ds / (cfg.v_ref_mps * cfg.dt)),
        "speed": cfg.w_speed * speed_mps * lane_ok,
        "lateral": -cfg.w_lateral * lateral_m ** 2,
        "heading": -cfg.w_heading * heading_err_rad ** 2,
        "action_delta": -cfg.w_action_delta * float(sum((float(a) - float(b)) ** 2 for a, b in zip(action, prev_action))),
        "jerk": -cfg.w_jerk * acceleration_change ** 2,
        "brake": -cfg.w_brake * max(0.0, -float(action[1])),
        "overspeed": -cfg.w_overspeed * (max(0.0, speed_mps - cfg.v_cap_mps) / cfg.overspeed_scale_mps) ** 2,
        "energy": -cfg.w_energy_per_kj * energy_measure,
        "lane_violation": lane_component,
        "still": -cfg.still_penalty
                 if speed_mps < cfg.still_speed_mps and abs(ds_m) < 0.01 else 0.0,
        "terminal": terminal,
    }
    return float(sum(comps.values())), comps
