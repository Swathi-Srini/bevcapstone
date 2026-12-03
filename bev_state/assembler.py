"""Assemble policy-ready BEV and ego-state observations.

This module is the bridge between the existing MetaDrive perception prototypes
and the next person's RL training code. It intentionally avoids training logic.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_ROOT = PROJECT_ROOT / "YOLO+weather module"
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))

from manual_drive_stereo_yolo_weather import (  # noqa: E402
    CAMERA_RIGS,
    CAM_FOV,
    CAM_H,
    CAM_W,
    YOLO_CAMERAS,
    build_stereo_matcher,
    estimate_detection_position,
    frame_from_sensor,
    front_stereo_depth,
    mount_camera_rig,
)
from yolo.yolo_utils import run_yolo  # noqa: E402


@dataclass(frozen=True)
class BEVValues:
    """Numeric BEV encoding used by downstream policy code."""

    unknown: float = -1.0
    free: float = 0.0
    route: float = 0.5
    boundary: float = 0.8
    occupied: float = 1.0
    ego: float = 0.9


@dataclass(frozen=True)
class BEVStateConfig:
    """Geometry and scaling for the final 64x64 state grid."""

    grid_size: int = 64
    lateral_range_m: float = 10.0
    forward_range_m: float = 17.5
    rear_range_m: float = 2.5
    camera_range_m: float = 30.0
    curvature_lookahead_m: float = 10.0
    ego_width_m: float = 1.9
    ego_length_m: float = 4.6
    values: BEVValues = BEVValues()

    @property
    def metres_per_cell(self) -> float:
        return (2.0 * self.lateral_range_m) / float(self.grid_size)

    @property
    def total_forward_extent_m(self) -> float:
        return self.forward_range_m + self.rear_range_m


@dataclass(frozen=True)
class ObjectFootprint:
    """A detected object projected into ego-frame metres."""

    label: str
    x_right_m: float
    y_forward_m: float
    width_m: float
    length_m: float
    confidence: float = 1.0
    camera: str = "unknown"
    depth_method: str = "unknown"


@dataclass(frozen=True)
class StateObservation:
    """Policy input assembled at one simulator step."""

    bev_grid: np.ndarray
    scalar_state: np.ndarray
    objects: tuple[ObjectFootprint, ...]
    frames: Mapping[str, np.ndarray] | None = None
    front_depth: np.ndarray | None = None


class BEVStateAssembler:
    """Build the final BEV grid and 6-D ego state.

    Scalar state order:
        [speed_mps, route_progress, lateral_deviation_m, heading_error_rad,
         curvature_ahead_rad_per_m, distance_to_goal_m]
    """

    CLASS_FOOTPRINTS_M = {
        "person": (0.8, 0.8),
        "car": (1.9, 4.6),
        "motorcycle": (0.8, 2.2),
        "bus": (2.6, 12.0),
        "truck": (2.6, 8.0),
    }

    def __init__(self, config: BEVStateConfig | None = None):
        self.config = config or BEVStateConfig()
        self.matcher = build_stereo_matcher()
        # MetaDrive retains the environment object while replacing the ego
        # vehicle (and its camera target) on reset. Track the current origin
        # so a new vehicle gets a freshly attached camera rig.
        self._mounted_agent_origins: dict[int, int | None] = {}

    def assemble(
        self,
        env: Any | None = None,
        yolo_model: Any | None = None,
        info: Mapping[str, Any] | None = None,
        detections_by_camera: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        frames: Mapping[str, np.ndarray] | None = None,
        visibility_range_m: float | None = None,
        front_depth_map: np.ndarray | None = None,
    ) -> StateObservation:
        """Return a policy-ready observation.

        Pass an active MetaDrive env and YOLO model for live assembly. For unit
        tests or offline use, pass detections_by_camera directly.
        """

        live_frames = dict(frames) if frames is not None else None
        front_depth = front_depth_map

        if env is not None and live_frames is None:
            self.mount_if_needed(env)
            live_frames = {name: frame_from_sensor(env, name) for name in CAMERA_RIGS}

        if (front_depth is None and live_frames is not None
                and {"front_left_camera", "front_right_camera"} <= set(live_frames)):
            front_depth = front_stereo_depth(
                live_frames["front_left_camera"],
                live_frames["front_right_camera"],
                self.matcher,
            )

        if detections_by_camera is None:
            detections_by_camera = {}
            if yolo_model is not None and live_frames is not None:
                detections_by_camera = {
                    name: run_yolo(yolo_model, live_frames[name])
                    for name in YOLO_CAMERAS
                }

        objects = self.objects_from_detections(detections_by_camera, front_depth)
        bev_grid = self.build_bev_grid(objects, visibility_range_m=visibility_range_m, env=env)
        scalar_state = self.extract_scalar_state(env, info)

        return StateObservation(
            bev_grid=bev_grid,
            scalar_state=scalar_state,
            objects=tuple(objects),
            frames=live_frames,
            front_depth=front_depth,
        )

    def mount_if_needed(self, env: Any, *, force: bool = False) -> None:
        """Attach the five-camera rig whenever MetaDrive creates a new ego."""

        env_id = id(env)
        agent = getattr(env, "agent", None)
        origin = getattr(agent, "origin", None)
        origin_id = id(origin) if origin is not None else None
        if (force or env_id not in self._mounted_agent_origins
                or self._mounted_agent_origins[env_id] != origin_id):
            mount_camera_rig(env)
            self._mounted_agent_origins[env_id] = origin_id

    def objects_from_detections(
        self,
        detections_by_camera: Mapping[str, Sequence[Mapping[str, Any]]],
        front_depth: np.ndarray | None,
    ) -> list[ObjectFootprint]:
        """Convert YOLO boxes into ego-frame object footprints."""

        objects: list[ObjectFootprint] = []
        depth = front_depth if front_depth is not None else np.zeros((CAM_H, CAM_W), dtype=np.float32)

        for camera, detections in detections_by_camera.items():
            for detection in detections:
                method, depth_m, x_right_m, y_forward_m = estimate_detection_position(camera, dict(detection), depth)
                if depth_m is None or x_right_m is None or y_forward_m is None:
                    continue
                width_m, length_m = self.estimate_footprint(dict(detection), depth_m)
                objects.append(ObjectFootprint(
                    label=str(detection.get("label", "unknown")),
                    x_right_m=float(x_right_m),
                    y_forward_m=float(y_forward_m),
                    width_m=float(width_m),
                    length_m=float(length_m),
                    confidence=float(detection.get("confidence", 1.0)),
                    camera=camera,
                    depth_method=method,
                ))

        return objects

    def estimate_footprint(self, detection: Mapping[str, Any], depth_m: float) -> tuple[float, float]:
        """Estimate physical width/length for a detected object.

        COCO classes do not provide object orientation, so class priors are the
        stable footprint contract. Bbox-derived width is used only as a sanity
        clamp for unusual scales.
        """

        label = str(detection.get("label", "car"))
        prior_width, prior_length = self.CLASS_FOOTPRINTS_M.get(label, (1.9, 4.6))

        try:
            bbox_width_px = float(detection["xmax"]) - float(detection["xmin"])
            apparent_width_m = bbox_width_px * float(depth_m) / 1000.0
            if math.isfinite(apparent_width_m) and apparent_width_m > 0:
                prior_width = float(np.clip(apparent_width_m, prior_width * 0.6, prior_width * 1.6))
        except (KeyError, TypeError, ValueError):
            pass

        return prior_width, prior_length

    def build_bev_grid(
        self,
        objects: Sequence[ObjectFootprint],
        visibility_range_m: float | None = None,
        env: Any | None = None,
    ) -> np.ndarray:
        """Build a grid, optionally masking the forward observable horizon.

        ``visibility_range_m`` is a privileged experimental intervention, not
        a camera-inferred physical visibility estimate. When supplied, every
        cell ahead of that ego-frame forward distance is unknown and detections
        whose centres are beyond the same horizon are omitted.
        """

        cfg = self.config
        visibility_range_m = self._validate_visibility_range(visibility_range_m)
        grid = np.full((cfg.grid_size, cfg.grid_size), cfg.values.unknown, dtype=np.float32)
        self._mark_visible_free_space(grid)
        if env is not None:
            self._draw_lane_geometry(grid, env, visibility_range_m)

        for obj in objects:
            if visibility_range_m is not None and obj.y_forward_m > visibility_range_m:
                continue
            self._draw_oriented_footprint(
                grid,
                obj.x_right_m,
                obj.y_forward_m,
                obj.width_m,
                obj.length_m,
                cfg.values.occupied,
            )

        self._draw_oriented_footprint(grid, 0.0, 0.0, cfg.ego_width_m, cfg.ego_length_m, cfg.values.ego)
        if visibility_range_m is not None:
            self._mask_beyond_visibility_range(grid, visibility_range_m)
        return grid

    def _draw_lane_geometry(
        self,
        grid: np.ndarray,
        env: Any,
        visibility_range_m: float | None,
    ) -> None:
        """Project the current route lane center and edges into ego-frame BEV."""

        agent = getattr(env, "agent", None)
        lane = getattr(agent, "lane", None)
        position = getattr(agent, "position", None)
        if agent is None or lane is None or position is None:
            return
        try:
            longitudinal, _ = lane.local_coordinates(position)
            longitudinal = float(longitudinal)
            lane_length = float(getattr(lane, "length", longitudinal + self.config.forward_range_m))
            heading = float(getattr(agent, "heading_theta", 0.0))
            ego_xy = np.asarray(position, dtype=np.float64).reshape(-1)[:2]
        except (AttributeError, TypeError, ValueError):
            return
        if ego_xy.size != 2 or not np.isfinite(ego_xy).all():
            return

        start = max(0.0, longitudinal - self.config.rear_range_m)
        horizon = self.config.forward_range_m
        if visibility_range_m is not None:
            horizon = min(horizon, visibility_range_m)
        end = min(lane_length, longitudinal + horizon)
        if end <= start:
            return

        width_at = getattr(lane, "width_at", None)
        lane_width = getattr(lane, "width", 3.5)
        samples = np.arange(start, end + self.config.metres_per_cell / 2.0,
                            self.config.metres_per_cell / 2.0)
        previous: dict[str, tuple[int, int]] = {}
        for sample in samples:
            try:
                width = width_at(float(sample)) if callable(width_at) else lane_width
                width = float(width() if callable(width) else width)
                center_world = np.asarray(lane.position(float(sample), 0.0), dtype=np.float64).reshape(-1)[:2]
                left_world = np.asarray(lane.position(float(sample), width / 2.0), dtype=np.float64).reshape(-1)[:2]
                right_world = np.asarray(lane.position(float(sample), -width / 2.0), dtype=np.float64).reshape(-1)[:2]
            except (AttributeError, TypeError, ValueError):
                break
            if (not math.isfinite(width) or width <= 0.0
                    or not np.isfinite(center_world).all()
                    or not np.isfinite(left_world).all()
                    or not np.isfinite(right_world).all()):
                break

            points = {
                "center": center_world,
                "left": left_world,
                "right": right_world,
            }
            values = {
                "center": self.config.values.route,
                "left": self.config.values.boundary,
                "right": self.config.values.boundary,
            }
            for name, world_xy in points.items():
                delta = world_xy - ego_xy
                x_right = delta[0] * math.cos(heading) - delta[1] * math.sin(heading)
                y_forward = delta[0] * math.sin(heading) + delta[1] * math.cos(heading)
                point = self.ego_to_grid(float(x_right), float(y_forward))
                if point is None:
                    previous.pop(name, None)
                    continue
                row, col = point
                if name in previous:
                    prior_row, prior_col = previous[name]
                    cv2.line(grid, (prior_col, prior_row), (col, row), float(values[name]), 1)
                else:
                    grid[row, col] = values[name]
                previous[name] = point

    def ego_to_grid(self, x_right_m: float, y_forward_m: float) -> tuple[int, int] | None:
        """Convert ego-frame metres to integer (row, col), or None if outside."""

        cfg = self.config
        col = int((x_right_m + cfg.lateral_range_m) / (2.0 * cfg.lateral_range_m) * cfg.grid_size)
        row = int((1.0 - (y_forward_m + cfg.rear_range_m) / cfg.total_forward_extent_m) * cfg.grid_size)
        if 0 <= row < cfg.grid_size and 0 <= col < cfg.grid_size:
            return row, col
        return None

    def _mark_visible_free_space(self, grid: np.ndarray) -> None:
        """Mark cells seen by the four logical camera views as free."""

        cfg = self.config
        half_fov = math.radians(CAM_FOV / 2.0)
        y_values = np.linspace(cfg.forward_range_m, -cfg.rear_range_m, cfg.grid_size)
        x_values = np.linspace(-cfg.lateral_range_m, cfg.lateral_range_m, cfg.grid_size)
        camera_yaws = {
            "front_left_camera": 0.0,
            "left_camera": -math.pi / 2.0,
            "right_camera": math.pi / 2.0,
            "rear_camera": math.pi,
        }

        for row, y_forward_m in enumerate(y_values):
            for col, x_right_m in enumerate(x_values):
                distance = math.hypot(x_right_m, y_forward_m)
                if distance > cfg.camera_range_m:
                    continue
                angle = math.atan2(x_right_m, y_forward_m)
                if any(abs(self._angle_diff(angle, yaw)) <= half_fov for yaw in camera_yaws.values()):
                    grid[row, col] = cfg.values.free

    def _mask_beyond_visibility_range(self, grid: np.ndarray, visibility_range_m: float) -> None:
        """Set forward cells beyond an explicitly supplied horizon to unknown."""

        cfg = self.config
        y_values = np.linspace(cfg.forward_range_m, -cfg.rear_range_m, cfg.grid_size)
        grid[y_values > visibility_range_m, :] = cfg.values.unknown

    @staticmethod
    def _validate_visibility_range(visibility_range_m: float | None) -> float | None:
        if visibility_range_m is None:
            return None
        value = float(visibility_range_m)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("visibility_range_m must be a finite value greater than or equal to zero.")
        return value

    def _draw_oriented_footprint(
        self,
        grid: np.ndarray,
        x_right_m: float,
        y_forward_m: float,
        width_m: float,
        length_m: float,
        value: float,
    ) -> None:
        """Draw a footprint scaled from physical metres into grid cells."""

        cfg = self.config
        center = self.ego_to_grid(x_right_m, y_forward_m)
        if center is None:
            return

        # Rasterise the physical footprint itself, not both rounded-up halves.
        # The previous half-cell rounding expanded a 1.9m x 4.6m ego vehicle
        # to roughly 2.8m x 5.3m at 0.3125m/cell.  Nearest whole-cell counts
        # give a 6 x 15 cell footprint (1.875m x 4.688m), which is the closest
        # faithful representation available on this grid.
        width_cells = max(1, int(round(width_m / cfg.metres_per_cell)))
        length_cells = max(1, int(round(length_m / cfg.metres_per_cell)))
        center_row, center_col = center

        row_min = max(0, center_row - length_cells // 2)
        col_min = max(0, center_col - width_cells // 2)
        row_max = min(cfg.grid_size, row_min + length_cells)
        col_max = min(cfg.grid_size, col_min + width_cells)
        grid[row_min:row_max, col_min:col_max] = value

    def extract_scalar_state(self, env: Any | None, info: Mapping[str, Any] | None = None) -> np.ndarray:
        """Extract the 6-D ego state expected by the BEV policy."""

        info = info or {}
        speed_mps = self._speed_mps(env, info)
        route_progress = self._route_progress(env, info)
        lateral_deviation = self._lane_offset(env)
        heading_error = self._heading_error(env)
        curvature_ahead = self._curvature_ahead(env)
        distance_to_goal = self._distance_to_goal(env, info)
        return np.asarray(
            [speed_mps, route_progress, lateral_deviation, heading_error, curvature_ahead, distance_to_goal],
            dtype=np.float32,
        )

    def _speed_mps(self, env: Any | None, info: Mapping[str, Any]) -> float:
        velocity = info.get("velocity")
        if velocity is not None:
            arr = np.asarray(velocity, dtype=np.float32)
            if arr.size > 1:
                return float(np.linalg.norm(arr))
            return float(arr.reshape(-1)[0])
        agent = getattr(env, "agent", None)
        speed = getattr(agent, "speed", None)
        if speed is not None:
            return float(speed)
        return float(getattr(agent, "speed_km_h", 0.0)) / 3.6

    def _heading_error(self, env: Any | None) -> float:
        agent = getattr(env, "agent", None)
        lane = getattr(agent, "lane", None)
        if agent is None or lane is None:
            return 0.0
        try:
            longitudinal, _ = lane.local_coordinates(agent.position)
            lane_heading = lane.heading_theta_at(longitudinal)
            return self._angle_diff(float(getattr(agent, "heading_theta", 0.0)), float(lane_heading))
        except Exception:
            return 0.0

    def _route_progress(self, env: Any | None, info: Mapping[str, Any]) -> float:
        value = info.get("route_completion", None)
        if value is None:
            navigation = getattr(getattr(env, "agent", None), "navigation", None)
            value = getattr(navigation, "route_completion", 0.0)
        return float(np.clip(self._as_scalar(value, default=0.0), 0.0, 1.0))

    def _lane_offset(self, env: Any | None) -> float:
        agent = getattr(env, "agent", None)
        lane = getattr(agent, "lane", None)
        if agent is None or lane is None:
            return 0.0
        try:
            _, lateral = lane.local_coordinates(agent.position)
            return float(lateral)
        except Exception:
            return 0.0

    def _curvature_ahead(self, env: Any | None) -> float:
        agent = getattr(env, "agent", None)
        lane = getattr(agent, "lane", None)
        if agent is None or lane is None:
            return 0.0
        try:
            longitudinal, _ = lane.local_coordinates(agent.position)
            lookahead = self.config.curvature_lookahead_m
            lane_length = float(getattr(lane, "length", longitudinal + lookahead))
            s0 = float(np.clip(longitudinal, 0.0, lane_length))
            s1 = float(np.clip(longitudinal + lookahead, 0.0, lane_length))
            if s1 <= s0:
                return 0.0
            heading_now = float(lane.heading_theta_at(s0))
            heading_next = float(lane.heading_theta_at(s1))
            return self._angle_diff(heading_next, heading_now) / (s1 - s0)
        except Exception:
            return 0.0

    def _distance_to_goal(self, env: Any | None, info: Mapping[str, Any]) -> float:
        for key in ("distance_to_goal", "distance_to_dest", "distance_to_destination"):
            if key in info:
                return max(0.0, self._as_scalar(info[key], default=0.0))

        agent = getattr(env, "agent", None)
        navigation = getattr(agent, "navigation", None)
        position = getattr(agent, "position", None)
        if agent is None or position is None:
            return 0.0

        final_lane = getattr(navigation, "final_lane", None)
        if final_lane is not None:
            try:
                goal = final_lane.position(final_lane.length, 0.0)
                return float(np.linalg.norm(np.asarray(goal, dtype=np.float32) - np.asarray(position, dtype=np.float32)))
            except Exception:
                pass

        if navigation is not None and hasattr(navigation, "get_checkpoints"):
            try:
                _, next_checkpoint = navigation.get_checkpoints()
                return float(np.linalg.norm(np.asarray(next_checkpoint, dtype=np.float32) - np.asarray(position, dtype=np.float32)))
            except Exception:
                pass

        return 0.0

    @staticmethod
    def _angle_diff(a: float, b: float) -> float:
        return (a - b + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _scalar_from_info(info: Mapping[str, Any], key: str, default: float = 0.0) -> float:
        return BEVStateAssembler._as_scalar(info.get(key, default), default)

    @staticmethod
    def _as_scalar(value: Any, default: float = 0.0) -> float:
        arr = np.asarray(value, dtype=np.float32)
        if arr.size == 0:
            return default
        return float(arr.reshape(-1)[0])

    @staticmethod
    def _agent_scalar(env: Any | None, key: str, default: float = 0.0) -> float:
        agent = getattr(env, "agent", None)
        value = getattr(agent, key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
