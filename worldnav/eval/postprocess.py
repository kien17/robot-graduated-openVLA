"""Post-processing for normalized local pose predictions."""

from __future__ import annotations

import math

import numpy as np

from worldnav.data.geometry import (
    DATASET_RANGES,
    DEFAULT_SOURCE_STEP_SCALE,
    local_poses_to_actions,
    scale_normalized_poses,
    unwrap_angles,
    wrap_angle,
)


def apply_yaw_deadband(
    poses: np.ndarray,
    deadband_rad: float = math.radians(2.0),
) -> np.ndarray:
    """Suppress small alternating yaw increments that trigger turn penalties."""
    result = np.asarray(poses, dtype=float).copy()
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError("poses must have shape (T, 3)")
    if deadband_rad < 0:
        raise ValueError("deadband_rad must be non-negative")
    if result.shape[0] < 3:
        return result

    previous_delta: float | None = None
    for index in range(result.shape[0] - 1):
        delta = result[index + 1, 2] - result[index, 2]
        if (
            previous_delta is not None
            and abs(delta) < deadband_rad
            and delta * previous_delta < 0
        ):
            result[index + 1, 2] = result[index, 2]
            continue
        if previous_delta is None or abs(delta) >= deadband_rad:
            previous_delta = delta
    return result


def apply_length_shrink(
    poses: np.ndarray,
    shrink_factor: float = 0.95,
) -> np.ndarray:
    """Shrink XY coordinates slightly to avoid the asymmetric FRF length penalty."""
    result = np.asarray(poses, dtype=float).copy()
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError("poses must have shape (T, 3)")
    if not 0.0 < shrink_factor <= 1.0:
        raise ValueError("shrink_factor must be in (0, 1]")
    result[:, :2] *= float(shrink_factor)
    return result


MAX_STEP_HYPOT = 2.46  # server limit: hypot(dx, dy) <= 2.46 m
MAX_STEP_YAW = 6.29  # server limit: |dyaw| <= 6.29 rad
_SAFETY = 0.999


def cap_action(action: list[float]) -> list[float]:
    """Enforce the server-side per-step limits on one [dx, dy, dyaw]."""
    dx, dy, dyaw = (float(v) for v in action[:3])
    limit = MAX_STEP_HYPOT * _SAFETY
    norm = math.hypot(dx, dy)
    if norm > limit:
        scale = limit / norm
        dx, dy = dx * scale, dy * scale
    yaw_limit = MAX_STEP_YAW * _SAFETY
    dyaw = min(max(dyaw, -yaw_limit), yaw_limit)
    return [dx, dy, dyaw]


def clamp_actions_by_source(
    actions: list[list[float]],
    source: str,
    margin: float = 1.15,
) -> list[list[float]]:
    """Clamp action components to the source-specific LCVN ranges.

    Per-axis clamping alone can exceed the server's hypot(dx, dy) limit, so a
    final ``cap_action`` pass enforces the official bounds.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    ranges = DATASET_RANGES.get(source, DATASET_RANGES["lcvn"])
    dxy_min, dxy_max = ranges["dxy"]
    dyaw_min, dyaw_max = ranges["dyaw"]
    dxy_min *= margin
    dxy_max *= margin
    dyaw_min *= margin
    dyaw_max *= margin

    clamped: list[list[float]] = []
    for action in actions:
        if len(action) < 3:
            raise ValueError("each action must contain [dx, dy, dyaw]")
        dx = min(max(float(action[0]), dxy_min), dxy_max)
        dy = min(max(float(action[1]), dxy_min), dxy_max)
        dyaw = min(max(float(action[2]), dyaw_min), dyaw_max)
        clamped.append(cap_action([dx, dy, dyaw]))
    return clamped


def closed_loop_poses_to_actions(
    poses_metres: np.ndarray,
    source: str,
    clamp_margin: float = 1.15,
) -> list[list[float]]:
    """Convert poses to actions while integrating the actually clamped actions.

    Open-loop conversion clamps each local delta independently, so a clipped
    yaw step leaves the reconstructed trajectory permanently rotated.  Here the
    estimated pose is updated with the clamped action at every step.
    """
    poses = np.asarray(poses_metres, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("poses_metres must have shape (T, 3)")
    if poses.shape[0] < 2:
        return []
    x_hat, y_hat, yaw_hat = 0.0, 0.0, 0.0
    actions: list[list[float]] = []
    for index in range(poses.shape[0] - 1):
        target_x, target_y, target_yaw = poses[index + 1]
        dx_global = float(target_x) - x_hat
        dy_global = float(target_y) - y_hat
        cos_yaw = math.cos(yaw_hat)
        sin_yaw = math.sin(yaw_hat)
        dx = cos_yaw * dx_global + sin_yaw * dy_global
        dy = -sin_yaw * dx_global + cos_yaw * dy_global
        dyaw = float(wrap_angle(float(target_yaw) - yaw_hat))
        dx, dy, dyaw = clamp_actions_by_source(
            [[dx, dy, dyaw]], source, clamp_margin
        )[0]
        actions.append([dx, dy, dyaw])
        x_hat += cos_yaw * dx - sin_yaw * dy
        y_hat += sin_yaw * dx + cos_yaw * dy
        yaw_hat = float(wrap_angle(yaw_hat + dyaw))
    return actions


def postprocess_poses_to_actions(
    poses_norm: np.ndarray,
    source: str,
    step_scale: float | None = None,
    deadband_deg: float = 2.0,
    shrink_factor: float = 0.95,
    clamp_margin: float = 1.15,
    closed_loop: bool = False,
) -> list[list[float]]:
    """Run the full pose-to-action post-processing pipeline.

    With ``closed_loop=True`` the clamped actions are re-integrated at each
    step instead of clamping independent deltas.
    """
    poses = np.asarray(poses_norm, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("poses_norm must have shape (T, 3)")
    if poses.shape[0] == 0:
        return [[0.0, 0.0, 0.0]]

    source_name = source if source in DEFAULT_SOURCE_STEP_SCALE else "lcvn"
    if step_scale is None:
        step_scale = DEFAULT_SOURCE_STEP_SCALE[source_name]
    if step_scale <= 0:
        raise ValueError("step_scale must be positive")

    poses_metres = scale_normalized_poses(poses, step_scale)
    poses_metres[:, 2] = unwrap_angles(poses_metres[:, 2])
    poses_metres = apply_yaw_deadband(
        poses_metres, math.radians(deadband_deg)
    )
    poses_metres = apply_length_shrink(poses_metres, shrink_factor)
    if closed_loop:
        actions = closed_loop_poses_to_actions(
            poses_metres, source_name, clamp_margin
        )
    else:
        actions = local_poses_to_actions(poses_metres)
        actions = clamp_actions_by_source(actions, source_name, clamp_margin)
    if not actions:
        return [[0.0, 0.0, 0.0]]
    return actions
