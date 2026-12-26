"""Synthetic scene generator with known 3D points, cameras and noise.

Used by unit tests for exact geometric checks (noise-free pose error near zero,
outlier rejection) and by the synthetic failure-case experiments.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def look_at_pose(
    camera_center: np.ndarray,
    target: np.ndarray,
    up: np.ndarray = np.array([0.0, 1.0, 0.0]),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return world-to-camera ``(R, t)`` for a camera at ``camera_center``.

    Camera convention: +z points forward (optical axis), +x right, +y down in
    the image (so world ``up`` maps to negative y). ``R`` rows are the camera
    axes expressed in world coordinates and ``t = -R C``.
    """
    C = np.asarray(camera_center, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - C
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-12:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    R = np.stack([right, down, forward], axis=0)
    t = -R @ C
    return R, t


def make_intrinsics(focal: float = 800.0, width: int = 640, height: int = 480) -> np.ndarray:
    """Simple pinhole intrinsic matrix with principal point at image centre."""
    return np.array(
        [[float(focal), 0.0, width / 2.0],
         [0.0, float(focal), height / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def project_points(
    points3d: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Project world points into pixels; returns (N,2) pixels and depths (N,)."""
    X = np.asarray(points3d, dtype=np.float64)
    Xc = (R @ X.T).T + t.reshape(1, 3)
    h = (K @ Xc.T).T
    uv = h[:, :2] / h[:, 2:3]
    return uv, Xc[:, 2]


def make_two_view_scene(
    n_points: int = 200,
    noise_px: float = 0.0,
    outlier_fraction: float = 0.0,
    seed: int = 0,
    baseline: float = 1.0,
    focal: float = 800.0,
    width: int = 640,
    height: int = 480,
) -> Dict[str, Any]:
    """Create a two-view scene with exact correspondences plus optional noise.

    Camera 0 is at the origin with ``R=I, t=0`` looking along +z; camera 1 is
    translated by ``baseline`` along x and rotated to keep the scene centred.
    Points lie in a volume around ``(0, 0, 5)`` and are visible in both views.
    Outliers replace the second-view pixel of a random subset with uniform
    random pixels, which is useful for RANSAC tests.
    """
    rng = np.random.default_rng(int(seed))
    K = make_intrinsics(focal, width, height)
    R0 = np.eye(3)
    t0 = np.zeros(3)
    target = np.array([0.0, 0.0, 5.0])
    R1, t1 = look_at_pose(np.array([baseline, 0.0, 0.0]), target)
    # Keep all points in front of both cameras and inside the image.
    points = np.column_stack(
        [
            rng.uniform(-1.4, 1.4, size=n_points),
            rng.uniform(-1.0, 1.0, size=n_points),
            rng.uniform(3.8, 6.2, size=n_points),
        ]
    )
    uv0, z0 = project_points(points, K, R0, t0)
    uv1, z1 = project_points(points, K, R1, t1)
    valid = (
        (z0 > 0) & (z1 > 0)
        & (uv0[:, 0] > 0) & (uv0[:, 0] < width)
        & (uv0[:, 1] > 0) & (uv0[:, 1] < height)
        & (uv1[:, 0] > 0) & (uv1[:, 0] < width)
        & (uv1[:, 1] > 0) & (uv1[:, 1] < height)
    )
    points = points[valid]
    uv0 = uv0[valid]
    uv1 = uv1[valid]
    n = len(points)
    if noise_px > 0:
        uv0 = uv0 + rng.normal(0.0, noise_px, size=uv0.shape)
        uv1 = uv1 + rng.normal(0.0, noise_px, size=uv1.shape)
    outlier_mask = np.zeros(n, dtype=bool)
    if outlier_fraction > 0:
        n_out = int(round(outlier_fraction * n))
        if n_out > 0:
            idx = rng.choice(n, size=n_out, replace=False)
            outlier_mask[idx] = True
            uv1[idx] = np.column_stack(
                [rng.uniform(0, width, size=n_out), rng.uniform(0, height, size=n_out)]
            )
    return {
        "K": K,
        "points3d": points,
        "cameras": [(R0, t0), (R1, t1)],
        "observations": [uv0, uv1],
        "outlier_mask": outlier_mask,
        "R1_gt": R1,
        "t1_gt": t1,
        "baseline": baseline,
    }


def make_multi_view_scene(
    n_views: int = 6,
    n_points: int = 150,
    noise_px: float = 0.0,
    seed: int = 0,
    focal: float = 800.0,
    width: int = 640,
    height: int = 480,
    radius: float = 4.5,
    arc_deg: float = 50.0,
    baseline: float = 0.0,
) -> Dict[str, Any]:
    """Generate a small ring-arc multi-view scene with known poses.

    Cameras lie on an arc around the z axis looking at ``(0, 0, 5)``. The
    first camera is placed at the origin (or at ``(baseline, 0, 0)`` if a
    non-zero baseline is requested) to follow the project convention that the
    first camera is ``R=I, t=0`` for two-view usage. Returns projections for
    every view and the ground-truth poses.
    """
    rng = np.random.default_rng(int(seed))
    K = make_intrinsics(focal, width, height)
    target = np.array([0.0, 0.0, 5.0])
    points = np.column_stack(
        [
            rng.uniform(-1.4, 1.4, size=n_points),
            rng.uniform(-1.0, 1.0, size=n_points),
            rng.uniform(3.8, 6.2, size=n_points),
        ]
    )
    angles = np.linspace(-np.radians(arc_deg) / 2, np.radians(arc_deg) / 2, n_views)
    cameras: List[Tuple[np.ndarray, np.ndarray]] = []
    observations: List[np.ndarray] = []
    for i, ang in enumerate(angles):
        if i == 0:
            C = np.array([0.0, 0.0, 0.0])
        else:
            # Arc around the target point in the x-z plane.
            C = target + radius * np.array([np.sin(ang), 0.0, -np.cos(ang)])
            C[2] = 0.0
            # Place cameras on a broad arc keeping depth near 5.
            C = np.array([radius * np.sin(ang), 0.0, 0.0])
        R, t = look_at_pose(C, target)
        cameras.append((R, t))
        uv, z = project_points(points, K, R, t)
        if noise_px > 0:
            uv = uv + rng.normal(0.0, noise_px, size=uv.shape)
        observations.append(uv)
    return {
        "K": K,
        "points3d": points,
        "cameras": cameras,
        "observations": observations,
    }
