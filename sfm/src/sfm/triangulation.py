"""DLT triangulation with cheirality, reprojection and ray-angle filters."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Full 3x4 projection matrix ``P = K [R | t]``."""
    return np.asarray(K, dtype=np.float64) @ np.hstack(
        [np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64).reshape(3, 1)]
    )


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Camera centre in world coordinates: ``C = -R^T t``."""
    return -np.asarray(R, dtype=np.float64).T @ np.asarray(t, dtype=np.float64).ravel()


def project_point(
    X: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Project one world point; returns pixel (u,v) and camera depth."""
    x_cam = np.asarray(R, dtype=np.float64) @ np.asarray(X, dtype=np.float64) + np.asarray(t).ravel()
    z = float(x_cam[2])
    if abs(z) < 1e-15:
        return np.array([np.nan, np.nan]), z
    h = np.asarray(K, dtype=np.float64) @ x_cam
    return h[:2] / h[2], z


def triangulate_dlt(
    projections: Sequence[np.ndarray], pixels: Sequence[np.ndarray]
) -> Optional[np.ndarray]:
    """Linear triangulation by SVD from >= 2 views.

    For each view with projection matrix ``P`` (3x4) and pixel ``(u, v)`` the
    cross-product constraint ``x × (P X) = 0`` gives two independent rows:
    ``u P3 - P1`` and ``v P3 - P2``. Stack all rows in A (2M x 4) and take the
    right singular vector of the smallest singular value as homogeneous X.
    """
    if len(projections) < 2 or len(projections) != len(pixels):
        return None
    A = np.empty((2 * len(projections), 4), dtype=np.float64)
    for i, (P, uv) in enumerate(zip(projections, pixels)):
        P = np.asarray(P, dtype=np.float64)
        u, v = float(uv[0]), float(uv[1])
        A[2 * i] = u * P[2] - P[0]
        A[2 * i + 1] = v * P[2] - P[1]
    try:
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-15:
        return None
    X = Xh[:3] / Xh[3]
    if not np.all(np.isfinite(X)):
        return None
    return X


def max_ray_angle_deg(
    X: np.ndarray, centers: Sequence[np.ndarray]
) -> float:
    """Largest angle between any two viewing rays from camera centres to X.

    A small maximum angle means the point is poorly triangulated (the rays are
    almost parallel), so the reconstruction is sensitive to noise.
    """
    if len(centers) < 2:
        return 0.0
    rays = []
    for c in centers:
        r = np.asarray(X, dtype=np.float64) - np.asarray(c, dtype=np.float64)
        n = np.linalg.norm(r)
        if n < 1e-15:
            return 0.0
        rays.append(r / n)
    rays_arr = np.asarray(rays)
    cosines = np.clip(rays_arr @ rays_arr.T, -1.0, 1.0)
    angles = np.degrees(np.arccos(cosines))
    return float(np.max(angles))


def triangulate_and_filter(
    observations: Dict[Any, np.ndarray],
    cameras: Dict[Any, Tuple[np.ndarray, np.ndarray]],
    K: np.ndarray,
    max_reproj_error_px: float = 4.0,
    min_angle_deg: float = 2.0,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Triangulate one track and apply all geometric quality filters.

    Parameters
    ----------
    observations : ``{image_id: uv}`` pixel observations of this track.
    cameras : ``{image_id: (R, t)}`` registered camera poses. Only images in
        both dictionaries are used.
    K : intrinsic matrix.

    A point is accepted only if:
      * it is reconstructed by DLT (finite, positive homogeneous scale),
      * depth in camera coordinates is positive in every view (cheirality),
      * mean pixel reprojection error over the views is <= max_reproj_error_px,
      * the maximum angle between viewing rays is >= min_angle_deg.
    """
    views = [(img, np.asarray(uv, dtype=np.float64)) for img, uv in observations.items() if img in cameras]
    info: Dict[str, Any] = {
        "accepted": False,
        "reason": None,
        "mean_reproj_error_px": None,
        "max_angle_deg": None,
        "min_depth": None,
        "n_views": len(views),
    }
    if len(views) < 2:
        info["reason"] = "fewer_than_two_views"
        return None, info
    projections = []
    centers = []
    for img, _ in views:
        R, t = cameras[img]
        projections.append(projection_matrix(K, R, t))
        centers.append(camera_center(R, t))
    pixels = [uv for _, uv in views]
    X = triangulate_dlt(projections, pixels)
    if X is None:
        info["reason"] = "dlt_failed"
        return None, info

    depths = []
    errors = []
    for (img, uv), (R, t), c in zip(views, [cameras[i] for i, _ in views], centers):
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64).ravel()
        x_cam = R @ X + t
        depths.append(float(x_cam[2]))
        uv_hat, _ = project_point(X, K, R, t)
        if not np.all(np.isfinite(uv_hat)):
            info["reason"] = "nonfinite_projection"
            return None, info
        errors.append(float(np.linalg.norm(uv_hat - uv)))
    min_depth = float(np.min(depths))
    mean_error = float(np.mean(errors))
    angle = max_ray_angle_deg(X, centers)
    info.update(
        {
            "mean_reproj_error_px": mean_error,
            "max_angle_deg": angle,
            "min_depth": min_depth,
            "per_view_errors_px": errors,
        }
    )
    if min_depth <= 0.0:
        info["reason"] = "cheirality_failed"
        return None, info
    if mean_error > max_reproj_error_px:
        info["reason"] = "reprojection_error_too_high"
        return None, info
    if angle < min_angle_deg:
        info["reason"] = "ray_angle_too_small"
        return None, info
    info["accepted"] = True
    info["reason"] = "ok"
    return X, info
