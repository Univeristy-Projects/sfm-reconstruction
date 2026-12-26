"""Bundle adjustment with Huber loss, sparse Jacobian pattern and scipy solver."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

Observation = Tuple[int, int, np.ndarray]  # (camera_id, point_id, pixel uv)


def _project_observations(
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    points: Dict[int, np.ndarray],
    observations: Sequence[Observation],
    K: np.ndarray,
) -> np.ndarray:
    """Projected pixel coordinates for each observation (N, 2)."""
    if not observations:
        return np.zeros((0, 2), dtype=np.float64)
    cam_ids = [o[0] for o in observations]
    pt_ids = [o[1] for o in observations]
    # Vectorize over unique cameras/points present.
    u_cams = sorted(set(cam_ids))
    u_pts = sorted(set(pt_ids))
    cam_map = {c: i for i, c in enumerate(u_cams)}
    pt_map = {p: i for i, p in enumerate(u_pts)}
    R = np.stack([np.asarray(cameras[c][0], dtype=np.float64) for c in u_cams])
    t = np.stack([np.asarray(cameras[c][1], dtype=np.float64).ravel() for c in u_cams])
    X = np.stack([np.asarray(points[p], dtype=np.float64).ravel() for p in u_pts])
    ci = np.array([cam_map[c] for c in cam_ids], dtype=np.int64)
    pi = np.array([pt_map[p] for p in pt_ids], dtype=np.int64)
    Xc = np.einsum("nij,nj->ni", R[ci], X[pi]) + t[ci]
    z = np.where(np.abs(Xc[:, 2]) < 1e-12, 1e-12, Xc[:, 2])
    h = Xc @ np.asarray(K, dtype=np.float64).T
    return h[:, :2] / z[:, None]


def observation_errors(
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    points: Dict[int, np.ndarray],
    observations: Sequence[Observation],
    K: np.ndarray,
) -> np.ndarray:
    """Per-observation Euclidean pixel reprojection errors."""
    if not observations:
        return np.zeros(0, dtype=np.float64)
    obs_uv = np.stack([np.asarray(o[2], dtype=np.float64) for o in observations])
    proj = _project_observations(cameras, points, observations, K)
    return np.linalg.norm(proj - obs_uv, axis=1)


def error_stats(errors: np.ndarray) -> Dict[str, float]:
    """Summary statistics of a vector of pixel errors."""
    e = np.asarray(errors, dtype=np.float64)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {"mean": 0.0, "median": 0.0, "rmse": 0.0, "p95": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": float(np.mean(e)),
        "median": float(np.median(e)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "p95": float(np.percentile(e, 95)),
        "max": float(np.max(e)),
        "n": int(len(e)),
    }


def build_sparsity_pattern(
    observations: Sequence[Observation],
    cam_col0: Dict[int, int],
    pt_col0: Dict[int, int],
    n_params: int,
) -> coo_matrix:
    """Sparse Jacobian pattern: residual rows (2 per observation) vs params.

    Each observation residual depends only on the 6 parameters of its camera
    (if that camera is free) and the 3 parameters of its 3D point. Giving this
    pattern to ``least_squares`` lets finite differences reuse evaluations
    across independent columns (graph colouring).
    """
    n_obs = len(observations)
    if n_obs == 0 or n_params == 0:
        return coo_matrix((2 * n_obs, n_params), dtype=np.uint8)
    rows_parts: List[np.ndarray] = []
    cols_parts: List[np.ndarray] = []

    # Point parameters (all observed points are free).
    obs_pt_col = np.array([pt_col0[o[1]] for o in observations], dtype=np.int64)
    row_base = 2 * np.arange(n_obs, dtype=np.int64)
    for j in range(3):
        col = obs_pt_col + j
        rows_parts.append(row_base)
        cols_parts.append(col)
        rows_parts.append(row_base + 1)
        cols_parts.append(col)

    # Active camera parameters.
    active_obs = [
        k for k, o in enumerate(observations)
        if o[0] in cam_col0
    ]
    if active_obs:
        idx = np.array(active_obs, dtype=np.int64)
        cam_base_col = np.array([cam_col0[observations[k][0]] for k in active_obs], dtype=np.int64)
        for j in range(6):
            col = cam_base_col + j
            rows_parts.append(2 * idx)
            cols_parts.append(col)
            rows_parts.append(2 * idx + 1)
            cols_parts.append(col)

    rows = np.concatenate(rows_parts)
    cols = np.concatenate(cols_parts)
    data = np.ones(len(rows), dtype=np.uint8)
    return coo_matrix((data, (rows, cols)), shape=(2 * n_obs, n_params)).tocsr()


def bundle_adjust(
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    points: Dict[int, np.ndarray],
    observations: Sequence[Observation],
    K: np.ndarray,
    fixed_cameras: Optional[Iterable[int]] = None,
    max_nfev: int = 60,
    loss: str = "huber",
    f_scale: float = 1.0,
    anchor_cameras: Optional[Tuple[int, int]] = None,
    verbose: int = 0,
) -> Dict[str, Any]:
    """Levenberg-style robust bundle adjustment with scipy ``least_squares``.

    Cost minimized::

        sum_ij rho( || x_ij - project(K, R_i, t_i, X_j) ||^2 )

    Parameters
    ----------
    cameras : ``{camera_id: (R, t)}`` with world-to-camera ``x_cam = R X + t``.
    points : ``{point_id: X (3,)}``.
    observations : list of ``(camera_id, point_id, uv)`` pixel observations.
    K : fixed 3x3 intrinsic matrix.
    fixed_cameras : camera ids whose poses are held constant. If None, the
        smallest camera id (the first camera) is fixed. The first camera is
        therefore always fixed by convention.
    max_nfev : maximum function evaluations for ``least_squares``.
    loss, f_scale : robust loss passed to ``least_squares`` (Huber threshold
        ``f_scale`` in pixels).
    anchor_cameras : optional pair of camera ids used to fix the remaining
        global scale freedom: after optimization all translations and points
        are divided by the distance between these two camera centres (after
        the first BA this baseline is 1). This changes no projection.

    Returns
    -------
    dict with updated ``cameras`` and ``points`` (all input entries preserved)
    and before/after reprojection statistics and solver diagnostics.
    """
    start = time.perf_counter()
    K = np.asarray(K, dtype=np.float64)
    cameras = {int(c): (np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64).ravel())
               for c, (R, t) in cameras.items()}
    points = {int(p): np.asarray(X, dtype=np.float64).ravel().copy() for p, X in points.items()}
    obs = [(int(c), int(p), np.asarray(uv, dtype=np.float64)) for c, p, uv in observations]
    obs = [o for o in obs if o[0] in cameras and o[1] in points]
    if not cameras or not points or not obs:
        return {
            "cameras": cameras,
            "points": points,
            "before": error_stats(np.zeros(0)),
            "after": error_stats(np.zeros(0)),
            "success": True,
            "nfev": 0,
            "message": "no observations",
            "seconds": 0.0,
        }

    if fixed_cameras is None:
        fixed = {min(cameras.keys())}
    else:
        fixed = {int(c) for c in fixed_cameras}

    active_cameras = sorted(c for c in cameras if c not in fixed)
    observed_points = sorted({o[1] for o in obs})
    before_err = observation_errors(cameras, points, obs, K)
    before_stats = error_stats(before_err)

    cam_col0: Dict[int, int] = {}
    offset = 0
    for c in active_cameras:
        cam_col0[c] = offset
        offset += 6
    pt_col0: Dict[int, int] = {}
    for p in observed_points:
        pt_col0[p] = offset
        offset += 3
    n_params = offset

    x0 = np.empty(n_params, dtype=np.float64)
    for c in active_cameras:
        R, t = cameras[c]
        x0[cam_col0[c]:cam_col0[c] + 3] = Rotation.from_matrix(R).as_rotvec()
        x0[cam_col0[c] + 3:cam_col0[c] + 6] = t
    for p in observed_points:
        x0[pt_col0[p]:pt_col0[p] + 3] = points[p]

    # Local observation indices used by the vectorized residual.
    obs_cam = [o[0] for o in obs]
    obs_pt = [o[1] for o in obs]
    obs_uv = np.stack([o[2] for o in obs])
    # Build lookup tables from camera id/point id to index in dense arrays.
    free_cam_idx = {c: i for i, c in enumerate(active_cameras)}
    fixed_cam_idx = {c: i for i, c in enumerate(sorted(c for c in cameras if c in fixed))}
    fixed_cams_list = sorted(c for c in cameras if c in fixed)
    pt_idx = {p: i for i, p in enumerate(observed_points)}

    # The residual uses only cameras that have observations or free params;
    # pre-stack matrices to avoid dict lookups per evaluation.
    residual_cams = sorted(set(obs_cam))
    cam_array_idx = {c: i for i, c in enumerate(residual_cams)}
    fixed_R = np.stack([cameras[c][0] for c in residual_cams if c in fixed]) if any(
        c in fixed for c in residual_cams) else np.zeros((0, 3, 3))
    fixed_t = np.stack([cameras[c][1] for c in residual_cams if c in fixed]) if len(fixed_R) else np.zeros((0, 3))
    free_positions = {c: i for i, c in enumerate([c for c in residual_cams if c not in fixed])}
    obs_cam_res = np.array([cam_array_idx[c] for c in obs_cam], dtype=np.int64)
    obs_pt_res = np.array([pt_idx[p] for p in obs_pt], dtype=np.int64)

    # Map each residual-camera index to either free-params index or fixed index.
    cam_slot: List[Tuple[str, int]] = []
    for c in residual_cams:
        if c in fixed:
            cam_slot.append(("fixed", fixed_cams_list.index(c)))
        else:
            cam_slot.append(("free", free_cam_idx[c]))
    free_slot_to_res = [i for i, s in enumerate(cam_slot) if s[0] == "free"]
    fixed_slot_to_res = [i for i, s in enumerate(cam_slot) if s[0] == "fixed"]
    # For each residual-camera index, give its free/fixed index.
    res_is_free = np.array([s[0] == "free" for s in cam_slot], dtype=bool)
    res_free_index = np.array([s[1] if s[0] == "free" else -1 for s in cam_slot], dtype=np.int64)
    res_fixed_index = np.array([s[1] if s[0] == "fixed" else -1 for s in cam_slot], dtype=np.int64)

    # Order the fixed camera matrices to match fixed_cams_list.
    fixed_R_ordered = np.stack([cameras[c][0] for c in fixed_cams_list]) if fixed_cams_list else np.zeros((0, 3, 3))
    fixed_t_ordered = np.stack([cameras[c][1] for c in fixed_cams_list]) if fixed_cams_list else np.zeros((0, 3))
    point_init = np.stack([points[p] for p in observed_points])

    def unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (R_active, t_active, points_array) from parameter vector."""
        if active_cameras:
            cam_params = x[:6 * len(active_cameras)].reshape(-1, 6)
            R_active = Rotation.from_rotvec(cam_params[:, :3]).as_matrix()
            t_active = cam_params[:, 3:6]
        else:
            R_active = np.zeros((0, 3, 3))
            t_active = np.zeros((0, 3))
        pts = x[6 * len(active_cameras):].reshape(-1, 3)
        return R_active, t_active, pts

    def residual_fn(x: np.ndarray) -> np.ndarray:
        R_active, t_active, pts = unpack(x)
        # Assemble per-residual-camera R,t arrays.
        R_res = np.empty((len(residual_cams), 3, 3), dtype=np.float64)
        t_res = np.empty((len(residual_cams), 3), dtype=np.float64)
        free_mask = res_is_free
        if np.any(free_mask):
            R_res[free_mask] = R_active[res_free_index[free_mask]]
            t_res[free_mask] = t_active[res_free_index[free_mask]]
        if np.any(~free_mask):
            R_res[~free_mask] = fixed_R_ordered[res_fixed_index[~free_mask]]
            t_res[~free_mask] = fixed_t_ordered[res_fixed_index[~free_mask]]
        Xc = np.einsum("nij,nj->ni", R_res[obs_cam_res], pts[obs_pt_res]) + t_res[obs_cam_res]
        z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
        h = Xc @ K.T
        uv = h[:, :2] / z[:, None]
        return (uv - obs_uv).ravel()

    sparsity = build_sparsity_pattern(obs, cam_col0, pt_col0, n_params)
    result = least_squares(
        residual_fn,
        x0,
        jac_sparsity=sparsity,
        method="trf",
        x_scale="jac",
        loss=loss,
        f_scale=float(f_scale),
        max_nfev=int(max_nfev),
        verbose=verbose,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
    )

    R_active, t_active, pts_opt = unpack(result.x)
    new_cameras = dict(cameras)
    for c in active_cameras:
        i = free_cam_idx[c]
        new_cameras[c] = (R_active[i], t_active[i].copy())
    new_points = dict(points)
    for i, p in enumerate(observed_points):
        new_points[p] = pts_opt[i].copy()

    # Fix the global scale freedom consistently by normalizing the baseline
    # between the initial pair to length 1 (no-op if already 1).
    scale_factor = 1.0
    if anchor_cameras is not None:
        c0, c1 = int(anchor_cameras[0]), int(anchor_cameras[1])
        if c0 in new_cameras and c1 in new_cameras:
            C0 = -new_cameras[c0][0].T @ new_cameras[c0][1]
            C1 = -new_cameras[c1][0].T @ new_cameras[c1][1]
            baseline = float(np.linalg.norm(C1 - C0))
            if baseline > 1e-12:
                scale_factor = 1.0 / baseline
                if abs(scale_factor - 1.0) > 1e-12:
                    for c in list(new_cameras.keys()):
                        R_c, t_c = new_cameras[c]
                        new_cameras[c] = (R_c, t_c * scale_factor)
                    for p in list(new_points.keys()):
                        new_points[p] = new_points[p] * scale_factor

    after_err = observation_errors(new_cameras, new_points, obs, K)
    after_stats = error_stats(after_err)
    elapsed = time.perf_counter() - start
    logger.info(
        "BA: cams=%d points=%d obs=%d mean err %.3f -> %.3f px "
        "(nfev=%d, %.2fs)",
        len(active_cameras), len(observed_points), len(obs),
        before_stats["mean"], after_stats["mean"], result.nfev, elapsed,
    )
    return {
        "cameras": new_cameras,
        "points": new_points,
        "before": before_stats,
        "after": after_stats,
        "before_errors": before_err,
        "after_errors": after_err,
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "nfev": int(result.nfev),
        "njev": int(result.njev) if result.njev is not None else None,
        "initial_cost": float(result.cost) if result.cost is not None else None,
        "optimality": float(result.optimality) if result.optimality is not None else None,
        "n_cameras_optimized": len(active_cameras),
        "n_points_optimized": len(observed_points),
        "n_observations": len(obs),
        "scale_factor_applied": float(scale_factor),
        "seconds": float(elapsed),
    }


def remove_outlier_points_with_pixels(
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    points: Dict[int, np.ndarray],
    tracks: Sequence[Dict[int, int]],
    keypoints: Sequence[np.ndarray],
    K: np.ndarray,
    threshold_px: float = 4.0,
    min_observations: int = 2,
) -> Dict[str, Any]:
    """Remove 3D points with too few views or high mean reprojection error.

    Pixel observations are looked up as ``keypoints[image][feature_index]``
    using the track dictionaries. Returns kept points and diagnostics.
    """
    kept: Dict[int, np.ndarray] = {}
    removed_ids: List[int] = []
    point_mean_errors: Dict[int, float] = {}
    for tid, X in points.items():
        if tid >= len(tracks):
            removed_ids.append(tid)
            continue
        errs = []
        depths_ok = True
        for img, kp_idx in tracks[tid].items():
            if img not in cameras:
                continue
            R, t = cameras[img]
            Xc = R @ X + t
            if Xc[2] <= 1e-12:
                depths_ok = False
                errs.append(np.inf)
                continue
            uv_hat = (K @ Xc)[:2] / Xc[2]
            uv_obs = keypoints[img][kp_idx]
            errs.append(float(np.linalg.norm(uv_hat - uv_obs)))
        if len(errs) < int(min_observations) or not depths_ok:
            removed_ids.append(tid)
            continue
        mean_err = float(np.mean(errs)) if errs else np.inf
        point_mean_errors[tid] = mean_err
        if mean_err > float(threshold_px):
            removed_ids.append(tid)
        else:
            kept[tid] = X
    return {
        "points": kept,
        "removed_ids": removed_ids,
        "n_removed": len(removed_ids),
        "n_kept": len(kept),
        "mean_errors": point_mean_errors,
    }
