"""Evaluation metrics, ground-truth parsing and similarity alignment."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bundle import error_stats, observation_errors
from .triangulation import camera_center

logger = logging.getLogger(__name__)


def load_middlebury_par(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Parse a Middlebury ``*_par.txt`` camera file.

    Each line has the form::

        image_name k11 k12 k13 k21 k22 k23 k31 k32 k33
                   r11 r12 r13 r21 r22 r23 r31 r32 r33 t1 t2 t3

    The projection matrix of an image is ``K [R | t]`` mapping world points to
    pixel homogeneous coordinates. Returns an insertion-ordered dict keyed by
    image filename.
    """
    path = Path(path)
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 22:
                continue
            name = parts[0]
            vals = np.array([float(v) for v in parts[1:22]], dtype=np.float64)
            K = vals[0:9].reshape(3, 3)
            R = vals[9:18].reshape(3, 3)
            t = vals[18:21].reshape(3)
            out[name] = {"K": K, "R": R, "t": t}
    if not out:
        raise ValueError(f"No camera lines parsed from {path}")
    return out


def umeyama_similarity(
    src: np.ndarray, dst: np.ndarray, with_scale: bool = True
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity transform ``dst ~= s * R @ src + t``.

    Umeyama (1991) closed-form solution using SVD of the cross-covariance
    between centred point sets. Works for column vectors (N,3) arranged as
    rows; returns ``(s, R, t)``. If ``with_scale`` is False, ``s = 1``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must both have shape (N, 3)")
    n = len(src)
    if n == 0:
        return 1.0, np.eye(3), np.zeros(3)
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    cov = (dst_c.T @ src_c) / float(n)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
        if var_src < 1e-15:
            scale = 1.0
        else:
            scale = float(np.sum(D * np.diag(S)) / var_src)
    else:
        scale = 1.0
    t = mu_dst - scale * (R @ mu_src)
    return scale, R, t


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Geodesic rotation angle in degrees between two rotation matrices."""
    R_diff = np.asarray(R_gt, dtype=np.float64).T @ np.asarray(R_est, dtype=np.float64)
    c = (np.trace(R_diff) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def evaluate_against_ground_truth(
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    image_names: Sequence[str],
    gt: Dict[str, Dict[str, Any]],
    K_gt: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare estimated camera poses with ground truth after alignment.

    The estimated camera centres are aligned to the GT centres with a
    similarity transform (Umeyama, rotation + translation + scale). Note that
    reconstructing with a fixed K gives an unknown global scale, so scale must
    be solved during alignment.

    Reported errors:
      * camera position RMSE / mean after alignment (in GT world units),
      * median and mean rotation error in degrees after removing the align-
        ment rotation (``R_corr = R_est @ R_sim^T``),
      * translation direction error: angle between the direction from the
        centroid of registered camera centres to each camera centre, estimated
        (aligned) vs GT, in degrees.
    """
    cam_ids: List[int] = []
    est_centers: List[np.ndarray] = []
    gt_centers: List[np.ndarray] = []
    est_rotations: List[np.ndarray] = []
    gt_rotations: List[np.ndarray] = []
    used_names: List[str] = []
    for idx in sorted(cameras.keys()):
        if idx < 0 or idx >= len(image_names):
            continue
        name = image_names[idx]
        gt_entry = gt.get(name)
        if gt_entry is None:
            # Middlebury par names may include directory prefix; try basename.
            base = Path(name).name
            for key, val in gt.items():
                if Path(key).name == base:
                    gt_entry = val
                    break
        if gt_entry is None:
            continue
        R_est, t_est = cameras[idx]
        est_centers.append(camera_center(R_est, t_est))
        gt_centers.append(camera_center(gt_entry["R"], gt_entry["t"]))
        est_rotations.append(np.asarray(R_est, dtype=np.float64))
        gt_rotations.append(np.asarray(gt_entry["R"], dtype=np.float64))
        cam_ids.append(idx)
        used_names.append(name)

    if len(cam_ids) < 3:
        return {
            "evaluated_cameras": len(cam_ids),
            "error": "Need at least 3 registered cameras with ground truth",
        }
    src = np.stack(est_centers)
    dst = np.stack(gt_centers)
    scale, R_sim, t_sim = umeyama_similarity(src, dst, with_scale=True)
    aligned = scale * (src @ R_sim.T) + t_sim
    pos_err = np.linalg.norm(aligned - dst, axis=1)

    rot_errs = []
    for R_est, R_gt in zip(est_rotations, gt_rotations):
        # R_new = R_est R_sim^T maps GT world coordinates to camera coords.
        R_corr = R_est @ R_sim.T
        rot_errs.append(rotation_error_deg(R_corr, R_gt))
    rot_errs_arr = np.asarray(rot_errs)

    # Translation direction: direction of each camera centre from the centroid
    # of all evaluated camera centres.
    c_est_mean = aligned.mean(axis=0)
    c_gt_mean = dst.mean(axis=0)
    trans_dir_errs = []
    for ce, cg in zip(aligned, dst):
        ve = ce - c_est_mean
        vg = cg - c_gt_mean
        ne, ng = np.linalg.norm(ve), np.linalg.norm(vg)
        if ne < 1e-12 or ng < 1e-12:
            trans_dir_errs.append(0.0)
        else:
            cosv = float(np.dot(ve, vg) / (ne * ng))
            trans_dir_errs.append(float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))))
    trans_dir_arr = np.asarray(trans_dir_errs)

    return {
        "evaluated_cameras": len(cam_ids),
        "position_rmse": float(np.sqrt(np.mean(pos_err ** 2))),
        "position_mean": float(np.mean(pos_err)),
        "position_max": float(np.max(pos_err)),
        "rotation_error_mean_deg": float(np.mean(rot_errs_arr)),
        "rotation_error_median_deg": float(np.median(rot_errs_arr)),
        "rotation_error_max_deg": float(np.max(rot_errs_arr)),
        "translation_direction_error_mean_deg": float(np.mean(trans_dir_arr)),
        "translation_direction_error_median_deg": float(np.median(trans_dir_arr)),
        "translation_direction_error_max_deg": float(np.max(trans_dir_arr)),
        "similarity_scale": float(scale),
        "similarity_R": R_sim.tolist(),
        "similarity_t": t_sim.tolist(),
        "per_camera": [
            {
                "image": used_names[i],
                "image_index": int(cam_ids[i]),
                "rotation_error_deg": float(rot_errs_arr[i]),
                "position_error": float(pos_err[i]),
                "translation_direction_error_deg": float(trans_dir_arr[i]),
            }
            for i in range(len(cam_ids))
        ],
    }


def reprojection_summary(
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    points: Dict[int, np.ndarray],
    observations: Sequence[Tuple[int, int, np.ndarray]],
    K: np.ndarray,
) -> Dict[str, float]:
    """Mean/median/RMSE/p95/max pixel reprojection error over observations."""
    errs = observation_errors(cameras, points, observations, K)
    return error_stats(errs)


def track_length_stats(tracks: Sequence[Dict[int, int]], points: Dict[int, np.ndarray]) -> Dict[str, float]:
    """Mean track length over reconstructed 3D points."""
    lengths = [len(tracks[tid]) for tid in points.keys() if 0 <= tid < len(tracks)]
    return {
        "mean_track_length": float(np.mean(lengths)) if lengths else 0.0,
        "median_track_length": float(np.median(lengths)) if lengths else 0.0,
        "max_track_length": int(max(lengths)) if lengths else 0,
    }
