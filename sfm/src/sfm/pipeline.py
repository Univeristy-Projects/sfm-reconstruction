"""Incremental Structure-from-Motion pipeline.

Pipeline outline
----------------
1. Detect features (SIFT/ORB) and match nearby image pairs.
2. Build feature tracks and choose a two-view initial pair with many inliers,
   a large enough median triangulation angle and low homography inlier ratio.
3. Initialize two cameras from the essential matrix (first camera is identity,
   baseline length 1) and triangulate points.
4. Repeatedly pick the unregistered image with the most 2D-3D correspondences,
   solve PnP with RANSAC + DLT, refine its pose, triangulate new tracks, and
   run local / global bundle adjustment with outlier point removal.
5. Export PLY point cloud, camera JSON, metrics and visualization figures.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .bundle import (
    bundle_adjust,
    error_stats,
    observation_errors,
    remove_outlier_points_with_pixels,
)
from .config import save_config, set_seed
from .epipolar import (
    estimate_fundamental_ransac,
    estimate_homography_ransac,
    recover_pose_from_essential,
)
from .export import (
    estimate_point_colors,
    export_cameras_json,
    export_metrics_json,
    export_ply,
)
from .features import detect_all_features
from .io import dataset_metadata
from .matching import match_image_pairs
from .metrics import (
    evaluate_against_ground_truth,
    reprojection_summary,
    track_length_stats,
    umeyama_similarity,
)
from .pnp import pnp_ransac, pnp_residuals, refine_pose
from .tracks import build_tracks, tracks_by_image
from .triangulation import camera_center, triangulate_and_filter
from .visualize import (
    save_3d_plot,
    save_match_visualization,
    save_reprojection_histogram,
)

logger = logging.getLogger(__name__)


class InitialPairError(RuntimeError):
    """Raised when no valid initial two-view pair can be found."""

    def __init__(self, message: str, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.stats = dict(stats) if stats is not None else {}


@dataclass
class ReconstructionState:
    """Mutable state of the incremental reconstruction."""

    image_names: List[str]
    images: List[np.ndarray]
    K: np.ndarray
    keypoints: List[np.ndarray] = field(default_factory=list)
    descriptors: List[np.ndarray] = field(default_factory=list)
    matches: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    tracks: List[Dict[int, int]] = field(default_factory=list)
    tracks_by_image: Dict[int, List[int]] = field(default_factory=dict)
    registered: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    registration_order: List[int] = field(default_factory=list)
    points3d: Dict[int, np.ndarray] = field(default_factory=dict)
    first_camera: Optional[int] = None
    second_camera: Optional[int] = None
    rejected_tracks: Set[int] = field(default_factory=set)
    failed_tri_signatures: Dict[int, Tuple[int, ...]] = field(default_factory=dict)


def state_observations(state: ReconstructionState) -> List[Tuple[int, int, np.ndarray]]:
    """All pixel observations of 3D points in currently registered cameras."""
    obs: List[Tuple[int, int, np.ndarray]] = []
    for tid in sorted(state.points3d.keys()):
        if tid >= len(state.tracks):
            continue
        for img, kp_idx in sorted(state.tracks[tid].items()):
            if img in state.registered:
                obs.append((img, tid, state.keypoints[img][kp_idx]))
    return obs


def _point_depths_positive(
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    points: Dict[int, np.ndarray],
) -> None:
    """Diagnostic helper (not used in the optimization loop)."""
    for tid, X in points.items():
        for img, (R, t) in cameras.items():
            if (R @ X + t)[2] <= 0:
                logger.debug("Point %d behind camera %d", tid, img)


def triangulate_new_points(
    state: ReconstructionState, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Triangulate all tracks that have >=2 registered views and no 3D point.

    Applies DLT triangulation, cheirality, mean reprojection error and minimum
    ray angle filters from :func:`triangulation.triangulate_and_filter`.
    Tracks failing with the same set of registered views are not retried until
    a new view of that track is registered.
    """
    tri_cfg = cfg.get("triangulation", {})
    max_reproj = float(tri_cfg.get("max_reproj_error_px", 4.0))
    min_angle = float(tri_cfg.get("min_angle_deg", 2.0))
    added = 0
    reasons: Dict[str, int] = {}
    t0 = time.perf_counter()
    for tid, track in enumerate(state.tracks):
        if tid in state.points3d or tid in state.rejected_tracks:
            continue
        reg_images = tuple(sorted(img for img in track if img in state.registered))
        if len(reg_images) < 2:
            continue
        sig = reg_images
        if state.failed_tri_signatures.get(tid) == sig:
            continue
        observations = {
            img: state.keypoints[img][track[img]] for img in reg_images
        }
        X, info = triangulate_and_filter(
            observations,
            {img: state.registered[img] for img in reg_images},
            state.K,
            max_reproj_error_px=max_reproj,
            min_angle_deg=min_angle,
        )
        if X is None:
            reason = str(info.get("reason", "unknown"))
            reasons[reason] = reasons.get(reason, 0) + 1
            state.failed_tri_signatures[tid] = sig
        else:
            state.points3d[tid] = X
            state.failed_tri_signatures.pop(tid, None)
            added += 1
    elapsed = time.perf_counter() - t0
    return {
        "added": added,
        "rejected_reasons": reasons,
        "total_points": len(state.points3d),
        "seconds": float(elapsed),
    }


def verify_pair_matches(
    state: ReconstructionState, cfg: Dict[str, Any]
) -> Tuple[Dict[Tuple[int, int], np.ndarray], Dict[str, Any]]:
    """Filter raw descriptor matches with per-pair fundamental RANSAC.

    Ratio-tested, mutual nearest-neighbour matches still contain occasional
    false correspondences, especially on repeated structures. A single false
    match can merge two unrelated tracks in the union-find track builder, so
    every pair with at least 8 matches is geometrically verified with the same
    normalized 8-point RANSAC used for two-view geometry. Pairs with fewer than
    8 matches cannot be verified and are dropped.
    """
    tw = cfg.get("two_view", {})
    threshold_px = float(tw.get("ransac_threshold_px", 1.0))
    confidence = float(tw.get("ransac_confidence", 0.999))
    max_iters = int(tw.get("ransac_max_iters", 2000))
    verify_iters = int(
        cfg.get("matching", {}).get("verification_max_iters", min(max_iters, 500))
    )
    seed = int(cfg.get("seed", 0))
    # At least 8 matches are required to fit F, but a minimal 8-point fit has
    # zero residual on 8 arbitrary points. Requiring more verified inliers
    # (default 15) prevents unrelated images from forming bogus track links.
    min_matches = max(
        9, int(cfg.get("matching", {}).get("verification_min_matches", 15))
    )
    verified: Dict[Tuple[int, int], np.ndarray] = {}
    stats = {
        "pairs_input": len(state.matches),
        "pairs_kept": 0,
        "pairs_dropped_too_few": 0,
        "pairs_dropped_ransac_failed": 0,
        "matches_before": int(sum(len(m) for m in state.matches.values())),
        "matches_after": 0,
    }
    for (i, j), raw in sorted(state.matches.items()):
        m = np.asarray(raw, dtype=np.int64)
        if len(m) < min_matches:
            stats["pairs_dropped_too_few"] += 1
            continue
        pts1 = state.keypoints[i][m[:, 0]]
        pts2 = state.keypoints[j][m[:, 1]]
        pair_seed = seed + 1009 * int(i) + 37 * int(j)
        res = estimate_fundamental_ransac(
            pts1, pts2, K=None, threshold_px=threshold_px,
            confidence=confidence, max_iters=verify_iters, seed=pair_seed,
            min_inliers=min_matches,
        )
        if not res.get("success") or res.get("F") is None:
            stats["pairs_dropped_ransac_failed"] += 1
            continue
        inliers = np.asarray(res["inliers"], dtype=bool)
        kept = m[inliers]
        if len(kept) >= min_matches:
            verified[(int(i), int(j))] = kept
            stats["pairs_kept"] += 1
            stats["matches_after"] += int(len(kept))
    return verified, stats


def select_initial_pair(
    state: ReconstructionState, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Find the best two-view initial pair.

    A candidate pair is accepted when:
      * RANSAC fundamental matrix has at least ``initial_pair.min_inliers``
        inliers and enough points in front of both cameras (cheirality),
      * the median triangulation angle of the in-front inliers is at least
        ``initial_pair.min_median_angle_deg`` (default 5 degrees),
      * a RANSAC homography does not explain most of the matches
        (``n_H_inliers / n_E_inliers <= max_homography_inlier_ratio``),
        rejecting planar scenes and pure rotations.
    Among accepted pairs the one with the most inliers is chosen (ties broken
    by median angle).
    """
    tw = cfg.get("two_view", {})
    ip = cfg.get("initial_pair", {})
    seed = int(cfg.get("seed", 0))
    thresh_px = float(tw.get("ransac_threshold_px", 1.0))
    conf = float(tw.get("ransac_confidence", 0.999))
    max_iters = int(tw.get("ransac_max_iters", 2000))
    min_matches = int(tw.get("min_matches", 30))
    h_min = int(ip.get("min_inliers", 50))
    min_angle_deg = float(ip.get("min_median_angle_deg", 5.0))
    max_h_ratio = float(ip.get("max_homography_inlier_ratio", 0.75))
    h_px = float(tw.get("homography_threshold_px", 4.0))
    h_conf = float(tw.get("homography_confidence", 0.999))
    h_iters = int(tw.get("homography_max_iters", 2000))

    candidates: List[Dict[str, Any]] = []
    stats = {
        "pairs_tested": 0,
        "too_few_matches": 0,
        "fundamental_failed": 0,
        "too_few_inliers": 0,
        "cheirality_failed": 0,
        "homography_rejected": 0,
        "small_angle_rejected": 0,
    }
    for (i, j), matches in sorted(state.matches.items()):
        m = np.asarray(matches)
        if len(m) < max(min_matches, 8):
            stats["too_few_matches"] += 1
            continue
        stats["pairs_tested"] += 1
        pts1 = state.keypoints[i][m[:, 0]]
        pts2 = state.keypoints[j][m[:, 1]]
        pair_seed = seed + 1009 * int(i) + 37 * int(j)
        f_res = estimate_fundamental_ransac(
            pts1, pts2, K=state.K, threshold_px=thresh_px,
            confidence=conf, max_iters=max_iters, seed=pair_seed,
            min_inliers=max(8, h_min // 2),
        )
        if not f_res.get("success") or f_res.get("F") is None:
            stats["fundamental_failed"] += 1
            continue
        n_inliers = int(f_res["n_inliers"])
        if n_inliers < h_min:
            stats["too_few_inliers"] += 1
            continue
        inl = np.asarray(f_res["inliers"], dtype=bool)
        p1 = pts1[inl]
        p2 = pts2[inl]
        E = f_res["E"]
        assert E is not None
        rec = recover_pose_from_essential(E, p1, p2, K=state.K)
        in_front = np.asarray(rec["in_front"], dtype=bool)
        n_front = int(np.count_nonzero(in_front))
        if n_front < h_min:
            stats["cheirality_failed"] += 1
            continue
        R = np.asarray(rec["R"], dtype=np.float64)
        t = np.asarray(rec["t"], dtype=np.float64).ravel()
        t_norm = np.linalg.norm(t)
        if t_norm > 0:
            t = t / t_norm
        X_front = np.asarray(rec["points3d"], dtype=np.float64)[in_front]
        C0 = np.zeros(3)
        C1 = -R.T @ t
        rays0 = X_front - C0
        rays1 = X_front - C1
        n0 = np.linalg.norm(rays0, axis=1)
        n1 = np.linalg.norm(rays1, axis=1)
        good = (n0 > 1e-12) & (n1 > 1e-12)
        if not np.any(good):
            stats["small_angle_rejected"] += 1
            continue
        cosang = np.sum((rays0[good] / n0[good, None]) * (rays1[good] / n1[good, None]), axis=1)
        angles = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
        median_angle = float(np.median(angles))

        hom_res = estimate_homography_ransac(
            p1, p2, threshold_px=h_px, confidence=h_conf,
            max_iters=h_iters, seed=pair_seed + 7,
        )
        h_ratio = (float(hom_res["n_inliers"]) / float(len(p1))) if len(p1) else 1.0
        if h_ratio > max_h_ratio:
            stats["homography_rejected"] += 1
            logger.debug(
                "Pair (%d,%d) rejected: homography ratio %.3f > %.3f",
                i, j, h_ratio, max_h_ratio,
            )
            continue
        if median_angle < min_angle_deg:
            stats["small_angle_rejected"] += 1
            logger.debug(
                "Pair (%d,%d) rejected: median angle %.2f < %.2f deg",
                i, j, median_angle, min_angle_deg,
            )
            continue
        candidates.append(
            {
                "i": int(i),
                "j": int(j),
                "R": R,
                "t": t,
                "F": f_res["F"],
                "E": E,
                "inliers": inl,
                "n_inliers": n_inliers,
                "n_in_front": n_front,
                "inlier_ratio": float(f_res["inlier_ratio"]),
                "median_angle_deg": median_angle,
                "homography_ratio": h_ratio,
                "ransac_iterations": int(f_res["n_iterations"]),
                "match_count": int(len(m)),
            }
        )
    stats["accepted_candidates"] = len(candidates)
    if not candidates:
        logger.error("No valid initial pair found: %s", stats)
        raise InitialPairError(f"No valid initial pair found: {stats}", stats=stats)
    best = max(candidates, key=lambda c: (c["n_inliers"], c["median_angle_deg"]))
    logger.info(
        "Initial pair: images %d & %d, inliers=%d/%d (%.1f%%), median angle=%.2f deg, "
        "homography ratio=%.2f",
        best["i"], best["j"], best["n_inliers"], best["match_count"],
        100.0 * best["inlier_ratio"], best["median_angle_deg"],
        best["homography_ratio"],
    )
    best["stats"] = stats
    return best


def _gauge_fix_local_ba(
    post_cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    post_points: Dict[int, np.ndarray],
    pre_cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    pre_points: Dict[int, np.ndarray],
    free_cameras: Sequence[int],
    fixed_observed_cameras: Sequence[int],
) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], Dict[int, np.ndarray], float]:
    """Remove unobservable similarity gauge drift from a local BA result.

    Fixed cameras in the BA are not parameters. If the optimized sub-problem
    observes only one fixed camera, scaling all free cameras and points about
    that fixed camera centre leaves every residual unchanged (the scale gauge).
    We restore the pre-BA distance between that fixed camera and one free
    camera by applying the corresponding scale about the fixed camera centre.
    With two or more fixed cameras the gauge is already fully determined.
    """
    updated_cameras = {c: (R.copy(), np.asarray(t).copy()) for c, (R, t) in post_cameras.items()}
    updated_points = {tid: np.asarray(X).copy() for tid, X in post_points.items()}
    if len(fixed_observed_cameras) != 1 or not free_cameras:
        return updated_cameras, updated_points, 1.0
    cf = int(fixed_observed_cameras[0])
    R_f, t_f = pre_cameras[cf]
    C_f = camera_center(R_f, t_f)
    # Pick a free camera that actually moved/was optimized as scale reference.
    ref_cam = None
    for c in free_cameras:
        if c in post_cameras and c in pre_cameras:
            ref_cam = int(c)
            break
    if ref_cam is None:
        return updated_cameras, updated_points, 1.0
    pre_Cr = camera_center(*pre_cameras[ref_cam])
    post_Cr = camera_center(*post_cameras[ref_cam])
    d_pre = float(np.linalg.norm(pre_Cr - C_f))
    d_post = float(np.linalg.norm(post_Cr - C_f))
    if d_pre < 1e-12 or d_post < 1e-12:
        return updated_cameras, updated_points, 1.0
    s = d_pre / d_post
    if abs(s - 1.0) < 1e-12:
        return updated_cameras, updated_points, 1.0
    for c in free_cameras:
        if c not in updated_cameras:
            continue
        R_c, t_c = updated_cameras[c]
        C_c = camera_center(R_c, t_c)
        C_new = C_f + s * (C_c - C_f)
        t_new = -R_c @ C_new
        updated_cameras[c] = (R_c, t_new)
    for tid, X in updated_points.items():
        updated_points[tid] = C_f + s * (X - C_f)
    return updated_cameras, updated_points, float(s)


def run_local_ba(
    state: ReconstructionState, cfg: Dict[str, Any], window: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """Bundle-adjust the most recently registered cameras and their points.

    Older cameras are fixed. Points observed by any active camera are optimized
    together with the active camera poses; observations of those points from
    fixed cameras are included to anchor the solution. Outlier points are
    removed afterwards by the caller (or here if requested).
    """
    ba_cfg = cfg.get("bundle_adjustment", {})
    if window is None:
        window = int(ba_cfg.get("local_window", 5))
    if window <= 0 or len(state.registration_order) < 2:
        return None
    first = state.first_camera
    active = [c for c in state.registration_order[-int(window):] if c != first]
    if not active:
        return None
    active_set = set(int(c) for c in active)

    # Candidate points are those seen by at least one active camera.
    selected_tids = [
        tid for tid in state.points3d
        if any(img in active_set for img in state.tracks[tid])
    ]
    if not selected_tids:
        return None

    fixed_all = set(state.registered.keys()) - active_set
    # Find which fixed cameras observe selected points (and are thus in BA).
    fixed_obs = set()
    cam_set = set(active_set)
    for tid in selected_tids:
        for img in state.tracks[tid]:
            if img in state.registered:
                cam_set.add(img)
                if img in fixed_all:
                    fixed_obs.add(img)
    if not fixed_obs:
        # All observing cameras are active: fix the oldest active camera to
        # remove the rigid + scale gauge, leaving the rest free.
        if len(active) < 2:
            return None
        anchor = active[0]
        active = active[1:]
        active_set = set(active)
        fixed_all.add(anchor)
        fixed_obs.add(anchor)
        selected_tids = [
            tid for tid in state.points3d
            if any(img in active_set for img in state.tracks[tid])
        ]
        if not selected_tids:
            return None
        cam_set = set(active_set)
        for tid in selected_tids:
            for img in state.tracks[tid]:
                if img in state.registered:
                    cam_set.add(img)

    cameras_sub = {c: state.registered[c] for c in sorted(cam_set)}
    points_sub = {tid: state.points3d[tid] for tid in selected_tids}
    pre_cameras = {c: (R.copy(), np.asarray(t).copy()) for c, (R, t) in cameras_sub.items()}
    pre_points = {tid: X.copy() for tid, X in points_sub.items()}
    obs: List[Tuple[int, int, np.ndarray]] = []
    for tid in selected_tids:
        for img, kp_idx in state.tracks[tid].items():
            if img in cam_set:
                obs.append((img, tid, state.keypoints[img][kp_idx]))
    if not obs:
        return None
    result = bundle_adjust(
        cameras_sub,
        points_sub,
        obs,
        state.K,
        fixed_cameras=fixed_all,
        max_nfev=int(ba_cfg.get("max_nfev", 60)),
        loss=str(ba_cfg.get("loss", "huber")),
        f_scale=float(ba_cfg.get("huber_f_scale", 1.0)),
        anchor_cameras=None,
    )
    free_cams = sorted(c for c in cam_set if c not in fixed_all)
    fixed_obs_sorted = sorted(c for c in cam_set if c in fixed_all)
    fixed_post_cameras, fixed_post_points, gauge_scale = _gauge_fix_local_ba(
        result["cameras"], result["points"], pre_cameras, pre_points,
        free_cams, fixed_obs_sorted,
    )
    for c in cam_set:
        if c in fixed_post_cameras:
            state.registered[c] = fixed_post_cameras[c]
    for tid in selected_tids:
        if tid in fixed_post_points:
            state.points3d[tid] = fixed_post_points[tid]
    result["cameras"] = fixed_post_cameras
    result["points"] = fixed_post_points
    result["gauge_scale"] = gauge_scale
    result["scope"] = "local"
    result["active_cameras"] = sorted(active)
    result["fixed_observed_cameras"] = fixed_obs_sorted
    return result


def run_global_ba(state: ReconstructionState, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Global bundle adjustment over all registered cameras and 3D points."""
    ba_cfg = cfg.get("bundle_adjustment", {})
    cameras = {c: (R.copy(), np.asarray(t).copy()) for c, (R, t) in state.registered.items()}
    points = {tid: X.copy() for tid, X in state.points3d.items()}
    obs = state_observations(state)
    if not obs or not points:
        return {
            "before": error_stats(np.zeros(0)),
            "after": error_stats(np.zeros(0)),
            "before_errors": np.zeros(0),
            "after_errors": np.zeros(0),
            "success": True,
            "seconds": 0.0,
            "n_observations": 0,
            "scope": "global",
            "n_points_optimized": 0,
            "n_cameras_optimized": 0,
        }
    result = bundle_adjust(
        cameras,
        points,
        obs,
        state.K,
        fixed_cameras={state.first_camera} if state.first_camera is not None else None,
        max_nfev=int(ba_cfg.get("max_nfev", 60)),
        loss=str(ba_cfg.get("loss", "huber")),
        f_scale=float(ba_cfg.get("huber_f_scale", 1.0)),
        anchor_cameras=(state.first_camera, state.second_camera)
        if state.first_camera is not None and state.second_camera is not None else None,
    )
    state.registered = result["cameras"]
    state.points3d = result["points"]
    result["scope"] = "global"
    return result


def clean_outlier_points(state: ReconstructionState, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Remove 3D points with high reprojection error or too few views."""
    ba_cfg = cfg.get("bundle_adjustment", {})
    res = remove_outlier_points_with_pixels(
        state.registered,
        state.points3d,
        state.tracks,
        state.keypoints,
        state.K,
        threshold_px=float(ba_cfg.get("outlier_reproj_px", 4.0)),
        min_observations=int(ba_cfg.get("min_observations", 2)),
    )
    removed = res["removed_ids"]
    state.points3d = res["points"]
    state.rejected_tracks.update(int(tid) for tid in removed)
    return {
        "n_removed": int(res["n_removed"]),
        "n_kept": int(res["n_kept"]),
        "removed_ids": [int(t) for t in removed],
    }


def _feature_count_stats(keypoints: Sequence[np.ndarray]) -> Dict[str, float]:
    """Summarise detected feature counts over all images."""
    counts = [int(len(k)) for k in keypoints]
    if not counts:
        return {"total": 0, "min": 0, "median": 0.0, "max": 0, "mean": 0.0}
    return {
        "total": int(sum(counts)),
        "min": int(min(counts)),
        "median": float(np.median(counts)),
        "max": int(max(counts)),
        "mean": float(np.mean(counts)),
    }


def _empty_failure_result(
    state: ReconstructionState,
    cfg: Dict[str, Any],
    stage: str,
    reason: str,
    timings: Dict[str, float],
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a consistent result dictionary when reconstruction stops early."""
    metrics = {
        "success": False,
        "failure_stage": stage,
        "failure_reason": reason,
        "num_images": len(state.image_names),
        "registered_images": len(state.registered),
        "registered_ratio": len(state.registered) / max(1, len(state.image_names)),
        "num_points": len(state.points3d),
        "mean_track_length": 0.0,
        "feature_counts": _feature_count_stats(state.keypoints),
        "num_matches_total": 0,
        "num_matches_verified": 0,
        "match_verification": {},
        "tracks": {},
        "reprojection_before_ba": {"mean": 0.0, "median": 0.0, "rmse": 0.0, "p95": 0.0, "max": 0.0, "n": 0},
        "reprojection_after_ba": {"mean": 0.0, "median": 0.0, "rmse": 0.0, "p95": 0.0, "max": 0.0, "n": 0},
        "ransac_inlier_ratio": 0.0,
        "timings": timings,
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    return {
        "success": False,
        "state": state,
        "metrics": metrics,
        "pre_ba_errors": np.zeros(0),
        "post_ba_errors": np.zeros(0),
        "ba_history": [],
        "pnp_records": [],
        "initial_pair": None,
        "failure_stage": stage,
        "failure_reason": reason,
    }


def run_reconstruction(
    images: Sequence[np.ndarray],
    image_names: Sequence[str],
    K: np.ndarray,
    cfg: Dict[str, Any],
    output_dir: Optional[str | Path] = None,
    source: str = "unknown",
    extra_dataset_meta: Optional[Dict[str, Any]] = None,
    gt_par: Optional[Dict[str, Dict[str, Any]]] = None,
    save_outputs: bool = True,
    ba_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full incremental SfM pipeline.

    ``ba_mode`` can be ``"full"`` (local after each registration + periodic
    and final global BA), ``"final"`` (no incremental BA, only final global
    BA), or ``"none"`` (no bundle adjustment at all). If None, it is read from
    ``cfg['bundle_adjustment'].get('mode', 'full')``.
    """
    start_time = time.perf_counter()
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    K = np.asarray(K, dtype=np.float64).copy()
    images_list = [np.asarray(img) for img in images]
    names = [str(n) for n in image_names]
    if ba_mode is None:
        ba_mode = str(cfg.get("bundle_adjustment", {}).get("mode", "full"))
    timings: Dict[str, float] = {}
    state = ReconstructionState(
        image_names=names,
        images=images_list,
        K=K,
    )
    logger.info(
        "Starting SfM on %d images, detector=%s, ba_mode=%s, seed=%d",
        len(images_list), cfg.get("features", {}).get("detector", "sift"),
        ba_mode, seed,
    )

    # ---------------- Stage: features --------------------------------------
    t0 = time.perf_counter()
    keypoints, descriptors = detect_all_features(images_list, cfg)
    state.keypoints = keypoints
    state.descriptors = descriptors
    timings["features"] = time.perf_counter() - t0

    # ---------------- Stage: matching --------------------------------------
    t0 = time.perf_counter()
    matches, match_timing = match_image_pairs(descriptors, cfg)
    state.matches = matches
    timings["matching"] = time.perf_counter() - t0
    total_match_count = int(sum(len(m) for m in matches.values()))
    if total_match_count == 0:
        timings["total"] = time.perf_counter() - start_time
        return _finish_failure(
            state, cfg, output_dir, source, extra_dataset_meta,
            "matching", "No descriptor matches found between any image pair",
            timings, save_outputs,
            extra_metrics={
                "num_matches_total": 0,
                "num_matches_verified": 0,
                "match_verification": {},
                "tracks": {},
            },
        )
    match_verification: Dict[str, Any] = {}
    if bool(cfg.get("matching", {}).get("geometric_verification", True)):
        t0 = time.perf_counter()
        matches, match_verification = verify_pair_matches(state, cfg)
        state.matches = matches
        timings["match_verification"] = time.perf_counter() - t0
        logger.info(
            "Geometric verification: pairs %d/%d kept, matches %d -> %d (%.2fs)",
            match_verification["pairs_kept"], match_verification["pairs_input"],
            match_verification["matches_before"], match_verification["matches_after"],
            timings["match_verification"],
        )
        if not matches:
            timings["total"] = time.perf_counter() - start_time
            return _finish_failure(
                state, cfg, output_dir, source, extra_dataset_meta,
                "match_verification",
                "No image pair passed geometric verification",
                timings, save_outputs,
                extra_metrics={
                    "num_matches_total": total_match_count,
                    "num_matches_verified": int(match_verification.get("matches_after", 0)),
                    "match_verification": match_verification,
                    "tracks": {},
                },
            )

    # ---------------- Stage: tracks ----------------------------------------
    t0 = time.perf_counter()
    tracks, track_stats = build_tracks(matches)
    state.tracks = tracks
    state.tracks_by_image = tracks_by_image(tracks)
    timings["tracks"] = time.perf_counter() - t0
    logger.info("Tracks: %s", track_stats)
    if not tracks:
        timings["total"] = time.perf_counter() - start_time
        return _finish_failure(
            state, cfg, output_dir, source, extra_dataset_meta,
            "tracks", "No feature tracks of length >= 2 could be built",
            timings, save_outputs,
            extra_metrics={
                "num_matches_total": total_match_count,
                "num_matches_verified": int(match_verification.get("matches_after", total_match_count)),
                "match_verification": match_verification,
                "tracks": track_stats,
            },
        )

    # ---------------- Stage: initial pair ----------------------------------
    t0 = time.perf_counter()
    try:
        init_pair = select_initial_pair(state, cfg)
    except InitialPairError as exc:
        timings["initial_pair"] = time.perf_counter() - t0
        timings["total"] = time.perf_counter() - start_time
        logger.error("Initial pair selection failed: %s", exc)
        return _finish_failure(
            state, cfg, output_dir, source, extra_dataset_meta,
            "initial_pair", str(exc), timings, save_outputs,
            extra_metrics={
                "num_matches_total": total_match_count,
                "num_matches_verified": int(match_verification.get("matches_after", total_match_count)),
                "match_verification": match_verification,
                "tracks": track_stats,
                "initial_pair_error": str(exc),
                "initial_pair_stats": dict(getattr(exc, "stats", {}) or {}),
            },
        )
    timings["initial_pair"] = time.perf_counter() - t0
    i0, j0 = int(init_pair["i"]), int(init_pair["j"])
    state.first_camera = i0
    state.second_camera = j0
    state.registered[i0] = (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    state.registered[j0] = (init_pair["R"], init_pair["t"])
    state.registration_order = [i0, j0]

    # ---------------- Stage: two-view triangulation ------------------------
    tri_stats = triangulate_new_points(state, cfg)
    timings["triangulation"] = tri_stats["seconds"]
    logger.info("Two-view triangulation added %d points", tri_stats["added"])
    if not state.points3d:
        timings["total"] = time.perf_counter() - start_time
        return _finish_failure(
            state, cfg, output_dir, source, extra_dataset_meta,
            "two_view_triangulation",
            "No points passed two-view triangulation filters",
            timings, save_outputs,
            extra_metrics={
                "num_matches_total": total_match_count,
                "num_matches_verified": int(match_verification.get("matches_after", total_match_count)),
                "match_verification": match_verification,
                "tracks": track_stats,
                "initial_pair": {
                    "first_image_index": i0,
                    "second_image_index": j0,
                    "n_inliers": int(init_pair["n_inliers"]),
                    "median_angle_deg": float(init_pair["median_angle_deg"]),
                    "homography_ratio": float(init_pair["homography_ratio"]),
                },
                "two_view_triangulation": tri_stats,
            },
        )

    pnp_records: List[Dict[str, Any]] = []
    ba_history: List[Dict[str, Any]] = []
    outlier_removals_total = 0
    pnp_cfg = cfg.get("pnp", {})
    ba_cfg = cfg.get("bundle_adjustment", {})
    local_window = int(ba_cfg.get("local_window", 5))
    global_every = int(ba_cfg.get("global_every", 5))
    global_every = max(0, global_every)

    def register_stage_time(key: str, seconds: float) -> None:
        timings[key] = timings.get(key, 0.0) + float(seconds)

    # ---------------- Stage: incremental registration ----------------------
    step_counter = 0
    stop_reason = "all images registered"
    while len(state.registered) < len(images_list):
        step_counter += 1
        # Rank unregistered images by number of available 2D-3D matches.
        candidates: List[Tuple[int, int]] = []
        for img in range(len(images_list)):
            if img in state.registered:
                continue
            count = 0
            for tid in state.tracks_by_image.get(img, []):
                if tid in state.points3d:
                    count += 1
            if count > 0:
                candidates.append((count, img))
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        min_inliers = int(pnp_cfg.get("min_inliers", 30))
        if not candidates or candidates[0][0] < min_inliers:
            max_count = candidates[0][0] if candidates else 0
            stop_reason = (
                f"remaining images have too few 2D-3D correspondences "
                f"(max={max_count}, min_inliers={min_inliers})"
            )
            logger.warning("Stopping incremental stage: %s", stop_reason)
            break

        registered_this_round = False
        for count, img in candidates:
            if count < min_inliers:
                continue
            tids = [tid for tid in state.tracks_by_image.get(img, []) if tid in state.points3d]
            X_corr = np.stack([state.points3d[tid] for tid in tids])
            uv_corr = np.stack(
                [state.keypoints[img][state.tracks[tid][img]] for tid in tids]
            )
            seed_pnp = seed + 100003 * step_counter + 7919 * img
            t_pnp = time.perf_counter()
            pnp_res = pnp_ransac(
                X_corr, uv_corr, state.K,
                threshold_px=float(pnp_cfg.get("reproj_threshold_px", 4.0)),
                confidence=float(pnp_cfg.get("ransac_confidence", 0.999)),
                max_iters=int(pnp_cfg.get("ransac_max_iters", 2000)),
                seed=seed_pnp,
                planar_tol=float(pnp_cfg.get("planar_singular_ratio", 0.01)),
                min_inliers=min_inliers,
            )
            record: Dict[str, Any] = {
                "image_index": int(img),
                "image_name": names[img],
                "n_correspondences": int(len(tids)),
                "n_inliers": int(pnp_res["n_inliers"]),
                "inlier_ratio": float(pnp_res["inlier_ratio"]),
                "n_iterations": int(pnp_res["n_iterations"]),
                "planar_rejections": int(pnp_res["planar_rejections"]),
                "planar_input": bool(pnp_res["planar_input"]),
                "accepted": False,
                "reason": None,
            }
            if not pnp_res["success"] or pnp_res["R"] is None:
                if pnp_res["planar_input"]:
                    record["reason"] = (
                        "DLT PnP degenerate: 3D correspondences nearly planar "
                        f"(planar_rejections={pnp_res['planar_rejections']})"
                    )
                elif pnp_res["n_inliers"] < min_inliers:
                    record["reason"] = (
                        f"inliers {pnp_res['n_inliers']} < minimum {min_inliers}"
                    )
                else:
                    record["reason"] = "PnP RANSAC failed"
                record["seconds"] = time.perf_counter() - t_pnp
                register_stage_time("pnp", record["seconds"])
                pnp_records.append(record)
                logger.debug(
                    "Rejected image %d (%s): %s", img, names[img], record["reason"]
                )
                continue

            inl_mask = np.asarray(pnp_res["inliers"], dtype=bool)
            R_pnp = np.asarray(pnp_res["R"], dtype=np.float64)
            t_pnp_vec = np.asarray(pnp_res["t"], dtype=np.float64).ravel()
            try:
                R_ref, t_ref, refine_err = refine_pose(
                    X_corr[inl_mask], uv_corr[inl_mask], state.K,
                    R_pnp, t_pnp_vec,
                )
            except Exception as exc:  # numerical failure of refinement
                R_ref, t_ref, refine_err = R_pnp, t_pnp_vec, float("nan")
                logger.warning("Pose refinement failed for image %d: %s", img, exc)
            # Re-evaluate inliers with refined pose.
            errs_ref = pnp_residuals(X_corr, uv_corr, state.K, R_ref, t_ref)
            refined_mask = np.isfinite(errs_ref) & (
                errs_ref <= float(pnp_cfg.get("reproj_threshold_px", 4.0))
            )
            n_refined_inliers = int(np.count_nonzero(refined_mask))
            if n_refined_inliers < min_inliers:
                record["reason"] = (
                    f"after pose refinement inliers {n_refined_inliers} < "
                    f"minimum {min_inliers}"
                )
                record["seconds"] = time.perf_counter() - t_pnp
                register_stage_time("pnp", record["seconds"])
                pnp_records.append(record)
                continue
            # One second refinement on the updated inlier set if it changed.
            if n_refined_inliers != int(np.count_nonzero(inl_mask)):
                try:
                    R_ref, t_ref, refine_err = refine_pose(
                        X_corr[refined_mask], uv_corr[refined_mask], state.K,
                        R_ref, t_ref,
                    )
                    errs_ref = pnp_residuals(X_corr, uv_corr, state.K, R_ref, t_ref)
                    refined_mask = np.isfinite(errs_ref) & (
                        errs_ref <= float(pnp_cfg.get("reproj_threshold_px", 4.0))
                    )
                    n_refined_inliers = int(np.count_nonzero(refined_mask))
                except Exception:
                    pass
            state.registered[img] = (R_ref, t_ref)
            state.registration_order.append(img)
            record.update(
                {
                    "accepted": True,
                    "n_inliers": n_refined_inliers,
                    "inlier_ratio": n_refined_inliers / max(1, len(tids)),
                    "refine_mean_error_px": float(refine_err),
                    "seconds": time.perf_counter() - t_pnp,
                }
            )
            register_stage_time("pnp", record["seconds"])
            pnp_records.append(record)
            logger.info(
                "Registered image %d (%s): inliers=%d/%d, iterations=%d, err=%.2f px",
                img, names[img], n_refined_inliers, len(tids),
                record["n_iterations"], refine_err,
            )
            registered_this_round = True
            break

        if not registered_this_round:
            stop_reason = "all remaining candidate images failed PnP inlier check"
            logger.warning("Stopping incremental stage: %s", stop_reason)
            break

        # Triangulate newly observable tracks.
        tri_res = triangulate_new_points(state, cfg)
        register_stage_time("triangulation", tri_res["seconds"])
        if tri_res["added"] > 0:
            logger.debug(
                "Triangulation added %d points (total %d)",
                tri_res["added"], tri_res["total_points"],
            )

        registrations_since_init = len(state.registration_order) - 2
        if ba_mode == "full":
            if local_window > 0 and len(state.registration_order) > 2:
                t_ba = time.perf_counter()
                local_res = run_local_ba(state, cfg, window=local_window)
                register_stage_time("local_ba", time.perf_counter() - t_ba)
                if local_res is not None:
                    t_clean = time.perf_counter()
                    clean_res = clean_outlier_points(state, cfg)
                    outlier_removals_total += clean_res["n_removed"]
                    register_stage_time("outlier_removal", time.perf_counter() - t_clean)
                    ba_history.append(
                        {
                            "step": int(step_counter),
                            "scope": "local",
                            "active_cameras": local_res.get("active_cameras", []),
                            "n_cameras_optimized": int(local_res.get("n_cameras_optimized", 0)),
                            "n_points_optimized": int(local_res.get("n_points_optimized", 0)),
                            "n_observations": int(local_res.get("n_observations", 0)),
                            "before": local_res.get("before", {}),
                            "after": local_res.get("after", {}),
                            "nfev": int(local_res.get("nfev", 0)),
                            "success": bool(local_res.get("success", True)),
                            "gauge_scale": float(local_res.get("gauge_scale", 1.0)),
                            "outliers_removed": int(clean_res["n_removed"]),
                            "seconds": float(local_res.get("seconds", 0.0)),
                        }
                    )
            if (
                global_every > 0
                and registrations_since_init > 0
                and registrations_since_init % global_every == 0
            ):
                t_ba = time.perf_counter()
                global_res = run_global_ba(state, cfg)
                register_stage_time("global_ba", time.perf_counter() - t_ba)
                t_clean = time.perf_counter()
                clean_res = clean_outlier_points(state, cfg)
                outlier_removals_total += clean_res["n_removed"]
                register_stage_time("outlier_removal", time.perf_counter() - t_clean)
                ba_history.append(
                    {
                        "step": int(step_counter),
                        "scope": "global",
                        "n_cameras_optimized": int(global_res.get("n_cameras_optimized", 0)),
                        "n_points_optimized": int(global_res.get("n_points_optimized", 0)),
                        "n_observations": int(global_res.get("n_observations", 0)),
                        "before": global_res.get("before", {}),
                        "after": global_res.get("after", {}),
                        "nfev": int(global_res.get("nfev", 0)),
                        "success": bool(global_res.get("success", True)),
                        "outliers_removed": int(clean_res["n_removed"]),
                        "seconds": float(global_res.get("seconds", 0.0)),
                    }
                )

    # ---------------- Stage: final BA --------------------------------------
    pre_ba_errors = observation_errors(
        state.registered, state.points3d, state_observations(state), state.K
    )
    final_ba_result: Optional[Dict[str, Any]] = None
    if ba_mode in ("full", "final") and state.points3d:
        t_ba = time.perf_counter()
        final_ba_result = run_global_ba(state, cfg)
        register_stage_time("global_ba", time.perf_counter() - t_ba)
        t_clean = time.perf_counter()
        clean_res = clean_outlier_points(state, cfg)
        outlier_removals_total += clean_res["n_removed"]
        register_stage_time("outlier_removal", time.perf_counter() - t_clean)
        ba_history.append(
            {
                "step": int(step_counter),
                "scope": "global_final",
                "n_cameras_optimized": int(final_ba_result.get("n_cameras_optimized", 0)),
                "n_points_optimized": int(final_ba_result.get("n_points_optimized", 0)),
                "n_observations": int(final_ba_result.get("n_observations", 0)),
                "before": final_ba_result.get("before", {}),
                "after": final_ba_result.get("after", {}),
                "nfev": int(final_ba_result.get("nfev", 0)),
                "success": bool(final_ba_result.get("success", True)),
                "outliers_removed": int(clean_res["n_removed"]),
                "seconds": float(final_ba_result.get("seconds", 0.0)),
            }
        )
    final_obs = state_observations(state)
    post_ba_errors = observation_errors(
        state.registered, state.points3d, final_obs, state.K
    )
    timings["total"] = time.perf_counter() - start_time

    # ---------------- Metrics ----------------------------------------------
    final_reproj = error_stats(post_ba_errors)
    before_reproj = error_stats(pre_ba_errors)
    accepted_pnp = [r for r in pnp_records if r["accepted"]]
    pnp_inlier_ratios = [r["inlier_ratio"] for r in accepted_pnp]
    track_stats_points = track_length_stats(state.tracks, state.points3d)
    n_images = len(images_list)
    n_reg = len(state.registered)
    def _ba_summary(res: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if res is None:
            return None
        keys = [
            "scope", "before", "after", "success", "status", "message",
            "nfev", "njev", "initial_cost", "optimality",
            "n_cameras_optimized", "n_points_optimized", "n_observations",
            "scale_factor_applied", "seconds", "gauge_scale",
        ]
        return {k: res.get(k) for k in keys if k in res}

    metrics: Dict[str, Any] = {
        "success": True,
        "failure_stage": None,
        "failure_reason": None,
        "dataset": dataset_metadata(
            images_list, source, cfg, extra_dataset_meta
        ),
        "config_summary": {
            "seed": seed,
            "detector": cfg.get("features", {}).get("detector"),
            "ratio": cfg.get("matching", {}).get("ratio"),
            "cross_check": cfg.get("matching", {}).get("cross_check"),
            "window": cfg.get("matching", {}).get("window"),
            "exhaustive": cfg.get("matching", {}).get("exhaustive"),
            "ransac_threshold_px": cfg.get("two_view", {}).get("ransac_threshold_px"),
            "ba_mode": ba_mode,
        },
        "num_images": n_images,
        "registered_images": n_reg,
        "unregistered_images": n_images - n_reg,
        "registered_ratio": n_reg / max(1, n_images),
        "registered_image_indices": sorted(int(c) for c in state.registered.keys()),
        "unregistered_image_indices": sorted(
            i for i in range(n_images) if i not in state.registered
        ),
        "num_points": len(state.points3d),
        "num_matches_total": total_match_count,
        "num_matches_verified": int(match_verification.get("matches_after", total_match_count)),
        "match_verification": match_verification,
        "mean_track_length": float(track_stats_points["mean_track_length"]),
        "median_track_length": float(track_stats_points["median_track_length"]),
        "max_track_length": int(track_stats_points["max_track_length"]),
        "tracks": track_stats,
        "feature_counts": _feature_count_stats(state.keypoints),
        "reprojection_before_ba": before_reproj,
        "reprojection_after_ba": final_reproj,
        "reprojection_final": final_reproj,
        "ransac_inlier_ratio": float(np.mean(pnp_inlier_ratios)) if pnp_inlier_ratios else 0.0,
        "initial_pair_ransac_inlier_ratio": float(init_pair["inlier_ratio"]),
        "initial_pair": {
            "first_image_index": i0,
            "second_image_index": j0,
            "first_image_name": names[i0],
            "second_image_name": names[j0],
            "n_inliers": int(init_pair["n_inliers"]),
            "inlier_ratio": float(init_pair["inlier_ratio"]),
            "median_angle_deg": float(init_pair["median_angle_deg"]),
            "homography_ratio": float(init_pair["homography_ratio"]),
            "ransac_iterations": int(init_pair["ransac_iterations"]),
            "match_count": int(init_pair["match_count"]),
            "selection_stats": init_pair.get("stats", {}),
        },
        "pnp": {
            "attempts": pnp_records,
            "n_rejected": sum(1 for r in pnp_records if not r["accepted"]),
            "n_accepted": len(accepted_pnp),
            "mean_inlier_ratio": float(np.mean(pnp_inlier_ratios)) if pnp_inlier_ratios else 0.0,
            "total_planar_rejections": int(sum(r["planar_rejections"] for r in pnp_records)),
        },
        "ba": {
            "mode": ba_mode,
            "history": ba_history,
            "outliers_removed_total": int(outlier_removals_total),
            "final_bundle_stats": _ba_summary(final_ba_result),
        },
        "incremental": {
            "registration_order": [int(c) for c in state.registration_order],
            "stop_reason": stop_reason,
        },
        "timings": timings,
        "outputs": {},
    }
    if gt_par is not None:
        metrics["ground_truth"] = evaluate_against_ground_truth(
            state.registered, names, gt_par
        )
    result: Dict[str, Any] = {
        "success": True,
        "state": state,
        "metrics": metrics,
        "pre_ba_errors": pre_ba_errors,
        "post_ba_errors": post_ba_errors,
        "ba_history": ba_history,
        "pnp_records": pnp_records,
        "initial_pair": init_pair,
        "failure_stage": None,
        "failure_reason": None,
    }
    if save_outputs:
        result["metrics"]["outputs"] = save_reconstruction_outputs(
            state, result, cfg, output_dir
        )
        if output_dir is not None:
            export_metrics_json(Path(output_dir) / "metrics.json", result["metrics"])
    return result


def _finish_failure(
    state: ReconstructionState,
    cfg: Dict[str, Any],
    output_dir: Optional[str | Path],
    source: str,
    extra_dataset_meta: Optional[Dict[str, Any]],
    stage: str,
    reason: str,
    timings: Dict[str, float],
    save_outputs: bool,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Finalize a failed run, saving consistent outputs if requested."""
    timings["total"] = timings.get("total", 0.0)
    result = _empty_failure_result(
        state, cfg, stage, reason, timings, extra_metrics=extra_metrics
    )
    result["metrics"]["dataset"] = dataset_metadata(
        state.images, source, cfg, extra_dataset_meta
    )
    result["metrics"]["config_summary"] = {
        "seed": int(cfg.get("seed", 0)),
        "detector": cfg.get("features", {}).get("detector"),
        "ratio": cfg.get("matching", {}).get("ratio"),
        "ransac_threshold_px": cfg.get("two_view", {}).get("ransac_threshold_px"),
        "ba_mode": cfg.get("bundle_adjustment", {}).get("mode", "full"),
    }
    if save_outputs:
        result["metrics"]["outputs"] = save_reconstruction_outputs(
            state, result, cfg, output_dir
        )
        if output_dir is not None:
            export_metrics_json(Path(output_dir) / "metrics.json", result["metrics"])
    return result


def save_reconstruction_outputs(
    state: ReconstructionState,
    result: Dict[str, Any],
    cfg: Dict[str, Any],
    output_dir: Optional[str | Path],
) -> Dict[str, str]:
    """Write PLY, cameras.json, config, match figure, 3D plot and histogram."""
    if output_dir is None:
        output_dir = cfg.get("output", {}).get("dir", "results")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    save_config(cfg, out / "config_used.yaml")
    paths["config"] = str(out / "config_used.yaml")

    colors = estimate_point_colors(
        state.images, state.keypoints, state.tracks, state.points3d
    )
    export_ply(out / "points.ply", state.points3d, colors)
    paths["points_ply"] = str(out / "points.ply")

    export_cameras_json(
        out / "cameras.json",
        state.registered,
        state.image_names,
        state.K,
        extra={
            "first_camera_index": state.first_camera,
            "second_camera_index": state.second_camera,
        },
    )
    paths["cameras_json"] = str(out / "cameras.json")

    # Match visualization: use initial pair if available, otherwise pair with
    # the most matches.
    if state.matches and state.keypoints:
        init = result.get("initial_pair") if isinstance(result, dict) else None
        if init is not None:
            pair = (int(init["i"]), int(init["j"]))
        else:
            pair = max(state.matches.keys(), key=lambda k: len(state.matches[k]))
        m = state.matches.get(pair)
        if m is not None and len(m) > 0:
            try:
                save_match_visualization(
                    state.images[pair[0]], state.images[pair[1]],
                    state.keypoints[pair[0]], state.keypoints[pair[1]],
                    m, out / "match_visualization.png",
                    max_matches=80, seed=int(cfg.get("seed", 0)),
                )
                paths["match_visualization"] = str(out / "match_visualization.png")
            except Exception as exc:
                logger.warning("Could not save match visualization: %s", exc)

    # 3D plot.
    try:
        tids = sorted(state.points3d.keys())
        pts_arr = (
            np.stack([state.points3d[t] for t in tids])
            if tids else np.zeros((0, 3))
        )
        col_arr = (
            np.stack([colors[t] for t in tids])
            if tids else np.zeros((0, 3), dtype=np.uint8)
        )
        save_3d_plot(pts_arr, col_arr, state.registered, out / "reconstruction_3d.png")
        paths["reconstruction_3d"] = str(out / "reconstruction_3d.png")
    except Exception as exc:
        logger.warning("Could not save 3D plot: %s", exc)

    # Histogram before/after BA.
    try:
        save_reprojection_histogram(
            result.get("pre_ba_errors"),
            result.get("post_ba_errors"),
            out / "reprojection_histogram.png",
        )
        paths["reprojection_histogram"] = str(out / "reprojection_histogram.png")
    except Exception as exc:
        logger.warning("Could not save reprojection histogram: %s", exc)
    return paths
