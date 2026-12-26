"""Tests for generic RANSAC, normalized 8-point, essential matrix and homography."""

from __future__ import annotations

import numpy as np
import pytest

from sfm.epipolar import (
    decompose_essential,
    enforce_essential,
    essential_from_fundamental,
    estimate_fundamental_ransac,
    estimate_homography_ransac,
    fundamental_8point,
    homography_dlt,
    homography_transfer_error_squared,
    normalize_points,
    recover_pose_from_essential,
    sampson_error_squared,
)
from sfm.metrics import rotation_error_deg
from sfm.ransac import ransac
from sfm.synthetic import make_two_view_scene


def test_generic_ransac_line_fit_with_outliers_and_reproducibility():
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 10.0, 80)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.02, size=len(x))
    outlier_idx = rng.choice(len(x), size=int(0.25 * len(x)), replace=False)
    y[outlier_idx] += rng.uniform(3.0, 6.0, size=len(outlier_idx))
    data = np.column_stack([x, y])

    def fit_model(data_arr, idx):
        pts = data_arr[idx]
        A = np.column_stack([pts[:, 0], np.ones(len(pts))])
        slope, intercept = np.linalg.lstsq(A, pts[:, 1], rcond=None)[0]
        return np.array([slope, intercept])

    def residual(model, data_arr):
        return np.abs(data_arr[:, 1] - (model[0] * data_arr[:, 0] + model[1]))

    res = ransac(
        data=data, n_data=len(data), sample_size=2, fit_model=fit_model,
        residual_fn=residual, threshold=0.15, max_iters=500, confidence=0.999,
        seed=1, min_inliers=40, refit=True,
    )
    assert res.success
    assert res.n_inliers >= 55
    assert res.model[0] == pytest.approx(2.0, abs=0.02)
    assert res.model[1] == pytest.approx(1.0, abs=0.05)
    assert res.n_iterations <= 500
    assert res.inlier_ratio == pytest.approx(res.n_inliers / len(data))

    res2 = ransac(
        data=data, n_data=len(data), sample_size=2, fit_model=fit_model,
        residual_fn=residual, threshold=0.15, max_iters=500, confidence=0.999,
        seed=1, min_inliers=40, refit=True,
    )
    assert np.allclose(res.model, res2.model)
    assert np.array_equal(res.inliers, res2.inliers)
    assert res.n_iterations == res2.n_iterations

    too_few = ransac(data, n_data=1, sample_size=2, fit_model=fit_model,
                     residual_fn=residual, threshold=1.0)
    assert not too_few.success and too_few.n_inliers == 0


def test_normalize_points_centroid_and_scale():
    pts = np.array([[10.0, 20.0], [30.0, 20.0], [20.0, 40.0], [20.0, 0.0]])
    norm, T = normalize_points(pts)
    assert np.allclose(norm.mean(axis=0), 0.0, atol=1e-12)
    assert np.mean(np.linalg.norm(norm, axis=1)) == pytest.approx(np.sqrt(2.0))
    h = np.column_stack([pts, np.ones(len(pts))])
    transformed = (T @ h.T).T
    assert np.allclose(transformed[:, :2] / transformed[:, 2:3], norm)


def test_normalized_8point_exact_and_minimal_sample():
    scene = make_two_view_scene(n_points=120, noise_px=0.0, seed=3)
    pts1, pts2 = scene["observations"]
    F = fundamental_8point(pts1, pts2)
    assert F.shape == (3, 3)
    assert np.linalg.matrix_rank(F, tol=1e-8) <= 2 or abs(np.linalg.det(F)) < 1e-8
    err = np.sqrt(sampson_error_squared(F, pts1, pts2))
    assert np.all(np.isfinite(err))
    assert np.max(err) < 1e-6

    # Minimal 8-point sample must work (requires full SVD).
    F8 = fundamental_8point(pts1[:8], pts2[:8])
    assert F8.shape == (3, 3) and np.all(np.isfinite(F8))
    assert np.sqrt(sampson_error_squared(F8, pts1[:8], pts2[:8])).max() < 1e-6
    with pytest.raises(ValueError):
        fundamental_8point(pts1[:7], pts2[:7])


def test_essential_and_pose_recovery_noise_free():
    scene = make_two_view_scene(n_points=140, noise_px=0.0, seed=5)
    K = scene["K"]
    pts1, pts2 = scene["observations"]
    F = fundamental_8point(pts1, pts2)
    E = essential_from_fundamental(F, K)
    _, s, _ = np.linalg.svd(E)
    assert s[0] == pytest.approx(s[1], rel=1e-6)
    assert abs(s[2]) < 1e-8
    assert np.allclose(E, enforce_essential(E), atol=1e-8)

    candidates = decompose_essential(E)
    assert len(candidates) == 4
    for R, t in candidates:
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-7)
        assert np.linalg.det(R) == pytest.approx(1.0)
        assert np.linalg.norm(t) == pytest.approx(1.0)

    rec = recover_pose_from_essential(E, pts1, pts2, K=K)
    assert rec["n_in_front"] >= 0.95 * len(scene["points3d"])
    assert rotation_error_deg(rec["R"], scene["R1_gt"]) < 1e-3
    t_true = scene["t1_gt"] / np.linalg.norm(scene["t1_gt"])
    t_est = rec["t"] / np.linalg.norm(rec["t"])
    cos = np.clip(np.dot(t_true, t_est), -1.0, 1.0)
    assert np.degrees(np.arccos(cos)) < 1e-3
    # Triangulated points agree with ground-truth 3D points.
    assert np.allclose(rec["points3d"], scene["points3d"], atol=1e-5)


def test_fundamental_ransac_with_30_percent_outliers():
    scene = make_two_view_scene(
        n_points=180, noise_px=0.15, outlier_fraction=0.30, seed=7
    )
    K = scene["K"]
    pts1, pts2 = scene["observations"]
    res = estimate_fundamental_ransac(
        pts1, pts2, K=K, threshold_px=1.5, confidence=0.999,
        max_iters=2000, seed=3, min_inliers=80,
    )
    assert res["success"] and res["F"] is not None and res["E"] is not None
    inliers = np.asarray(res["inliers"], dtype=bool)
    true_inliers = ~scene["outlier_mask"]
    assert np.count_nonzero(inliers & true_inliers) >= 0.9 * np.count_nonzero(true_inliers)
    assert res["n_inliers"] >= 100
    rec = recover_pose_from_essential(
        res["E"], pts1[inliers], pts2[inliers], K=K
    )
    assert rotation_error_deg(rec["R"], scene["R1_gt"]) < 1.0
    t_true = scene["t1_gt"] / np.linalg.norm(scene["t1_gt"])
    t_est = rec["t"] / np.linalg.norm(rec["t"])
    angle = np.degrees(np.arccos(np.clip(np.dot(t_true, t_est), -1.0, 1.0)))
    assert angle < 5.0
    assert rec["n_in_front"] >= 0.8 * res["n_inliers"]


def test_homography_dlt_and_ransac_with_outliers():
    rng = np.random.default_rng(11)
    src = rng.uniform(0, [640, 480], size=(100, 2))
    # Projective homography with mild perspective.
    H_true = np.array(
        [[0.95, 0.08, 40.0], [-0.05, 1.02, -25.0], [1e-4, -7e-5, 1.0]],
        dtype=np.float64,
    )
    h = np.column_stack([src, np.ones(len(src))])
    proj = h @ H_true.T
    dst = proj[:, :2] / proj[:, 2:3]
    H_est = homography_dlt(src, dst)
    err = homography_transfer_error_squared(H_est, src, dst)
    assert np.sqrt(np.max(err)) < 1e-8

    # Add 30% outliers and recover with RANSAC.
    dst_noisy = dst + rng.normal(0.0, 0.1, size=dst.shape)
    out_idx = rng.choice(len(src), size=30, replace=False)
    dst_noisy[out_idx] = rng.uniform(0, [640, 480], size=(30, 2))
    res = estimate_homography_ransac(
        src, dst_noisy, threshold_px=2.0, confidence=0.999,
        max_iters=1000, seed=2,
    )
    assert res["success"] and res["H"] is not None
    assert res["n_inliers"] >= 65
    inlier_mask = np.asarray(res["inliers"], dtype=bool)
    assert np.count_nonzero(inlier_mask & np.isin(np.arange(len(src)), out_idx)) <= 2

    # Perfect data has zero transfer error.
    zero_err = homography_transfer_error_squared(H_true, src, dst)
    assert np.max(zero_err) < 1e-10
